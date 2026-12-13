"""Unit tests for fast_call (<2 s edge model path) and RX-only CAN ingest unit/daemon."""
from __future__ import annotations

import configparser
import datetime as dt
import os
import sqlite3
import tempfile
import unittest

from demo import catalogue as cat
from demo import store as store_mod
from demo.agent import fast_call as fc
from demo.agent import loop as loop_mod
from demo.tests import helpers
from ingest import can_fd, rx_only


class _FakeFastModel:
    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list[dict] = []
        self.stream_calls = 0

    def call(self, messages, grammar: str, max_tokens: int) -> str:
        self.calls.append({"messages": messages, "grammar": grammar, "max_tokens": max_tokens})
        return self.replies.pop(0)

    def stream(self, messages, max_tokens: int):
        self.stream_calls += 1
        yield "should not be called for factual fast_call"


class FastCallTests(unittest.TestCase):
    def test_prompt_is_compact_and_omits_history_unless_followup(self):
        sys_txt = fc.fast_system_text()
        self.assertLess(len(sys_txt), 1100, "fast system prompt must stay ~210 tokens")
        prev = [{"q": "prior question", "tool": "signal_daily_mean", "args": {"signal": "speed_kmh"}}]
        m_standalone = fc.build_fast_messages("Average battery temp on 2026-10-05?", prev)
        self.assertNotIn("prev=", m_standalone[1]["content"])
        m_followup = fc.build_fast_messages("What about highway for that?", prev)
        self.assertIn("prev=", m_followup[1]["content"])

    def test_parse_all_four_fast_call_shapes(self):
        t, a, _ = fc.parse_fast_call("signal_daily_mean battery_temp_c", ["2026-10-03", "2026-10-07"], "daily temp")
        self.assertEqual(t, "signal_daily_mean")
        self.assertEqual(a["signal"], "battery_temp_c")
        self.assertEqual((a["start_day"], a["end_day"]), ("2026-10-03", "2026-10-07"))

        t2, a2, _ = fc.parse_fast_call("find_events ADAS_DISENGAGE", ["2026-10-01", "2026-10-21"], "ADAS takeovers")
        self.assertEqual((t2, a2["event_type"]), ("find_events", "ADAS_DISENGAGE"))

        t3, a3, _ = fc.parse_fast_call(
            "signal_before_event BATTERY_OVERHEAT_WARN speed_kmh",
            ["2026-10-19"],
            "speed 20 minutes before overheat",
        )
        self.assertEqual((t3, a3["event_type"], a3["signal"], a3["minutes_before"]),
                         ("signal_before_event", "BATTERY_OVERHEAT_WARN", "speed_kmh", 20))

        t4, a4, _ = fc.parse_fast_call("list_dtcs", ["2026-10-01", "2026-10-21"], "active faults")
        self.assertEqual(t4, "list_dtcs")
        self.assertEqual((a4["start_day"], a4["end_day"]), ("2026-10-01", "2026-10-21"))

    def test_agent_loop_fast_call_answers_in_one_model_call_without_stream(self):
        db = helpers.demo_db()
        try:
            fake = _FakeFastModel(["signal_daily_mean battery_temp_c"])
            loop = loop_mod.AgentLoop(
                model=fake,
                run_tool=loop_mod.default_run_tool(db, "synthetic"),
                reference_day=dt.date(2026, 10, 21),
                now_iso="2026-10-21T12:00",
                fast_call=True,
            )
            res = loop.ask("Average battery temperature on 2026-10-05?")
            self.assertEqual(res.path, "model")
            self.assertEqual(res.tool, "signal_daily_mean")
            self.assertEqual(len(fake.calls), 1)
            self.assertEqual(fake.stream_calls, 0)
            self.assertIn("°C", res.answer)
            self.assertIn("2026-10-05", res.call_text)
        finally:
            helpers.cleanup()


class RxOnlyIngestTests(unittest.TestCase):
    def test_rx_only_decodes_can_fd_frames_to_sqlite_with_zero_tx_symbols(self):
        import ast

        with open(rx_only.__file__, encoding="utf-8") as fh:
            src = fh.read()
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, ("send", "sendto", "sendall", "sendmsg", "VcanTx"))
            elif isinstance(node, ast.Name):
                self.assertNotEqual(node.id, "VcanTx")

        ad = can_fd.CanFdAdapter()
        msg_name = next(iter(ad.by_name))
        msg = ad.by_name[msg_name]
        sigs = {name: 10.0 for name in msg.signals}
        good_frames = ad.encode({"payload": {"message": msg_name, "signals": sigs}})
        with tempfile.TemporaryDirectory() as tmp:
            dbp = os.path.join(tmp, "rx.sqlite")
            conn = sqlite3.connect(dbp)
            conn.executescript(store_mod.SCHEMA)
            summary = rx_only.ingest_frames_to_store(
                good_frames + [b"\x00\x01"],  # 1 valid + 1 malformed
                conn,
                ad,
                now_fn=lambda: float(cat.BASE_TS),
            )
            self.assertEqual(summary["rx_frames"], len(good_frames) + 1)
            self.assertEqual(summary["decode_errors"], 1)
            self.assertGreater(summary["signals_written"], 0)
            conn.close()

    def test_rx_only_systemd_unit_denies_transmit_syscalls(self):
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        unit_path = os.path.join(repo, "deploy", "systemd", "vehiclegpt-ingest-rx.service")
        cp = configparser.ConfigParser(strict=False, interpolation=None)
        cp.optionxform = str
        cp.read(unit_path, encoding="utf-8")
        svc = cp["Service"]
        with open(unit_path, encoding="utf-8") as fh:
            raw_unit = fh.read()
        self.assertIn("ingest.rx_only", svc["ExecStart"])
        self.assertEqual(svc["RestrictAddressFamilies"], "AF_CAN")
        self.assertIn("SystemCallFilter=@system-service", raw_unit)
        self.assertIn("SystemCallFilter=~sendto sendmsg sendmmsg", raw_unit)
        self.assertEqual(svc["NoNewPrivileges"], "yes")

    def test_documents_seccomp_does_not_block_os_write_on_socket(self):
        """Explicitly documents the known seccomp limit: write() on a socket fd is NOT blocked
        (because SQLite requires write()); kernel-enforced one-way isolation needs cangw + netns."""
        import socket

        s1, s2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            n = os.write(s1.fileno(), b"can-frame-bytes")
            self.assertEqual(n, 15)
            self.assertEqual(s2.recv(64), b"can-frame-bytes")
        finally:
            s1.close()
            s2.close()


if __name__ == "__main__":
    unittest.main()
