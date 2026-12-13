"""Unit tests for fast_call client-side early stop and static template caching."""
from __future__ import annotations

import http.server
import json
import os
import threading
import unittest
from pathlib import Path

from demo import catalogue as cat
from demo.agent import backend as agent_backend
from demo.agent import fast_call as fast_mod
from demo.llm import LlamaClient

ROOT = Path(__file__).resolve().parents[1]


class FastCallEarlyStopTests(unittest.TestCase):
    def test_valid_fast_calls_universe_and_byte_identity(self):
        cands = fast_mod.valid_fast_calls(None)
        expected_n = (
            len(fast_mod.SIGNAL_TOOLS) * len(cat.SIGNAL_IDS)
            + len(fast_mod.EVENT_TOOLS) * len(cat.EVENT_IDS)
            + len(fast_mod.PAIR_TOOLS) * len(cat.EVENT_IDS) * len(cat.SIGNAL_IDS)
            + len(fast_mod.NO_SLOT_TOOLS)
        )
        self.assertEqual(len(cands), expected_n)
        self.assertEqual(len(set(cands)), expected_n)

        # Every valid string must resolve byte-identically under prefix streaming
        for target in cands:
            resolved = None
            stop_idx = None
            for i in range(1, len(target) + 1):
                r = fast_mod.resolve_early_stop(target[:i], cands)
                if r is not None:
                    resolved = r
                    stop_idx = i
                    break
            self.assertEqual(resolved, target, f"early-stop mismatch for {target!r}")
            self.assertIsNotNone(stop_idx)
            # For long pair/event/signal calls we must stop strictly before the end
            if " " in target:
                self.assertLess(stop_idx, len(target), f"expected early stop before end for {target!r}")

    def test_all_300_dev_items_early_stop_byte_identical(self):
        dev_res_path = ROOT / "results" / "pi5" / "v2_eval" / "dev_v2_postfix.json"
        self.assertTrue(dev_res_path.is_file(), f"missing {dev_res_path}")
        records = json.loads(dev_res_path.read_text(encoding="utf-8"))["passes"][0]["records"]
        cands = fast_mod.valid_fast_calls(None)
        n = 0
        for item in records:
            tool = item["gold_tool"]
            args = item["gold_args"]
            if tool in fast_mod.SIGNAL_TOOLS:
                raw = f"{tool} {args['signal']}"
            elif tool in fast_mod.EVENT_TOOLS:
                raw = f"{tool} {args['event_type']}"
            elif tool in fast_mod.PAIR_TOOLS:
                raw = f"{tool} {args['event_type']} {args['signal']}"
            else:
                raw = tool
            self.assertIn(raw, cands)
            resolved = None
            for i in range(1, len(raw) + 1):
                r = fast_mod.resolve_early_stop(raw[:i], cands)
                if r is not None:
                    resolved = r
                    break
            self.assertEqual(resolved, raw)
            n += 1
        self.assertEqual(n, 300)

    def test_stop_strings_disambiguate_all_53_valid_fast_calls(self):
        cands = fast_mod.valid_fast_calls(None)
        stops = fast_mod.fast_call_stop_strings(None)
        for target in cands:
            hit_prefix = None
            for i in range(1, len(target) + 1):
                sub = target[:i]
                if any(sub.endswith(sw) for sw in stops):
                    hit_prefix = sub
                    break
            self.assertIsNotNone(hit_prefix, f"no stop string matched {target!r}")
            self.assertEqual(fast_mod.resolve_early_stop(hit_prefix, cands), target)

    def test_stop_strings_never_collide_prematurely_with_any_enum_or_grammar_slot(self):
        """Exhaustive proof over all grammar enums/tools: no stop string can match prematurely.

        The fast_call GBNF grammar emits ONLY fixed catalogue tool, event, and signal identifiers
        (never free-form user text or numbers). Verify that for every one of the 17 stop strings
        and every valid output string (and every enum token), any occurrence of the stop string
        strictly and uniquely identifies the full candidate without ambiguity.
        """
        cands = fast_mod.valid_fast_calls(None)
        stops = fast_mod.fast_call_stop_strings(None)
        self.assertEqual(len(stops), 17)

        # 1. Every individual enum value (tool, signal, event) contains no stop string that would
        #    cause an ambiguous prefix inside any valid candidate.
        for sw in stops:
            for target in cands:
                idx = target.find(sw)
                while idx != -1:
                    prefix_at_hit = target[: idx + len(sw)]
                    resolved = fast_mod.resolve_early_stop(prefix_at_hit, cands)
                    self.assertEqual(
                        resolved,
                        target,
                        f"premature/ambiguous stop string {sw!r} at pos {idx} inside {target!r} -> {resolved!r}",
                    )
                    idx = target.find(sw, idx + 1)

        # 2. Prove the grammar contains zero number/free-text productions (closed finite enum language).
        gbnf = fast_mod.build_fast_gbnf(None)
        for forbidden_pattern in ("[0-9]", "[a-z]", "[^"):
            self.assertNotIn(forbidden_pattern, gbnf)

    def test_partial_progress_line_deterministic_no_invented_numbers(self):
        line = fast_mod.partial_progress_line(
            "signal_before_event BATTERY_OVERHEAT_WARN",
            "What was speed 15 minutes before the overheat warning on 2026-10-14?",
        )
        self.assertEqual(line, "Looking at 15 minutes before the battery overheating warning...")
        line2 = fast_mod.partial_progress_line("signal_before_event ", "speed before overheat?")
        self.assertEqual(line2, "Looking at the window before the event...")
        self.assertIsNone(fast_mod.partial_progress_line("signal_daily_mean ", "daily temp?"))

    def test_streaming_client_early_stop_and_template_cache(self):
        tpl_calls = {"n": 0}
        tpl_bodies: list[dict] = []
        full_text = "signal_before_event BATTERY_OVERHEAT_WARN energy_kwh_100km"

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/apply-template":
                    tpl_calls["n"] += 1
                    tpl_bodies.append(body)
                    msgs = body["messages"]
                    prompt = f"<|sys|>{msgs[0]['content']}<|usr|>{msgs[1]['content']}<|asst|>"
                    out = json.dumps({"prompt": prompt}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
                if self.path == "/completion":
                    stops = body.get("stop") or []
                    content = full_text
                    stopping_word = ""
                    stopped_word = False
                    for i in range(1, len(full_text) + 1):
                        sub = full_text[:i]
                        for sw in stops:
                            if sub.endswith(sw):
                                content = sub[:-len(sw)]
                                stopping_word = sw
                                stopped_word = True
                                break
                        if stopped_word:
                            break
                    out = json.dumps({
                        "content": content,
                        "stopped_word": stopped_word,
                        "stopping_word": stopping_word,
                        "timings": {"predicted_n": 11 if stopped_word else 16},
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            cli = LlamaClient(f"http://127.0.0.1:{port}", timeout=5.0)
            model = agent_backend.LlamaAgentModel(cli)
            m1 = fast_mod.build_fast_messages("energy 15 min before overheat on 2026-10-14")
            m2 = fast_mod.build_fast_messages("speed 10 min before overheat on 2026-10-15")
            p1 = model._prompt(m1)
            p2 = model._prompt(m2)
            # Only ONE /apply-template round-trip needed for the static system prompt!
            self.assertEqual(tpl_calls["n"], 1)
            self.assertEqual(tpl_bodies[0].get("reasoning_effort"), "none")
            self.assertEqual(tpl_bodies[0].get("chat_template_kwargs"), {"enable_thinking": False})
            self.assertEqual(p1, cli.apply_template(m1))
            self.assertEqual(p2, cli.apply_template(m2))

            # Early stop applies only when no token probabilities are requested. The L1 margin gate (on by
            # default) requests top-2 logprobs, so this test pins the gate off to exercise early stop.
            prev = os.environ.get("VGPT_FAST_EARLY_STOP")
            prev_tau = os.environ.get("VGPT_CLARIFY_MARGIN")
            os.environ["VGPT_FAST_EARLY_STOP"] = "1"
            os.environ["VGPT_CLARIFY_MARGIN"] = "0"
            try:
                out_early = model.call_fast(m1, fast_mod.build_fast_gbnf(None), fast_mod.FAST_CALL_MAX_TOKENS)
            finally:
                if prev is None:
                    os.environ.pop("VGPT_FAST_EARLY_STOP", None)
                else:
                    os.environ["VGPT_FAST_EARLY_STOP"] = prev
                if prev_tau is None:
                    os.environ.pop("VGPT_CLARIFY_MARGIN", None)
                else:
                    os.environ["VGPT_CLARIFY_MARGIN"] = prev_tau
            self.assertEqual(out_early, full_text)
            self.assertTrue(cli.last_timings.get("early_stopped"))
            self.assertEqual(cli.last_timings.get("predicted_n"), 11)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_pre_event_replay_window_clamp_disclosed_and_cel_verified(self):
        import datetime as dt
        import tempfile
        from cel import ledger as cel_ledger, verifier as cel_verifier
        from demo import render as render_mod, store as store_mod
        from demo.agent import loop as loop_mod

        class _FakeFastModel:
            def call(self, messages, grammar, max_tokens):
                return "pre_event_replay BATTERY_OVERHEAT_WARN"

        with tempfile.TemporaryDirectory() as td:
            db_path = str(Path(td) / "clamp_test.sqlite")
            store_mod.build_store(db_path)
            reader = store_mod.Reader(db_path)
            try:
                row = reader.fetchall(
                    "SELECT ts FROM events WHERE type = 'BATTERY_OVERHEAT_WARN' ORDER BY ts LIMIT 1"
                )[0]
                ev_day = dt.datetime.fromtimestamp(int(row[0]), tz=dt.timezone.utc).date().isoformat()
            finally:
                reader.close()

            al = loop_mod.AgentLoop(
                model=_FakeFastModel(),
                run_tool=loop_mod.default_run_tool(db_path, "synthetic"),
                reference_day=dt.date(2026, 10, 21),
                now_iso="2026-10-21T12:00",
                fast_call=True,
                constraint="free",
            )
            try:
                res_clamped = al.ask(f"Replay the 120 minutes before the overheat warning on {ev_day}.")
                self.assertEqual(res_clamped.path, "model")
                self.assertEqual(res_clamped.args["window_s"], 3600)
                self.assertIn("Showing the 60 minutes before the battery overheating warning (maximum window).", res_clamped.answer)
                self.assertIsNotNone(res_clamped.env)
                self.assertEqual(res_clamped.env["window_clamped"]["window_min"], 60)

                rendered = render_mod.render(res_clamped.env, {"kind": "model", "tool": "pre_event_replay", "fast_call": True})
                card_rows = rendered["card"]["rows"] if isinstance(rendered.get("card"), dict) else rendered.get("card")
                ev_rec = cel_ledger.build_evidence_record(res_clamped.env)
                ver = cel_verifier.verify_claim(ev_rec, res_clamped.answer, card_rows, envelope=res_clamped.env)
                self.assertTrue(ver.passed, f"CEL verifier rejected clamped window answer: {ver.violations}")
                self.assertEqual(ver.violations, ())

                res_unclamped = al.ask(f"Replay the 3 minutes before the overheat warning on {ev_day}.")
                self.assertEqual(res_unclamped.args["window_s"], 180)
                self.assertNotIn("maximum window", res_unclamped.answer)
                self.assertNotIn("window_clamped", res_unclamped.env or {})
            finally:
                al.close()


if __name__ == "__main__":
    unittest.main()
