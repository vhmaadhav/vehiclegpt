"""No raw VIN reaches the store file, the LLM prompt text, or the ingest CLI output.

Checks: (1) store bytes after the ingest write path (main file and WAL), (2) prompt text built by
demo/llm.py, (3) stdout and stderr of `python3 -m ingest.replay` run with VEHICLEGPT_VIN set.
"""
from __future__ import annotations

import glob
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "bench")]   # demo/llm.py imports bench helpers by bare name

from demo import store as demo_store  # noqa: E402
from ingest import replay, router  # noqa: E402
from ingest.base import PROTOCOLS, Normalised  # noqa: E402
from privacy import pseudonym  # noqa: E402

VIN = "5YJ3E1EA7KF317000"   # test VIN (not a real vehicle)


class RawVinNeverStoredTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.env_keys = ("VEHICLEGPT_VIN", "VEHICLEGPT_DEVICE_KEY")
        self._saved = {k: os.environ.get(k) for k in self.env_keys}
        os.environ["VEHICLEGPT_VIN"] = VIN
        os.environ["VEHICLEGPT_DEVICE_KEY"] = os.path.join(self._tmp.name, "device.key")
        router._device_key.cache_clear()
        self.pseudo = router.default_vehicle_id()

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        router._device_key.cache_clear()
        self._tmp.cleanup()

    def _store_bytes(self, path: str) -> bytes:
        blob = b""
        for p in (path, path + "-wal"):
            if os.path.exists(p):
                with open(p, "rb") as fh:
                    blob += fh.read()
        return blob

    def test_store_and_prompt_have_no_raw_vin(self):
        path = os.path.join(self._tmp.name, "store.sqlite")
        conn = sqlite3.connect(path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(demo_store.SCHEMA)
        router.ensure_schema(conn)
        router.register_sources(conn, PROTOCOLS)
        # A UDS VIN response (0x09 0x02) would carry the VIN in the payload; simulate it arriving
        # as raw text in a signal's raw_ref, an event value and an event detail.
        recs = [
            Normalised(1.0, "uds", "Vehicle.Speed", 42.0, "km/h", f"uds vin={VIN} 0902"),
            Normalised(2.0, "uds", "DTC_REPORTED", f"VIN {VIN}", "", f"raw {VIN.lower()}"),
        ]
        stats = router.write(conn, recs)
        conn.commit()
        self.assertEqual(stats.signals, 1)
        self.assertEqual(stats.events, 1)
        vid = conn.execute("SELECT vehicle_id FROM sources WHERE id='ingest-uds'").fetchone()[0]
        self.assertEqual(vid, self.pseudo)
        conn.close()

        blob = self._store_bytes(path)
        self.assertNotEqual(blob, b"")
        self.assertNotIn(VIN.encode(), blob)
        self.assertNotIn(VIN.lower().encode(), blob)
        self.assertIn(self.pseudo.encode(), blob)

        from demo import llm
        q = f"What was the battery temperature for {self.pseudo}?"
        prompts = llm.arm_g_messages(q, "battery_temp", ["battery_temp_c"]) + llm.arm_f_messages(q, "battery_temp")
        text = "\n".join(m["content"] for m in prompts)
        self.assertNotIn(VIN, text)
        self.assertNotIn(VIN.lower(), text)
        self.assertIn(self.pseudo, text)

    def test_ingest_cli_output_has_no_raw_vin(self):
        timeline = os.path.join(self._tmp.name, "tl.jsonl")
        store = os.path.join(self._tmp.name, "cli.sqlite")
        report = os.path.join(self._tmp.name, "report.json")
        env = dict(os.environ, PYTHONPATH=REPO)
        subprocess.run([sys.executable, "-m", "ingest.replay", "--write-sample", timeline, "--duration", "3"],
                       check=True, capture_output=True, env=env, cwd=REPO)
        proc = subprocess.run(
            [sys.executable, "-m", "ingest.replay", "--timeline", timeline, "--speed", "max",
             "--db", store, "--json-out", report, "--can", "udp"],
            capture_output=True, text=True, env=env, cwd=REPO, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for text in (proc.stdout, proc.stderr, open(report, encoding="utf-8").read()):
            self.assertNotIn(VIN, text)
        self.assertNotIn(VIN.encode(), self._store_bytes(store))
        self.assertEqual(json.loads(proc.stdout)["dropped_total"], 0)
        self.assertNotIn(VIN.encode(), open(timeline, "rb").read())


class DefaultBehaviourUnchangedTests(unittest.TestCase):
    def test_without_vin_the_store_uses_the_legacy_id(self):
        saved = os.environ.pop("VEHICLEGPT_VIN", None)
        try:
            self.assertEqual(router.default_vehicle_id(), router.DEFAULT_VEHICLE_ID)
            self.assertIsNone(router._scrubber())
        finally:
            if saved is not None:
                os.environ["VEHICLEGPT_VIN"] = saved


if __name__ == "__main__":
    unittest.main()
