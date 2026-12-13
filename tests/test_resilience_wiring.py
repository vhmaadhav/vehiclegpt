"""End-to-end wiring tests for Step 7 resilience integration:
- ingest/router.py -> demo.store.ResilientWriter (raw_tier=True signals, raw_tier=False events)
- demo/server.py -> degraded.status_flag() merged into /api/ask answers + degraded.status() on /api/health
- demo/server.py -> AuditRingBuffer buffering on ENOSPC and flushing after recovery.
"""
from __future__ import annotations

import errno
import json
import os
import sqlite3
import tempfile
import threading
import unittest
import urllib.request

from demo import degraded, server, store
from ingest import router
from ingest.base import Normalised
from safety import audit_log as auditlib


def _reset_default_monitor() -> None:
    """Restore the process-wide StorageMonitor to a fresh healthy state between tests."""
    degraded._DEFAULT_MONITOR = degraded.StorageMonitor()


class ResilienceWiringTests(unittest.TestCase):
    def setUp(self) -> None:
        _reset_default_monitor()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "wired.sqlite")
        # Build a small real VehicleGPT store so /api/ask can query it.
        store.build_store(self.db_path, store.DEFAULT_MACH_E, seed=7)

    def tearDown(self) -> None:
        _reset_default_monitor()
        self.tmpdir.cleanup()

    def _start_server(self, audit_path: str | None = None):
        inc_db = os.path.join(self.tmpdir.name, "incidents.sqlite")
        httpd = server.make_server(
            self.db_path,
            llm_url=None,
            port=0,
            use_trained_router=False,
            use_vss_retriever=False,
            enable_live=False,
            incident_db_path=inc_db,
            audit_log_path=audit_path,
        )
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        return httpd, httpd.server_address[1]

    def _post_json(self, port: int, path: str, body: dict) -> dict:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get_json(self, port: int, path: str) -> dict:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_store_full_via_ingest_router_sets_storage_degraded_on_api_ask(self) -> None:
        """Fill store with PRAGMA max_page_count via ingest.router.write -> next /api/ask has storage_degraded."""
        conn = sqlite3.connect(self.db_path)
        try:
            router.ensure_schema(conn)
            router.register_sources(conn, ["can_fd", "uds"])
            # Delete raw samples first so there are no raw rows left to purge, then cap page count at current size.
            with conn:
                conn.execute("DELETE FROM samples")
            conn.execute("VACUUM")
            pages = conn.execute("PRAGMA page_count").fetchone()[0]
            conn.execute(f"PRAGMA max_page_count = {pages}")

            # Attempt a large raw-tier batch that exceeds max_page_count -> purge finds nothing -> DEGRADED_READONLY.
            big_batch = [
                Normalised(
                    ts=1_760_000_000.0 + i,
                    name="Vehicle.Powertrain.TractionBattery.StateOfCharge.Current",
                    value=75.0 - 0.001 * i,
                    unit="%",
                    source_protocol="can_fd",
                    raw_ref="x" * 200,
                )
                for i in range(400)
            ]
            stats = router.write(conn, big_batch)
            self.assertEqual(degraded.default_monitor().state, degraded.DEGRADED_READONLY)
            self.assertEqual(stats.signals, 0)
            self.assertGreater(degraded.default_monitor().dropped_frames, 0)

            # Non-raw event write while degraded must be caught and counted as skipped (never crash ingest).
            evt_stats = router.write(
                conn,
                [
                    Normalised(
                        ts=1_760_001_000.0,
                        name="DTC_CONFIRMED",
                        value="P0A80",
                        unit="",
                        source_protocol="uds",
                        raw_ref="uds:P0A80",
                    )
                ],
            )
            self.assertEqual(evt_stats.events, 0)
            self.assertGreaterEqual(evt_stats.skipped_non_numeric, 1)
        finally:
            conn.close()

        # Now start the server and verify /api/ask and /api/health both report storage_degraded.
        httpd, port = self._start_server()
        try:
            health = self._get_json(port, "/api/health")
            self.assertIn("storage", health)
            self.assertTrue(health["storage"]["storage_degraded"])
            self.assertEqual(health["storage"]["state"], degraded.DEGRADED_READONLY)

            ans = self._post_json(
                port,
                "/api/ask",
                {
                    "question": "What was the average speed on 2026-10-05?",
                    "vehicle": "synthetic",
                    "role": "engineer",
                },
            )
            self.assertTrue(ans.get("storage_degraded"))
            self.assertIsNotNone(ans.get("since"))
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_audit_ring_buffers_on_enospc_and_flushes_on_recovery(self) -> None:
        """Disk-full on audit_log.append buffers in AuditRingBuffer and flushes into hash chain once recovered."""
        audit_path = os.path.join(self.tmpdir.name, "audit.jsonl")
        real_log = auditlib.HashChainedAuditLog(audit_path)
        fail_disk = {"active": True}
        orig_append = real_log.append

        def flaky_append(event_type: str, actor: str, payload: dict):
            if fail_disk["active"]:
                raise OSError(errno.ENOSPC, "No space left on device")
            return orig_append(event_type, actor, payload)

        real_log.append = flaky_append  # type: ignore[method-assign]

        inc_db = os.path.join(self.tmpdir.name, "incidents2.sqlite")
        pipeline = server.Pipeline(self.db_path, llm=None, use_trained_router=False, use_vss_retriever=False)
        product = server.VehicleGPTProductService(inc_db, llm=None)
        httpd = server.ThreadingHTTPServer(
            ("127.0.0.1", 0),
            server.make_handler(pipeline, self.db_path, product=product, audit_log=real_log),
        )
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        port = httpd.server_address[1]
        try:
            # First /api/ask succeeds even though audit log raises ENOSPC; entry buffered in ring.
            ans1 = self._post_json(
                port,
                "/api/ask",
                {
                    "question": "What was the average speed on 2026-10-05?",
                    "vehicle": "synthetic",
                    "role": "engineer",
                },
            )
            self.assertEqual(ans1.get("status"), "ok")
            self.assertEqual(degraded.default_monitor().audit_ring.pending(), 1)

            # Disk recovers; next /api/ask flushes buffered entry and appends the new entry in order.
            fail_disk["active"] = False
            self._post_json(
                port,
                "/api/ask",
                {
                    "question": "What was the average battery temperature on 2026-10-05?",
                    "vehicle": "synthetic",
                    "role": "engineer",
                },
            )
            self.assertEqual(degraded.default_monitor().audit_ring.pending(), 0)

            ok, bad_seq, msg = auditlib.verify_chain(audit_path)
            self.assertTrue(ok, f"audit chain verification failed: {bad_seq} {msg}")
            with open(audit_path, encoding="utf-8") as fh:
                lines = [ln for ln in fh if ln.strip()]
            self.assertEqual(len(lines), 2)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
