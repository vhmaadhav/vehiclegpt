"""Comprehensive unit tests for M7 WP4 Operational Incident Lifecycle & SQLite Persistence.

Covers all 8 mandatory WP4 experiments:
  1. Duplicate event ingestion (strict idempotency).
  2. Repeated CAN alerts from the same attack (aggregation + OPEN -> CONFIRMED).
  3. Concurrent cooling fault and manipulated temperature telemetry (CRITICAL + continuity).
  4. Multiple unrelated incidents on the same vehicle (strict isolation).
  5. Vehicle / process restart during an open incident (SQLite recovery).
  6. Recovery after a temporary sensor dropout (INDETERMINATE never auto-normalizes).
  7. Incident resolution followed by recurrence (RESOLVED -> REOPENED).
  8. Tampered or invalid provenance (strict rejection).
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

from cansec import MultiBusCANMonitor
from cyber_physical.lifecycle import ACTIVE_STATES
from cyber_physical import (
    INCIDENT_CONCURRENT,
    INCIDENT_CYBER_ONLY,
    INCIDENT_INDETERMINATE,
    SEVERITY_CRITICAL,
    SEVERITY_HIGH,
    STATE_CONFIRMED,
    STATE_INVESTIGATING,
    STATE_OPEN,
    STATE_REOPENED,
    STATE_RESOLVED,
    OperationalIncidentManager,
    investigate_incident,
)
from tests.test_cyber_physical import (
    _clean_can_window,
    _cooling_fault_series,
    _healthy_series,
    _spoofed_can_window,
    _train_profile,
)


class TestM7WP4OperationalLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        self.profiles = _train_profile()

    def _make_cyber_obs(self, *, t_base: float, vehicle_id: str = "EV-WP4-01", target: str = "battery_temp_c"):
        s_ok, w0, w1 = _healthy_series()
        return investigate_incident(
            vehicle_id=vehicle_id, target_signal=target,
            series=s_ok, window_start=w0, window_end=w1,
            can_frames=_spoofed_can_window(t_base=t_base),
            can_monitor=MultiBusCANMonitor(self.profiles),
            can_id_to_signal={"0x220": target},
        )

    def _make_normal_obs(self, *, t_base: float, vehicle_id: str = "EV-WP4-01", target: str = "battery_temp_c"):
        s_ok, w0, w1 = _healthy_series()
        return investigate_incident(
            vehicle_id=vehicle_id, target_signal=target,
            series=s_ok, window_start=w0, window_end=w1,
            can_frames=_clean_can_window(0, t_base=t_base),
            can_monitor=MultiBusCANMonitor(self.profiles),
            can_id_to_signal={"0x220": target},
        )

    def _make_concurrent_obs(self, *, t_base: float, vehicle_id: str = "EV-WP4-01"):
        s_conc, w0, w1 = _cooling_fault_series(mask_battery_temp=True)
        return investigate_incident(
            vehicle_id=vehicle_id, target_signal="battery_temp_c",
            series=s_conc, window_start=w0, window_end=w1,
            can_frames=_spoofed_can_window(t_base=t_base),
            can_monitor=MultiBusCANMonitor(self.profiles),
            can_id_to_signal={"0x220": "battery_temp_c"},
        )

    def _make_indeterminate_obs(self, *, t_base: float, vehicle_id: str = "EV-WP4-01"):
        ts = [1760700000 + i * 10 for i in range(10)]
        only_temp = {"battery_temp_c": [(t, 31.0) for t in ts]}
        return investigate_incident(
            vehicle_id=vehicle_id, target_signal="battery_temp_c",
            series=only_temp, window_start=ts[0], window_end=ts[-1],
            can_frames=_spoofed_can_window(t_base=t_base),
            can_monitor=MultiBusCANMonitor(self.profiles),
            can_id_to_signal={"0x220": "battery_temp_c"},
        )

    def test_exp1_duplicate_event_ingestion_idempotent(self) -> None:
        obs = self._make_cyber_obs(t_base=100.0)
        with OperationalIncidentManager(":memory:") as mgr:
            r1 = mgr.ingest(obs, event_ts=1000.0)
            r2 = mgr.ingest(obs, event_ts=1000.0)
            r3 = mgr.ingest(obs, event_ts=1005.0)
            self.assertTrue(r1.accepted and not r1.duplicate)
            self.assertTrue(r2.accepted and r2.duplicate)
            self.assertTrue(r3.accepted and r3.duplicate)
            self.assertEqual(len(mgr.list_incidents()), 1)
            inc = mgr.get_incident(r1.op_incident_id)
            self.assertEqual(inc.observation_count, 1)
            self.assertEqual(len(mgr.get_timeline(r1.op_incident_id)), 1)

    def test_exp2_repeated_can_alerts_same_attack_aggregate_and_confirm(self) -> None:
        with OperationalIncidentManager(":memory:") as mgr:
            op_ids = set()
            states = []
            for k in range(5):
                obs = self._make_cyber_obs(t_base=100.0 + k * 10.0)
                res = mgr.ingest(obs, event_ts=2000.0 + k * 5.0)
                self.assertTrue(res.accepted and not res.duplicate)
                op_ids.add(res.op_incident_id)
                states.append(res.current_state)
            self.assertEqual(len(op_ids), 1)
            self.assertEqual(states[0], STATE_OPEN)
            self.assertEqual(states[-1], STATE_CONFIRMED)
            inc = mgr.get_incident(next(iter(op_ids)))
            self.assertEqual(inc.observation_count, 5)
            self.assertEqual(inc.severity, SEVERITY_HIGH)
            self.assertEqual(len(inc.cpi_incident_ids), 5)
            self.assertEqual(len(mgr.get_timeline(inc.op_incident_id)), 5)

    def test_exp3_concurrent_cooling_and_temp_manipulation_preserves_all_evidence(self) -> None:
        obs = self._make_concurrent_obs(t_base=150.0)
        with OperationalIncidentManager(":memory:") as mgr:
            res = mgr.ingest(obs, event_ts=3000.0)
            self.assertEqual(res.current_state, STATE_CONFIRMED)
            self.assertEqual(res.severity, SEVERITY_CRITICAL)
            inc = mgr.get_incident(res.op_incident_id)
            self.assertEqual(inc.incident_class, INCIDENT_CONCURRENT)
            self.assertIn("battery_temp_c", inc.compromised_channels)
            self.assertIn("cell_voltage_spread_mv", inc.trustworthy_channels)
            self.assertGreater(inc.contradictory_evidence_count, 0)
            self.assertGreaterEqual(len(inc.cel_claim_ids), 1)
            self.assertGreaterEqual(len(inc.cansec_digests), 1)

    def test_exp4_multiple_unrelated_incidents_same_vehicle_isolated(self) -> None:
        obs_temp = self._make_concurrent_obs(t_base=100.0, vehicle_id="EV-SHARED")
        obs_spd = self._make_cyber_obs(t_base=110.0, vehicle_id="EV-SHARED", target="speed_kmh")
        with OperationalIncidentManager(":memory:") as mgr:
            r1 = mgr.ingest(obs_temp, event_ts=4000.0)
            r2 = mgr.ingest(obs_spd, event_ts=4005.0)
            self.assertNotEqual(r1.op_incident_id, r2.op_incident_id)
            incs = mgr.list_incidents(vehicle_id="EV-SHARED")
            self.assertEqual(len(incs), 2)
            by_sig = {i.target_signal: i for i in incs}
            self.assertEqual(by_sig["battery_temp_c"].incident_class, INCIDENT_CONCURRENT)
            self.assertEqual(by_sig["speed_kmh"].incident_class, INCIDENT_CYBER_ONLY)

    def test_exp5_vehicle_restart_recovery_from_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "incidents.sqlite"
            obs1 = self._make_cyber_obs(t_base=100.0)
            obs2 = self._make_concurrent_obs(t_base=120.0)

            with OperationalIncidentManager(db) as mgr1:
                r1 = mgr1.ingest(obs1, event_ts=5000.0)
                op_id = r1.op_incident_id
                self.assertEqual(r1.current_state, STATE_OPEN)

            # Simulate full process/vehicle restart by opening a fresh manager on the same SQLite DB
            with OperationalIncidentManager(db) as mgr2:
                recovered = mgr2.get_incident(op_id)
                self.assertIsNotNone(recovered)
                self.assertEqual(recovered.state, STATE_OPEN)
                self.assertEqual(recovered.observation_count, 1)
                # Replay of obs1 after restart MUST still be idempotent!
                r_dup = mgr2.ingest(obs1, event_ts=5000.0)
                self.assertTrue(r_dup.duplicate)
                # New concurrent evidence upgrades incident cleanly across restart!
                r2 = mgr2.ingest(obs2, event_ts=5020.0)
                self.assertEqual(r2.op_incident_id, op_id)
                self.assertEqual(r2.current_state, STATE_CONFIRMED)
                self.assertEqual(r2.severity, SEVERITY_CRITICAL)
                ok, _ = mgr2.verify_store_integrity()
                self.assertTrue(ok)

    def test_exp6_recovery_after_temporary_sensor_dropout(self) -> None:
        with OperationalIncidentManager(":memory:") as mgr:
            r1 = mgr.ingest(self._make_indeterminate_obs(t_base=100.0), event_ts=6000.0)
            self.assertEqual(r1.current_state, STATE_OPEN)
            # Second INDETERMINATE observation MUST NOT normalize or resolve the incident!
            r2 = mgr.ingest(self._make_indeterminate_obs(t_base=110.0), event_ts=6010.0)
            self.assertEqual(r2.current_state, STATE_INVESTIGATING)
            inc_mid = mgr.get_incident(r1.op_incident_id)
            self.assertEqual(inc_mid.incident_class, INCIDENT_INDETERMINATE)
            # 1 clean window is not enough; 2 consecutive clean windows resolve cleanly
            r3 = mgr.ingest(self._make_normal_obs(t_base=120.0), event_ts=6020.0)
            self.assertEqual(r3.current_state, STATE_INVESTIGATING)
            r4 = mgr.ingest(self._make_normal_obs(t_base=130.0), event_ts=6030.0)
            self.assertEqual(r4.current_state, STATE_RESOLVED)

    def test_exp7_resolution_followed_by_recurrence_reopens(self) -> None:
        with OperationalIncidentManager(":memory:") as mgr:
            r1 = mgr.ingest(self._make_concurrent_obs(t_base=100.0), event_ts=7000.0)
            self.assertEqual(r1.current_state, STATE_CONFIRMED)
            mgr.ingest(self._make_normal_obs(t_base=110.0), event_ts=7010.0)
            r_res = mgr.ingest(self._make_normal_obs(t_base=120.0), event_ts=7020.0)
            self.assertEqual(r_res.current_state, STATE_RESOLVED)
            # Recurrence of fault -> REOPENED with continuous timeline!
            r_re = mgr.ingest(self._make_concurrent_obs(t_base=140.0), event_ts=7040.0)
            self.assertEqual(r_re.op_incident_id, r1.op_incident_id)
            self.assertEqual(r_re.current_state, STATE_REOPENED)
            inc = mgr.get_incident(r1.op_incident_id)
            self.assertEqual(inc.reopen_count, 1)
            tl = mgr.get_timeline(r1.op_incident_id)
            self.assertEqual([e.event_type for e in tl], ["DETECTED", "EVIDENCE_ADDED", "RESOLVED", "REOPENED"])

    def test_exp8_tampered_provenance_rejected(self) -> None:
        obs = self._make_concurrent_obs(t_base=100.0).to_dict()
        obs["incident_class"] = "NORMAL"  # tamper after SHA-256 signing!
        with OperationalIncidentManager(":memory:") as mgr:
            res = mgr.ingest(obs, event_ts=8000.0)
            self.assertFalse(res.accepted)
            self.assertIn("tampered", res.reason)
            self.assertEqual(len(mgr.list_incidents()), 0)


if __name__ == "__main__":
    unittest.main()


class TestM7WP4Hardening(unittest.TestCase):
    """Concurrency, state-hash coverage and missing-timestamp handling (review fixes)."""

    def setUp(self) -> None:
        self.profiles = _train_profile()

    def _cyber_obs(self, t_base: float):
        s_ok, w0, w1 = _healthy_series()
        return investigate_incident(
            vehicle_id="EV-RACE-01", target_signal="battery_temp_c",
            series=s_ok, window_start=w0, window_end=w1,
            can_frames=_spoofed_can_window(t_base=t_base),
            can_monitor=MultiBusCANMonitor(self.profiles),
            can_id_to_signal={"0x220": "battery_temp_c"},
        )

    def _normal_obs(self, t_base: float):
        s_ok, w0, w1 = _healthy_series()
        return investigate_incident(
            vehicle_id="EV-RACE-01", target_signal="battery_temp_c",
            series=s_ok, window_start=w0, window_end=w1,
            can_frames=_clean_can_window(0, t_base=t_base),
            can_monitor=MultiBusCANMonitor(self.profiles),
            can_id_to_signal={"0x220": "battery_temp_c"},
        )

    def test_concurrent_ingest_yields_single_active_incident(self) -> None:
        n = 8
        observations = [self._cyber_obs(t_base=300.0 + 0.5 * i) for i in range(n)]
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "race.sqlite"
            OperationalIncidentManager(db).close()
            barrier = threading.Barrier(n)
            errors: list[str] = []
            results = []
            lock = threading.Lock()

            def worker(i: int) -> None:
                try:
                    with OperationalIncidentManager(db) as mgr:
                        barrier.wait(timeout=30)
                        res = mgr.ingest(observations[i], event_ts=9000.0 + i)
                    with lock:
                        results.append(res)
                except BaseException as exc:  # noqa: BLE001 - any exception fails the test
                    with lock:
                        errors.append(repr(exc))

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=120)

            self.assertEqual(errors, [])
            self.assertEqual(len(results), n)
            with OperationalIncidentManager(db) as mgr:
                active = [inc for inc in mgr.list_incidents(vehicle_id="EV-RACE-01") if inc.state in ACTIVE_STATES]
                self.assertEqual(len(active), 1)
                self.assertEqual(active[0].observation_count, len({o.provenance_sha256 for o in observations}))
                self.assertTrue(mgr.verify_store_integrity()[0])
                idx = mgr._conn.execute(
                    "SELECT sql FROM sqlite_master WHERE name = 'idx_opinc_one_active_per_key'"
                ).fetchone()
                self.assertIsNotNone(idx)
                self.assertIn("WHERE", idx["sql"])

    def test_duplicate_observation_from_concurrent_writers_is_idempotent(self) -> None:
        obs = self._cyber_obs(t_base=400.0)
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "dup.sqlite"
            OperationalIncidentManager(db).close()
            errors: list[str] = []
            barrier = threading.Barrier(4)

            def worker() -> None:
                try:
                    with OperationalIncidentManager(db) as mgr:
                        barrier.wait(timeout=30)
                        mgr.ingest(obs, event_ts=9100.0)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(repr(exc))

            ths = [threading.Thread(target=worker) for _ in range(4)]
            for th in ths:
                th.start()
            for th in ths:
                th.join(timeout=120)
            self.assertEqual(errors, [])
            with OperationalIncidentManager(db) as mgr:
                self.assertEqual(len(mgr.list_incidents()), 1)
                rows = mgr._conn.execute("SELECT COUNT(*) FROM incident_observations").fetchone()[0]
                self.assertEqual(rows, 1)

    def test_state_sha256_covers_lifecycle_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "hash.sqlite"
            with OperationalIncidentManager(db) as mgr:
                mgr.ingest(self._cyber_obs(t_base=100.0), event_ts=7000.0)
                mgr.ingest(self._normal_obs(t_base=110.0), event_ts=7010.0)
                mgr.ingest(self._normal_obs(t_base=120.0), event_ts=7020.0)  # RESOLVED
                mgr.ingest(self._cyber_obs(t_base=140.0), event_ts=7040.0)   # REOPENED
                inc = mgr.list_incidents()[0]
                self.assertEqual(inc.state, STATE_REOPENED)
                self.assertEqual(inc.reopen_count, 1)
                self.assertTrue(mgr.verify_store_integrity()[0])

            original = {
                "resolved_ts": None,
                "clean_recovery_streak": 0,
                "reopen_count": 1,
                "last_seen_ts": inc.last_seen_ts,
                "latest_axes_json": json.dumps(inc.latest_axes, sort_keys=True),
            }
            tampers = {
                "resolved_ts": 1.0,
                "clean_recovery_streak": 7,
                "reopen_count": 0,
                "last_seen_ts": inc.last_seen_ts + 1.0,
                "latest_axes_json": json.dumps({"tampered": True}),
            }
            conn = sqlite3.connect(str(db))
            try:
                for col, bad in tampers.items():
                    conn.execute(f"UPDATE operational_incidents SET {col} = ? WHERE op_incident_id = ?", (bad, inc.op_incident_id))
                    conn.commit()
                    with OperationalIncidentManager(db) as mgr:
                        ok, msg = mgr.verify_store_integrity()
                    self.assertFalse(ok, f"tampering {col} was not detected")
                    self.assertIn("state_sha256 mismatch", msg)
                    conn.execute(f"UPDATE operational_incidents SET {col} = ? WHERE op_incident_id = ?", (original[col], inc.op_incident_id))
                    conn.commit()
                with OperationalIncidentManager(db) as mgr:
                    self.assertTrue(mgr.verify_store_integrity()[0])
            finally:
                conn.close()

    def test_legacy_v1_0_hash_rows_migrate_only_when_untampered(self) -> None:
        from cyber_physical.schema import canonical_sha256

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "legacy.sqlite"
            with OperationalIncidentManager(db) as mgr:
                mgr.ingest(self._cyber_obs(t_base=100.0), event_ts=8000.0)
                mgr.ingest(self._cyber_obs(t_base=110.0), event_ts=8005.0)
                inc = mgr.list_incidents()[0]
                legacy = canonical_sha256({
                    "op_incident_id": inc.op_incident_id, "state": inc.state, "severity": inc.severity,
                    "incident_class": inc.incident_class, "observation_count": inc.observation_count,
                    "cpi_incident_ids": list(inc.cpi_incident_ids),
                })
            conn = sqlite3.connect(str(db))
            conn.execute("UPDATE operational_incidents SET state_sha256 = ? WHERE op_incident_id = ?", (legacy, inc.op_incident_id))
            conn.execute("PRAGMA user_version = 0")
            conn.commit()
            conn.close()
            with OperationalIncidentManager(db) as mgr:  # migration re-hashes the untampered legacy row
                self.assertTrue(mgr.verify_store_integrity()[0])

            # A legacy row whose v1.0-covered fields were altered must not be re-blessed by the migration.
            conn = sqlite3.connect(str(db))
            conn.execute("UPDATE operational_incidents SET state_sha256 = ?, severity = 'INFO' WHERE op_incident_id = ?", (legacy, inc.op_incident_id))
            conn.execute("PRAGMA user_version = 0")
            conn.commit()
            conn.close()
            with OperationalIncidentManager(db) as mgr:
                self.assertFalse(mgr.verify_store_integrity()[0])

    def test_missing_timestamp_never_reopens_resolved_incident(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "zero_ts.sqlite"
            with OperationalIncidentManager(db) as mgr:
                mgr.ingest(self._cyber_obs(t_base=100.0), event_ts=7000.0)
                mgr.ingest(self._normal_obs(t_base=110.0), event_ts=7010.0)
                mgr.ingest(self._normal_obs(t_base=120.0), event_ts=7020.0)
                resolved = mgr.list_incidents()[0]
                self.assertEqual(resolved.state, STATE_RESOLVED)
                res = mgr.ingest(self._cyber_obs(t_base=140.0), event_ts=0.0)
                self.assertNotEqual(res.op_incident_id, resolved.op_incident_id)
                self.assertEqual(res.reason, "new_incident_opened")
                self.assertEqual(mgr.get_incident(resolved.op_incident_id).state, STATE_RESOLVED)
