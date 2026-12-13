"""100%-coverage decision-table tests for Phase A6 safety gate + 1,000-record hash-chain tamper test."""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

from safety.audit_log import HashChainedAuditLog, verify_chain
from safety.safety_gate import evaluate_safety_gate


class SafetyGateDecisionTableTests(unittest.TestCase):
    """Exhaustive decision-table coverage of all severity tiers, rules, and driving-UI lock states."""

    def test_full_decision_table(self) -> None:
        cases = [
            # (kwargs, expected_severity, expected_locked, expected_allow_clarify, expected_rule_prefix)
            ({"speed_kmh": 0.0, "gear": "P"}, "NOMINAL", False, True, None),
            ({"speed_kmh": 40.0, "gear": "D"}, "NOMINAL", True, True, None),
            ({"speed_kmh": 0.0, "gear": "D"}, "NOMINAL", True, True, None),
            ({"speed_kmh": 0.0, "gear": "P", "motion_state_known": False}, "NOMINAL", True, True, None),
            ({"speed_kmh": 0.0, "gear": "P", "hv_isolation_fault": True}, "STOP_SAFELY", False, False, "HV_ISOLATION_FAULT"),
            ({"speed_kmh": 50.0, "gear": "D", "brake_fault": True}, "STOP_SAFELY", True, False, "BRAKE_SYSTEM_FAULT"),
            ({"speed_kmh": 30.0, "gear": "D", "battery_temp_c": 61.0}, "STOP_SAFELY", True, False, "BATTERY_THERMAL_CRITICAL"),
            ({"speed_kmh": 0.0, "gear": "P", "active_dtcs": ["P0A80"]}, "STOP_SAFELY", False, False, "CRITICAL_DTC:P0A80"),
            ({"speed_kmh": 60.0, "gear": "D", "battery_temp_c": 52.0}, "PULL_OVER_SOON", True, False, "BATTERY_OVERHEAT_WARN"),
            ({"speed_kmh": 70.0, "gear": "D", "adas_state": "TAKEOVER_REQ"}, "PULL_OVER_SOON", True, False, "ADAS_TAKEOVER_REQ"),
            ({"speed_kmh": 70.0, "gear": "D", "adas_state": "FAULT"}, "PULL_OVER_SOON", True, False, "ADAS_FAULT"),
            ({"speed_kmh": 20.0, "gear": "D", "soc_pct": 4.0}, "PULL_OVER_SOON", True, False, "SOC_CRITICAL_LOW"),
            ({"speed_kmh": 0.0, "gear": "P", "active_dtcs": ["P0113"]}, "PULL_OVER_SOON", False, False, "WARNING_DTC:P0113"),
            ({"speed_kmh": 40.0, "gear": "D", "battery_temp_c": 46.0}, "DRIVE_CAUTION", True, False, "BATTERY_TEMP_ELEVATED"),
            ({"speed_kmh": 40.0, "gear": "D", "soc_pct": 12.0}, "DRIVE_CAUTION", True, False, "SOC_LOW"),
            ({"speed_kmh": 0.0, "gear": "P", "active_dtcs": ["B1234"]}, "DRIVE_CAUTION", False, False, "OTHER_DTC:B1234"),
            # Precedence: STOP_SAFELY overrides PULL_OVER_SOON and DRIVE_CAUTION
            ({"speed_kmh": 50.0, "gear": "D", "battery_temp_c": 62.0, "soc_pct": 3.0, "active_dtcs": ["P0113"]},
             "STOP_SAFELY", True, False, "BATTERY_THERMAL_CRITICAL"),
        ]
        for kwargs, exp_sev, exp_lock, exp_clarify, exp_rule in cases:
            dec = evaluate_safety_gate(**kwargs)
            self.assertEqual(dec.severity, exp_sev, f"Failed for {kwargs}")
            self.assertEqual(dec.driving_ui_locked, exp_lock, f"Failed lock for {kwargs}")
            self.assertEqual(dec.allow_clarify, exp_clarify, f"Failed clarify for {kwargs}")
            if exp_rule:
                self.assertTrue(any(r.startswith(exp_rule) for r in dec.triggered_rules), f"Missing {exp_rule} in {dec.triggered_rules}")

    def test_latency_under_2ms(self) -> None:
        t0 = time.perf_counter()
        for _ in range(200):
            evaluate_safety_gate(speed_kmh=65.0, gear="D", battery_temp_c=51.0, active_dtcs=["P0113"])
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / 200.0
        self.assertLess(avg_ms, 2.0)


class HashChainedAuditLogTests(unittest.TestCase):
    def test_1000_records_and_single_record_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_p = Path(td) / "audit.jsonl"
            alog = HashChainedAuditLog(log_p)
            for i in range(1000):
                alog.append("query", "driver", {"idx": i, "tool": "signal_daily_mean"})
            ok, bad, msg = verify_chain(log_p)
            self.assertTrue(ok, msg)
            self.assertIsNone(bad)

            lines = log_p.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1000)

            # Spot-check tampering at start (0), middle (499), and end (999) + deletion
            for target_idx in (0, 499, 999):
                tampered = list(lines)
                rec = json.loads(tampered[target_idx])
                rec["payload"]["tool"] = "TAMPERED_TOOL"
                tampered[target_idx] = json.dumps(rec, sort_keys=True, separators=(",", ":"))
                tp = Path(td) / f"tampered_{target_idx}.jsonl"
                tp.write_text("\n".join(tampered) + "\n", encoding="utf-8")
                ok2, bad2, _ = verify_chain(tp)
                self.assertFalse(ok2, f"Failed to detect tamper at index {target_idx}")
                self.assertEqual(bad2, target_idx + 1)

            # Deletion of a middle record must also fail
            deleted = lines[:250] + lines[251:]
            dp = Path(td) / "deleted.jsonl"
            dp.write_text("\n".join(deleted) + "\n", encoding="utf-8")
            ok3, bad3, _ = verify_chain(dp)
            self.assertFalse(ok3)
            self.assertEqual(bad3, 251)


if __name__ == "__main__":
    unittest.main()
