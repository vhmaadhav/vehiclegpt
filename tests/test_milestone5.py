"""Independent automated tests for Milestone 5 EAVR-Adapt (WP2..WP8)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from adaptation import (
    ACTION_FREEZE,
    ACTION_QUARANTINE,
    ACTION_UPDATE,
    CALIBRATION_CALIBRATED,
    CALIBRATION_COLD_START,
    CALIBRATION_PROVISIONAL,
    CALIBRATION_SUSPENDED,
    BaselinePersistenceError,
    GlobalFleetPrior,
    HierarchicalBaselineManager,
    PersistentBaselineStore,
)
from diag import diagnose_deviation, recommend_next_evidence
from openset import (
    ALL_KNOWN_FAMILIES,
    OUTCOME_INDETERMINATE,
    OUTCOME_KNOWN_CORRUPTION,
    OUTCOME_KNOWN_FAULT,
    OUTCOME_KNOWN_NORMAL,
    OUTCOME_UNKNOWN_CONDITION,
    OpenWorldClassifier,
)
from physics import evaluate_physics_consistency
from qsig.dual_axis import assess_dual_axis
from temporal import (
    STATE_CONFIRMED_EVIDENCE,
    STATE_INDETERMINATE,
    STATE_INVESTIGATE,
    STATE_NORMAL,
    STATE_SUSPECTED_FAULT,
    STATE_WATCH,
    TemporalDiagnosticTracker,
    compute_detection_delay,
)


def _drive(temp_c: float = 22.0, n: int = 32, dt_s: int = 30, t0: int = 1_775_000_000):
    ts = [t0 + i * dt_s for i in range(n)]
    return {
        "speed_kmh": [(t, 56.0 + (i % 4) * 2.5) for i, t in enumerate(ts)],
        "soc_pct": [(t, 76.0 - i * 0.16) for i, t in enumerate(ts)],
        "battery_temp_c": [(t, temp_c + (i % 3) * 0.3) for i, t in enumerate(ts)],
        "pack_current_a": [(t, 28.0 + (i % 3) * 1.5) for i, t in enumerate(ts)],
        "pack_voltage_v": [(t, 386.0 - i * 0.1) for i, t in enumerate(ts)],
        "compressor_power_w": [(t, 650.0 + (i % 3) * 25.0) for i, t in enumerate(ts)],
        "ambient_temp_c": [(t, 20.0 + (i % 2) * 0.2) for i, t in enumerate(ts)],
        "cell_voltage_spread_mv": [(t, 16.0 + (i % 3) * 2.0) for i, t in enumerate(ts)],
    }, ts[0], ts[-1]


class Milestone5AdaptationTests(unittest.TestCase):
    def test_zero_shot_prior_shrinkage_lifecycle_and_poison_defense(self):
        # Strictly isolate fleet prior from unseen EV
        f1, _, _ = _drive(28.0, n=35)
        f2, _, _ = _drive(31.0, n=35)
        prior = GlobalFleetPrior()
        prior.fit([("FLEET-1", f1), ("FLEET-2", f2), ("UNSEEN-EV", _drive(12.0, n=35)[0])], excluded_vehicles={"UNSEEN-EV"})
        self.assertNotIn("UNSEEN-EV", prior.source_vehicles)

        mgr = HierarchicalBaselineManager(fleet_prior=prior, min_provisional=12, min_calibrated=30)
        self.assertEqual(mgr.get_calibration_state("UNSEEN-EV"), CALIBRATION_COLD_START)

        # Provisional update on clean telemetry (18 samples) -> PROVISIONAL, weight 0 < w < 1
        c1, s1, e1 = _drive(12.0, n=18)
        ph1 = evaluate_physics_consistency(c1)
        da1 = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], c1, s1, e1, physics_report=ph1)
        dec1 = mgr.update_adaptive("UNSEEN-EV", c1, dual_axis=da1, physics_report=ph1, session_id="s1")
        self.assertEqual(dec1.action, ACTION_UPDATE)
        self.assertEqual(dec1.calibration_state, CALIBRATION_PROVISIONAL)

        # Second clean update (+15 samples) -> CALIBRATED
        c2, s2, e2 = _drive(12.2, n=15, t0=s1 + 3600)
        ph2 = evaluate_physics_consistency(c2)
        da2 = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], c2, s2, e2, physics_report=ph2)
        dec2 = mgr.update_adaptive("UNSEEN-EV", c2, dual_axis=da2, physics_report=ph2, session_id="s2")
        self.assertEqual(dec2.action, ACTION_UPDATE)
        self.assertEqual(dec2.calibration_state, CALIBRATION_CALIBRATED)

        # Poison attempt (+7 C shift) -> QUARANTINE + SUSPENDED
        bad, sb, eb = _drive(19.5, n=20, t0=s1 + 7200)
        phb = evaluate_physics_consistency(bad)
        dab = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], bad, sb, eb, physics_report=phb)
        decb = mgr.update_adaptive("UNSEEN-EV", bad, dual_axis=dab, physics_report=phb, session_id="s-poison")
        self.assertIn(decb.action, (ACTION_QUARANTINE, ACTION_FREEZE))
        self.assertEqual(decb.calibration_state, CALIBRATION_SUSPENDED)

        # Atomic rollback restores revision 1
        ok, rev, _ = mgr.rollback("UNSEEN-EV", to_revision=1)
        self.assertTrue(ok)
        self.assertEqual(rev, 1)

    def test_atomic_persistence_subprocess_reload_and_checksum_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "baselines.json"
            mgr = HierarchicalBaselineManager(min_provisional=12, min_calibrated=30)
            c1, s1, e1 = _drive(15.0, n=32)
            ph1 = evaluate_physics_consistency(c1)
            da1 = assess_dual_axis("signal_daily_mean", ["battery_temp_c"], c1, s1, e1, physics_report=ph1)
            mgr.update_adaptive("EV-PERSIST", c1, dual_axis=da1, physics_report=ph1, session_id="p1")

            pstore = PersistentBaselineStore(store_path)
            sha = pstore.save(mgr)
            self.assertEqual(len(sha), 64)

            # Verify true process-restart persistence in a child Python interpreter
            repo_root = str(Path(__file__).resolve().parents[1])
            script = (
                f"import sys; sys.path.insert(0, {repo_root!r}); "
                f"from adaptation import HierarchicalBaselineManager, PersistentBaselineStore; "
                f"m = HierarchicalBaselineManager(); "
                f"sha = PersistentBaselineStore({str(store_path)!r}).load_into(m); "
                f"env, w = m.get_envelope('EV-PERSIST', 'battery_temp_c', 'DRIVING'); "
                f"print(sha, env.median, m.get_calibration_state('EV-PERSIST'))"
            )
            proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
            self.assertIn(sha, proc.stdout)
            self.assertIn("CALIBRATED", proc.stdout)

            # Corrupt checksum -> BaselinePersistenceError
            corrupt = json.loads(store_path.read_text(encoding="utf-8"))
            corrupt["sha256"] = "0" * 64
            store_path.write_text(json.dumps(corrupt), encoding="utf-8")
            with self.assertRaises(BaselinePersistenceError):
                pstore.load_into(HierarchicalBaselineManager())


class Milestone5TemporalAndOpenSetTests(unittest.TestCase):
    def test_temporal_state_machine_requires_corroboration_and_guards_missing(self):
        tr = TemporalDiagnosticTracker()
        # Transient single spike -> WATCH only, not SUSPECTED_FAULT
        s0 = tr.step(100, residual_score=0.50, measurement_trust=0.95)
        self.assertEqual(s0.state, STATE_WATCH)
        s1 = tr.step(130, residual_score=0.10, measurement_trust=0.95)
        self.assertIn(s1.state, (STATE_NORMAL, STATE_WATCH))

        # Sustained corroborated deterioration progresses to INVESTIGATE -> SUSPECTED -> CONFIRMED_EVIDENCE
        for k in range(8):
            tr.step(200 + k * 30, residual_score=0.72, measurement_trust=0.92, corroborated=True)
        self.assertEqual(tr.state, STATE_CONFIRMED_EVIDENCE)
        self.assertIsNotNone(compute_detection_delay(tr.history, 200))

        # Missing prerequisites / low trust -> INDETERMINATE immediately
        s_ind = tr.step(500, residual_score=0.95, measurement_trust=0.40, corroborated=True, prerequisites_ok=False)
        self.assertEqual(s_ind.state, STATE_INDETERMINATE)

    def test_openset_distinguishes_unknown_condition_from_indeterminate(self):
        base, s0, e0 = _drive(28.0, n=30)
        ts = [t for t, _ in base["battery_temp_c"]]
        # 1. Held-out thermal fault family -> UNKNOWN_CONDITION + NBE
        flt = dict(base)
        flt["compressor_power_w"] = [(t, 140.0) for t in ts]
        flt["battery_temp_c"] = [(t, round(38.0 + i * 1.1, 2)) for i, t in enumerate(ts)]
        ph = evaluate_physics_consistency(flt)
        dr = diagnose_deviation("battery_temp_c", flt, s0, e0, physics_report=ph)
        nbe = recommend_next_evidence(dr, physics_report=ph)
        clf_no_thermal = OpenWorldClassifier(allowed_fault_families=ALL_KNOWN_FAMILIES - {"thermal_anomaly"})
        dec_unk = clf_no_thermal.classify(dr.dual_axis, dr, physics_report=ph, next_evidence=nbe)
        self.assertEqual(dec_unk.outcome, OUTCOME_UNKNOWN_CONDITION)

        # 2. Truly sparse missing-packet window -> INDETERMINATE (NOT UNKNOWN_CONDITION, NOT KNOWN_CORRUPTION)
        sparse = {"battery_temp_c": [(ts[0], 43.0), (ts[1], 44.0), (ts[25], 45.0)], "speed_kmh": base["speed_kmh"]}
        phs = evaluate_physics_consistency(sparse)
        drs = diagnose_deviation("battery_temp_c", sparse, s0, e0, physics_report=phs)
        dec_ind = OpenWorldClassifier().classify(drs.dual_axis, drs, physics_report=phs)
        self.assertEqual(dec_ind.outcome, OUTCOME_INDETERMINATE)


if __name__ == "__main__":
    unittest.main()
