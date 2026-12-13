"""Unit tests for WP2 (Q-SIG signal integrity graph & 9 faults) and WP3 (CEL ledger & verifier)."""
from __future__ import annotations

import datetime as dt
import unittest

from cel import build_evidence_record, verify_claim
from demo import catalogue as cat
from demo import pipeline, store
from demo.tests import helpers
from qsig import (
    FAULT_TYPES,
    RelationType,
    assess_query_integrity,
    build_default_graph,
    evaluate_method,
    inject_fault,
    load_window_series,
)


class QSIGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.start_ts = cat.day_to_ts(dt.date(2026, 10, 2))
        cls.end_ts = cat.day_to_ts(dt.date(2026, 10, 8)) + cat.DAY_S
        rd = store.Reader(cls.db)
        try:
            cls.clean_series = load_window_series(
                rd, "ev_diag", cat.SIGNAL_IDS, cls.start_ts, cls.end_ts
            )
        finally:
            rd.close()

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def test_graph_contains_all_five_relation_types(self):
        g = build_default_graph()
        present = {e.relation for e in g.edges}
        self.assertEqual(present, set(RelationType))

    def test_clean_telemetry_scores_sufficient(self):
        for sig in ("speed_kmh", "soc_pct", "battery_temp_c", "energy_kwh_100km", "range_km"):
            rep = assess_query_integrity("signal_daily_mean", [sig], self.clean_series, self.start_ts, self.end_ts)
            self.assertEqual(rep.decision, "sufficient", f"{sig} unexpectedly flagged: {rep.reasons}")
            self.assertGreaterEqual(rep.overall_reliability, 0.85)

    def test_all_nine_fault_types_detected_by_qsig(self):
        fault_targets = {
            "spike": ("largest_daily_drop", "speed_kmh"),
            "drift": ("signal_daily_mean", "battery_temp_c"),
            "stuck_at": ("signal_daily_mean", "battery_temp_c"),
            "missing": ("signal_daily_mean", "speed_kmh"),
            "stale": ("largest_daily_drop", "battery_temp_c"),
            "unit_mismatch": ("signal_daily_mean", "battery_temp_c"),
            "sign_inversion": ("signal_daily_mean", "speed_kmh"),
            "time_shift": ("signal_daily_mean", "range_km"),
            "contradiction": ("signal_daily_mean", "range_km"),
        }
        self.assertEqual(set(fault_targets.keys()), set(FAULT_TYPES))
        for ftype, (tool, sig) in fault_targets.items():
            corrupted, spec = inject_fault(self.clean_series, sig, ftype, seed=123)
            self.assertEqual(spec.fault_type, ftype)
            rep = assess_query_integrity(tool, [sig], corrupted, self.start_ts, self.end_ts)
            self.assertEqual(rep.decision, "abstain", f"Q-SIG missed {ftype} on {sig}: r={rep.overall_reliability}")

    def test_query_conditioned_avoids_off_target_false_abstention(self):
        # Corrupt compressor_power_w with unit mismatch while querying speed_kmh
        corrupted, _ = inject_fault(self.clean_series, "compressor_power_w", "unit_mismatch", seed=7)
        dec_qsig = evaluate_method("qsig_full", "signal_daily_mean", ["speed_kmh"], corrupted, self.start_ts, self.end_ts)
        dec_nonq = evaluate_method("non_query_conditioned", "signal_daily_mean", ["speed_kmh"], corrupted, self.start_ts, self.end_ts)
        self.assertFalse(dec_qsig.flagged_corrupt)
        self.assertTrue(dec_nonq.flagged_corrupt)


class CELTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.pipe = pipeline.Pipeline(
            cls.db, use_trained_router=True, use_vss_retriever=True,
            enable_qsig=True, enable_cel=True,
        )

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def test_pipeline_attaches_verified_qsig_and_cel_records(self):
        res = self.pipe.ask("Why did my range drop between 2026-10-01 and 2026-10-28?", "ev_diag")
        self.assertEqual(res["status"], "ok")
        self.assertIn("qsig", res)
        self.assertIn("cel", res)
        self.assertIn("cel_verification", res)
        self.assertEqual(res["qsig"]["decision"], "sufficient")
        self.assertEqual(res["cel"]["verification_status"], "verified")
        self.assertTrue(res["cel_verification"]["passed"])
        self.assertEqual(len(res["cel"]["sha256_digest"]), 64)

    def test_verifier_catches_all_three_independent_violation_classes(self):
        res = self.pipe.ask("Why did my range drop between 2026-10-01 and 2026-10-28?", "ev_diag")
        rec = build_evidence_record(res["envelope"])

        # Check 1: fabricated number
        v1 = verify_claim(rec, res["spoken"] + " Extra claim: 42.7 kWh saved.", res["card"], envelope=res["envelope"])
        self.assertFalse(v1.passed)
        self.assertFalse(v1.check_numeric_provenance)

        # Check 3: direction contradiction ("dropped" -> "rose")
        v3 = verify_claim(rec, res["spoken"].replace("dropped", "rose"), res["card"], envelope=res["envelope"])
        self.assertFalse(v3.passed)
        self.assertFalse(v3.check_explanation_consistency)

        # Check 2: unvalidated input (simulated verified status despite low Q-SIG reliability)
        bad_rec = build_evidence_record(res["envelope"])
        bad_rec = type(bad_rec)(**{**bad_rec.__dict__, "qsig_decision": "abstain", "qsig_reliability": 0.2})
        v2 = verify_claim(bad_rec, res["spoken"], res["card"], envelope=res["envelope"])
        self.assertFalse(v2.passed)
        self.assertFalse(v2.check_validated_inputs)


if __name__ == "__main__":
    unittest.main()
