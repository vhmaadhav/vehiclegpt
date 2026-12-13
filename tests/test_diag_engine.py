"""Unit tests for Multi-Hypothesis Diagnostic Engine & Next-Best Evidence (Phase 2 Steps 8.3 & 8.4)."""
from __future__ import annotations

import unittest

from diag import (
    diagnose_deviation,
    diagnose_earliest_event_baseline,
    recommend_next_evidence,
    shannon_entropy_bits,
)


class DiagnosticEngineTests(unittest.TestCase):
    def _ts(self, n: int = 30, dt_s: int = 60) -> list[int]:
        t0 = 1_760_000_000
        return [t0 + i * dt_s for i in range(n)]

    def test_cooling_system_failure_ranked_top1_with_contradictory_evidence(self):
        ts = self._ts(30)
        series = {
            "speed_kmh": [(t, 55.0 + (i % 4) * 3.0) for i, t in enumerate(ts)],
            "soc_pct": [(t, 76.0 - i * 0.25) for i, t in enumerate(ts)],
            "battery_temp_c": [(t, 34.0 + i * 1.1) for i, t in enumerate(ts)],  # climbs to 65.9 C
            "pack_current_a": [(t, 28.0 + (i % 3) * 2.0) for i, t in enumerate(ts)],  # modest current (contradicts load!)
            "compressor_power_w": [(t, 120.0 + (i % 2) * 10.0) for i, t in enumerate(ts)],  # compressor dead/low!
            "ambient_temp_c": [(t, 21.0 + (i % 2) * 0.2) for i, t in enumerate(ts)],  # mild ambient (contradicts ambient!)
            "cell_voltage_spread_mv": [(t, 18.0 + (i % 3) * 2.0) for i, t in enumerate(ts)],  # balanced cells!
        }
        rep = diagnose_deviation("battery_temp_c", series, ts[0], ts[-1])
        self.assertEqual(rep.top_hypothesis, "cooling_system_abnormality")
        top = rep.ranked_hypotheses[0]
        self.assertTrue(top.supporting_evidence)
        # Contradictory evidence should be populated on competing hypotheses
        by_id = {h.hypothesis_id: h for h in rep.ranked_hypotheses}
        self.assertTrue(by_id["high_charge_discharge_load"].contradictory_evidence)
        self.assertTrue(by_id["ambient_thermal_effect"].contradictory_evidence)
        self.assertTrue(by_id["cell_imbalance_internal_fault"].contradictory_evidence)
        # Well-separated diagnosis should NOT require next-best evidence
        nbe = recommend_next_evidence(rep)
        self.assertFalse(nbe.needed)

    def test_internal_cell_fault_ranked_top1_with_temporal_precedence(self):
        ts = self._ts(30)
        series = {
            "speed_kmh": [(t, 48.0 + (i % 4) * 2.0) for i, t in enumerate(ts)],
            "soc_pct": [(t, 70.0 - i * 0.3) for i, t in enumerate(ts)],
            # Cell voltage spread spikes at step 5 BEFORE battery temp crosses 45 C at step 12
            "cell_voltage_spread_mv": [(t, 25.0 if i < 5 else 240.0 + i * 2.0) for i, t in enumerate(ts)],
            "pack_voltage_v": [(t, 385.0 if i < 5 else 350.0) for i, t in enumerate(ts)],
            "battery_temp_c": [(t, 33.0 + i * 1.1) for i, t in enumerate(ts)],
            "compressor_power_w": [(t, 2100.0 + (i % 3) * 50.0) for i, t in enumerate(ts)],
            "pack_current_a": [(t, 25.0 + (i % 3) * 2.0) for i, t in enumerate(ts)],
            "ambient_temp_c": [(t, 22.0) for t in ts],
        }
        rep = diagnose_deviation("battery_temp_c", series, ts[0], ts[-1])
        self.assertEqual(rep.top_hypothesis, "cell_imbalance_internal_fault")
        top = rep.ranked_hypotheses[0]
        self.assertEqual(top.temporal_evidence, "cause_precedes_effect")

    def test_kelvin_sensor_corruption_ranked_top1_beats_earliest_event(self):
        ts = self._ts(30)
        series = {
            "speed_kmh": [(t, 60.0 + (i % 4) * 3.0) for i, t in enumerate(ts)],
            "soc_pct": [(t, 80.0 - i * 0.2) for i, t in enumerate(ts)],
            "battery_temp_c": [(t, 298.15 + (i % 2) * 0.05) for i, t in enumerate(ts)],
            "compressor_power_w": [(t, 1350.0 + (i % 3) * 30.0) for i, t in enumerate(ts)],  # fools naive earliest-event!
        }
        rep = diagnose_deviation("battery_temp_c", series, ts[0], ts[-1])
        naive = diagnose_earliest_event_baseline("battery_temp_c", series)
        self.assertEqual(rep.top_hypothesis, "sensor_corruption")
        self.assertNotEqual(naive, "sensor_corruption")

    def test_next_best_evidence_triggers_on_ambiguous_missing_channels(self):
        ts = self._ts(30)
        # Only speed, soc, and rising battery_temp_c available — no current, compressor, ambient, or cell spread!
        series = {
            "speed_kmh": [(t, 50.0 + (i % 5) * 3.0) for i, t in enumerate(ts)],
            "soc_pct": [(t, 75.0 - i * 0.3) for i, t in enumerate(ts)],
            "battery_temp_c": [(t, 35.0 + i * 0.9) for i, t in enumerate(ts)],
        }
        rep = diagnose_deviation("battery_temp_c", series, ts[0], ts[-1])
        self.assertTrue(rep.ambiguous)
        nbe = recommend_next_evidence(rep)
        self.assertTrue(nbe.needed)
        self.assertIsNotNone(nbe.recommended_signal)
        self.assertGreater(nbe.expected_info_gain_bits, 0.05)
        self.assertIn("expected information gain", nbe.rationale)
        self.assertGreater(shannon_entropy_bits([h.confidence for h in rep.ranked_hypotheses]), 1.0)


if __name__ == "__main__":
    unittest.main()
