"""Regression tests for the `revision_cue` structural reject in `CalibratedFastRouter.decide`.

The class: a user retracts or revises a request mid-sentence. The superseded slot mention stays in
the text, and the intended slot can be a paraphrase the signal lexicon does not know, so the router's
single-signal check accepts the retracted signal. The rule escalates such queries. It only removes
bypasses, never adds one, and it is keyed on discourse markers, not on any suite item's text.
"""
from __future__ import annotations

import unittest
from pathlib import Path

from bench.calibrated_fast_router import (
    _REVISION_CUE_RE,
    CalibratedFastRouter,
    _load_ood_v1,
)
from bench.eval_v4_1_cert_pi5 import router_bypass
from demo.intent_router import get_router

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = {"min_confidence": 0.35, "min_margin": 0.05, "min_raw_score": 0.15}

# Synthetic, not taken from any committed suite.
SYNTHETIC_RETRACTION = "Hold on, skip tire pressure; get the daily mean cabin temperature for 2026-10-04 to 2026-10-06."


class TestRevisionCueFilter(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.trained = get_router()

    def _gate(self, *, revision_filter: bool) -> CalibratedFastRouter:
        return CalibratedFastRouter(self.trained, **SHIPPED, revision_filter=revision_filter)

    def test_pattern_matches_revision_markers_only(self) -> None:
        for text in (
            "Actually, pull daily mean speed for 2026-10-01.",
            "Scratch that and show the daily mean soc for 2026-10-02.",
            "Never mind, fetch the range for 2026-10-03.",
            "Forget that; daily mean battery temp for 2026-10-04.",
            "Wait, check telemetry cause for usable range drift.",
            "Sorry, I mean the compressor power.",
        ):
            self.assertIsNotNone(_REVISION_CUE_RE.search(text), text)
        for text in (
            "Show the daily mean speed for 2026-10-01.",
            "Factually the range was fine on 2026-10-02.",
            "The waiting list for service on 2026-10-03.",
        ):
            self.assertIsNone(_REVISION_CUE_RE.search(text), text)

    def test_synthetic_retraction_is_escalated_with_filter_on(self) -> None:
        dec = self._gate(revision_filter=True).decide(SYNTHETIC_RETRACTION)
        self.assertFalse(dec.bypass)
        self.assertIsNone(dec.pred_call)
        self.assertEqual(dec.escalate_reason, "revision_cue")

    def test_filter_off_does_not_report_revision_reason(self) -> None:
        dec = self._gate(revision_filter=False).decide(SYNTHETIC_RETRACTION)
        self.assertNotEqual(dec.escalate_reason, "revision_cue")

    def test_filter_is_monotone_and_leaves_non_cue_queries_unchanged(self) -> None:
        rows = _load_ood_v1(ROOT / "bench" / "ood_r2" / "ood_v1.jsonl")
        rows += _load_ood_v1(ROOT / "data" / "queries.jsonl")[:80]
        before_gate = self._gate(revision_filter=False)
        after_gate = self._gate(revision_filter=True)
        for r in rows:
            q = str(r["question"])
            b_dec, b_ok, _ = router_bypass(before_gate, q)
            a_dec, a_ok, _ = router_bypass(after_gate, q)
            if a_ok:
                # The new rule can only remove bypasses.
                self.assertTrue(b_ok, q)
            if not _REVISION_CUE_RE.search(q):
                self.assertEqual(a_ok, b_ok, q)
                self.assertEqual(a_dec.pred_call, b_dec.pred_call, q)


if __name__ == "__main__":
    unittest.main()
