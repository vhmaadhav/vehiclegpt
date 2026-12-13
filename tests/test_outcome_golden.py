"""Golden replay of the recorded Pi 5 arm-d rows (results/pi5/three_layer/ckpt_d2) on the demo
store, scored as the harness scores them. REFUSED and NO_ROWS rows hold a mapped label: counted."""

import datetime as dt
import re
import unittest
from pathlib import Path

from bench import eval_three_layer_pi5 as harness
from demo.agent import loop as loop_mod
from demo.tests import helpers

ROOT = Path(__file__).resolve().parents[1]
RECORDS = [
    ROOT / f"results/pi5/three_layer/ckpt_d2/d__{s}.jsonl" for s in ("nhtsa_ev_ood", "ood_v1")
]
PROMPTS = [ROOT / "results/v4_prod/nhtsa_ev_ood_prompts.jsonl", ROOT / "bench/ood_r2/ood_v1.jsonl"]


def _field(line: str, key: str) -> str:
    """A flat string field of one JSON line (the only escape these files use is \\")."""
    match = re.search(rf'"{key}": "((?:[^"\\]|\\.)*)"', line)
    return match.group(1).replace('\\"', '"') if match else ""


def _lines(paths: list[Path]) -> list[str]:
    return [line for p in paths for line in p.read_text(encoding="utf-8").splitlines() if line]


class _Replay:
    def __init__(self, line: str) -> None:
        self.line: str = line

    def call_fast(self, _messages: object, _grammar: str, _max_tokens: int, **_kw: object) -> str:
        return self.line


@unittest.skipUnless(all(p.exists() for p in RECORDS + PROMPTS), "recorded Pi outputs absent")
class GoldenReplayTests(unittest.TestCase):
    def test_every_replayable_row_keeps_its_recorded_outcome(self) -> None:
        questions = {
            _field(r, "id") or _field(r, "episode_id"): _field(r, "question")
            for r in _lines(PROMPTS)
        }
        runner = loop_mod.default_run_tool(helpers.demo_db(), "synthetic")
        self.addCleanup(helpers.cleanup)
        replayed = skipped = 0
        for row in _lines(RECORDS):
            rid, pred = _field(row, "id"), _field(row, "pred")
            if pred in ("REFUSED", "NO_ROWS"):
                skipped += 1
                continue
            loop = loop_mod.AgentLoop(
                model=_Replay(pred),
                run_tool=runner,
                reference_day=dt.date(2026, 10, 21),
                now_iso="2026-10-21T12:00",
                fast_call=True,
                abstain_lines=True,
            )
            res = loop.ask(questions[rid])
            assert (harness.loop_outcome_to_pred(res) or pred) == pred, (rid, res.answer)
            replayed += 1
        assert (replayed, skipped) == (98, 22)
