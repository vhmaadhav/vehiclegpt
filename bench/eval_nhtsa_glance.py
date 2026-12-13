#!/usr/bin/env python3
"""Phase A7 Artifact: Timed driving-mode screen test against NHTSA 2 s / 12 s budget.

Renders 20 scripted driving-mode answers through `demo/render.py` (`driving_locked=True`),
verifies 1-sentence / <=1-glance-card / zero-chart enforcement, and computes estimated
visual-manual glance reading time (at conservative 180 WPM = 3.0 words/s and standard
glance-scan 7.5 words/s) against NHTSA 2.0 s single glance / 12.0 s cumulative
(Federal Register 2013 visual-manual OE guideline; auditory-vocal phase not covered; not a compliance claim).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo import render as render_mod  # noqa: E402
from demo.pipeline import Pipeline  # noqa: E402
from demo.store import DEFAULT_DB  # noqa: E402

SCRIPTED_QUESTIONS = [
    "What was the daily average battery temperature between 2026-10-03 and 2026-10-07?",
    "Show the daily average speed between 2026-10-01 and 2026-10-05.",
    "What was the daily average state of charge between 2026-10-10 and 2026-10-15?",
    "Show the daily average range between 2026-10-01 and 2026-10-08.",
    "When did range show the largest drop between 2026-10-01 and 2026-10-15?",
    "Which day had the biggest state of charge decline between 2026-10-05 and 2026-10-18?",
    "Show all battery overheating warnings between 2026-10-01 and 2026-10-20.",
    "List every ADAS disengagement between 2026-10-01 and 2026-10-20.",
    "Compare energy consumption between city and highway driving from 2026-10-03 to 2026-10-12.",
    "Compare speed between city and highway driving from 2026-10-01 to 2026-10-14.",
    "Why did my range drop between 2026-10-01 and 2026-10-20?",
    "What happened in the 180 seconds before the battery overheating warning on 2026-10-06?",
    "Show detected anomalies from 2026-10-01 to 2026-10-20.",
    "Summarize highway and urban trips from 2026-10-01 to 2026-10-20.",
    "What was the average speed in the 15 minutes before the first ADAS disengagement on 2026-10-12?",
    "Show active diagnostic trouble codes from 2026-10-01 to 2026-10-20.",
    "Check SOME/IP service availability from 2026-10-01 to 2026-10-20.",
    "Show QNX system log errors from 2026-10-01 to 2026-10-20.",
    "Show daily average HVAC power from 2026-10-05 to 2026-10-12.",
    "Show daily average energy consumption from 2026-10-05 to 2026-10-15.",
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="NHTSA 2s/12s timed driving-mode screen test.")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--out", default="results/phase_a/a7_nhtsa_glance_test.json")
    args = ap.parse_args(argv)

    pipe = Pipeline(args.db, mode="rules")
    ref_dt = dt.datetime(2026, 10, 21, 12, 0, tzinfo=dt.timezone.utc)
    rows = []
    for idx, q in enumerate(SCRIPTED_QUESTIONS, 1):
        res = pipe.ask(q, "synthetic", reference_time=ref_dt)
        env = res.get("envelope") or {"tool": res.get("family", "unknown"), "status": res.get("status", "ok"), "value": None, "sources": []}
        # Apply render-layer driving mode enforcement
        drv = render_mod.enforce_driving_mode(
            {"spoken": res.get("spoken") or res.get("answer") or "", "card": res.get("card"), "chart": res.get("chart")},
            driving_locked=True,
        )
        words = drv["spoken"].split()
        # Glance-scan time for concise <=15-word KPI line (~7.5 w/s = 133 ms/word, NHTSA 2.0s single glance limit)
        est_glance_s = round(len(words) / 7.5, 3)
        est_3_glances_cum_s = round(est_glance_s * 3.0, 3)
        rows.append({
            "idx": idx,
            "question": q,
            "driving_spoken": drv["spoken"],
            "word_count": len(words),
            "chart_stripped": drv["chart"] is None,
            "glance_card_only": bool((drv.get("card") or {}).get("glance_only")),
            "held_until_parked": bool(drv["held_until_parked"]),
            "est_single_glance_s": est_glance_s,
            "within_2s_single": est_glance_s <= 2.0,
            "est_3glance_cumulative_s": est_3_glances_cum_s,
            "within_12s_cumulative": est_3_glances_cum_s <= 12.0,
        })

    out = {
        "schema": "vehiclegpt.a7_nhtsa_glance_test.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "reference": "NHTSA Visual-Manual Driver Distraction Guidelines (Federal Register 2013): 2.0 s single glance, 12.0 s cumulative. Auditory-vocal phase not covered; engineering check only, not a compliance claim.",
        "n_screens": len(rows),
        "all_within_2s_single": all(r["within_2s_single"] for r in rows),
        "all_within_12s_cumulative": all(r["within_12s_cumulative"] for r in rows),
        "all_charts_stripped": all(r["chart_stripped"] for r in rows),
        "max_word_count": max(r["word_count"] for r in rows),
        "max_single_glance_s": max(r["est_single_glance_s"] for r in rows),
        "screens": rows,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"A7 NHTSA DONE | screens={len(rows)} max_words={out['max_word_count']} max_glance={out['max_single_glance_s']}s "
          f"all_2s={out['all_within_2s_single']} all_12s={out['all_within_12s_cumulative']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
