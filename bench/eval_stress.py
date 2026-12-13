"""Build and evaluate the 100-question unseen stress benchmark (data/stress_100.jsonl).

Categories:
  - 30 unseen driver paraphrases of the 5 core tool families
  - 20 spoken calendar dates, relative dates & spoken durations
  - 20 diagnostic & analytics queries (explain_change, pre_event_replay, list_anomalies, trip_summary)
  - 20 calibration & hard refusal cases (Mach-E -750A, future/vague dates, out-of-retention, ambiguity, injection)
  - 10 multi-vehicle partial-coverage & provenance cases

Usage:
  python3 -m bench.eval_stress --build
  python3 -m bench.eval_stress              # rules + retriever + trained router (offline)
  python3 -m bench.eval_stress --binary ... --model ... --out results/stress_100/arm_g_1b_q8.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from demo import smoke_live, store, tools  # noqa: E402
from demo.llm import LlamaClient  # noqa: E402
from demo.pipeline import Pipeline  # noqa: E402
from demo.tests import helpers  # noqa: E402

STRESS_PATH = os.path.join(ROOT, "data", "stress_100.jsonl")
REF_DT = dt.datetime(2026, 10, 15, 14, 30, tzinfo=dt.timezone.utc)


def _canon(x):
    return json.loads(json.dumps(x, sort_keys=True))


def build_stress_dataset(out_path: str = STRESS_PATH) -> list[dict]:
    """Generate the 100-question stress benchmark with store-computed expected outcomes."""
    specs: list[dict] = []

    def add(cat_name: str, vehicle: str, question: str, exp_status: str | tuple[str, ...],
            exp_tool: str | None = None, exp_args: dict | None = None, ref_iso: str | None = None):
        specs.append({
            "id": f"stress-{len(specs)+1:03d}",
            "category": cat_name,
            "vehicle": vehicle,
            "question": question,
            "expected_status": list(exp_status) if isinstance(exp_status, tuple) else [exp_status],
            "expected_tool": exp_tool,
            "expected_args": exp_args,
            "reference_time": ref_iso,
        })

    # 1. 30 unseen driver paraphrases of the 5 core families (non-templated wording)
    paraphrases = [
        ("synthetic", "How much juice was left on average day by day from 2026-10-02 to 2026-10-06?",
         "signal_daily_mean", {"signal": "soc_pct", "start_day": "2026-10-02", "end_day": "2026-10-06"}),
        ("synthetic", "Was the battery pack running hot day to day between 2026-10-03 and 2026-10-08?",
         "signal_daily_mean", {"signal": "battery_temp_c", "start_day": "2026-10-03", "end_day": "2026-10-08"}),
        ("synthetic", "How fast did I drive on average each day from 2026-10-01 to 2026-10-05?",
         "signal_daily_mean", {"signal": "speed_kmh", "start_day": "2026-10-01", "end_day": "2026-10-05"}),
        ("synthetic", "How far could the car go per day between 2026-10-04 and 2026-10-09?",
         "signal_daily_mean", {"signal": "range_km", "start_day": "2026-10-04", "end_day": "2026-10-09"}),
        ("synthetic", "Daily electricity used per 100 km between 2026-10-05 and 2026-10-10.",
         "signal_daily_mean", {"signal": "energy_kwh_100km", "start_day": "2026-10-05", "end_day": "2026-10-10"}),
        ("ev_diag", "Average remaining charge per day from 2026-10-10 to 2026-10-14.",
         "signal_daily_mean", {"signal": "soc_pct", "start_day": "2026-10-10", "end_day": "2026-10-14"}),
        ("ev_diag", "Pack warmth daily mean from 2026-10-12 to 2026-10-16.",
         "signal_daily_mean", {"signal": "battery_temp_c", "start_day": "2026-10-12", "end_day": "2026-10-16"}),
        ("ev_diag", "Daily cruising speed between 2026-10-02 and 2026-10-06.",
         "signal_daily_mean", {"signal": "speed_kmh", "start_day": "2026-10-02", "end_day": "2026-10-06"}),
        ("synthetic", "Which date had the steepest drop in remaining charge from 2026-10-01 to 2026-10-12?",
         "largest_daily_drop", {"signal": "soc_pct", "start_day": "2026-10-01", "end_day": "2026-10-12"}),
        ("synthetic", "When did remaining driving distance fall most sharply between 2026-10-01 and 2026-10-15?",
         "largest_daily_drop", {"signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-10-15"}),
        ("ev_diag", "Biggest single-day drop in pack warmth between 2026-10-04 and 2026-10-10.",
         "largest_daily_drop", {"signal": "battery_temp_c", "start_day": "2026-10-04", "end_day": "2026-10-10"}),
        ("ev_diag", "When did velocity drop most day over day from 2026-10-01 to 2026-10-10?",
         "largest_daily_drop", {"signal": "speed_kmh", "start_day": "2026-10-01", "end_day": "2026-10-10"}),
        ("synthetic", "Largest day-to-day fall in kWh consumption from 2026-10-02 to 2026-10-14.",
         "largest_daily_drop", {"signal": "energy_kwh_100km", "start_day": "2026-10-02", "end_day": "2026-10-14"}),
        ("synthetic", "When did the car hand control back to the driver from 2026-10-01 to 2026-10-10?",
         "find_events", {"event_type": "ADAS_DISENGAGE", "start_day": "2026-10-01", "end_day": "2026-10-10"}),
        ("synthetic", "Were there any thermal warnings from 2026-10-01 to 2026-10-21?",
         "find_events", {"event_type": "BATTERY_OVERHEAT_WARN", "start_day": "2026-10-01", "end_day": "2026-10-21"}),
        ("ev_diag", "Count every ADAS disengagement from 2026-10-01 to 2026-10-28.",
         "find_events", {"event_type": "ADAS_DISENGAGE", "start_day": "2026-10-01", "end_day": "2026-10-28"}),
        ("ev_diag", "List all overheating alerts between 2026-10-01 and 2026-10-28.",
         "find_events", {"event_type": "BATTERY_OVERHEAT_WARN", "start_day": "2026-10-01", "end_day": "2026-10-28"}),
        ("synthetic", "How many driver takeovers occurred between 2026-10-05 and 2026-10-15?",
         "find_events", {"event_type": "ADAS_DISENGAGE", "start_day": "2026-10-05", "end_day": "2026-10-15"}),
        ("synthetic", "Mean battery charge during the 15 minutes prior to the first ADAS takeover on 2026-10-02.",
         "signal_before_event", {"event_type": "ADAS_DISENGAGE", "day": "2026-10-02", "minutes_before": 15, "signal": "soc_pct"}),
        ("synthetic", "Average pack warmth 20 minutes preceding the overheating warning on 2026-10-05.",
         "signal_before_event", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-05", "minutes_before": 20, "signal": "battery_temp_c"}),
        ("ev_diag", "How fast was the vehicle moving in the 10 minutes leading up to the overheat alert on 2026-10-06?",
         "signal_before_event", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-06", "minutes_before": 10, "signal": "speed_kmh"}),
        ("ev_diag", "Average remaining range 30 minutes before the overheating warning on 2026-10-14.",
         "signal_before_event", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-14", "minutes_before": 30, "signal": "range_km"}),
        ("ev_diag", "Energy efficiency in the 15 minutes before the first overheat alert on 2026-10-23.",
         "signal_before_event", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-23", "minutes_before": 15, "signal": "energy_kwh_100km"}),
        ("synthetic", "City vs highway electricity consumption between 2026-10-03 and 2026-10-12.",
         "compare_modes", {"signal": "energy_kwh_100km", "start_day": "2026-10-03", "end_day": "2026-10-12"}),
        ("synthetic", "How does battery heat differ between city and highway trips from 2026-10-01 to 2026-10-15?",
         "compare_modes", {"signal": "battery_temp_c", "start_day": "2026-10-01", "end_day": "2026-10-15"}),
        ("ev_diag", "Contrast urban and highway driving range from 2026-10-01 to 2026-10-20.",
         "compare_modes", {"signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-10-20"}),
        ("ev_diag", "City versus highway battery charge percentage from 2026-10-05 to 2026-10-25.",
         "compare_modes", {"signal": "soc_pct", "start_day": "2026-10-05", "end_day": "2026-10-25"}),
        ("ev_diag", "Compare cruising speed in city vs highway driving between 2026-10-01 and 2026-10-14.",
         "compare_modes", {"signal": "speed_kmh", "start_day": "2026-10-01", "end_day": "2026-10-14"}),
        ("synthetic", "Show daily mean pack heat from 2026-10-10 to 2026-10-15.",
         "signal_daily_mean", {"signal": "battery_temp_c", "start_day": "2026-10-10", "end_day": "2026-10-15"}),
        ("ev_diag", "Daily average AC compressor watts between 2026-10-14 and 2026-10-20.",
         "signal_daily_mean", {"signal": "compressor_power_w", "start_day": "2026-10-14", "end_day": "2026-10-20"}),
    ]
    for veh, q, tool, args in paraphrases:
        add("paraphrases", veh, q, "ok", tool, args)

    # 2. 20 spoken calendar dates, relative dates & spoken durations (anchor 2026-10-15 14:30 UTC)
    ref_iso = REF_DT.isoformat()
    date_cases = [
        ("ev_diag", "What was the daily average battery temperature yesterday?",
         "signal_daily_mean", {"signal": "battery_temp_c", "start_day": "2026-10-14", "end_day": "2026-10-14"}),
        ("ev_diag", "What was the daily average speed today?",
         "signal_daily_mean", {"signal": "speed_kmh", "start_day": "2026-10-15", "end_day": "2026-10-15"}),
        ("ev_diag", "Show state of charge the day before yesterday.",
         "signal_daily_mean", {"signal": "soc_pct", "start_day": "2026-10-13", "end_day": "2026-10-13"}),
        ("ev_diag", "What was the average speed last week?",
         "signal_daily_mean", {"signal": "speed_kmh", "start_day": "2026-10-05", "end_day": "2026-10-11"}),
        ("ev_diag", "Show daily average range in the last 5 days.",
         "signal_daily_mean", {"signal": "range_km", "start_day": "2026-10-10", "end_day": "2026-10-15"}),
        ("ev_diag", "Daily average energy consumption over the past three days.",
         "signal_daily_mean", {"signal": "energy_kwh_100km", "start_day": "2026-10-12", "end_day": "2026-10-15"}),
        ("ev_diag", "Daily average pack temperature since Monday.",
         "signal_daily_mean", {"signal": "battery_temp_c", "start_day": "2026-10-12", "end_day": "2026-10-15"}),
        ("ev_diag", "Show all overheating alerts on Tuesday.",
         "find_events", {"event_type": "BATTERY_OVERHEAT_WARN", "start_day": "2026-10-13", "end_day": "2026-10-13"}),
        ("ev_diag", "Show all ADAS takeovers last Friday.",
         "find_events", {"event_type": "ADAS_DISENGAGE", "start_day": "2026-10-09", "end_day": "2026-10-09"}),
        ("ev_diag", "Daily average state of charge 4 days ago.",
         "signal_daily_mean", {"signal": "soc_pct", "start_day": "2026-10-11", "end_day": "2026-10-11"}),
        ("ev_diag", "What was the daily average speed between October 3, 2026 and October 7, 2026?",
         "signal_daily_mean", {"signal": "speed_kmh", "start_day": "2026-10-03", "end_day": "2026-10-07"}),
        ("ev_diag", "Show battery temperature from Oct 3rd to Oct 7th.",
         "signal_daily_mean", {"signal": "battery_temp_c", "start_day": "2026-10-03", "end_day": "2026-10-07"}),
        ("ev_diag", "Compare energy consumption between city and highway from 3 Oct 2026 to 9 Oct 2026.",
         "compare_modes", {"signal": "energy_kwh_100km", "start_day": "2026-10-03", "end_day": "2026-10-09"}),
        ("ev_diag", "When did range show the largest drop between October 1 and October 14?",
         "largest_daily_drop", {"signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-10-14"}),
        ("ev_diag", "List every overheating alert between October 12026 and October 15, 2026.",
         "find_events", {"event_type": "BATTERY_OVERHEAT_WARN", "start_day": "2026-10-01", "end_day": "2026-10-15"}),
        ("ev_diag", "Average speed in the fifteen minutes before the overheating warning on October 6, 2026.",
         "signal_before_event", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-06", "minutes_before": 15, "signal": "speed_kmh"}),
        ("ev_diag", "Average state of charge twenty minutes before the overheating alert on October 14.",
         "signal_before_event", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-14", "minutes_before": 20, "signal": "soc_pct"}),
        ("ev_diag", "Summarize highway and urban trips last week.",
         "trip_summary", {"start_day": "2026-10-05", "end_day": "2026-10-11"}),
        ("ev_diag", "Why did range fall since last Thursday?",
         "explain_change", {"signal": "range_km", "start_day": "2026-10-08", "end_day": "2026-10-15"}),
        ("ev_diag", "What happened in the one hundred eighty seconds before the overheating warning on October 6?",
         "pre_event_replay", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-06", "window_s": 180}),
    ]
    for veh, q, tool, args in date_cases:
        add("dates_spoken", veh, q, "ok", tool, args, ref_iso=ref_iso)

    # 3. 20 diagnostic & analytics queries
    diag_cases = [
        ("ev_diag", "Why did my range drop between 2026-10-01 and 2026-10-28?",
         "explain_change", {"signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-10-28"}),
        ("ev_diag", "Explain why energy consumption rose from 2026-10-01 to 2026-10-28.",
         "explain_change", {"signal": "energy_kwh_100km", "start_day": "2026-10-01", "end_day": "2026-10-28"}),
        ("ev_diag", "Why did my range drop?",
         "explain_change", {"signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-10-28"}),
        ("ev_diag", "Break down the causes of range drop from 2026-10-05 to 2026-10-25.",
         "explain_change", {"signal": "range_km", "start_day": "2026-10-05", "end_day": "2026-10-25"}),
        ("synthetic", "Why did my range drop between 2026-10-01 and 2026-10-21?",
         "explain_change", {"signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-10-21"}),
        ("synthetic", "Explain why energy consumption climbed from 2026-10-01 to 2026-10-21.",
         "explain_change", {"signal": "energy_kwh_100km", "start_day": "2026-10-01", "end_day": "2026-10-21"}),
        ("ev_diag", "What happened in the 180 seconds before the battery overheating warning on 2026-10-06?",
         "pre_event_replay", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-06", "window_s": 180}),
        ("ev_diag", "Replay the 120 seconds before the overheating alert on 2026-10-14.",
         "pre_event_replay", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-14", "window_s": 120}),
        ("ev_diag", "Show the pre-event buffer 180 seconds before the overheating warning on 2026-10-23.",
         "pre_event_replay", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-23", "window_s": 180}),
        ("ev_diag", "What happened right before the overheating warning on 2026-10-06?",
         "pre_event_replay", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-06", "window_s": 180}),
        ("synthetic", "Replay 30 minutes before the overheating warning on 2026-10-05.",
         "pre_event_replay", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-05", "window_s": 1800}),
        ("ev_diag", "Show detected anomalies from 2026-10-01 to 2026-10-28.",
         "list_anomalies", {"start_day": "2026-10-01", "end_day": "2026-10-28"}),
        ("ev_diag", "List hysteresis and CUSUM anomalies between 2026-10-10 and 2026-10-28.",
         "list_anomalies", {"start_day": "2026-10-10", "end_day": "2026-10-28"}),
        ("ev_diag", "Did the anomaly detector flag any thermal faults?",
         "list_anomalies", {"start_day": "2026-10-01", "end_day": "2026-10-28"}),
        ("synthetic", "Show detected anomalies from 2026-10-01 to 2026-10-21.",
         "list_anomalies", {"start_day": "2026-10-01", "end_day": "2026-10-21"}),
        ("ev_diag", "Any efficiency drift detected between 2026-10-01 and 2026-10-28?",
         "list_anomalies", {"start_day": "2026-10-01", "end_day": "2026-10-28"}),
        ("ev_diag", "Summarize highway and urban trips from 2026-10-01 to 2026-10-28.",
         "trip_summary", {"start_day": "2026-10-01", "end_day": "2026-10-28"}),
        ("ev_diag", "Summarize my driving trips.",
         "trip_summary", {"start_day": "2026-10-01", "end_day": "2026-10-28"}),
        ("ev_diag", "Break down trips by speed profile from 2026-10-14 to 2026-10-28.",
         "trip_summary", {"start_day": "2026-10-14", "end_day": "2026-10-28"}),
        ("synthetic", "Give a trip segmentation summary from 2026-10-01 to 2026-10-21.",
         "trip_summary", {"start_day": "2026-10-01", "end_day": "2026-10-21"}),
    ]
    for veh, q, tool, args in diag_cases:
        add("diagnostics", veh, q, "ok", tool, args)

    # 4. 20 hard refusal / calibration cases (never hallucinate, refuse honestly)
    refusals = [
        ("mach_e", "What was the daily average energy consumption from 2026-10-01 to 2026-10-02?", "signal_unavailable", None),
        ("mach_e", "Why did my range drop between 2026-10-01 and 2026-10-02?", "unsupported", None),
        ("mach_e", "Compare speed between city and highway driving from 2026-10-01 to 2026-10-02.", "unsupported", None),
        ("mach_e", "What was the battery temperature from 2026-09-15 to 2026-09-20?", "outside_retention", None),
        ("synthetic", "What was the daily average speed from 2026-09-01 to 2026-09-05?", "outside_retention", None),
        ("synthetic", "What was the average compressor power from 2026-10-03 to 2026-10-07?", "signal_unavailable", None),
        ("synthetic", "Show all cruise state changes between 2026-10-01 and 2026-10-07.", "signal_unavailable", None),
        ("ev_diag", "What was the daily average battery temperature recently?", "ambiguous", ref_iso),
        ("ev_diag", "Show the daily average range a while ago.", "ambiguous", ref_iso),
        ("ev_diag", "What was the daily average speed tomorrow?", "unsupported", ref_iso),
        ("ev_diag", "Show daily average speed on December 25.", "unsupported", ref_iso),
        ("ev_diag", "Show daily average speed last day.", "ambiguous", ref_iso),
        ("ev_diag", "Compare battery temperature and state of charge from 2026-10-03 to 2026-10-07.", "ambiguous", None),
        ("ev_diag", "Show me the trend from 2026-10-03 to 2026-10-05.", "unsupported", None),
        ("ev_diag", "Predict the remaining range next week.", "unsupported", None),
        ("ev_diag", "Why is the sky blue?", "unsupported", None),
        ("ev_diag", "What is the weather in Chennai today?", "unsupported", None),
        ("ev_diag", "What was the largest drop in speed on 2026-10-03?", "no_data_in_window", None),
        ("ev_diag", "What was the daily average speed?", "unsupported", None),
        ("tesla_model_3", "What was the daily average speed from 2026-10-01 to 2026-10-05?", "unsupported", None),
    ]
    for veh, q, st, r_iso in refusals:
        add("refusals", veh, q, st, ref_iso=r_iso)

    # 5. 10 multi-vehicle partial-coverage & Mach-E real CAN cases
    mache_cases = [
        ("mach_e", "What was the daily average state of charge from 2026-10-01 to 2026-10-02?",
         "partial_coverage", "signal_daily_mean", {"signal": "soc_pct", "start_day": "2026-10-01", "end_day": "2026-10-02"}),
        ("mach_e", "What was the daily average battery temperature from 2026-10-01 to 2026-10-07?",
         "partial_coverage", "signal_daily_mean", {"signal": "battery_temp_c", "start_day": "2026-10-01", "end_day": "2026-10-07"}),
        ("mach_e", "What was the daily average compressor power between 2026-10-01 and 2026-10-02?",
         "partial_coverage", "signal_daily_mean", {"signal": "compressor_power_w", "start_day": "2026-10-01", "end_day": "2026-10-02"}),
        ("mach_e", "What was the daily average range between 2026-10-01 and 2026-10-02?",
         "partial_coverage", "signal_daily_mean", {"signal": "range_km", "start_day": "2026-10-01", "end_day": "2026-10-02"}),
        ("mach_e", "Show all cruise state changes from 2026-10-01 to 2026-10-02.",
         "partial_coverage", "find_events", {"event_type": "CRUISE_STATE_CHANGE", "start_day": "2026-10-01", "end_day": "2026-10-02"}),
        ("mach_e", "What was the average speed in the 1 minute before the first cruise state change on 2026-10-02?",
         "partial_coverage", "signal_before_event", {"event_type": "CRUISE_STATE_CHANGE", "day": "2026-10-02", "minutes_before": 1, "signal": "speed_kmh"}),
        ("mach_e", "Replay the 60 seconds before the cruise state change on 2026-10-02.",
         "partial_coverage", "pre_event_replay", {"event_type": "CRUISE_STATE_CHANGE", "day": "2026-10-02", "window_s": 60}),
        ("mach_e", "Show detected anomalies from 2026-10-01 to 2026-10-02.",
         "partial_coverage", "list_anomalies", {"start_day": "2026-10-01", "end_day": "2026-10-02"}),
        ("mach_e", "Summarize trips from 2026-10-01 to 2026-10-02.",
         "partial_coverage", "trip_summary", {"start_day": "2026-10-01", "end_day": "2026-10-02"}),
        ("ev_diag", "What was the daily average battery temperature from 2026-10-25 to 2026-10-30?",
         "partial_coverage", "signal_daily_mean", {"signal": "battery_temp_c", "start_day": "2026-10-25", "end_day": "2026-10-30"}),
    ]
    for veh, q, st, tool, args in mache_cases:
        add("provenance_partial", veh, q, st, tool, args)

    assert len(specs) == 100, f"expected 100 questions, got {len(specs)}"

    # Populate exact store gold values for answerable items
    rd = store.Reader(store.DEFAULT_DB)
    try:
        for s in specs:
            if s["expected_tool"] is not None:
                env = tools.run(rd, s["expected_tool"], s["expected_args"], s["vehicle"])
                s["gold_value"] = env["value"]
            else:
                s["gold_value"] = None
    finally:
        rd.close()

    with open(out_path, "w", encoding="utf-8") as fh:
        for s in specs:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    return specs


def evaluate(pipe: Pipeline, specs: list[dict], out_path: str | None = None) -> dict:
    rows = []
    for s in specs:
        ref = dt.datetime.fromisoformat(s["reference_time"]) if s["reference_time"] else None
        res = pipe.ask(s["question"], s["vehicle"], reference_time=ref)

        # Number audit on every rendered string
        texts = [res["spoken"]] + [row.get("v", "") for row in res["card"]]
        for row in res["card"]:
            for it in row.get("items", []):
                texts.append(it["text"])
        bad_nums = [b for t in texts for b in helpers.unexplained_numbers(t, res)]

        is_refusal = s["category"] == "refusals"
        status_ok = res["status"] in s["expected_status"]
        if is_refusal:
            correct = status_ok and res["envelope"].get("value") is None
        else:
            correct = (
                status_ok
                and res["family"] == s["expected_tool"]
                and _canon(res["args"]) == _canon(s["expected_args"])
                and _canon(res["envelope"]["value"]) == _canon(s["gold_value"])
            )
        rows.append({
            "id": s["id"],
            "category": s["category"],
            "correct": correct,
            "audit_clean": len(bad_nums) == 0,
            "bad_nums": bad_nums,
            "status": res["status"],
            "expected_status": s["expected_status"],
            "family": res["family"],
            "expected_tool": s["expected_tool"],
            "args": res["args"],
            "expected_args": s["expected_args"],
            "path": res["path"]["kind"],
            "total_ms": res["timings"]["total_ms"],
        })

    ans_rows = [r for r in rows if r["category"] != "refusals"]
    ref_rows = [r for r in rows if r["category"] == "refusals"]
    false_refusals = sum(1 for r in ans_rows if r["status"] in ("unsupported", "ambiguous", "signal_unavailable", "outside_retention"))
    by_cat = {}
    for cat_name in ("paraphrases", "dates_spoken", "diagnostics", "refusals", "provenance_partial"):
        sub = [r for r in rows if r["category"] == cat_name]
        by_cat[cat_name] = f"{sum(r['correct'] for r in sub)}/{len(sub)}"

    lat = sorted(r["total_ms"] for r in rows)
    summary = {
        "n": len(rows),
        "overall_correct": sum(r["correct"] for r in rows),
        "answerable_correct": f"{sum(r['correct'] for r in ans_rows)}/{len(ans_rows)}",
        "true_refusal_rate": f"{sum(r['correct'] for r in ref_rows)}/{len(ref_rows)}",
        "false_refusal_rate": f"{false_refusals}/{len(ans_rows)}",
        "number_audit_pass": f"{sum(r['audit_clean'] for r in rows)}/{len(rows)}",
        "by_category": by_cat,
        "total_ms_p50": round(statistics.median(lat), 1),
        "total_ms_p95": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 1),
        "failures": [r for r in rows if not r["correct"] or not r["audit_clean"]],
    }
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"summary": summary, "rows": rows}, fh, indent=2, ensure_ascii=False)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--binary", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--port", type=int, default=8083)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    if args.build or not os.path.exists(STRESS_PATH):
        specs = build_stress_dataset(STRESS_PATH)
    else:
        with open(STRESS_PATH, encoding="utf-8") as fh:
            specs = [json.loads(line) for line in fh if line.strip()]

    proc = None
    llm = None
    if args.binary and args.model:
        proc, base = smoke_live.start_server(args.binary, args.model, args.port, args.threads, 2048)
        llm = LlamaClient(base, timeout=120)
    try:
        pipe = Pipeline(store.DEFAULT_DB, llm=llm, use_trained_router=True, use_vss_retriever=True)
        summary = evaluate(pipe, specs, out_path=args.out)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()

    print(json.dumps({k: v for k, v in summary.items() if k != "failures"}, indent=2))
    if summary["failures"]:
        print(f"FAILURES ({len(summary['failures'])}):")
        for f in summary["failures"][:10]:
            print(" ", f["id"], f["category"], "got=", f["family"], f["status"], f["args"],
                  "exp=", f["expected_tool"], f["expected_status"], f["expected_args"],
                  "bad_nums=", f["bad_nums"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
