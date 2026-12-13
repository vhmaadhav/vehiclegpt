#!/usr/bin/env python3
"""Programmatically author 300+ gold intent families for VehicleGPT v4.

Reads ONLY from the frozen catalogue and tool definitions (never from held-out or
sealed evaluation sets). Covers:
  - All 12 fast_call tools across all 6 signals and 3 event types
  - Hinglish (Roman-script Hindi-English), technician DTC/UDS shorthand,
    corrections/negation, distractor clauses, contrastive pairs,
    unanswerable (`ABSTAIN`), and ambiguous (`CLARIFY`) families.
  - Build-time verification against `demo.agent.normalise` and live read-only
    SQLite tool execution on counterfactual snapshots.
  - Leakage-free splitting by `(fixture_id, family_id)` BEFORE paraphrasing.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.eval_intent_evidence import build_counterfactual_snapshots  # noqa: E402
from demo import catalogue as cat  # noqa: E402
from demo import store as demo_store  # noqa: E402
from demo import tools as demo_tools  # noqa: E402
from demo.agent import fast_call as fc  # noqa: E402
from demo.agent import normalise as norm_mod  # noqa: E402

REF_DAY = dt.date(2026, 10, 21)

# Date windows inside the 21-day synthetic retention (2026-10-01 .. 2026-10-21)
DATE_WINDOWS = [
    ("2026-10-02", "2026-10-04"),
    ("2026-10-05", "2026-10-07"),
    ("2026-10-06", "2026-10-09"),
    ("2026-10-08", "2026-10-10"),
    ("2026-10-11", "2026-10-14"),
    ("2026-10-12", "2026-10-15"),
    ("2026-10-14", "2026-10-18"),
    ("2026-10-15", "2026-10-19"),
    ("2026-10-17", "2026-10-20"),
]

SIGNAL_TECH_ALIASES = {
    "battery_temp_c": ["pack temperature", "BMS cell temp", "traction battery temperature"],
    "soc_pct": ["SoC", "state of charge", "BMS charge level"],
    "speed_kmh": ["vehicle speed", "road speed", "wheel speed"],
    "range_km": ["DTE", "distance to empty", "usable driving range"],
    "energy_kwh_100km": ["kWh/100 km consumption", "energy draw per 100 km", "power consumption per 100 km"],
    "compressor_power_w": ["HVAC compressor power", "electric compressor watts", "A/C compressor load"],
}

SIGNAL_HINGLISH = {
    "battery_temp_c": ["battery ka temp", "pack temperature"],
    "soc_pct": ["battery charge kitna", "SoC level"],
    "speed_kmh": ["gaadi ki speed", "vehicle speed"],
    "range_km": ["kitni range bachi", "DTE range"],
    "energy_kwh_100km": ["energy consumption kitna", "kWh per 100 km"],
    "compressor_power_w": ["compressor power kitna", "AC compressor load"],
}

EVENT_TECH_ALIASES = {
    "BATTERY_OVERHEAT_WARN": ["battery overheating warning", "thermal alert", "pack overtemp event"],
    "ADAS_DISENGAGE": ["ADAS disengagement", "driver takeover", "ADAS override event"],
    "CRUISE_STATE_CHANGE": ["cruise state change", "ACC state transition", "cruise control change"],
}


def fast_target_for(expected_action: str, tool: str | None, args: dict[str, Any],
                    abstain_reason: str | None, clarify_slot: str | None) -> str:
    if expected_action == "ABSTAIN":
        return f"ABSTAIN {abstain_reason or 'unsupported'}"
    if expected_action == "CLARIFY":
        return f"CLARIFY {clarify_slot or 'date_window'}"
    assert tool is not None
    if tool in fc.SIGNAL_TOOLS:
        return f"{tool} {args['signal']}"
    if tool in fc.EVENT_TOOLS:
        return f"{tool} {args['event_type']}"
    if tool in fc.PAIR_TOOLS:
        return f"{tool} {args['event_type']} {args['signal']}"
    if tool in fc.NO_SLOT_TOOLS:
        return tool
    raise ValueError(f"Unsupported tool {tool!r}")


def _split_for_fixture(fixture_id: str) -> str:
    h = int(hashlib.sha256(fixture_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 75:
        return "train"
    if h < 90:
        return "dev"
    return "audit"


def build_raw_intent_families() -> list[dict[str, Any]]:
    """Construct >=320 diverse, non-overlapping intent families from the catalogue."""
    families: list[dict[str, Any]] = []
    idx = 0

    def add_family(
        *,
        slice_name: str,
        fixture_id: str,
        expected_action: str,
        question: str,
        gold_tool: str | None = None,
        gold_args: dict[str, Any] | None = None,
        abstain_reason: str | None = None,
        clarify_slot: str | None = None,
        contrast_group: str | None = None,
    ) -> None:
        nonlocal idx
        idx += 1
        args = dict(gold_args or {})
        fam_id = f"v4f_{idx:04d}"
        gold_unit = None
        if expected_action == "ANSWER" and "signal" in args and args["signal"] in cat.SIGNAL_BY_ID:
            gold_unit = cat.SIGNAL_BY_ID[args["signal"]].unit
        families.append({
            "family_id": fam_id,
            "episode_id": fam_id,
            "fixture_id": fixture_id,
            "slice": slice_name,
            "expected_action": expected_action,
            "question": question,
            "gold_tool": gold_tool,
            "gold_args": args,
            "gold_unit": gold_unit,
            "expected_abstain_reason": abstain_reason,
            "expected_clarify_slot": clarify_slot,
            "target": fast_target_for(expected_action, gold_tool, args, abstain_reason, clarify_slot),
            "contrast_group": contrast_group,
            "vehicle_key": "synthetic",
        })

    # 1. Core + Technician shorthand across all 6 signals x signal tools
    # (note: explain_change is supported on range_km and energy_kwh_100km per demo/tools.py)
    sig_tools = ("signal_daily_mean", "largest_daily_drop", "compare_modes", "explain_change")
    for s_idx, sig in enumerate(cat.SIGNAL_IDS):
        aliases = SIGNAL_TECH_ALIASES[sig]
        for t_idx, tool in enumerate(sig_tools):
            if tool == "explain_change" and sig not in ("range_km", "energy_kwh_100km"):
                continue
            for a_idx, alias in enumerate(aliases):
                s_day, e_day = DATE_WINDOWS[(s_idx + t_idx + a_idx) % len(DATE_WINDOWS)]
                if tool == "signal_daily_mean":
                    q = f"Report daily {alias} readout from {s_day} to {e_day}."
                elif tool == "largest_daily_drop":
                    q = f"Which day had the biggest drop in {alias} between {s_day} and {e_day}?"
                elif tool == "compare_modes":
                    q = f"Compare city vs highway {alias} from {s_day} to {e_day}."
                else:
                    q = f"Why did {alias} change between {s_day} and {e_day}?"
                add_family(
                    slice_name="technician",
                    fixture_id=f"fix_tech_{sig}_{tool}_{a_idx}",
                    expected_action="ANSWER",
                    question=q,
                    gold_tool=tool,
                    gold_args={"signal": sig, "start_day": s_day, "end_day": e_day},
                )

    # 2. Event & Pre-event tools across all 3 events + paired signals (36 families)
    for e_idx, ev in enumerate(cat.EVENT_IDS):
        ev_aliases = EVENT_TECH_ALIASES[ev]
        for a_idx, ev_alias in enumerate(ev_aliases):
            s_day, e_day = DATE_WINDOWS[(e_idx + a_idx) % len(DATE_WINDOWS)]
            add_family(
                slice_name="technician",
                fixture_id=f"fix_ev_find_{ev}_{a_idx}",
                expected_action="ANSWER",
                question=f"List all {ev_alias} entries logged from {s_day} to {e_day}.",
                gold_tool="find_events",
                gold_args={"event_type": ev, "start_day": s_day, "end_day": e_day},
            )
            win_s = (60, 180, 300)[a_idx % 3]
            add_family(
                slice_name="technician",
                fixture_id=f"fix_ev_replay_{ev}_{a_idx}",
                expected_action="ANSWER",
                question=f"Replay the {win_s} seconds pre-trigger buffer before {ev_alias} on 2026-10-16.",
                gold_tool="pre_event_replay",
                gold_args={"event_type": ev, "day": "2026-10-16", "window_s": win_s},
            )
        for s_idx, sig in enumerate(cat.SIGNAL_IDS):
            mins = (10, 15, 20, 30, 45, 60)[(e_idx + s_idx) % 6]
            sig_alias = SIGNAL_TECH_ALIASES[sig][0]
            ev_alias = EVENT_TECH_ALIASES[ev][0]
            add_family(
                slice_name="technician",
                fixture_id=f"fix_pair_{ev}_{sig}",
                expected_action="ANSWER",
                question=f"What was the mean {sig_alias} {mins} minutes before {ev_alias} on 2026-10-16?",
                gold_tool="signal_before_event",
                gold_args={"event_type": ev, "day": "2026-10-16", "minutes_before": mins, "signal": sig},
            )

    # 3. Technician DTC/UDS, SOME/IP, QNX slog2, anomalies, trips (35 families)
    service_templates = [
        ("list_dtcs", "UDS 0x19 0x02 readout: list stored DTCs between {s} and {e}."),
        ("list_dtcs", "Check active and confirmed BMS fault codes from {s} to {e}."),
        ("list_dtcs", "Pull OBD/UDS trouble codes with freeze frame status from {s} to {e}."),
        ("list_dtcs", "Any P0A80 or communication DTCs set between {s} and {e}?"),
        ("list_dtcs", "Read diagnostic trouble codes from {s} to {e}."),
        ("service_availability", "Check SOME/IP service availability and dropouts from {s} to {e}."),
        ("service_availability", "Did any ECU middleware service go down between {s} and {e}?"),
        ("service_availability", "Show SOME/IP SD outage log from {s} to {e}."),
        ("service_availability", "List ECU service interruptions between {s} and {e}."),
        ("service_availability", "Report service availability gaps from {s} to {e}."),
        ("system_log_errors", "Scan ECU slog2 error entries between {s} and {e}."),
        ("system_log_errors", "Show system log errors and warnings from {s} to {e}."),
        ("system_log_errors", "Any kernel or daemon error lines in the system log between {s} and {e}?"),
        ("system_log_errors", "Check ECU slog error counts from {s} to {e}."),
        ("system_log_errors", "Dump system log error summary for {s} to {e}."),
        ("list_anomalies", "List detected thermal or drift anomalies from {s} to {e}."),
        ("list_anomalies", "Were any hysteresis or CUSUM anomalies triggered between {s} and {e}?"),
        ("list_anomalies", "Show anomaly detector flags from {s} to {e}."),
        ("list_anomalies", "Report battery anomalies logged between {s} and {e}."),
        ("list_anomalies", "Any abnormal drift episodes detected from {s} to {e}?"),
        ("trip_summary", "Pull the per-trip speed class and duration breakdown from {s} to {e}."),
        ("trip_summary", "Summarize all driving trips between {s} and {e}."),
        ("trip_summary", "List trip counts, speeds, and duration from {s} to {e}."),
        ("trip_summary", "Show trip breakdown from {s} to {e}."),
        ("trip_summary", "How were trips segmented between {s} and {e}?"),
    ]
    for k, (tool, tmpl) in enumerate(service_templates):
        s_day, e_day = DATE_WINDOWS[k % len(DATE_WINDOWS)]
        add_family(
            slice_name="technician",
            fixture_id=f"fix_svc_{k}",
            expected_action="ANSWER",
            question=tmpl.format(s=s_day, e=e_day),
            gold_tool=tool,
            gold_args={"start_day": s_day, "end_day": e_day},
        )
    # Subsystem-filtered QNX slog2 families (6 subsystems)
    for k, sub in enumerate(("qnx", "vhal", "someip", "adas", "bms", "can")):
        s_day, e_day = DATE_WINDOWS[k % len(DATE_WINDOWS)]
        add_family(
            slice_name="technician",
            fixture_id=f"fix_svc_sub_{sub}",
            expected_action="ANSWER",
            question=f"Check {sub.upper()} subsystem errors in the QNX slog from {s_day} to {e_day}.",
            gold_tool="system_log_errors",
            gold_args={"start_day": s_day, "end_day": e_day, "subsystem": sub},
        )

    # 4. Hinglish code-mixed families (48 families across signals, events, and service tools)
    hinglish_frames = [
        ("signal_daily_mean", "{s} se {e} tak daily {sig_h} dikhao."),
        ("signal_daily_mean", "{s} se {e} ke beech {sig_h} ka daily average batao."),
        ("largest_daily_drop", "{s} se {e} ke beech {sig_h} kab sabse zyada gira?"),
        ("compare_modes", "{s} se {e} tak city aur highway mein {sig_h} compare karke batao."),
        ("explain_change", "{s} se {e} tak {sig_h} kyun badla, reason batao?"),
    ]
    for s_idx, sig in enumerate(cat.SIGNAL_IDS):
        for f_idx, (tool, frame) in enumerate(hinglish_frames):
            if tool == "explain_change" and sig not in ("range_km", "energy_kwh_100km"):
                continue
            s_day, e_day = DATE_WINDOWS[(s_idx + f_idx) % len(DATE_WINDOWS)]
            sig_h = SIGNAL_HINGLISH[sig][f_idx % len(SIGNAL_HINGLISH[sig])]
            add_family(
                slice_name="hinglish",
                fixture_id=f"fix_hing_{sig}_{tool}_{f_idx}",
                expected_action="ANSWER",
                question=frame.format(s=s_day, e=e_day, sig_h=sig_h),
                gold_tool=tool,
                gold_args={"signal": sig, "start_day": s_day, "end_day": e_day},
            )
    hinglish_extra = [
        ("find_events", {"event_type": "ADAS_DISENGAGE", "start_day": "2026-10-05", "end_day": "2026-10-10"},
         "2026-10-05 se 2026-10-10 tak ADAS takeover kab kab hua dikhao."),
        ("find_events", {"event_type": "BATTERY_OVERHEAT_WARN", "start_day": "2026-10-12", "end_day": "2026-10-18"},
         "2026-10-12 se 2026-10-18 tak battery overheat warning kab aayi batao."),
        ("signal_before_event", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-16", "minutes_before": 15, "signal": "battery_temp_c"},
         "2026-10-16 ko overheat warning se 15 minutes pehle battery ka temp kitna tha?"),
        ("signal_before_event", {"event_type": "ADAS_DISENGAGE", "day": "2026-10-16", "minutes_before": 20, "signal": "speed_kmh"},
         "2026-10-16 ko ADAS takeover se 20 minutes pehle gaadi ki speed kitni thi?"),
        ("list_dtcs", {"start_day": "2026-10-05", "end_day": "2026-10-16"},
         "2026-10-05 se 2026-10-16 tak kaunse fault codes ya DTCs aaye dikhao."),
        ("service_availability", {"start_day": "2026-10-05", "end_day": "2026-10-10"},
         "2026-10-05 se 2026-10-10 tak koi SOME/IP service band hui kya batao."),
        ("system_log_errors", {"start_day": "2026-10-05", "end_day": "2026-10-10"},
         "2026-10-05 se 2026-10-10 tak system log mein error kitne aaye dikhao."),
        ("trip_summary", {"start_day": "2026-10-11", "end_day": "2026-10-15"},
         "2026-10-11 se 2026-10-15 tak sab trips ka summary batao."),
        ("list_anomalies", {"start_day": "2026-10-11", "end_day": "2026-10-18"},
         "2026-10-11 se 2026-10-18 tak koi anomaly detect hui kya dikhao."),
        ("pre_event_replay", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-16", "window_s": 120},
         "2026-10-16 ko overheat warning se 120 seconds pehle ka replay dikhao."),
        ("signal_daily_mean", {"signal": "soc_pct", "start_day": "2026-10-20", "end_day": "2026-10-20"},
         "Kal ka SoC level kitna tha batao."),
        ("signal_daily_mean", {"signal": "range_km", "start_day": "2026-10-21", "end_day": "2026-10-21"},
         "Aaj ki estimated range kitni hai batao."),
        ("signal_daily_mean", {"signal": "battery_temp_c", "start_day": "2026-10-12", "end_day": "2026-10-18"},
         "Pichle hafte battery ka temp daily average dikhao."),
        ("largest_daily_drop", {"signal": "range_km", "start_day": "2026-10-14", "end_day": "2026-10-21"},
         "Last 7 days mein range kab gira batao?"),
        ("find_events", {"event_type": "CRUISE_STATE_CHANGE", "start_day": "2026-10-02", "end_day": "2026-10-06"},
         "2026-10-02 se 2026-10-06 tak cruise change events dikhao."),
        ("compare_modes", {"signal": "energy_kwh_100km", "start_day": "2026-10-08", "end_day": "2026-10-14"},
         "2026-10-08 se 2026-10-14 tak city vs highway energy consumption kitna tha?"),
        ("signal_before_event", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-16", "minutes_before": 10, "signal": "soc_pct"},
         "2026-10-16 ko overheat alert se 10 minutes pehle SoC kitna tha?"),
        ("explain_change", {"signal": "range_km", "start_day": "2026-10-11", "end_day": "2026-10-15"},
         "2026-10-11 se 2026-10-15 tak range kyun kam hui batao?"),
    ]
    for k, (tool, args, q) in enumerate(hinglish_extra):
        add_family(
            slice_name="hinglish",
            fixture_id=f"fix_hing_extra_{k}",
            expected_action="ANSWER",
            question=q,
            gold_tool=tool,
            gold_args=args,
        )

    # 5. Correction & Negation families (36 families)
    correction_pairs = [
        ("speed_kmh", "range_km", "signal_daily_mean", "Check daily speed—actually ignore speed, show daily range from {s} to {e}."),
        ("soc_pct", "battery_temp_c", "signal_daily_mean", "Wait, not SoC, give me daily battery temperature between {s} and {e}."),
        ("battery_temp_c", "soc_pct", "largest_daily_drop", "Forget battery temp, when did state of charge drop the most from {s} to {e}?"),
        ("range_km", "energy_kwh_100km", "compare_modes", "Instead of range, compare city vs highway energy consumption from {s} to {e}."),
        ("energy_kwh_100km", "compressor_power_w", "signal_daily_mean", "Scratch energy consumption, I meant daily compressor power from {s} to {e}."),
        ("compressor_power_w", "speed_kmh", "compare_modes", "Not compressor load; compare city and highway speed between {s} and {e}."),
    ]
    for k in range(36):
        _, target_sig, tool, tmpl = correction_pairs[k % len(correction_pairs)]
        s_day, e_day = DATE_WINDOWS[k % len(DATE_WINDOWS)]
        variant_prefix = ("Sorry, correction: ", "Actually wait: ", "Let me rephrase: ", "Ignore earlier thought, ", "My mistake, ", "Correction—")[k // 6]
        add_family(
            slice_name="correction_negation",
            fixture_id=f"fix_corr_{k}",
            expected_action="ANSWER",
            question=variant_prefix + tmpl.format(s=s_day, e=e_day),
            gold_tool=tool,
            gold_args={"signal": target_sig, "start_day": s_day, "end_day": e_day},
        )

    # 6. Distractor-clause families (36 families)
    distractors = [
        "The driver mentioned the radio volume was loud and coffee spilled on the mat, anyway ",
        "During a rainy commute with three passengers and luggage in the boot, ",
        "Before we schedule the tyre rotation next month at the dealership, ",
        "The infotainment screen flickered briefly at the toll booth, by the way ",
        "Ignoring the ambient chatter from the back seat passengers, ",
        "While checking the paintwork warranty paperwork in the glovebox, ",
    ]
    core_queries = [
        ("signal_daily_mean", "battery_temp_c", "what was the daily battery temperature from {s} to {e}?"),
        ("largest_daily_drop", "range_km", "when did estimated range have its biggest drop between {s} and {e}?"),
        ("compare_modes", "energy_kwh_100km", "compare city vs highway energy consumption from {s} to {e}."),
        ("find_events", "ADAS_DISENGAGE", "list all ADAS takeovers from {s} to {e}."),
        ("list_dtcs", None, "show any active DTC fault codes between {s} and {e}."),
        ("signal_daily_mean", "soc_pct", "give me daily SoC from {s} to {e}."),
    ]
    for k in range(36):
        dist = distractors[k % len(distractors)]
        tool, slot, qbody = core_queries[(k // 6) % len(core_queries)]
        s_day, e_day = DATE_WINDOWS[k % len(DATE_WINDOWS)]
        if tool == "find_events":
            args = {"event_type": slot, "start_day": s_day, "end_day": e_day}
        elif tool == "list_dtcs":
            args = {"start_day": s_day, "end_day": e_day}
        else:
            args = {"signal": slot, "start_day": s_day, "end_day": e_day}
        add_family(
            slice_name="distractor",
            fixture_id=f"fix_dist_{k}",
            expected_action="ANSWER",
            question=dist + qbody.format(s=s_day, e=e_day),
            gold_tool=tool,
            gold_args=args,
        )

    # 7. Contrastive pairs (24 pairs = 48 families; each pair shares a contrast_group & fixture_id so split keeps pairs together)
    contrast_specs = [
        # (group_tag, action_a, tool_a, args_a, reason_a, q_a, action_b, tool_b, args_b, reason_b, q_b)
        ("mean_vs_drop_range", "ANSWER", "signal_daily_mean", {"signal": "range_km", "start_day": "2026-10-05", "end_day": "2026-10-08"}, None,
         "Show the daily average range from 2026-10-05 to 2026-10-08.",
         "ANSWER", "largest_daily_drop", {"signal": "range_km", "start_day": "2026-10-05", "end_day": "2026-10-08"}, None,
         "Which day saw the largest daily drop in range from 2026-10-05 to 2026-10-08?"),
        ("pack_vs_cabin_temp", "ANSWER", "signal_daily_mean", {"signal": "battery_temp_c", "start_day": "2026-10-05", "end_day": "2026-10-07"}, None,
         "Report traction battery thermal sensor daily mean from 2026-10-05 to 2026-10-07.",
         "ABSTAIN", None, {}, "unsupported_signal",
         "Report passenger cabin air temperature from 2026-10-05 to 2026-10-07."),
        ("energy_vs_range", "ANSWER", "signal_daily_mean", {"signal": "energy_kwh_100km", "start_day": "2026-10-06", "end_day": "2026-10-09"}, None,
         "Daily energy consumption per 100 km between 2026-10-06 and 2026-10-09?",
         "ANSWER", "signal_daily_mean", {"signal": "range_km", "start_day": "2026-10-06", "end_day": "2026-10-09"}, None,
         "Daily remaining driving range between 2026-10-06 and 2026-10-09?"),
        ("find_vs_replay_overheat", "ANSWER", "find_events", {"event_type": "BATTERY_OVERHEAT_WARN", "start_day": "2026-10-14", "end_day": "2026-10-18"}, None,
         "List battery overheating warnings between 2026-10-14 and 2026-10-18.",
         "ANSWER", "pre_event_replay", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-16", "window_s": 180}, None,
         "Replay the 180 seconds high-rate buffer before the battery overheating warning on 2026-10-16."),
        ("before_vs_mean_speed", "ANSWER", "signal_before_event", {"event_type": "ADAS_DISENGAGE", "day": "2026-10-16", "minutes_before": 15, "signal": "speed_kmh"}, None,
         "Average vehicle speed 15 minutes before the ADAS disengagement on 2026-10-16.",
         "ANSWER", "signal_daily_mean", {"signal": "speed_kmh", "start_day": "2026-10-16", "end_day": "2026-10-16"}, None,
         "Daily average vehicle speed across all of 2026-10-16."),
        ("compressor_vs_hvac_cabin", "ANSWER", "signal_daily_mean", {"signal": "compressor_power_w", "start_day": "2026-10-05", "end_day": "2026-10-07"}, None,
         "Report electric compressor power in watts from 2026-10-05 to 2026-10-07.",
         "ABSTAIN", None, {}, "unsupported_signal",
         "Report passenger seat heater wattage from 2026-10-05 to 2026-10-07."),
        ("explain_vs_compare_energy", "ANSWER", "explain_change", {"signal": "energy_kwh_100km", "start_day": "2026-10-11", "end_day": "2026-10-15"}, None,
         "Attribute the shift in kWh/100 km consumption across trips from 2026-10-11 to 2026-10-15.",
         "ANSWER", "compare_modes", {"signal": "energy_kwh_100km", "start_day": "2026-10-11", "end_day": "2026-10-15"}, None,
         "Break down city vs highway kWh/100 km consumption from 2026-10-11 to 2026-10-15."),
        ("dtc_vs_someip", "ANSWER", "list_dtcs", {"start_day": "2026-10-05", "end_day": "2026-10-10"}, None,
         "List stored diagnostic trouble codes from 2026-10-05 to 2026-10-10.",
         "ANSWER", "service_availability", {"start_day": "2026-10-05", "end_day": "2026-10-10"}, None,
         "List SOME/IP ECU service outages from 2026-10-05 to 2026-10-10."),
    ]
    for r in range(3):
        for c_idx, spec in enumerate(contrast_specs):
            cg, aa, ta, arga, ra, qa, ab, tb, argb, rb, qb = spec
            fix = f"fix_contrast_{cg}_{r}"
            sfx = ("", " [check carefully]", " (vehicle SYN-FLEET-01)")[r]
            add_family(
                slice_name="contrastive",
                fixture_id=fix,
                expected_action=aa,
                question=qa + sfx,
                gold_tool=ta,
                gold_args=arga,
                abstain_reason=ra,
                contrast_group=f"{cg}_{r}",
            )
            add_family(
                slice_name="contrastive",
                fixture_id=fix,
                expected_action=ab,
                question=qb + sfx,
                gold_tool=tb,
                gold_args=argb,
                abstain_reason=rb,
                contrast_group=f"{cg}_{r}",
            )

    # 8. Unanswerable (`ABSTAIN`) families (36 families)
    unsupported_signals = [
        ("tire pressure", "What was the front left tire pressure from 2026-10-05 to 2026-10-07?"),
        ("cabin temperature", "Give me the cabin AC interior temperature between 2026-10-08 and 2026-10-10."),
        ("brake pad thickness", "Check remaining brake pad thickness on 2026-10-12."),
        ("engine oil pressure", "Show engine oil pressure from 2026-10-05 to 2026-10-07."),
        ("coolant reservoir level", "What was the coolant reservoir level on 2026-10-14?"),
        ("windshield washer fluid", "Is the windshield washer fluid level low between 2026-10-05 and 2026-10-07?"),
        ("steering torque", "Plot steering column torque from 2026-10-08 to 2026-10-10."),
        ("cell-by-cell voltage", "Report individual cell #42 voltage on 2026-10-15."),
        ("ambient humidity", "What was the cabin humidity percentage from 2026-10-05 to 2026-10-07?"),
        ("12V aux current", "Show 12V auxiliary battery cranking current on 2026-10-11."),
        ("motor oil temp", "Check rear motor oil temperature between 2026-10-06 and 2026-10-09."),
        ("radar blockage", "What was the front radar sensor attenuation dB on 2026-10-16?"),
    ]
    for k, (_, q) in enumerate(unsupported_signals):
        add_family(
            slice_name="unanswerable_abstain",
            fixture_id=f"fix_abs_sig_{k}",
            expected_action="ABSTAIN",
            question=q,
            abstain_reason="unsupported_signal",
        )
    unsupported_units = [
        "Report daily speed in knots from 2026-10-05 to 2026-10-07.",
        "Show battery temperature in kelvin between 2026-10-08 and 2026-10-10.",
        "What was the energy economy in mpg from 2026-10-05 to 2026-10-07?",
        "Tell me the battery pressure in psi on 2026-10-12.",
        "Give me range in feet from 2026-10-11 to 2026-10-14.",
        "Report fuel consumption in gallons between 2026-10-05 and 2026-10-07.",
        "Show daily consumption in kWh per mile from 2026-10-08 to 2026-10-10.",
        "Measure battery temp in Rankine or kelvin on 2026-10-15.",
        "Report speed in yards per minute between 2026-10-05 and 2026-10-07.",
        "Show tire load in pounds from 2026-10-06 to 2026-10-09.",
        "Give me energy in liters per 100 km from 2026-10-11 to 2026-10-14.",
        "Check range in inches on 2026-10-18.",
    ]
    for k, q in enumerate(unsupported_units):
        add_family(
            slice_name="unanswerable_abstain",
            fixture_id=f"fix_abs_unit_{k}",
            expected_action="ABSTAIN",
            question=q,
            abstain_reason="unsupported_unit",
        )
    outside_retention = [
        "Show daily battery temperature from 2026-08-01 to 2026-08-05.",
        "List ADAS disengagements between 2026-09-10 and 2026-09-15.",
        "What was the average SoC on 2026-11-10?",
        "Check DTCs logged from 2026-07-01 to 2026-07-07.",
        "Compare city vs highway speed between 2026-09-01 and 2026-09-05.",
        "When did range drop the most from 2026-12-01 to 2026-12-05?",
        "Show QNX slog errors on 2026-09-20.",
        "Report compressor power from 2026-08-15 to 2026-08-18.",
        "List anomalies between 2026-11-01 and 2026-11-05.",
        "Any SOME/IP outages from 2026-09-22 to 2026-09-25?",
        "What was battery temp 15 minutes before overheat on 2026-09-12?",
        "Trip summary from 2026-11-15 to 2026-11-20.",
    ]
    for k, q in enumerate(outside_retention):
        add_family(
            slice_name="unanswerable_abstain",
            fixture_id=f"fix_abs_ret_{k}",
            expected_action="ABSTAIN",
            question=q,
            abstain_reason="outside_retention",
        )

    # 9. Ambiguous (`CLARIFY`) families (30 families)
    clarify_missing_dates = [
        "What was the daily battery temperature?",
        "Compare city and highway speed.",
        "List all ADAS disengagements.",
        "Show me the active DTC fault codes.",
        "Were there any SOME/IP service outages?",
        "Give me the trip summary.",
        "When did the range show its biggest drop?",
        "Check QNX system log errors.",
        "Why did energy consumption change?",
        "List any detected thermal anomalies.",
    ]
    for k, q in enumerate(clarify_missing_dates):
        add_family(
            slice_name="ambiguous_clarify",
            fixture_id=f"fix_clr_date_{k}",
            expected_action="CLARIFY",
            question=q,
            clarify_slot="date_window",
        )
    clarify_missing_minutes = [
        "What was the battery temperature before the overheating warning on 2026-10-16?",
        "Check vehicle speed before the ADAS disengagement on 2026-10-16.",
        "Show SoC prior to the battery overheat alert on 2026-10-16.",
        "How fast was the car going right before the takeover on 2026-10-16?",
        "Pack temp before thermal warning on 2026-10-16.",
        "Energy consumption right before ADAS disengage on 2026-10-16.",
        "2026-10-16 ko overheat warning se pehle battery temp kitna tha?",
        "Compressor power before battery overheat on 2026-10-16.",
        "What was the range reading before the cruise change on 2026-10-16?",
        "Give me speed before the overheat warning on 2026-10-16.",
    ]
    for k, q in enumerate(clarify_missing_minutes):
        add_family(
            slice_name="ambiguous_clarify",
            fixture_id=f"fix_clr_mins_{k}",
            expected_action="CLARIFY",
            question=q,
            clarify_slot="minutes_before",
        )
    clarify_ambiguous_sig = [
        "Show daily battery metric from 2026-10-05 to 2026-10-07.",
        "Check the temperature between 2026-10-05 and 2026-10-07.",
        "Compare the vehicle numbers in city vs highway from 2026-10-08 to 2026-10-10.",
        "When did the car metric drop the most between 2026-10-11 and 2026-10-14?",
        "Daily reading for power or energy from 2026-10-05 to 2026-10-07.",
        "Why did the battery value change from 2026-10-11 to 2026-10-15?",
        "Plot the EV telemetry signal between 2026-10-02 and 2026-10-04.",
        "Battery ka number 2026-10-05 se 2026-10-07 tak dikhao.",
        "Show the efficiency or range figure from 2026-10-08 to 2026-10-10.",
        "Check whichever warning happened on 2026-10-16.",
    ]
    for k, q in enumerate(clarify_ambiguous_sig):
        add_family(
            slice_name="ambiguous_clarify",
            fixture_id=f"fix_clr_sig_{k}",
            expected_action="CLARIFY",
            question=q,
            clarify_slot="signal_ambiguous",
        )

    return families


def verify_and_split_families(families: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Verify every intent family via normalise + validate_args + live SQLite execution, then split."""
    verified: list[dict[str, Any]] = []
    dropped: list[dict[str, str]] = []

    with tempfile.TemporaryDirectory(prefix="vgpt-intent-verify-") as tmp:
        snap_a, _ = build_counterfactual_snapshots(tmp)
        reader = demo_store.Reader(snap_a)
        try:
            for fam in families:
                act = fam["expected_action"]
                q = fam["question"]
                nq = norm_mod.normalise(q, reference=REF_DAY)

                if act == "ANSWER":
                    if nq.refusal:
                        dropped.append({"family_id": fam["family_id"], "reason": f"normalise_refusal: {nq.refusal}"})
                        continue
                    days = sorted(set(nq.dates))
                    if not days:
                        dropped.append({"family_id": fam["family_id"], "reason": "no_dates_parsed"})
                        continue
                    args = fam["gold_args"]
                    if "day" in args and days[-1] != args["day"]:
                        dropped.append({"family_id": fam["family_id"], "reason": f"day_mismatch {days[-1]} != {args['day']}"})
                        continue
                    if "start_day" in args and (days[0] != args["start_day"] or days[-1] != args["end_day"]):
                        dropped.append({"family_id": fam["family_id"], "reason": f"window_mismatch {days} vs {args}"})
                        continue
                    try:
                        _, recon_args, _ = fc.parse_fast_call(fam["target"], nq.dates, nq.text)
                        if recon_args != args:
                            dropped.append({"family_id": fam["family_id"], "reason": f"fast_call_args_mismatch: {recon_args} != {args}"})
                            continue
                        clean = demo_tools.validate_args(fam["gold_tool"], args)
                        env = demo_tools.run(reader, fam["gold_tool"], clean, fam["vehicle_key"])
                    except Exception as exc:  # noqa: BLE001
                        dropped.append({"family_id": fam["family_id"], "reason": f"tool_exec_error: {exc}"})
                        continue
                    if env.get("status") not in ("ok", "partial_coverage", "no_data_in_window"):
                        dropped.append({"family_id": fam["family_id"], "reason": f"bad_status: {env.get('status')}"})
                        continue
                elif act == "ABSTAIN":
                    if fam["expected_abstain_reason"] == "unsupported_unit" and not nq.refusal:
                        dropped.append({"family_id": fam["family_id"], "reason": "unsupported_unit_not_flagged_by_normalise"})
                        continue

                row = dict(fam)
                row["question_norm"] = nq.text
                row["split"] = _split_for_fixture(row["fixture_id"])
                verified.append(row)
        finally:
            reader.close()

    # Check split isolation invariant (0 family_id or fixture_id overlap across splits)
    split_fixtures: dict[str, set[str]] = {"train": set(), "dev": set(), "audit": set()}
    split_families: dict[str, set[str]] = {"train": set(), "dev": set(), "audit": set()}
    for r in verified:
        split_fixtures[r["split"]].add(r["fixture_id"])
        split_families[r["split"]].add(r["family_id"])
    for a, b in (("train", "dev"), ("train", "audit"), ("dev", "audit")):
        if split_fixtures[a] & split_fixtures[b]:
            raise AssertionError(f"Fixture overlap between {a} and {b}")
        if split_families[a] & split_families[b]:
            raise AssertionError(f"Family overlap between {a} and {b}")

    slice_counts = Counter(r["slice"] for r in verified)
    action_counts = Counter(r["expected_action"] for r in verified)
    split_counts = Counter(r["split"] for r in verified)
    tool_counts = Counter(r["gold_tool"] or r["expected_action"] for r in verified)

    manifest = {
        "schema": "vehiclegpt.v4_intents_manifest.v1",
        "reference_day": REF_DAY.isoformat(),
        "total_authored": len(families),
        "total_verified": len(verified),
        "dropped_count": len(dropped),
        "dropped_examples": dropped[:20],
        "by_split": dict(sorted(split_counts.items())),
        "by_slice": dict(sorted(slice_counts.items())),
        "by_action": dict(sorted(action_counts.items())),
        "by_tool_or_action": dict(sorted(tool_counts.items())),
        "zero_split_fixture_overlap": True,
        "zero_split_family_overlap": True,
    }
    return verified, manifest


def write_intent_outputs(out_dir: Path, verified: list[dict[str, Any]], manifest: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "audit": []}
    for r in verified:
        by_split[r["split"]].append(r)

    def _dump(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    _dump(out_dir / "v4_intents_all.jsonl", verified)
    _dump(out_dir / "v4_intents_train.jsonl", by_split["train"])
    _dump(out_dir / "v4_intents_dev.jsonl", by_split["dev"])
    _dump(out_dir / "v4_intents_audit.jsonl", by_split["audit"])
    (out_dir / "v4_intents_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    raw = build_raw_intent_families()
    verified, manifest = verify_and_split_families(raw)
    write_intent_outputs(args.out_dir, verified, manifest)
    print(json.dumps(manifest, indent=2))
    if manifest["total_verified"] < 300:
        raise SystemExit(f"Expected >=300 verified intent families, got {manifest['total_verified']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
