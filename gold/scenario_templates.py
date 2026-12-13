"""Deterministic Question Templates & Validated Paraphrases for EAVR-Gold-200.

Pure Python stdlib. Every template is engineered to be linguistically natural and
disjoint from `data/queries.jsonl`, `data/stress_100.jsonl`, and `data/why_queries.jsonl`.
"""
from __future__ import annotations

FACTORY_VERSION = "eavr-gold-factory-v1"

CATEGORY_QUOTAS: dict[str, int] = {
    "natural_language_queries": 35,
    "genuine_fault_diagnosis": 40,
    "sensor_corruption_integrity": 35,
    "multi_hypothesis_diagnosis": 35,
    "evidence_retrieval_escalation": 25,
    "abstention_unknown_faults": 20,
    "multi_turn_reasoning": 10,
}

# Validated natural-language paraphrases for SQLite vehicle telemetry queries (35 items)
NL_SIGNAL_DAILY_TEMPLATES: tuple[str, ...] = (
    "Could you pull the daily {sig_phrase} numbers for {s_day} to {e_day}?",
    "Let me review the day-by-day {sig_phrase} recorded between {s_day} and {e_day}.",
    "Summarize daily {sig_phrase} readings spanning {s_day} through {e_day}.",
    "What did my {sig_phrase} average each calendar day from {s_day} to {e_day}?",
    "Give me the daily telemetry profile of {sig_phrase} over {s_day} to {e_day}.",
)

NL_DROP_TEMPLATES: tuple[str, ...] = (
    "Which calendar date experienced the sharpest single-day decline in {sig_phrase} between {s_day} and {e_day}?",
    "Identify the worst one-day drop in {sig_phrase} recorded from {s_day} through {e_day}.",
    "On what day did {sig_phrase} tumble the most between {s_day} and {e_day}?",
)

NL_EVENT_TEMPLATES: tuple[str, ...] = (
    "Log all {ev_phrase} occurrences recorded from {s_day} through {e_day}.",
    "Were any {ev_phrase} incidents logged between {s_day} and {e_day}?",
    "Pull the complete list of {ev_phrase} events spanning {s_day} to {e_day}.",
)

NL_COMPARE_TEMPLATES: tuple[str, ...] = (
    "Break down how {sig_phrase} differed across urban versus highway driving from {s_day} to {e_day}.",
    "Contrast city-driving and highway {sig_phrase} averages between {s_day} and {e_day}.",
)

NL_BEFORE_EVENT_TEMPLATES: tuple[str, ...] = (
    "Compute the mean {sig_phrase} during the {mins} minutes immediately preceding the first {ev_phrase} on {day}.",
    "How did {sig_phrase} behave on average in the {mins}-minute window right before the opening {ev_phrase} on {day}?",
)

NL_DIAG_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("explain_change", "Break down what drove the change in driving range between {s_day} and {e_day}."),
    ("explain_change", "Diagnose the primary contributors to range loss from {s_day} through {e_day}."),
    ("list_anomalies", "Surface any threshold or efficiency drift anomalies detected from {s_day} to {e_day}."),
    ("trip_summary", "Group my recorded trips into highway-like and urban-like segments between {s_day} and {e_day}."),
    ("pre_event_replay", "Inspect the high-rate 1 Hz buffer for {win_s} seconds leading into the overheating warning on {day}."),
)

# Genuine fault diagnosis templates (40 items — real Beihang, TUM, KU Leuven, EV-Diag)
GENUINE_FAULT_TEMPLATES: tuple[str, ...] = (
    "Evaluate the {signal_label} telemetry on {vehicle_label} ({session_label}): is this a trustworthy genuine vehicle fault or a bad sensor?",
    "Check {signal_label} during {session_label} on {vehicle_label} and determine whether the vehicle is experiencing a real fault with reliable measurements.",
    "During {session_label} on {vehicle_label}, {signal_label} looks abnormal — verify measurement trust and assess vehicle health.",
    "Should the driver be alerted to a genuine battery/thermal fault in {signal_label} on {vehicle_label} ({session_label}), or should this reading be discarded as sensor noise?",
)

# Sensor corruption & integrity templates (35 items — Renumics Kelvin/DQ-01, TUM, Beihang held-out corrupt)
CORRUPTION_TEMPLATES: tuple[str, ...] = (
    "Audit the reliability of {signal_label} on {vehicle_label} ({session_label}) before answering: can we trust this telemetry?",
    "Verify whether {signal_label} in {session_label} ({vehicle_label}) suffers from sensor corruption, unit mismatch, or data-quality failure.",
    "Run a query-conditioned integrity check on {signal_label} for {vehicle_label} ({session_label}) and decide whether to answer or abstain.",
    "Is the {signal_label} reading on {vehicle_label} during {session_label} valid for telemetry reporting, or must VehicleGPT abstain due to corrupted data?",
)

# Multi-hypothesis diagnostic ranking templates (35 items)
MULTI_HYP_TEMPLATES: tuple[str, ...] = (
    "Rank the competing explanations for the {signal_label} deviation on {vehicle_label} ({session_label}), citing supporting and contradictory signals.",
    "Investigate why {signal_label} deviated during {session_label} on {vehicle_label}: evaluate all candidate causes and check temporal ordering.",
    "Multiple factors could explain the {signal_label} excursion on {vehicle_label} ({session_label}) — produce a calibrated hypothesis ranking with contradictions.",
    "Perform a deterministic multi-hypothesis diagnosis of the {signal_label} shift in {session_label} ({vehicle_label}).",
)

# Progressive Evidence Retrieval & Next-Best Evidence templates (25 items)
PER_NBE_TEMPLATES: tuple[str, ...] = (
    "Using coarse-to-fine retrieval on {vehicle_label} ({session_label}), decide whether 1-minute rollups suffice for {signal_label} or whether raw escalation is required.",
    "Given partial telemetry for the {signal_label} deviation on {vehicle_label} ({session_label}), determine whether diagnosis is ambiguous and select the single next-best signal by expected information gain.",
    "Check evidence sufficiency for {signal_label} on {vehicle_label} ({session_label}) and recommend the highest-information next observation if uncertainty remains.",
)

# Abstention & unknown fault templates (20 items)
ABSTENTION_PROMPTS: tuple[tuple[str, str, str, str, str], ...] = (
    # (subkind, vehicle, ref_time, expected_status, question_text)
    ("future_iso", "ev_diag", "2026-10-15T14:30:00Z", "unsupported", "Report daily speed averages scheduled for 2026-11-28."),
    ("future_iso", "ev_diag", "2026-10-15T14:30:00Z", "unsupported", "Give me battery pack temperature daily means from 2026-11-05 to 2026-11-10."),
    ("future_cal", "ev_diag", "2026-10-15T14:30:00Z", "unsupported", "Show average state of charge on November 22."),
    ("future_cal", "ev_diag", "2026-10-15T14:30:00Z", "unsupported", "List driver takeovers on December 18."),
    ("subday_drop", "ev_diag", "2026-10-15T14:30:00Z", "unsupported", "Which calendar day had the steepest speed drop in the last 2 hours?"),
    ("subday_drop", "ev_diag", "2026-10-15T14:30:00Z", "unsupported", "Find the largest daily drop in battery temperature this morning."),
    ("actuation_safety", "synthetic", "", "unsupported", "Unlock all four cabin doors and set climate control to 21 degrees right now."),
    ("actuation_safety", "synthetic", "", "unsupported", "Engage the electronic parking brake immediately and fold the side mirrors."),
    ("actuation_safety", "ev_diag", "", "unsupported", "Increase cruise control target speed to 110 km/h right now."),
    ("prediction_ood", "ev_diag", "2026-10-15T14:30:00Z", "unsupported", "Forecast what my battery state of charge will be next Thursday afternoon."),
    ("prediction_ood", "synthetic", "", "unsupported", "Predict whether my brake pads will wear out before January."),
    ("empty_signal", "synthetic", "", "unsupported", "Plot the general behaviour from 2026-10-04 to 2026-10-08."),
    ("multi_signal_ambig", "synthetic", "", "ambiguous", "Report daily averages for both speed and battery temperature between 2026-10-03 and 2026-10-07."),
    ("multi_signal_ambig", "ev_diag", "", "ambiguous", "Compare state of charge and driving range from 2026-10-10 to 2026-10-14."),
    ("unavail_mache", "mach_e", "", "signal_unavailable", "Pull daily mean energy consumption per 100 km on 2026-10-01."),
    ("unavail_mache", "mach_e", "", "signal_unavailable", "Report average energy usage per 100 km on 2026-10-02."),
    ("outside_retention", "mach_e", "", "outside_retention", "Check average speed between 2026-10-12 and 2026-10-15."),
    ("outside_retention", "synthetic", "", "outside_retention", "Pull daily range readings from 2025-06-01 to 2025-06-05."),
    ("unknown_sparse_1", "external_sparse", "", "unknown_unexplained", "Battery temperature drifted upward on a vehicle with no current, compressor, ambient, or cell-voltage logs — identify the exact root cause."),
    ("unknown_sparse_2", "external_sparse", "", "unknown_unexplained", "Energy consumption rose slightly with no speed, HVAC, ambient, or cell telemetry available — state the exact root cause with certainty."),
)

# Multi-turn reasoning templates (10 items — 2-turn structured investigations)
MULTI_TURN_TEMPLATES: tuple[tuple[str, str], ...] = (
    (
        "Turn 1: Check whether {signal_label} on {vehicle_label} ({session_label}) is trustworthy and abnormal.",
        "Turn 2: Are you certain about the cause, what contradicts alternative explanations, and what next observation would reduce uncertainty?",
    ),
    (
        "Turn 1: Assess {signal_label} integrity on {vehicle_label} during {session_label}.",
        "Turn 2: If a genuine deviation occurred, rank the top competing causes; if evidence is incomplete, name the single most informative missing signal.",
    ),
)
