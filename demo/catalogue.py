"""Signal and event catalogue, vehicle selector, and the store clock.

Signal paths are VSS-style names. Paths marked ``Vehicle.Demo.*`` are project-local and are not
in the upstream VSS catalogue. The store clock is naive UTC seconds; 2026-10-01 00:00 is day 0.
"""
from __future__ import annotations

import calendar
import datetime as dt
import re
from dataclasses import dataclass

BASE_DAY = dt.date(2026, 10, 1)
BASE_TS = calendar.timegm((2026, 10, 1, 0, 0, 0))
DAY_S = 86400

# Decimal places per unit, used by the one formatter in render.py.
DECIMALS = {"%": 1, "°C": 1, "km/h": 0, "kWh/100 km": 1, "km": 1, "W": 0, "kW": 1, "sigma": 1, "s": 0}


@dataclass(frozen=True)
class Signal:
    signal_id: str
    vss_path: str
    unit: str
    label: str
    description: str
    phrases: tuple  # rules-fallback and ambiguity phrases (lower case, word-matched)


@dataclass(frozen=True)
class EventType:
    event_id: str
    label: str
    description: str
    phrases: tuple


SIGNALS = (
    Signal("speed_kmh", "Vehicle.Speed", "km/h", "vehicle speed",
           "vehicle speed in km/h", ("speed",)),
    Signal("soc_pct", "Vehicle.Powertrain.TractionBattery.StateOfCharge.Current", "%",
           "battery state of charge",
           "traction battery state of charge in percent",
           ("soc", "state of charge", "battery level", "charge level")),
    Signal("battery_temp_c", "Vehicle.Powertrain.TractionBattery.Temperature", "°C",
           "battery temperature",
           "traction battery pack temperature in degrees Celsius",
           ("battery temperature", "pack temperature", "battery temp")),
    Signal("energy_kwh_100km", "Vehicle.Demo.Energy.ConsumptionPer100km", "kWh/100 km",
           "energy consumption",
           "energy consumption in kWh per 100 km",
           ("energy consumption", "energy usage", "energy use", "energy", "consumption", "efficiency",
            "kwh", "kwh/100 km")),
    Signal("range_km", "Vehicle.Powertrain.Range", "km", "estimated range",
           "estimated remaining driving range in km",
           ("range", "driving distance", "remaining driving distance", "remaining distance",
            "distance to empty")),
    Signal("compressor_power_w", "Vehicle.Demo.Compressor.Power", "W", "compressor power",
           "electric compressor power in watts (this is not cabin HVAC)", ("compressor",)),
)

EVENTS = (
    EventType("ADAS_DISENGAGE", "ADAS driver takeovers",
              "the driver took back control from an ADAS feature",
              ("adas", "takeover", "takeovers", "disengage", "disengagement")),
    EventType("BATTERY_OVERHEAT_WARN", "battery overheating warnings",
              "the battery pack overheating warning",
              ("overheat", "overheating", "overheat alert", "overheating alert")),
    EventType("CRUISE_STATE_CHANGE", "cruise state changes",
              "a change of cruise control state",
              ("cruise",)),
)

SIGNAL_BY_ID = {s.signal_id: s for s in SIGNALS}
EVENT_BY_ID = {e.event_id: e for e in EVENTS}
SIGNAL_IDS = tuple(s.signal_id for s in SIGNALS)
EVENT_IDS = tuple(e.event_id for e in EVENTS)

TOOLS = (
    "signal_daily_mean",
    "largest_daily_drop",
    "find_events",
    "signal_before_event",
    "compare_modes",
    "explain_change",
    "pre_event_replay",
    "list_anomalies",
    "trip_summary",
    "list_dtcs",
    "service_availability",
    "system_log_errors",
)

# --- claude triage rules (feat/r2-claude-round3) ---
# Deterministic technician triage (demo/triage_session.py). Not in TOOLS: the GBNF enum is unchanged.
TRIAGE_TOOL = "guided_triage_session"
# --- end claude triage rules ---

# --- claude prefs rules ---
# Driver preferences and proactive suggestions (demo/preferences.py, demo/copilot.py). Rules-only and
# NOT in TOOLS: the GBNF enum is unchanged and no fast_call prompt or grammar change is needed.
PREFERENCES_TOOL = "driver_preferences"
# --- end claude prefs rules ---

# Vehicle selector. Each vehicle maps to the sources it reads from.
VEHICLES = {
    "synthetic": {
        "vehicle_id": "SYN-FLEET-01",
        "label": "Synthetic fleet (21 days)",
        "sources": ("synthetic-v1",),
    },
    "mach_e": {
        "vehicle_id": "MACH-E-REC",
        "label": "Mach-E (recorded)",
        "sources": ("mache-A", "mache-B"),
    },
    "ev_diag": {
        "vehicle_id": "EV-DIAG-01",
        "label": "EV diagnostics fleet (28 days, cold-snap + faults)",
        "sources": ("synthetic-diag-v1",),
    },
    # Brief 5 demo vehicle: scenarios/yaml/brief5_demo.yaml, replayed through the ingest adapters
    # into demo/data/brief5_demo.sqlite (source row written by scenarios/replay_store.py).
    "brief5": {
        "vehicle_id": "BRIEF5-DEMO-01",
        "label": "Brief 5 demo (21 days, replayed through ingest)",
        "sources": ("replay-brief5_demo",),
    },
}

DEFAULT_REFERENCE_TS = {
    "synthetic": BASE_TS + 21 * DAY_S - 60,
    "mach_e": BASE_TS + 2 * DAY_S - 60,
    "ev_diag": BASE_TS + 28 * DAY_S - 60,
    "brief5": BASE_TS + 21 * DAY_S - 60,   # 2026-10-21 23:59 UTC: today 10-21, yesterday 10-20
}

# Store text that may reach the spoken line or the card. Only these values are shown; anything
# else in the store's availability notes or source names is replaced (see render.py). The note
# texts mirror bench-built store values in store.py; a note not listed here shows as a fixed phrase.
KNOWN_NOTES = frozenset({
    "generated per trip minute",
    "generated per trip minute with cold-snap, drift and 1 Hz pre-event buffers",
    "no compressor channel in the synthetic generator",
    "decoded from CAN",
    "pack current reads a constant -750 A in these drives, so energy cannot be integrated",
    # wording in the shipped demo/data/vehicle_demo.sqlite (earlier build); keep it unchanged
    "not recorded in the Mach-E drives: pack current reads a constant -750 A, so energy cannot be integrated",
    "decoded from the cruise state field",
    "not in the Mach-E recordings",
    "generated by bench/make_dataset.py",
    "generated by demo/synth_diag.py",
    "the synthetic generator emits no cruise events",
    "not catalogued",
    # Brief 5 store, rebuilt by scenarios/replay_store.py (replayed signals and events)
    "rebuilt per minute from the replayed signals",
    "from the replayed events",
    "from the replayed DTC, SOME/IP and QNX records",
    "no compressor channel in the scenario engine",
    "from the scenario timeline (DTC, SOME/IP and QNX records)",
    "from the scenario timeline",
    "generated per minute from the scenario timeline",
})
FALLBACK_NOTE = "no further detail is recorded for this source"

# Source names: the synthetic fleet, EV diagnostics fleet and the Mach-E drive names.
KNOWN_SOURCE_NAMES = (
    re.compile(r"Synthetic fleet, 21 days \(seed \d+\)"),
    re.compile(r"EV diagnostics fleet, 28 days \(seed \d+\)"),
    re.compile(r"Mach-E recording, drive [AB] \(\d+ s; time-of-day anchored to 00:00\)"),
    re.compile(r"Scenario brief5_demo, replayed through ingest"),
)

STATUSES = (
    "ok",
    "partial_coverage",
    "no_data_in_window",
    "outside_retention",
    "signal_unavailable",
    "unsupported",
    "ambiguous",
)


def day_to_ts(day: dt.date) -> int:
    return BASE_TS + (day - BASE_DAY).days * DAY_S


def ts_to_dt(ts: float) -> dt.datetime:
    return dt.datetime(1970, 1, 1) + dt.timedelta(seconds=ts)


def fmt_ts(ts: float) -> str:
    """Bench-compatible timestamp string, minute resolution."""
    return ts_to_dt(ts).strftime("%Y-%m-%d %H:%M")


def fmt_day(ts: float) -> str:
    return ts_to_dt(ts).date().isoformat()

# --- whatif rules (feat/r2-copilot-whatif) ---
# Rules-only what-if planner (demo/whatif.py). Deliberately NOT in TOOLS above: TOOLS feeds the
# model's grammar enum (bench/run_eval.py), and the grammar and tool-call format stay unchanged.
WHATIF_TOOL = "whatif_range"
WHATIF_PURPOSE = "estimated range gain, arrival charge and max speed from logged trips (no model call)"
# --- end whatif rules ---

# --- BEGIN ANTIGRAVITY TELLTALE CATALOGUE ---
# Deterministic warning-light (telltale) explainer metadata. Kept separate from TOOLS so
# the frozen 12-tool fast_call GBNF grammar and prompt stay byte-for-byte unchanged.
TELLTALE_TOOL = "explain_telltale"
TELLTALE_CATALOGUE_PATH = "data/telltales/telltales.json"
# --- END ANTIGRAVITY TELLTALE CATALOGUE ---
