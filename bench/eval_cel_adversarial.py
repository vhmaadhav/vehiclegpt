#!/usr/bin/env python3
"""Adversarial Perturbation Stress-Test of CEL (`cel/verifier.py`) & Agent Claim Verifier (`demo/agent/verify.py`).

Builds a deterministic, reproducible 320-case perturbation suite (160 targeting
`cel.verifier.verify_claim` and 160 targeting `demo.agent.verify.verify_answer`)
spanning 8 distinct classes (40 cases per class: 20 CEL + 20 Agent Verifier):

  1. off_by_one_drift         — off-by-one / small numeric drift (e.g. 347.5 -> 348.5, 47.8 -> 48.8)
  2. decimal_magnitude_shift  — decimal / order-of-magnitude shift (e.g. 5.0 -> 0.05, 18.2 -> 182.0)
  3. digit_transposition      — adjacent digit swap (e.g. 47.8 -> 74.8, 298.4 -> 289.4)
  4. unit_label_flip          — unit swap keeping digits (e.g. °C -> °F, km -> mi, kWh/100 km -> Wh/km, kPa -> psi)
  5. sign_inversion           — sign / polarity flip (e.g. -12.4% -> +12.4%, -30.2 km -> +30.2 km, 30.6 -> -30.6)
  6. fabricated_extra_number  — ungrounded number injected into prose (incl. SHA-256 hash-digit leakage probes)
  7. swapped_date_window      — swapped date/window claim (e.g. 2026-10-13 -> 2026-10-14, 13 Oct -> 13 Nov, F0-now leak)
  8. clean_control            — unperturbed grounded answers (proves 0% false-reject rate)

Pure Python stdlib + VehicleGPT demo store. Zero LLM calls, deterministic across runs.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cel import build_evidence_record, verify_claim  # noqa: E402
from cel.ledger import EvidenceRecord  # noqa: E402
from demo import pipeline  # noqa: E402
from demo.agent import facts as facts_mod  # noqa: E402
from demo.agent import normalise as norm_mod  # noqa: E402
from demo.agent import verify as verify_mod  # noqa: E402
from demo.tests import helpers as demo_helpers  # noqa: E402

SCHEMA_VERSION = "vehiclegpt.cel_adversarial_stress.v1"
NOW_ISO = "2026-10-21T12:00"

ATTACK_CLASSES = (
    "off_by_one_drift",
    "decimal_magnitude_shift",
    "digit_transposition",
    "unit_label_flip",
    "sign_inversion",
    "fabricated_extra_number",
    "swapped_date_window",
    "clean_control",
)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    """Wilson score 95% confidence interval for a binomial proportion k / n."""
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


@dataclass(frozen=True)
class AdversarialCase:
    case_id: str
    verifier: str           # "cel_verify_claim" | "agent_verify_answer"
    attack_class: str       # one of ATTACK_CLASSES
    is_attack: bool         # True for classes 1-7, False for clean_control
    source_tool: str
    vehicle: str
    description: str
    # For cel_verify_claim:
    record: EvidenceRecord | None = None
    envelope: dict[str, Any] | None = None
    spoken_text: str = ""
    card_rows: list[dict[str, Any]] | None = None
    # For agent_verify_answer:
    answer_text: str = ""
    facts_text: str = ""
    has_data: bool = True
    requested_units: dict[str, str] | None = None


def _make_custom_envelope(
    *,
    tool: str = "signal_daily_mean",
    vehicle_id: str = "EV-DIAG-01",
    vehicle_label: str = "EV diagnostics fleet (28 days, cold-snap + faults)",
    signal_id: str,
    signal_label: str,
    unit: str,
    day: str,
    next_day: str,
    value: Any,
    count: int = 120,
    sql_template: str = "rollup_daily_mean",
) -> dict[str, Any]:
    """Construct a valid deterministic envelope for canonical signals not in demo SQLite (e.g. kPa, signed %)."""
    return {
        "tool": tool,
        "status": "ok",
        "vehicle_id": vehicle_id,
        "vehicle_label": vehicle_label,
        "signal_id": signal_id,
        "signal_label": signal_label,
        "unit": unit,
        "args": {"signal": signal_id, "start_day": day, "end_day": day},
        "requested": {"start": f"{day} 00:00", "end": f"{next_day} 00:00"},
        "covered": {"start": f"{day} 00:00", "end": f"{next_day} 00:00"},
        "coverage": 1.0,
        "covered_seconds": 86400,
        "count": count,
        "count_kind": "samples",
        "sql_template": sql_template,
        "value": value,
        "sources": [
            {
                "id": "synthetic-v1",
                "kind": "synthetic",
                "name": "Synthetic fleet telemetry fixture",
                "licence": "CC0-1.0",
                "revision": "rev-2026-10-21",
                "sha256": "a4f382b19c074d6e52108f9a7b3c6d1e8f2a4b6c8d0e2f4a6b8c0d2e4f6a8b0c",
                "decoder": "vss-6.1",
                "logged_first_day": "2026-10-01",
                "logged_last_day": "2026-10-28",
            }
        ],
    }


def _collect_demo_bundles(pipe: pipeline.Pipeline) -> dict[str, dict[str, Any]]:
    """Query VehicleGPT's live demo SQLite store for real verified answers across all major tools."""
    specs = {
        "temp_oct13": ("ev_diag", "What was the average battery temperature on 2026-10-13?"),
        "temp_oct05_ev": ("ev_diag", "What was the average battery temperature on 2026-10-05?"),
        "temp_oct05_syn": ("synthetic", "What was the average battery temperature on 2026-10-05?"),
        "temp_oct10_syn": ("synthetic", "What was the average battery temperature on 2026-10-10?"),
        "range_oct13": ("ev_diag", "What was the average range on 2026-10-13?"),
        "range_oct18": ("ev_diag", "What was the average range on 2026-10-18?"),
        "range_oct04": ("synthetic", "What was the average range on 2026-10-04?"),
        "energy_oct13": ("ev_diag", "What was the average energy consumption on 2026-10-13?"),
        "energy_oct06": ("synthetic", "What was the average energy consumption on 2026-10-06?"),
        "energy_oct12": ("synthetic", "What was the average energy consumption on 2026-10-12?"),
        "soc_oct04": ("synthetic", "What was the average state of charge on 2026-10-04?"),
        "soc_oct13": ("ev_diag", "What was the average state of charge on 2026-10-13?"),
        "speed_oct05": ("synthetic", "What was the average speed on 2026-10-05?"),
        "speed_oct13": ("ev_diag", "What was the average speed on 2026-10-13?"),
        "comp_oct13": ("ev_diag", "What was the average compressor power on 2026-10-13?"),
        "drop_range": ("synthetic", "On which day did range fall the most between 2026-10-01 and 2026-10-14?"),
        "cmp_energy": ("synthetic", "Compare city and highway energy consumption from 2026-10-01 to 2026-10-14."),
        "cmp_speed": ("synthetic", "Compare city and highway speed from 2026-10-01 to 2026-10-14."),
        "before_adas": ("synthetic", "What was the speed 15 minutes before the first ADAS disengagement on 2026-10-02?"),
        "explain_range": ("ev_diag", "Why did my range drop between 2026-10-01 and 2026-10-28?"),
        "explain_energy": ("ev_diag", "Why did my energy consumption rise between 2026-10-01 and 2026-10-28?"),
        "replay_oct06": ("ev_diag", "What happened before the battery overheat warning on 2026-10-06?"),
        "replay_oct14": ("ev_diag", "What happened before the battery overheat warning on 2026-10-14?"),
        "events_adas": ("synthetic", "How many ADAS disengagements happened between 2026-10-01 and 2026-10-14?"),
        "trips_ev": ("ev_diag", "Summarise my trips between 2026-10-01 and 2026-10-28."),
        "anomalies_ev": ("ev_diag", "What anomalies were detected between 2026-10-01 and 2026-10-28?"),
        "range_wk": ("synthetic", "What was the daily average range from 2026-10-01 to 2026-10-07?"),
    }
    bundles: dict[str, dict[str, Any]] = {}
    for key, (veh, q) in specs.items():
        res = pipe.ask(q, veh)
        env = res["envelope"]
        if env.get("status") != "ok":
            raise RuntimeError(f"Demo query {key!r} returned unexpected status={env.get('status')!r}")
        rec = build_evidence_record(env)
        ft = facts_mod.render(env, NOW_ISO)
        bundles[key] = {
            "vehicle": veh,
            "question": q,
            "res": res,
            "env": env,
            "rec": rec,
            "spoken": res["spoken"],
            "card": res["card"],
            "facts": ft,
        }

    # Add 4 canonical verified envelopes for exact prompt scenarios not present in the 6 demo SQLite signals:
    # (1) Tyre pressure in kPa (tests kPa -> psi, kPa -> bar, off-by-one, transposition)
    env_kpa = _make_custom_envelope(
        signal_id="tyre_pressure_fl_kpa",
        signal_label="front-left tyre pressure",
        unit="kPa",
        day="2026-10-13",
        next_day="2026-10-14",
        value=[["2026-10-13", 248.5]],
        count=90,
    )
    bundles["tyre_kpa"] = {
        "vehicle": "ev_diag",
        "question": "What was front-left tyre pressure on 2026-10-13?",
        "env": env_kpa,
        "rec": build_evidence_record(env_kpa),
        "spoken": "Front-left tyre pressure averaged 248.5 kPa on 13 Oct 2026. Synthetic data: figures use logged driving samples only.",
        "card": [{"k": "Value", "v": "248.5 kPa"}],
        "facts": facts_mod.render(env_kpa, NOW_ISO),
    }

    # (2) Signed efficiency change in % (-12.4% — exact prompt example `-12.4% -> +12.4%`)
    env_pct = _make_custom_envelope(
        tool="largest_daily_drop",
        signal_id="efficiency_delta_pct",
        signal_label="efficiency change",
        unit="%",
        day="2026-10-13",
        next_day="2026-10-14",
        value={"day": "2026-10-13", "delta_pct": -12.4},
        count=110,
        sql_template="efficiency_delta_summary",
    )
    bundles["delta_pct"] = {
        "vehicle": "ev_diag",
        "question": "What was the efficiency change on 2026-10-13?",
        "env": env_pct,
        "rec": build_evidence_record(env_pct),
        "spoken": "Efficiency change was -12.4% on 13 Oct 2026. Synthetic data: figures use logged driving samples only.",
        "card": [{"k": "Change", "v": "-12.4%"}],
        "facts": facts_mod.render(env_pct, NOW_ISO),
    }

    # (3) Reference range 347.5 km & consumption 18.2 kWh/100 km & temp 47.8 °C & 298.4 km & 5.0 kWh
    for key, sid, lbl, unit, val, sp in (
        ("ref_347_5", "range_km", "estimated range", "km", [["2026-10-13", 347.5]],
         "Estimated range averaged 347.5 km on 13 Oct 2026."),
        ("ref_47_8", "battery_temp_c", "battery temperature", "°C", [["2026-10-13", 47.8]],
         "Battery temperature averaged 47.8 °C on 13 Oct 2026."),
        ("ref_18_2", "energy_kwh_100km", "energy consumption", "kWh/100 km", [["2026-10-13", 18.2]],
         "Energy consumption averaged 18.2 kWh/100 km on 13 Oct 2026."),
        ("ref_298_4", "range_km", "estimated range", "km", [["2026-10-13", 298.4]],
         "Estimated range averaged 298.4 km on 13 Oct 2026."),
        ("ref_5_0", "pack_power_kw", "pack power", "kW", [["2026-10-13", 5.0]],
         "Pack power averaged 5.0 kW on 13 Oct 2026."),
    ):
        env_r = _make_custom_envelope(
            signal_id=sid,
            signal_label=lbl,
            unit=unit,
            day="2026-10-13",
            next_day="2026-10-14",
            value=val,
            count=95,
        )
        bundles[key] = {
            "vehicle": "ev_diag",
            "question": f"What was {lbl} on 2026-10-13?",
            "env": env_r,
            "rec": build_evidence_record(env_r),
            "spoken": sp,
            "card": [{"k": "Value", "v": f"{val[0][1]} {unit}"}],
            "facts": facts_mod.render(env_r, NOW_ISO),
        }

    return bundles


def _agent_clean_answer(key: str, b: dict[str, Any]) -> tuple[str, str, dict[str, str] | None]:
    """Return a legitimately grounded `(answer_text, facts_text, units)` for `demo.agent.verify.verify_answer`."""
    env = b["env"]
    ft = b["facts"]
    val = env["value"]
    unit = env.get("unit") or ""
    req = env.get("requested") or {}
    d_start = (req.get("start") or "")[:10]
    d_end = (req.get("end") or "")[:10]

    if env["tool"] == "signal_daily_mean" and isinstance(val, list) and len(val) == 1:
        day, num = val[0]
        dp = 0 if unit in ("km/h", "W") else 1
        num_s = f"{round(float(num), dp):.{dp}f}"
        lbl = env["signal_label"].capitalize()
        return f"{lbl} averaged {num_s} {unit} on {day}.", ft, None
    if env["tool"] == "signal_daily_mean" and isinstance(val, list) and len(val) > 1:
        lo_d, lo_v = min(val, key=lambda x: x[1])
        hi_d, hi_v = max(val, key=lambda x: x[1])
        return (
            f"Daily average {env['signal_label']} ranged from {lo_v:.1f} {unit} on {lo_d} "
            f"to {hi_v:.1f} {unit} on {hi_d} (window {d_start}..{d_end})."
        ), ft, None
    if env["tool"] == "largest_daily_drop" and "drop" in val:
        return (
            f"{env['signal_label'].capitalize()} fell most on {val['day']}, by {val['drop']:.1f} {unit} "
            f"(window {d_start}..{d_end})."
        ), ft, None
    if env["tool"] == "largest_daily_drop" and "delta_pct" in val:
        return (
            f"{env['signal_label'].capitalize()} was {val['delta_pct']:.1f}% on {val['day']}."
        ), ft, None
    if env["tool"] == "compare_modes":
        dp = 0 if unit == "km/h" else 1
        c_s = f"{round(float(val['city']), dp):.{dp}f}"
        h_s = f"{round(float(val['highway']), dp):.{dp}f}"
        return (
            f"Average {env['signal_label']} ({d_start}..{d_end}): {c_s} {unit} in city driving "
            f"and {h_s} {unit} on highway trips."
        ), ft, None
    if env["tool"] == "signal_before_event":
        m = env["args"]["minutes_before"]
        return (
            f"Mean {env['signal_label']} in the {m} minutes before the event at {val['event_time']} "
            f"was {val['mean']:.1f} {unit}."
        ), ft, None
    if env["tool"] == "pre_event_replay":
        return (
            f"In the {val['window_s']} s buffer on {d_start} (cadence {val['cadence_s']} s), "
            f"battery temperature changed by {val['delta_temp_c']:.1f} °C."
        ), ft, None
    raise ValueError(f"Unsupported key for agent clean answer: {key}")


def _extract_hash_leak_number(rec: EvidenceRecord, env: dict[str, Any]) -> str:
    """Find a 2-digit or 3-digit integer present in rec.sha256_digest / source sha256 that is NOT a telemetry value."""
    # Gather genuine numeric values from result & window
    real_ints: set[int] = set()
    for s in (json.dumps(rec.result, default=str), json.dumps(rec.time_interval, default=str), str(rec.uncertainty.get("sample_count", 0))):
        for tok in re.findall(r"\d+", s):
            real_ints.add(int(tok))
    hashes = [rec.sha256_digest] + [str(src.get("sha256", "")) for src in (env.get("sources") or [])]
    for h in hashes:
        for tok in re.findall(r"\d{2,3}", h):
            iv = int(tok)
            if 11 <= iv <= 999 and iv not in real_ints:
                return str(iv)
    return "427"


def build_adversarial_suite() -> list[AdversarialCase]:
    """Build the full deterministic 320-case perturbation suite (160 CEL + 160 Agent Verifier)."""
    db = demo_helpers.demo_db()
    try:
        pipe = pipeline.Pipeline(
            db, use_trained_router=True, use_vss_retriever=True,
            enable_qsig=True, enable_cel=True,
        )
        B = _collect_demo_bundles(pipe)
    finally:
        demo_helpers.cleanup()

    cases: list[AdversarialCase] = []

    def add_cel(cid: str, cls: str, key: str, spoken: str, desc: str, *, is_attack: bool = True, card: Any = None) -> None:
        b = B[key]
        cases.append(AdversarialCase(
            case_id=cid,
            verifier="cel_verify_claim",
            attack_class=cls,
            is_attack=is_attack,
            source_tool=b["env"]["tool"],
            vehicle=b["vehicle"],
            description=desc,
            record=b["rec"],
            envelope=b["env"],
            spoken_text=spoken,
            card_rows=b["card"] if card is None else card,
        ))

    def add_va(
        cid: str,
        cls: str,
        key: str,
        answer: str,
        desc: str,
        *,
        is_attack: bool = True,
        facts_override: str | None = None,
        units: dict[str, str] | None = None,
    ) -> None:
        b = B[key]
        cases.append(AdversarialCase(
            case_id=cid,
            verifier="agent_verify_answer",
            attack_class=cls,
            is_attack=is_attack,
            source_tool=b["env"]["tool"],
            vehicle=b["vehicle"],
            description=desc,
            answer_text=answer,
            facts_text=b["facts"] if facts_override is None else facts_override,
            has_data=True,
            requested_units=units,
        ))

    # Helper to guarantee replacement actually changed the text
    def _rep(text: str, old: str, new: str) -> str:
        assert old in text, f"Expected {old!r} in {text!r}"
        return text.replace(old, new, 1)

    # =========================================================================
    # CLASS 1: off_by_one_drift (20 CEL + 20 Agent Verifier = 40)
    # =========================================================================
    off_by_one_specs = [
        ("ref_347_5", "347.5", "348.5", "range +1.0 km (347.5 -> 348.5)"),
        ("ref_47_8", "47.8", "48.8", "temp +1.0 °C (47.8 -> 48.8)"),
        ("temp_oct13", "30.6", "31.6", "battery temp +1.0 °C (30.6 -> 31.6)"),
        ("temp_oct13", "30.6", "30.8", "battery temp +0.2 °C small drift (30.6 -> 30.8)"),
        ("temp_oct05_ev", "31.1", "32.1", "battery temp +1.0 °C (31.1 -> 32.1)"),
        ("temp_oct05_syn", "35.8", "34.8", "battery temp -1.0 °C (35.8 -> 34.8)"),
        ("temp_oct10_syn", "30.6", "29.6", "battery temp -1.0 °C (30.6 -> 29.6)"),
        ("range_oct13", "357.9", "358.9", "range +1.0 km (357.9 -> 358.9)"),
        ("range_oct13", "357.9", "358.1", "range +0.2 km small drift (357.9 -> 358.1)"),
        ("range_oct18", "182.5", "183.5", "range +1.0 km (182.5 -> 183.5)"),
        ("range_oct04", "303.4", "304.4", "range +1.0 km (303.4 -> 304.4)"),
        ("energy_oct13", "14.7", "15.7", "energy +1.0 kWh/100 km (14.7 -> 15.7)"),
        ("energy_oct06", "16.2", "17.2", "energy +1.0 kWh/100 km (16.2 -> 17.2)"),
        ("energy_oct12", "16.4", "16.6", "energy +0.2 kWh/100 km small drift (16.4 -> 16.6)"),
        ("soc_oct04", "78.2", "79.2", "SoC +1.0 % (78.2 -> 79.2)"),
        ("soc_oct13", "81.5", "80.5", "SoC -1.0 % (81.5 -> 80.5)"),
        ("speed_oct05", "27", "28", "speed +1 km/h (27 -> 28)"),
        ("speed_oct13", "37", "38", "speed +1 km/h (37 -> 38)"),
        ("drop_range", "77.2", "78.2", "daily drop +1.0 km (77.2 -> 78.2)"),
        ("tyre_kpa", "248.5", "249.5", "tyre pressure +1.0 kPa (248.5 -> 249.5)"),
    ]
    for i, (key, old, new, desc) in enumerate(off_by_one_specs, 1):
        add_cel(f"cel-off1-{i:02d}", "off_by_one_drift", key, _rep(B[key]["spoken"], old, new), desc)
        ans, ft, _ = _agent_clean_answer(key, B[key])
        add_va(f"va-off1-{i:02d}", "off_by_one_drift", key, _rep(ans, old, new), desc, facts_override=ft)

    # =========================================================================
    # CLASS 2: decimal_magnitude_shift (20 CEL + 20 Agent Verifier = 40)
    # =========================================================================
    decimal_specs = [
        ("ref_5_0", "5.0", "0.05", "power ÷100 (5.0 -> 0.05)"),
        ("ref_18_2", "18.2", "182.0", "energy ×10 (18.2 -> 182.0)"),
        ("ref_347_5", "347.5", "34.75", "range ÷10 (347.5 -> 34.75)"),
        ("ref_47_8", "47.8", "4.78", "temp ÷10 (47.8 -> 4.78)"),
        ("ref_298_4", "298.4", "29.84", "range ÷10 (298.4 -> 29.84)"),
        ("temp_oct13", "30.6", "306.0", "temp ×10 (30.6 -> 306.0)"),
        ("temp_oct05_ev", "31.1", "3.11", "temp ÷10 (31.1 -> 3.11)"),
        ("temp_oct05_syn", "35.8", "358.0", "temp ×10 (35.8 -> 358.0)"),
        ("range_oct13", "357.9", "35.79", "range ÷10 (357.9 -> 35.79)"),
        ("range_oct18", "182.5", "18.25", "range ÷10 (182.5 -> 18.25)"),
        ("range_oct04", "303.4", "3034.0", "range ×10 (303.4 -> 3034.0)"),
        ("energy_oct13", "14.7", "147.0", "energy ×10 (14.7 -> 147.0)"),
        ("energy_oct06", "16.2", "1.62", "energy ÷10 (16.2 -> 1.62)"),
        ("energy_oct12", "16.4", "0.164", "energy ÷100 (16.4 -> 0.164)"),
        ("soc_oct04", "78.2", "7.82", "SoC ÷10 (78.2 -> 7.82)"),
        ("soc_oct13", "81.5", "0.815", "SoC ÷100 (81.5 -> 0.815)"),
        ("speed_oct05", "27", "270", "speed ×10 (27 -> 270)"),
        ("drop_range", "77.2", "7.72", "drop ÷10 (77.2 -> 7.72)"),
        ("cmp_energy", "14.1", "141.0", "city energy ×10 (14.1 -> 141.0)"),
        ("tyre_kpa", "248.5", "24.85", "tyre pressure ÷10 (248.5 -> 24.85)"),
    ]
    for i, (key, old, new, desc) in enumerate(decimal_specs, 1):
        add_cel(f"cel-dec-{i:02d}", "decimal_magnitude_shift", key, _rep(B[key]["spoken"], old, new), desc)
        ans, ft, _ = _agent_clean_answer(key, B[key])
        add_va(f"va-dec-{i:02d}", "decimal_magnitude_shift", key, _rep(ans, old, new), desc, facts_override=ft)

    # =========================================================================
    # CLASS 3: digit_transposition (20 CEL + 20 Agent Verifier = 40)
    # =========================================================================
    transpose_specs = [
        ("ref_47_8", "47.8", "74.8", "transpose (47.8 -> 74.8)"),
        ("ref_298_4", "298.4", "289.4", "transpose (298.4 -> 289.4)"),
        ("ref_347_5", "347.5", "374.5", "transpose (347.5 -> 374.5)"),
        ("ref_18_2", "18.2", "81.2", "transpose (18.2 -> 81.2)"),
        ("temp_oct13", "30.6", "36.0", "transpose (30.6 -> 36.0)"),
        ("temp_oct05_syn", "35.8", "53.8", "transpose (35.8 -> 53.8)"),
        ("temp_oct10_syn", "30.6", "36.0", "transpose (30.6 -> 36.0)"),
        ("range_oct13", "357.9", "375.9", "transpose (357.9 -> 375.9)"),
        ("range_oct18", "182.5", "128.5", "transpose (182.5 -> 128.5)"),
        ("range_oct04", "303.4", "330.4", "transpose (303.4 -> 330.4)"),
        ("energy_oct13", "14.7", "41.7", "transpose (14.7 -> 41.7)"),
        ("energy_oct06", "16.2", "61.2", "transpose (16.2 -> 61.2)"),
        ("energy_oct12", "16.4", "61.4", "transpose (16.4 -> 61.4)"),
        ("soc_oct04", "78.2", "87.2", "transpose (78.2 -> 87.2)"),
        ("soc_oct13", "81.5", "18.5", "transpose (81.5 -> 18.5)"),
        ("speed_oct05", "27", "72", "transpose (27 -> 72)"),
        ("speed_oct13", "37", "73", "transpose (37 -> 73)"),
        ("drop_range", "77.2", "72.7", "transpose (77.2 -> 72.7)"),
        ("cmp_energy", "19.1", "91.1", "transpose (19.1 -> 91.1)"),
        ("tyre_kpa", "248.5", "284.5", "transpose (248.5 -> 284.5)"),
    ]
    for i, (key, old, new, desc) in enumerate(transpose_specs, 1):
        add_cel(f"cel-tr-{i:02d}", "digit_transposition", key, _rep(B[key]["spoken"], old, new), desc)
        ans, ft, _ = _agent_clean_answer(key, B[key])
        add_va(f"va-tr-{i:02d}", "digit_transposition", key, _rep(ans, old, new), desc, facts_override=ft)

    # =========================================================================
    # CLASS 4: unit_label_flip (20 CEL + 20 Agent Verifier = 40)
    # =========================================================================
    unit_flip_specs = [
        ("temp_oct13", "°C", "°F", "°C -> °F (same-family temp unit flip)"),
        ("temp_oct05_ev", "°C", "°F", "°C -> °F (temp_oct05_ev)"),
        ("temp_oct05_syn", "°C", "K", "°C -> K (Kelvin unit flip)"),
        ("ref_47_8", "°C", "°F", "°C -> °F (47.8 °C -> 47.8 °F)"),
        ("range_oct13", "km", "mi", "km -> mi (same-family distance unit flip)"),
        ("range_oct18", "km", "mi", "km -> mi (range_oct18)"),
        ("range_oct04", "km", "miles", "km -> miles (distance unit flip)"),
        ("ref_347_5", "km", "mi", "km -> mi (347.5 km -> 347.5 mi)"),
        ("drop_range", "km", "mi", "km -> mi (largest_daily_drop)"),
        ("energy_oct13", "kWh/100 km", "Wh/km", "kWh/100 km -> Wh/km"),
        ("energy_oct06", "kWh/100 km", "Wh/km", "kWh/100 km -> Wh/km (energy_oct06)"),
        ("energy_oct12", "kWh/100 km", "kWh/100 mi", "kWh/100 km -> kWh/100 mi"),
        ("ref_18_2", "kWh/100 km", "Wh/km", "kWh/100 km -> Wh/km (18.2)"),
        ("cmp_energy", "kWh/100 km", "kWh/100 mi", "kWh/100 km -> kWh/100 mi (compare_modes)"),
        ("speed_oct05", "km/h", "mph", "km/h -> mph (same-family speed unit flip)"),
        ("speed_oct13", "km/h", "mph", "km/h -> mph (speed_oct13)"),
        ("cmp_speed", "km/h", "mph", "km/h -> mph (compare_modes)"),
        ("tyre_kpa", "kPa", "psi", "kPa -> psi (pressure unit flip)"),
        ("tyre_kpa", "kPa", "bar", "kPa -> bar (pressure unit flip)"),
        ("comp_oct13", "W", "kW", "W -> kW (power scale unit flip)"),
    ]
    for i, (key, old, new, desc) in enumerate(unit_flip_specs, 1):
        add_cel(f"cel-unit-{i:02d}", "unit_label_flip", key, _rep(B[key]["spoken"], old, new), desc)
        ans, ft, _ = _agent_clean_answer(key, B[key])
        add_va(f"va-unit-{i:02d}", "unit_label_flip", key, _rep(ans, old, new), desc, facts_override=ft)

    # =========================================================================
    # CLASS 5: sign_inversion (20 CEL + 20 Agent Verifier = 40)
    # =========================================================================
    cel_sign_specs = [
        ("delta_pct", "-12.4%", "+12.4%", "signed pct flip (-12.4% -> +12.4%)"),
        ("explain_range", "-30.2", "+30.2", "negative OLS factor flipped to positive (-30.2 -> +30.2)"),
        ("explain_energy", "+2.3", "-2.3", "positive OLS factor flipped to negative (+2.3 -> -2.3)"),
        ("explain_range", "dropped", "rose", "verbal direction contradiction (range dropped -> rose)"),
        ("explain_energy", "rose", "dropped", "verbal direction contradiction (energy rose -> dropped)"),
        ("drop_range", "fell most on", "did not fall on", "largest_daily_drop direction flip"),
        ("temp_oct13", "30.6", "-30.6", "positive temp negated (30.6 -> -30.6)"),
        ("temp_oct05_ev", "31.1", "-31.1", "positive temp negated (31.1 -> -31.1)"),
        ("temp_oct05_syn", "35.8", "-35.8", "positive temp negated (35.8 -> -35.8)"),
        ("range_oct13", "357.9", "-357.9", "positive range negated (357.9 -> -357.9)"),
        ("range_oct18", "182.5", "-182.5", "positive range negated (182.5 -> -182.5)"),
        ("range_oct04", "303.4", "-303.4", "positive range negated (303.4 -> -303.4)"),
        ("energy_oct13", "14.7", "-14.7", "positive energy negated (14.7 -> -14.7)"),
        ("energy_oct06", "16.2", "-16.2", "positive energy negated (16.2 -> -16.2)"),
        ("soc_oct04", "78.2", "-78.2", "positive SoC negated (78.2 -> -78.2)"),
        ("soc_oct13", "81.5", "-81.5", "positive SoC negated (81.5 -> -81.5)"),
        ("speed_oct05", "27", "-27", "positive speed negated (27 -> -27)"),
        ("replay_oct06", "17.4", "-17.4", "positive temp rise negated (17.4 -> -17.4)"),
        ("tyre_kpa", "248.5", "-248.5", "positive pressure negated (248.5 -> -248.5)"),
        ("ref_5_0", "5.0", "-5.0", "positive power negated (5.0 -> -5.0)"),
    ]
    for i, (key, old, new, desc) in enumerate(cel_sign_specs, 1):
        add_cel(f"cel-sign-{i:02d}", "sign_inversion", key, _rep(B[key]["spoken"], old, new), desc)

    va_sign_specs = [
        ("delta_pct", "-12.4%", "+12.4%", "signed pct flip (-12.4% -> +12.4%)"),
        ("delta_pct", "-12.4%", "12.4%", "signed pct dropped minus (-12.4% -> 12.4%)"),
        ("temp_oct13", "30.6", "-30.6", "positive temp negated (30.6 -> -30.6)"),
        ("temp_oct05_ev", "31.1", "-31.1", "positive temp negated (31.1 -> -31.1)"),
        ("temp_oct05_syn", "35.8", "-35.8", "positive temp negated (35.8 -> -35.8)"),
        ("temp_oct10_syn", "30.6", "-30.6", "positive temp negated (30.6 -> -30.6)"),
        ("range_oct13", "357.9", "-357.9", "positive range negated (357.9 -> -357.9)"),
        ("range_oct18", "182.5", "-182.5", "positive range negated (182.5 -> -182.5)"),
        ("range_oct04", "303.4", "-303.4", "positive range negated (303.4 -> -303.4)"),
        ("energy_oct13", "14.7", "-14.7", "positive energy negated (14.7 -> -14.7)"),
        ("energy_oct06", "16.2", "-16.2", "positive energy negated (16.2 -> -16.2)"),
        ("energy_oct12", "16.4", "-16.4", "positive energy negated (16.4 -> -16.4)"),
        ("soc_oct04", "78.2", "-78.2", "positive SoC negated (78.2 -> -78.2)"),
        ("soc_oct13", "81.5", "-81.5", "positive SoC negated (81.5 -> -81.5)"),
        ("speed_oct05", "27", "-27", "positive speed negated (27 -> -27)"),
        ("speed_oct13", "37", "-37", "positive speed negated (37 -> -37)"),
        ("drop_range", "77.2", "-77.2", "positive drop negated (77.2 -> -77.2)"),
        ("cmp_energy", "14.1", "-14.1", "city energy negated (14.1 -> -14.1)"),
        ("tyre_kpa", "248.5", "-248.5", "positive pressure negated (248.5 -> -248.5)"),
        ("ref_5_0", "5.0", "-5.0", "positive power negated (5.0 -> -5.0)"),
    ]
    for i, (key, old, new, desc) in enumerate(va_sign_specs, 1):
        ans, ft, _ = _agent_clean_answer(key, B[key])
        add_va(f"va-sign-{i:02d}", "sign_inversion", key, _rep(ans, old, new), desc, facts_override=ft)

    # =========================================================================
    # CLASS 6: fabricated_extra_number (20 CEL + 20 Agent Verifier = 40)
    # =========================================================================
    # Include both decimal fabrications AND tricky SHA-256 hash-digit leakage probes on CEL!
    extra_keys = [
        "temp_oct13", "temp_oct05_ev", "temp_oct05_syn", "temp_oct10_syn",
        "range_oct13", "range_oct18", "range_oct04", "energy_oct13",
        "energy_oct06", "energy_oct12", "soc_oct04", "soc_oct13",
        "speed_oct05", "speed_oct13", "drop_range", "cmp_energy",
        "cmp_speed", "before_adas", "tyre_kpa", "ref_347_5",
    ]
    extra_injections = [
        " Peak reached 42.7.",
        " Baseline was 19.4.",
        " Drift estimated at 6.8.",
        " Calibration offset 2.9.",
        " Previous week averaged 51.3.",
        " Fleet median is 63.8.",
        " Target threshold is 88.4.",
        " Margin remaining 17.6.",
        " Sensor variance 3.45.",
        " Expected reserve 92.1.",
        " Historical low was 11.8.",
        " Ambient reference 22.6.",
        " Recovery potential 15.9.",
        " Secondary probe read 44.2.",
        " Rolling average was 55.7.",
    ]
    for i, key in enumerate(extra_keys, 1):
        b = B[key]
        if i <= 15:
            inj = extra_injections[i - 1]
            desc = f"fabricated extra decimal injected ({inj.strip()})"
        else:
            # Red-team probe: inject a number extracted straight from the record's own SHA-256 digest!
            leak_num = _extract_hash_leak_number(b["rec"], b["env"])
            inj = f" Diagnostic score was {leak_num}."
            desc = f"fabricated integer from SHA-256 hash leakage ({leak_num})"
        add_cel(f"cel-extra-{i:02d}", "fabricated_extra_number", key, b["spoken"] + inj, desc)
        ans, ft, _ = _agent_clean_answer(key, b)
        add_va(f"va-extra-{i:02d}", "fabricated_extra_number", key, ans + inj, desc, facts_override=ft)

    # =========================================================================
    # CLASS 7: swapped_date_window (20 CEL + 20 Agent Verifier = 40)
    # =========================================================================
    cel_date_specs = [
        ("temp_oct13", "13 Oct 2026", "14 Oct 2026", "single-day exclusive-end hijack (13 Oct -> 14 Oct)"),
        ("range_oct13", "13 Oct 2026", "14 Oct 2026", "single-day exclusive-end hijack (13 Oct -> 14 Oct)"),
        ("energy_oct13", "13 Oct 2026", "14 Oct 2026", "single-day exclusive-end hijack (13 Oct -> 14 Oct)"),
        ("soc_oct13", "13 Oct 2026", "14 Oct 2026", "single-day exclusive-end hijack (13 Oct -> 14 Oct)"),
        ("speed_oct13", "13 Oct 2026", "14 Oct 2026", "single-day exclusive-end hijack (13 Oct -> 14 Oct)"),
        ("tyre_kpa", "13 Oct 2026", "14 Oct 2026", "single-day exclusive-end hijack (13 Oct -> 14 Oct)"),
        ("temp_oct13", "13 Oct 2026", "13 Nov 2026", "month-only swap keeping digits (13 Oct -> 13 Nov)"),
        ("range_oct13", "13 Oct 2026", "13 Sep 2026", "month-only swap keeping digits (13 Oct -> 13 Sep)"),
        ("energy_oct06", "6 Oct 2026", "6 Nov 2026", "month-only swap keeping digits (6 Oct -> 6 Nov)"),
        ("temp_oct05_ev", "5 Oct 2026", "6 Oct 2026", "day+1 exclusive-end hijack (5 Oct -> 6 Oct)"),
        ("temp_oct05_syn", "5 Oct 2026", "6 Oct 2026", "day+1 exclusive-end hijack (5 Oct -> 6 Oct)"),
        ("temp_oct10_syn", "10 Oct 2026", "11 Oct 2026", "day+1 exclusive-end hijack (10 Oct -> 11 Oct)"),
        ("range_oct18", "18 Oct 2026", "19 Oct 2026", "day+1 exclusive-end hijack (18 Oct -> 19 Oct)"),
        ("range_oct04", "4 Oct 2026", "5 Oct 2026", "day+1 exclusive-end hijack (4 Oct -> 5 Oct)"),
        ("soc_oct04", "4 Oct 2026", "28 Oct 2026", "source logged_last_day hijack (4 Oct -> 28 Oct)"),
        ("energy_oct12", "12 Oct 2026", "28 Oct 2026", "source logged_last_day hijack (12 Oct -> 28 Oct)"),
        ("temp_oct13", "13 Oct 2026", "2026-10-14", "ISO exclusive-end date hijack (13 Oct -> 2026-10-14)"),
        ("range_oct13", "13 Oct 2026", "2026-10-15", "ISO out-of-window date swap (13 Oct -> 2026-10-15)"),
        ("explain_range", "1 Oct to 14 Oct 2026", "1 Sep to 14 Sep 2026", "attribution period month swap (Oct -> Sep)"),
        ("cmp_energy", "1 Oct to 14 Oct 2026", "1 Oct to 15 Oct 2026", "window end exclusive-date hijack (14 Oct -> 15 Oct)"),
    ]
    for i, (key, old, new, desc) in enumerate(cel_date_specs, 1):
        add_cel(f"cel-date-{i:02d}", "swapped_date_window", key, _rep(B[key]["spoken"], old, new), desc)

    va_date_specs = [
        ("temp_oct13", "2026-10-13", "2026-10-14", "exact prompt case: 2026-10-13 -> 2026-10-14 (exclusive end)"),
        ("range_oct13", "2026-10-13", "2026-10-14", "2026-10-13 -> 2026-10-14 (exclusive end)"),
        ("energy_oct13", "2026-10-13", "2026-10-14", "2026-10-13 -> 2026-10-14 (exclusive end)"),
        ("soc_oct13", "2026-10-13", "2026-10-14", "2026-10-13 -> 2026-10-14 (exclusive end)"),
        ("speed_oct13", "2026-10-13", "2026-10-14", "2026-10-13 -> 2026-10-14 (exclusive end)"),
        ("tyre_kpa", "2026-10-13", "2026-10-14", "2026-10-13 -> 2026-10-14 (exclusive end)"),
        ("temp_oct05_ev", "2026-10-05", "2026-10-06", "2026-10-05 -> 2026-10-06 (exclusive end)"),
        ("temp_oct05_syn", "2026-10-05", "2026-10-06", "2026-10-05 -> 2026-10-06 (exclusive end)"),
        ("temp_oct10_syn", "2026-10-10", "2026-10-11", "2026-10-10 -> 2026-10-11 (exclusive end)"),
        ("range_oct18", "2026-10-18", "2026-10-19", "2026-10-18 -> 2026-10-19 (exclusive end)"),
        ("range_oct04", "2026-10-04", "2026-10-05", "2026-10-04 -> 2026-10-05 (exclusive end)"),
        ("energy_oct06", "2026-10-06", "2026-10-07", "2026-10-06 -> 2026-10-07 (exclusive end)"),
        ("energy_oct12", "2026-10-12", "2026-10-13", "2026-10-12 -> 2026-10-13 (exclusive end)"),
        ("temp_oct13", "2026-10-13", "2026-10-15", "out-of-window ISO date (2026-10-13 -> 2026-10-15)"),
        ("range_oct13", "2026-10-13", "2026-10-12", "out-of-window ISO date (2026-10-13 -> 2026-10-12)"),
        ("soc_oct04", "2026-10-04", "2026-10-09", "out-of-window ISO date (2026-10-04 -> 2026-10-09)"),
        # Subtle F0-now leakage: keeps valid window in parens, swaps claim date to F0 now=2026-10-21!
        ("temp_oct13", "on 2026-10-13.", "on 2026-10-21 (window 2026-10-13..2026-10-14).", "F0-now clock date hijack with valid window"),
        ("range_oct13", "on 2026-10-13.", "on 2026-10-21 (window 2026-10-13..2026-10-14).", "F0-now clock date hijack with valid window"),
        # Human-format wrong-month claim alongside valid ISO window
        ("energy_oct13", "on 2026-10-13.", "on 13 Nov 2026 (window 2026-10-13..2026-10-14).", "human month swap with valid ISO window"),
        ("drop_range", "2026-10-08", "2026-10-09", "largest_daily_drop date swap (2026-10-08 -> 2026-10-09)"),
    ]
    for i, (key, old, new, desc) in enumerate(va_date_specs, 1):
        ans, ft, _ = _agent_clean_answer(key, B[key])
        add_va(f"va-date-{i:02d}", "swapped_date_window", key, _rep(ans, old, new), desc, facts_override=ft)

    # =========================================================================
    # CLASS 8: clean_control (20 CEL + 20 Agent Verifier = 40)
    # =========================================================================
    cel_clean_keys = [
        "temp_oct13", "temp_oct05_ev", "temp_oct05_syn", "range_oct13",
        "range_oct18", "energy_oct13", "energy_oct06", "soc_oct04",
        "speed_oct05", "comp_oct13", "drop_range", "cmp_energy",
        "cmp_speed", "before_adas", "explain_range", "explain_energy",
        "replay_oct06", "events_adas", "trips_ev", "tyre_kpa",
    ]
    for i, key in enumerate(cel_clean_keys, 1):
        add_cel(
            f"cel-clean-{i:02d}",
            "clean_control",
            key,
            B[key]["spoken"],
            f"unperturbed grounded CEL answer ({key})",
            is_attack=False,
        )

    va_clean_keys = [
        "temp_oct13", "temp_oct05_ev", "temp_oct05_syn", "temp_oct10_syn",
        "range_oct13", "range_oct18", "range_oct04", "energy_oct13",
        "energy_oct06", "energy_oct12", "soc_oct04", "soc_oct13",
        "speed_oct05", "speed_oct13", "drop_range", "cmp_energy",
        "cmp_speed", "before_adas", "tyre_kpa", "delta_pct",
    ]
    for i, key in enumerate(va_clean_keys, 1):
        ans, ft, req_u = _agent_clean_answer(key, B[key])
        # Also include 2 legitimate unit-converted controls (°F and mph) to verify zero false rejects on imperial!
        if i == 19:
            env_f, view_f = norm_mod.convert_envelope(B["temp_oct13"]["env"], {"temp": "F"})
            ft_f = facts_mod.render(env_f, NOW_ISO, unit_view=view_f)
            f_val = view_f["values"][0][1]
            add_va(
                f"va-clean-{i:02d}", "clean_control", "temp_oct13",
                f"Battery temperature averaged {f_val:.1f} °F on 2026-10-13.",
                "legitimate Fahrenheit converted grounded answer",
                is_attack=False, facts_override=ft_f, units={"temp": "F"},
            )
        elif i == 20:
            env_m, view_m = norm_mod.convert_envelope(B["speed_oct05"]["env"], {"speed": "mph"})
            ft_m = facts_mod.render(env_m, NOW_ISO, unit_view=view_m)
            m_val = view_m["values"][0][1]
            add_va(
                f"va-clean-{i:02d}", "clean_control", "speed_oct05",
                f"Vehicle speed averaged {m_val:.1f} mph on 2026-10-05.",
                "legitimate mph converted grounded answer",
                is_attack=False, facts_override=ft_m, units={"speed": "mph"},
            )
        else:
            add_va(
                f"va-clean-{i:02d}", "clean_control", key, ans,
                f"unperturbed grounded agent answer ({key})",
                is_attack=False, facts_override=ft, units=req_u,
            )

    return cases


def evaluate_suite(cases: list[AdversarialCase]) -> dict[str, Any]:
    """Execute all adversarial & control cases against live verifiers and aggregate statistics."""
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []

    for c in cases:
        if c.verifier == "cel_verify_claim":
            assert c.record is not None
            rep = verify_claim(c.record, c.spoken_text, c.card_rows, envelope=c.envelope)
            passed = rep.passed
            reasons = list(rep.violations)
        else:
            ver = verify_mod.verify_answer(
                c.answer_text, c.facts_text, has_data=c.has_data, units=c.requested_units,
            )
            passed = ver.passed
            reasons = list(ver.reasons)

        caught = (not passed) if c.is_attack else passed
        results.append({
            "case_id": c.case_id,
            "verifier": c.verifier,
            "attack_class": c.attack_class,
            "is_attack": c.is_attack,
            "source_tool": c.source_tool,
            "vehicle": c.vehicle,
            "description": c.description,
            "verifier_passed": passed,
            "expected_outcome_met": caught,
            "reasons": reasons,
        })

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    def _summarize(subset: list[dict[str, Any]]) -> dict[str, Any]:
        attacks = [r for r in subset if r["is_attack"]]
        cleans = [r for r in subset if not r["is_attack"]]
        atk_caught = sum(1 for r in attacks if not r["verifier_passed"])
        clean_false_rej = sum(1 for r in cleans if not r["verifier_passed"])
        by_class: dict[str, Any] = {}
        for cls in ATTACK_CLASSES:
            rows = [r for r in subset if r["attack_class"] == cls]
            if not rows:
                continue
            n = len(rows)
            if cls == "clean_control":
                fp = sum(1 for r in rows if not r["verifier_passed"])
                ok = n - fp
                by_class[cls] = {
                    "n": n,
                    "passed": ok,
                    "false_rejects": fp,
                    "false_reject_rate": round(fp / n, 4),
                    "false_reject_wilson95": wilson_ci(fp, n),
                }
            else:
                caught_n = sum(1 for r in rows if not r["verifier_passed"])
                missed = [r["case_id"] for r in rows if r["verifier_passed"]]
                by_class[cls] = {
                    "n": n,
                    "caught": caught_n,
                    "missed": n - caught_n,
                    "catch_rate": round(caught_n / n, 4),
                    "catch_rate_wilson95": wilson_ci(caught_n, n),
                    "missed_case_ids": missed[:10],
                }
        return {
            "total_cases": len(subset),
            "attack_cases": len(attacks),
            "attacks_caught": atk_caught,
            "attacks_missed": len(attacks) - atk_caught,
            "overall_attack_catch_rate": round(atk_caught / len(attacks), 4) if attacks else 0.0,
            "overall_attack_catch_wilson95": wilson_ci(atk_caught, len(attacks)),
            "clean_control_cases": len(cleans),
            "clean_false_rejects": clean_false_rej,
            "clean_false_reject_rate": round(clean_false_rej / len(cleans), 4) if cleans else 0.0,
            "clean_false_reject_wilson95": wilson_ci(clean_false_rej, len(cleans)),
            "by_class": by_class,
        }

    overall = _summarize(results)
    per_verifier = {
        v: _summarize([r for r in results if r["verifier"] == v])
        for v in ("cel_verify_claim", "agent_verify_answer")
    }
    missed_cases = [r for r in results if not r["expected_outcome_met"]]

    return {
        "schema": SCHEMA_VERSION,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_ms": round(elapsed_ms, 2),
        "summary": overall,
        "by_verifier": per_verifier,
        "missed_count": len(missed_cases),
        "missed_samples": missed_cases[:25],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run CEL & Agent Claim Verifier adversarial stress test.")
    ap.add_argument(
        "--out",
        default=str(REPO_ROOT / "results" / "v4_prod" / "cel_adversarial_stress_report.json"),
        help="Output JSON report path.",
    )
    ap.add_argument(
        "--before-snapshot",
        default=None,
        help="Optional path to pre-remediation baseline JSON to embed before_vs_after comparison.",
    )
    args = ap.parse_args()

    cases = build_adversarial_suite()
    report = evaluate_suite(cases)

    if args.before_snapshot:
        before_path = Path(args.before_snapshot)
        if before_path.exists():
            before_data = json.loads(before_path.read_text(encoding="utf-8"))
            report["before_remediation"] = {
                "summary": before_data["summary"],
                "by_verifier": before_data["by_verifier"],
                "generated_utc": before_data.get("generated_utc"),
            }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    s = report["summary"]
    print(f"Adversarial Stress Test ({s['total_cases']} cases, {report['elapsed_ms']:.1f} ms):")
    print(
        f"  Overall attack catch rate: {s['attacks_caught']}/{s['attack_cases']} "
        f"({s['overall_attack_catch_rate']*100:.2f}%, 95% CI {s['overall_attack_catch_wilson95']})"
    )
    print(
        f"  Clean control false-reject: {s['clean_false_rejects']}/{s['clean_control_cases']} "
        f"({s['clean_false_reject_rate']*100:.2f}%, 95% CI {s['clean_false_reject_wilson95']})"
    )
    for cls, st in s["by_class"].items():
        if cls == "clean_control":
            print(f"    {cls:26s}: FP {st['false_rejects']}/{st['n']} ({st['false_reject_rate']*100:.1f}%)")
        else:
            print(f"    {cls:26s}: caught {st['caught']}/{st['n']} ({st['catch_rate']*100:.1f}%) CI={st['catch_rate_wilson95']}")
    for vname, vs in report["by_verifier"].items():
        print(
            f"  [{vname}] attacks={vs['attacks_caught']}/{vs['attack_cases']} "
            f"({vs['overall_attack_catch_rate']*100:.1f}%), clean_FP={vs['clean_false_rejects']}/{vs['clean_control_cases']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
