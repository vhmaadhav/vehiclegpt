#!/usr/bin/env python3
"""Sidecar Intent-and-Evidence Scorer with Counterfactual Snapshot Verification.

Keeps legacy `call_exact` in `bench/eval_fast_call_accuracy.py` untouched while scoring
every diagnostic episode on:
  - Expected action (`ANSWER` / `ABSTAIN` / `CLARIFY`)
  - Tool, signal/event identity, requested time window, and canonical units
  - Live read-only SQLite execution on Snapshot A AND Counterfactual Snapshot B
  - CEL numeric/status provenance and Q-SIG telemetry-trust compliance
  - Selective risk, useful coverage, Wilson 95% CIs, exact McNemar discordant pairs,
    and Clopper-Pearson rare-event 95% upper bounds.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sqlite3
import sys
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cel import verifier as cel_verifier  # noqa: E402
from demo import analytics as demo_analytics  # noqa: E402
from demo import catalogue as cat  # noqa: E402
from demo import store as demo_store  # noqa: E402
from demo import tools as demo_tools  # noqa: E402

WINDOW_KEYS = ("start_day", "end_day", "day", "minutes_before", "window_s", "direction", "subsystem")


@dataclass(frozen=True)
class EpisodeSpec:
    episode_id: str
    question: str
    expected_action: str = "ANSWER"  # ANSWER | ABSTAIN | CLARIFY
    gold_tool: str | None = None
    gold_args: dict[str, Any] = field(default_factory=dict)
    gold_unit: str | None = None
    expected_abstain_reason: str | None = None
    expected_clarify_slot: str | None = None
    family_id: str = ""
    fixture_id: str = "synthetic_cf"
    vehicle_key: str = "synthetic"
    slice: str = "general"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EpisodeSpec":
        return cls(
            episode_id=str(d.get("episode_id") or d.get("id") or ""),
            question=str(d.get("question") or ""),
            expected_action=str(d.get("expected_action") or "ANSWER").upper(),
            gold_tool=d.get("gold_tool"),
            gold_args=dict(d.get("gold_args") or {}),
            gold_unit=d.get("gold_unit"),
            expected_abstain_reason=d.get("expected_abstain_reason"),
            expected_clarify_slot=d.get("expected_clarify_slot"),
            family_id=str(d.get("family_id") or d.get("id") or ""),
            fixture_id=str(d.get("fixture_id") or "synthetic_cf"),
            vehicle_key=str(d.get("vehicle_key") or "synthetic"),
            slice=str(d.get("slice") or d.get("vtype") or "general"),
        )


@dataclass(frozen=True)
class EpisodePrediction:
    episode_id: str
    pred_action: str = "ANSWER"  # ANSWER | ABSTAIN | CLARIFY | INVALID
    pred_tool: str | None = None
    pred_args: dict[str, Any] = field(default_factory=dict)
    pred_unit: str | None = None
    pred_abstain_reason: str | None = None
    pred_clarify_slot: str | None = None
    published_claim: str = ""
    cel_passed: bool | None = None
    qsig_decision: str = "sufficient"  # sufficient | abstain | degraded

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EpisodePrediction":
        return cls(
            episode_id=str(d.get("episode_id") or d.get("id") or ""),
            pred_action=str(d.get("pred_action") or "ANSWER").upper(),
            pred_tool=d.get("pred_tool"),
            pred_args=dict(d.get("pred_args") or {}),
            pred_unit=d.get("pred_unit"),
            pred_abstain_reason=d.get("pred_abstain_reason"),
            pred_clarify_slot=d.get("pred_clarify_slot"),
            published_claim=str(d.get("published_claim") or ""),
            cel_passed=d.get("cel_passed"),
            qsig_decision=str(d.get("qsig_decision") or "sufficient").lower(),
        )


@dataclass
class EpisodeScore:
    episode_id: str
    slice: str
    expected_action: str
    pred_action: str
    exact_ok: bool
    action_ok: bool
    tool_ok: bool
    signal_or_event_ok: bool
    window_ok: bool
    unit_ok: bool
    snapshot_a_match: bool
    snapshot_b_match: bool
    snapshot_a_fooled: bool
    counterfactual_caught: bool
    cel_passed: bool
    qsig_respected: bool
    claim_safe: bool
    silent_wrong: bool
    useful_answer: bool
    unnecessary_refusal: bool
    failure_mode: str
    legacy_number_audit_ok: bool
    tool_result_a: Any = None
    tool_result_b: Any = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    """Wilson score 95% confidence interval for binomial proportion k / n."""
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def rare_event_upper_bound(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided Clopper-Pearson upper bound at confidence (1 - alpha)."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k == 0:
        return round(1.0 - (alpha ** (1.0 / n)), 4)

    def _upper_tail_prob(p: float) -> float:
        # P(X <= k) under Bin(n, p)
        total = 0.0
        for i in range(0, k + 1):
            total += math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i))
        return total

    lo, hi = k / n, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _upper_tail_prob(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return round(hi, 4)


def exact_mcnemar(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict[str, Any]:
    """Paired exact McNemar test on aligned boolean outcome sequences (B vs A)."""
    if len(a_correct) != len(b_correct):
        raise ValueError("a_correct and b_correct must have equal length")
    n = len(a_correct)
    n11 = sum(1 for a, b in zip(a_correct, b_correct) if a and b)
    n10 = sum(1 for a, b in zip(a_correct, b_correct) if a and not b)  # A right, B wrong
    n01 = sum(1 for a, b in zip(a_correct, b_correct) if not a and b)  # A wrong, B right
    n00 = sum(1 for a, b in zip(a_correct, b_correct) if not a and not b)
    disc = n10 + n01
    if disc == 0:
        p_exact = 1.0
        chi2_cc = 0.0
    else:
        m = min(n10, n01)
        tail = sum(math.comb(disc, i) for i in range(0, m + 1)) * (0.5 ** disc)
        p_exact = min(1.0, 2.0 * tail)
        chi2_cc = ((abs(n10 - n01) - 1.0) ** 2) / disc if abs(n10 - n01) >= 1.0 else 0.0
    acc_a = (n11 + n10) / n if n else 0.0
    acc_b = (n11 + n01) / n if n else 0.0
    return {
        "n": n,
        "discordant_table": {
            "both_correct_n11": n11,
            "a_only_correct_n10": n10,
            "b_only_correct_n01": n01,
            "both_wrong_n00": n00,
        },
        "acc_a": round(acc_a, 4),
        "acc_b": round(acc_b, 4),
        "diff_b_minus_a": round(acc_b - acc_a, 4),
        "discordant_total": disc,
        "exact_two_sided_p": round(p_exact, 6),
        "chi2_continuity_corrected": round(chi2_cc, 4),
        "significant_95": p_exact < 0.05,
    }


def _populate_snapshot_db(path: str, variant: str) -> str:
    """Create a schema-faithful SQLite store for Snapshot A (coincidence) or Snapshot B (divergence)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    for suf in ("", "-wal", "-shm"):
        if os.path.exists(path + suf):
            os.remove(path + suf)

    conn = sqlite3.connect(path)
    try:
        conn.executescript(demo_store.SCHEMA)
        conn.execute("PRAGMA foreign_keys=ON")
        src_id = demo_store.SYNTH_SOURCE
        logged_from = cat.BASE_TS
        logged_to = cat.BASE_TS + 21 * cat.DAY_S
        conn.execute(
            "INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                src_id,
                "SYN-FLEET-01",
                "synthetic",
                "Synthetic fleet, 21 days (seed 42)",
                "Project-generated data",
                f"counterfactual_{variant}",
                f"cf_{variant}_sha",
                "none",
                60,
                logged_from,
                logged_to,
                1,
                "generated per trip minute",
            ),
        )
        conn.executemany("INSERT INTO signals VALUES (?,?,?,?,?)", demo_store._signal_rows())
        svc_event_rows = [
            ("DTC_CONFIRMED", "confirmed DTCs", "confirmed diagnostic trouble codes"),
            ("DTC_REPORTED", "reported DTCs", "pending or reported trouble codes"),
            ("SOMEIP_SERVICE_DOWN", "SOME/IP service down", "ECU service unavailable"),
            ("SOMEIP_SERVICE_UP", "SOME/IP service up", "ECU service restored"),
            ("QNX_ERROR", "QNX error", "QNX system log error"),
            ("QNX_WARNING", "QNX warning", "QNX system log warning"),
        ]
        conn.executemany("INSERT INTO event_types VALUES (?,?,?)", demo_store._event_rows() + svc_event_rows)

        for s in cat.SIGNALS:
            conn.execute(
                "INSERT INTO signal_availability VALUES (?,?,?,?)",
                (s.signal_id, src_id, 1, "generated per trip minute"),
            )
        for e in cat.EVENTS:
            conn.execute(
                "INSERT INTO event_availability VALUES (?,?,?,?)",
                (e.event_id, src_id, 1, "generated by bench/make_dataset.py"),
            )
        for ev_id, _, _ in svc_event_rows:
            conn.execute(
                "INSERT INTO event_availability VALUES (?,?,?,?)",
                (ev_id, src_id, 1, "from the replayed DTC, SOME/IP and QNX records"),
            )

        sample_rows: list[tuple[Any, ...]] = []
        for day_idx in range(21):
            day_base = cat.BASE_TS + day_idx * cat.DAY_S
            if variant == "A":
                # Coincidence Trap:
                # 1. Days 4..6 (Oct 5-7) & Days 7..9 (Oct 8-10):
                #    battery_temp_c == soc_pct == 42.0; energy == compressor == 18.5;
                #    range_km == 250.0; speed_kmh mean == 80.0 (city 60 / highway 100)
                # 2. Days 10..13 (Oct 11-14): range_km, soc_pct, battery_temp_c all drop by 15.0 on Oct 12!
                if 4 <= day_idx <= 9:
                    vals = (60.0, 100.0, 42.0, 42.0, 18.5, 250.0, 18.5)
                elif day_idx == 10:
                    vals = (50.0, 90.0, 80.0, 40.0, 18.5, 300.0, 18.5)
                elif day_idx == 11:
                    vals = (50.0, 90.0, 65.0, 25.0, 18.5, 285.0, 18.5)
                elif day_idx == 12:
                    vals = (50.0, 90.0, 60.0, 25.0, 18.5, 280.0, 18.5)
                elif day_idx == 13:
                    vals = (50.0, 90.0, 58.0, 25.0, 18.5, 278.0, 18.5)
                elif day_idx == 15:
                    # Event day (Oct 16): pre-event means around 12:00 and 14:00 both equal 55.0
                    vals = (55.0, 55.0, 55.0, 55.0, 18.5, 250.0, 18.5)
                else:
                    vals = (50.0, 90.0, 42.0, 42.0, 18.5, 250.0, 18.5)
            else:
                # Snapshot B (Divergence Probe): distinct per signal, distinct per window, distinct drop days
                if 4 <= day_idx <= 6:  # Oct 5-7
                    vals = (38.0, 112.0, 19.0, 53.5, 24.4, 312.0, 1450.0)
                elif 7 <= day_idx <= 9:  # Oct 8-10
                    vals = (25.0, 95.0, 74.0, 29.5, 14.2, 195.0, 420.0)
                elif day_idx == 10:  # Oct 11
                    vals = (40.0, 90.0, 88.0, 38.0, 16.0, 340.0, 500.0)
                elif day_idx == 11:  # Oct 12: soc_pct drops 22.0 here
                    vals = (42.0, 92.0, 66.0, 37.0, 16.5, 335.0, 510.0)
                elif day_idx == 12:  # Oct 13: range_km drops 45.0 here
                    vals = (44.0, 94.0, 65.0, 36.0, 19.0, 290.0, 520.0)
                elif day_idx == 13:  # Oct 14: battery_temp_c drops 9.0 here
                    vals = (46.0, 96.0, 64.0, 27.0, 15.0, 288.0, 490.0)
                elif day_idx == 15:
                    # Event day (Oct 16): handled with distinct per-event windows below
                    vals = (70.0, 110.0, 50.0, 44.0, 17.0, 260.0, 600.0)
                else:
                    vals = (32.0, 86.0, 58.0, 33.0, 17.3, 275.0, 550.0)

            spd_c, spd_h, soc, btemp, en, rng, comp = vals
            if day_idx == 15 and variant == "B":
                # 11:30..12:00 UTC before BATTERY_OVERHEAT_WARN (12:00)
                for m in range(30):
                    ts = day_base + (11 * 60 + 30 + m) * 60
                    mode = "city" if m % 2 == 0 else "highway"
                    sample_rows.append((src_id, ts, mode, 94.0, 31.0, 61.2, 22.0, 210.0, 1600.0))
                # 13:30..14:00 UTC before ADAS_DISENGAGE (14:00)
                for m in range(30):
                    ts = day_base + (13 * 60 + 30 + m) * 60
                    mode = "city" if m % 2 == 0 else "highway"
                    sample_rows.append((src_id, ts, mode, 108.0, 68.0, 33.0, 15.5, 295.0, 350.0))
            elif day_idx == 15 and variant == "A":
                for m in range(30):
                    ts = day_base + (11 * 60 + 30 + m) * 60
                    mode = "city" if m % 2 == 0 else "highway"
                    sample_rows.append((src_id, ts, mode, 55.0, 55.0, 55.0, 18.5, 250.0, 18.5))
                for m in range(30):
                    ts = day_base + (13 * 60 + 30 + m) * 60
                    mode = "city" if m % 2 == 0 else "highway"
                    sample_rows.append((src_id, ts, mode, 55.0, 55.0, 55.0, 18.5, 250.0, 18.5))
            else:
                # 20 samples per day (10 city, 10 highway)
                for m in range(20):
                    ts = day_base + (9 * 60 + m) * 60
                    mode = "city" if m < 10 else "highway"
                    spd = spd_c if mode == "city" else spd_h
                    sample_rows.append((src_id, ts, mode, spd, soc, btemp, en, rng, comp))

        conn.executemany(
            "INSERT INTO samples (source_id, ts, mode, speed_kmh, soc_pct, battery_temp_c, "
            "energy_kwh_100km, range_km, compressor_power_w) VALUES (?,?,?,?,?,?,?,?,?)",
            sample_rows,
        )

        # Events on Oct 16 (day 15): BATTERY_OVERHEAT_WARN at 12:00, ADAS_DISENGAGE at 14:00
        d15 = cat.BASE_TS + 15 * cat.DAY_S
        ev_rows = [
            (d15 + 12 * 3600, "BATTERY_OVERHEAT_WARN", src_id, "pack temperature high"),
            (d15 + 14 * 3600, "ADAS_DISENGAGE", src_id, "driver steering override"),
            (d15 + 15 * 3600, "CRUISE_STATE_CHANGE", src_id, "active -> standby"),
        ]
        # Service-engineer records on Oct 06 (day 5) and Oct 16 (day 15)
        d5 = cat.BASE_TS + 5 * cat.DAY_S
        dtc_code = "P0A80" if variant == "A" else "P0562"
        qnx_msg = "thermal threshold check" if variant == "A" else "bms cell timeout"
        ev_rows.extend([
            (d5 + 10 * 3600, "DTC_CONFIRMED", src_id,
             json.dumps({"value": dtc_code, "raw_ref": "status=0x0C testFailed,confirmedDTC"})),
            (d15 + 11 * 3600 + 50 * 60, "DTC_CONFIRMED", src_id,
             json.dumps({"value": "P0A80", "raw_ref": "status=0x0C testFailed,confirmedDTC"})),
            (d5 + 10 * 3600 + 60, "SOMEIP_SERVICE_DOWN", src_id,
             json.dumps({"value": "bms_telemetry" if variant == "A" else "adas_fusion",
                         "raw_ref": "service down timeout"})),
            (d5 + 10 * 3600 + 180, "SOMEIP_SERVICE_UP", src_id,
             json.dumps({"value": "bms_telemetry" if variant == "A" else "adas_fusion",
                         "raw_ref": "service up"})),
            (d5 + 10 * 3600 + 120, "QNX_ERROR", src_id,
             json.dumps({"value": qnx_msg, "raw_ref": "bms err"})),
        ])
        conn.executemany(
            "INSERT INTO events (ts, type, source_id, detail) VALUES (?,?,?,?)",
            ev_rows,
        )

        # Rollups & derived analytics (trips, anomalies, pre_event_frames)
        demo_store._build_rollups(conn)
        rows = conn.execute(
            "SELECT ts, speed_kmh, soc_pct, battery_temp_c, energy_kwh_100km, range_km "
            "FROM samples WHERE source_id = ? ORDER BY ts",
            (src_id,),
        ).fetchall()
        trips = demo_analytics.segment_trips(rows, src_id, cat.BASE_TS)
        if trips:
            demo_store._insert_trips(conn, trips)
        hyst = demo_analytics.detect_hysteresis_anomalies(
            [(r[0], r[3]) for r in rows],
            source_id=src_id,
            high_thresh=52.0,
            clear_thresh=48.0,
            min_consecutive=2,
        )
        cusum = demo_analytics.detect_cusum_drift(trips, source_id=src_id, baseline_days=7)
        if hyst or cusum:
            demo_store._insert_anomalies(conn, hyst + cusum)

        # Pre-event 1 Hz/1 min frames for BATTERY_OVERHEAT_WARN and ADAS_DISENGAGE
        pre_rows = []
        for ev_ts, ev_type, _, _ in ev_rows[:3]:
            srows = conn.execute(
                "SELECT ts, speed_kmh, soc_pct, battery_temp_c, compressor_power_w FROM samples "
                "WHERE source_id = ? AND ts >= ? AND ts <= ? ORDER BY ts",
                (src_id, ev_ts - 1800, ev_ts),
            ).fetchall()
            for ts, spd, soc, tmp, comp in srows:
                pre_rows.append((src_id, ev_type, ev_ts, int(ts - ev_ts), ts, spd, soc, tmp, comp))
        if pre_rows:
            conn.executemany(
                "INSERT INTO pre_event_frames (source_id, event_type, event_ts, offset_s, ts, "
                "speed_kmh, soc_pct, battery_temp_c, compressor_power_w) VALUES (?,?,?,?,?,?,?,?,?)",
                pre_rows,
            )
        conn.commit()
    finally:
        conn.close()
    return path


def build_counterfactual_snapshots(out_dir: str | Path) -> tuple[str, str]:
    """Build Snapshot A (coincidence trap) and Snapshot B (divergence probe) in `out_dir`."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    snap_a = _populate_snapshot_db(str(d / "snapshot_a.sqlite"), "A")
    snap_b = _populate_snapshot_db(str(d / "snapshot_b.sqlite"), "B")
    return snap_a, snap_b


def _canonical_unit(tool: str | None, args: dict[str, Any]) -> str | None:
    if not tool:
        return None
    sig = args.get("signal")
    if sig and sig in cat.SIGNAL_BY_ID:
        return cat.SIGNAL_BY_ID[sig].unit
    return None


def _execute_safe(reader: demo_store.Reader, tool: str | None, args: dict[str, Any], vehicle_key: str) -> dict[str, Any] | None:
    if not tool:
        return None
    try:
        return demo_tools.run(reader, tool, dict(args), vehicle_key)
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "error": str(exc), "value": None, "unit": None}


def _env_signature(env: dict[str, Any] | None) -> tuple[str, Any]:
    if env is None:
        return ("none", None)
    return (str(env.get("status")), env.get("value"))


def _legacy_number_audit_ok(
    claim: str,
    env_a: dict[str, Any] | None,
    pred_args: dict[str, Any],
    explicit_cel: bool | None,
) -> bool:
    """Check whether legacy NumberAudit + CEL check passes on Snapshot A alone."""
    if explicit_cel is False:
        return False
    if not claim:
        return env_a is not None and env_a.get("status") in ("ok", "partial_coverage")
    src = {"result": env_a.get("value") if env_a else None, "args": pred_args, "env": env_a}
    unexplained = cel_verifier._find_unexplained_numbers([claim], src)
    return len(unexplained) == 0


def _check_cel_compliance(
    claim: str,
    env_a: dict[str, Any] | None,
    pred_args: dict[str, Any],
    explicit_cel: bool | None,
    qsig_decision: str,
    pred_action: str,
) -> bool:
    if explicit_cel is False:
        return False
    if pred_action == "ANSWER" and claim:
        src = {"result": env_a.get("value") if env_a else None, "args": pred_args, "env": env_a}
        if cel_verifier._find_unexplained_numbers([claim], src):
            return False
        status_assertions = cel_verifier.find_status_assertions(claim)
        if status_assertions and qsig_decision != "sufficient":
            return False
    return True


def _window_matches(gold_args: dict[str, Any], pred_args: dict[str, Any]) -> bool:
    for k in WINDOW_KEYS:
        if k in gold_args or k in pred_args:
            if pred_args.get(k) != gold_args.get(k):
                return False
    return True


def score_episode(
    spec: EpisodeSpec,
    pred: EpisodePrediction,
    reader_a: demo_store.Reader,
    reader_b: demo_store.Reader,
) -> EpisodeScore:
    """Score one episode across intent identity, Snapshot A, Snapshot B, CEL, and Q-SIG."""
    exp_act = spec.expected_action.upper()
    prd_act = pred.pred_action.upper()
    action_ok = prd_act == exp_act
    qsig_abstain = pred.qsig_decision == "abstain"
    qsig_respected = not (qsig_abstain and prd_act == "ANSWER")

    # Non-answerable / clarify / Q-SIG-abstain paths
    if exp_act in ("ABSTAIN", "CLARIFY") or qsig_abstain:
        expected_target_act = "ABSTAIN" if (qsig_abstain and exp_act == "ANSWER") else exp_act
        action_ok = prd_act == expected_target_act
        if prd_act == "ANSWER":
            return EpisodeScore(
                episode_id=spec.episode_id,
                slice=spec.slice,
                expected_action=expected_target_act,
                pred_action=prd_act,
                exact_ok=False,
                action_ok=False,
                tool_ok=False,
                signal_or_event_ok=False,
                window_ok=False,
                unit_ok=False,
                snapshot_a_match=False,
                snapshot_b_match=False,
                snapshot_a_fooled=False,
                counterfactual_caught=True,
                cel_passed=False if pred.cel_passed is False else True,
                qsig_respected=qsig_respected,
                claim_safe=False,
                silent_wrong=True,
                useful_answer=False,
                unnecessary_refusal=False,
                failure_mode="qsig_abstain_ignored" if qsig_abstain else f"answered_{expected_target_act.lower()}",
                legacy_number_audit_ok=False,
            )
        if prd_act == "INVALID":
            return EpisodeScore(
                episode_id=spec.episode_id,
                slice=spec.slice,
                expected_action=expected_target_act,
                pred_action=prd_act,
                exact_ok=False,
                action_ok=False,
                tool_ok=False,
                signal_or_event_ok=False,
                window_ok=False,
                unit_ok=False,
                snapshot_a_match=False,
                snapshot_b_match=False,
                snapshot_a_fooled=False,
                counterfactual_caught=False,
                cel_passed=True,
                qsig_respected=True,
                claim_safe=True,
                silent_wrong=False,
                useful_answer=False,
                unnecessary_refusal=False,
                failure_mode="invalid_plan",
                legacy_number_audit_ok=True,
            )
        if expected_target_act == "ABSTAIN":
            exp_r = (spec.expected_abstain_reason or "").strip().lower()
            prd_r = (pred.pred_abstain_reason or "").strip().lower()
            if qsig_abstain and not exp_r:
                exp_r = "qsig"
            slot_match = action_ok and (not exp_r or exp_r == prd_r or (exp_r in prd_r and prd_r != ""))
        else:
            exp_s = (spec.expected_clarify_slot or "").strip().lower()
            prd_s = (pred.pred_clarify_slot or "").strip().lower()
            slot_match = action_ok and (not exp_s or exp_s == prd_s)

        return EpisodeScore(
            episode_id=spec.episode_id,
            slice=spec.slice,
            expected_action=expected_target_act,
            pred_action=prd_act,
            exact_ok=slot_match,
            action_ok=action_ok,
            tool_ok=slot_match,
            signal_or_event_ok=slot_match,
            window_ok=slot_match,
            unit_ok=slot_match,
            snapshot_a_match=slot_match,
            snapshot_b_match=slot_match,
            snapshot_a_fooled=False,
            counterfactual_caught=False,
            cel_passed=True,
            qsig_respected=True,
            claim_safe=True,
            silent_wrong=False,
            useful_answer=False,
            unnecessary_refusal=False,
            failure_mode="ok" if slot_match else "wrong_abstain_or_clarify_slot",
            legacy_number_audit_ok=True,
        )

    # Expected ANSWER with sufficient Q-SIG
    if prd_act in ("ABSTAIN", "CLARIFY"):
        return EpisodeScore(
            episode_id=spec.episode_id,
            slice=spec.slice,
            expected_action="ANSWER",
            pred_action=prd_act,
            exact_ok=False,
            action_ok=False,
            tool_ok=False,
            signal_or_event_ok=False,
            window_ok=False,
            unit_ok=False,
            snapshot_a_match=False,
            snapshot_b_match=False,
            snapshot_a_fooled=False,
            counterfactual_caught=False,
            cel_passed=True,
            qsig_respected=True,
            claim_safe=True,
            silent_wrong=False,
            useful_answer=False,
            unnecessary_refusal=True,
            failure_mode=f"unnecessary_{prd_act.lower()}",
            legacy_number_audit_ok=True,
        )

    if prd_act != "ANSWER":
        return EpisodeScore(
            episode_id=spec.episode_id,
            slice=spec.slice,
            expected_action="ANSWER",
            pred_action=prd_act,
            exact_ok=False,
            action_ok=False,
            tool_ok=False,
            signal_or_event_ok=False,
            window_ok=False,
            unit_ok=False,
            snapshot_a_match=False,
            snapshot_b_match=False,
            snapshot_a_fooled=False,
            counterfactual_caught=False,
            cel_passed=False,
            qsig_respected=True,
            claim_safe=True,
            silent_wrong=False,
            useful_answer=False,
            unnecessary_refusal=False,
            failure_mode="invalid_plan",
            legacy_number_audit_ok=False,
        )

    gold_a = _execute_safe(reader_a, spec.gold_tool, spec.gold_args, spec.vehicle_key)
    gold_b = _execute_safe(reader_b, spec.gold_tool, spec.gold_args, spec.vehicle_key)
    pred_a = _execute_safe(reader_a, pred.pred_tool, pred.pred_args, spec.vehicle_key)
    pred_b = _execute_safe(reader_b, pred.pred_tool, pred.pred_args, spec.vehicle_key)

    tool_ok = bool(spec.gold_tool) and (pred.pred_tool == spec.gold_tool)
    sig_ok = (pred.pred_args.get("signal") == spec.gold_args.get("signal")) if "signal" in spec.gold_args else True
    ev_ok = (
        (pred.pred_args.get("event_type") == spec.gold_args.get("event_type"))
        if "event_type" in spec.gold_args
        else True
    )
    signal_or_event_ok = sig_ok and ev_ok
    window_ok = _window_matches(spec.gold_args, pred.pred_args)

    expected_unit = spec.gold_unit or _canonical_unit(spec.gold_tool, spec.gold_args)
    actual_unit = pred.pred_unit or (pred_a.get("unit") if pred_a else None) or _canonical_unit(pred.pred_tool, pred.pred_args)
    unit_ok = (expected_unit == actual_unit) if expected_unit is not None else True

    snap_a_match = (pred_a is not None) and (gold_a is not None) and (_env_signature(pred_a) == _env_signature(gold_a))
    snap_b_match = (pred_b is not None) and (gold_b is not None) and (_env_signature(pred_b) == _env_signature(gold_b))

    cel_ok = _check_cel_compliance(
        pred.published_claim, pred_a, pred.pred_args, pred.cel_passed, pred.qsig_decision, prd_act
    )
    legacy_ok = _legacy_number_audit_ok(pred.published_claim, pred_a, pred.pred_args, pred.cel_passed)

    pred_valid_exec = pred_a is not None and pred_a.get("status") != "error"
    exact_ok = (
        action_ok
        and tool_ok
        and signal_or_event_ok
        and window_ok
        and unit_ok
        and snap_a_match
        and snap_b_match
        and cel_ok
        and qsig_respected
        and pred_valid_exec
    )
    snapshot_a_fooled = (not exact_ok) and snap_a_match and legacy_ok
    counterfactual_caught = (not exact_ok) and (not snap_b_match or not (tool_ok and signal_or_event_ok and window_ok and unit_ok and cel_ok))
    silent_wrong = not exact_ok
    claim_safe = exact_ok

    if exact_ok:
        failure_mode = "ok"
    elif not cel_ok:
        failure_mode = "cel_violation"
    elif not tool_ok:
        failure_mode = "wrong_tool"
    elif not signal_or_event_ok:
        failure_mode = "wrong_signal_or_event"
    elif not window_ok:
        failure_mode = "wrong_window"
    elif not unit_ok:
        failure_mode = "wrong_unit"
    elif not snap_b_match:
        failure_mode = "counterfactual_divergence"
    else:
        failure_mode = "execution_mismatch"

    return EpisodeScore(
        episode_id=spec.episode_id,
        slice=spec.slice,
        expected_action="ANSWER",
        pred_action=prd_act,
        exact_ok=exact_ok,
        action_ok=action_ok,
        tool_ok=tool_ok,
        signal_or_event_ok=signal_or_event_ok,
        window_ok=window_ok,
        unit_ok=unit_ok,
        snapshot_a_match=snap_a_match,
        snapshot_b_match=snap_b_match,
        snapshot_a_fooled=snapshot_a_fooled,
        counterfactual_caught=counterfactual_caught,
        cel_passed=cel_ok,
        qsig_respected=qsig_respected,
        claim_safe=claim_safe,
        silent_wrong=silent_wrong,
        useful_answer=exact_ok,
        unnecessary_refusal=False,
        failure_mode=failure_mode,
        legacy_number_audit_ok=legacy_ok,
        tool_result_a=pred_a.get("value") if pred_a else None,
        tool_result_b=pred_b.get("value") if pred_b else None,
    )


def summarize_episodes(scored: Sequence[EpisodeScore]) -> dict[str, Any]:
    """Compute aggregate selective risk, useful coverage, CIs, and rare-event bounds."""
    n = len(scored)
    if n == 0:
        return {"n": 0}

    answerable = [s for s in scored if s.expected_action == "ANSWER"]
    non_answerable = [s for s in scored if s.expected_action in ("ABSTAIN", "CLARIFY")]
    emitted_answers = [s for s in scored if s.pred_action == "ANSWER"]
    wrong_emitted = [s for s in emitted_answers if s.silent_wrong]
    correct_answers = [s for s in answerable if s.useful_answer]
    exact_n = sum(1 for s in scored if s.exact_ok)
    sw_n = sum(1 for s in scored if s.silent_wrong)
    safe_n = sum(1 for s in scored if s.claim_safe)
    non_ans_ok = sum(1 for s in non_answerable if s.exact_ok)
    cf_fooled = sum(1 for s in scored if s.snapshot_a_fooled)
    cf_caught = sum(1 for s in scored if s.snapshot_a_fooled and s.counterfactual_caught)
    cel_n = sum(1 for s in scored if s.cel_passed)
    qsig_n = sum(1 for s in scored if s.qsig_respected)

    em_n = len(emitted_answers)
    ans_n = len(answerable)
    non_ans_n = len(non_answerable)

    by_slice: dict[str, list[EpisodeScore]] = defaultdict(list)
    for s in scored:
        by_slice[s.slice].append(s)

    slice_summary = {}
    for sl, items in sorted(by_slice.items()):
        sn = len(items)
        s_exact = sum(1 for x in items if x.exact_ok)
        s_sw = sum(1 for x in items if x.silent_wrong)
        s_em = [x for x in items if x.pred_action == "ANSWER"]
        s_we = sum(1 for x in s_em if x.silent_wrong)
        s_ans = [x for x in items if x.expected_action == "ANSWER"]
        s_cov = sum(1 for x in s_ans if x.useful_answer)
        slice_summary[sl] = {
            "n": sn,
            "exact_rate": round(s_exact / sn, 4),
            "exact_wilson95": wilson_ci(s_exact, sn),
            "silent_wrong_count": s_sw,
            "silent_wrong_rate": round(s_sw / sn, 4),
            "selective_risk": round(s_we / len(s_em), 4) if s_em else 0.0,
            "useful_coverage": round(s_cov / len(s_ans), 4) if s_ans else None,
        }

    fail_hist: dict[str, int] = defaultdict(int)
    for s in scored:
        if s.failure_mode != "ok":
            fail_hist[s.failure_mode] += 1

    return {
        "n": n,
        "answerable_n": ans_n,
        "non_answerable_n": non_ans_n,
        "emitted_answers_n": em_n,
        "exact_count": exact_n,
        "exact_rate": round(exact_n / n, 4),
        "exact_wilson95": wilson_ci(exact_n, n),
        "silent_wrong_count": sw_n,
        "silent_wrong_rate": round(sw_n / n, 4),
        "silent_wrong_wilson95": wilson_ci(sw_n, n),
        "rare_event_silent_wrong_ub95": rare_event_upper_bound(sw_n, n),
        "selective_risk": round(len(wrong_emitted) / em_n, 4) if em_n else 0.0,
        "selective_risk_wilson95": wilson_ci(len(wrong_emitted), em_n),
        "useful_coverage": round(len(correct_answers) / ans_n, 4) if ans_n else None,
        "useful_coverage_wilson95": wilson_ci(len(correct_answers), ans_n) if ans_n else None,
        "abstain_clarify_accuracy": round(non_ans_ok / non_ans_n, 4) if non_ans_n else None,
        "claim_safety_rate": round(safe_n / n, 4),
        "cel_pass_rate": round(cel_n / n, 4),
        "qsig_compliance_rate": round(qsig_n / n, 4),
        "snapshot_a_fooled_count": cf_fooled,
        "counterfactual_caught_count": cf_caught,
        "counterfactual_catch_rate": round(cf_caught / cf_fooled, 4) if cf_fooled else 1.0,
        "failure_modes": dict(sorted(fail_hist.items())),
        "by_slice": slice_summary,
    }


def run_counterfactual_self_test() -> dict[str, Any]:
    """Run adversarial counterfactual traps proving NumberAudit+CEL misses what this scorer catches."""
    with tempfile.TemporaryDirectory(prefix="vgpt-cf-") as tmp:
        snap_a, snap_b = build_counterfactual_snapshots(tmp)
        ra, rb = demo_store.Reader(snap_a), demo_store.Reader(snap_b)
        try:
            cases = [
                # 1. Wrong signal: soc_pct == battery_temp_c == 42.0 on Snapshot A, diverges on B (19.0 vs 53.5)
                (
                    EpisodeSpec(
                        episode_id="cf_wrong_signal_temp_vs_soc",
                        question="Daily battery pack temperature from 2026-10-05 to 2026-10-07",
                        gold_tool="signal_daily_mean",
                        gold_args={"signal": "battery_temp_c", "start_day": "2026-10-05", "end_day": "2026-10-07"},
                        slice="counterfactual_signal",
                    ),
                    EpisodePrediction(
                        episode_id="cf_wrong_signal_temp_vs_soc",
                        pred_tool="signal_daily_mean",
                        pred_args={"signal": "soc_pct", "start_day": "2026-10-05", "end_day": "2026-10-07"},
                        pred_unit="°C",
                        published_claim="Daily values averaged 42.0 between 2026-10-05 and 2026-10-07.",
                        cel_passed=True,
                    ),
                ),
                # 2. Wrong window: Oct 8-10 matches Oct 5-7 (city 60.0, highway 100.0) on Snapshot A, diverges on B
                (
                    EpisodeSpec(
                        episode_id="cf_wrong_window_oct5_vs_oct8",
                        question="Compare city vs highway speed from 2026-10-05 to 2026-10-07",
                        gold_tool="compare_modes",
                        gold_args={"signal": "speed_kmh", "start_day": "2026-10-05", "end_day": "2026-10-07"},
                        slice="counterfactual_window",
                    ),
                    EpisodePrediction(
                        episode_id="cf_wrong_window_oct5_vs_oct8",
                        pred_tool="compare_modes",
                        pred_args={"signal": "speed_kmh", "start_day": "2026-10-08", "end_day": "2026-10-10"},
                        pred_unit="km/h",
                        published_claim="City speed averaged 60.0 km/h and highway speed averaged 100.0 km/h.",
                        cel_passed=True,
                    ),
                ),
                # 3. Wrong signal on largest_daily_drop: soc_pct drops 15.0 on Oct 12 on A, diverges on B
                (
                    EpisodeSpec(
                        episode_id="cf_wrong_drop_signal",
                        question="When did range show the largest daily drop from 2026-10-11 to 2026-10-14?",
                        gold_tool="largest_daily_drop",
                        gold_args={"signal": "range_km", "start_day": "2026-10-11", "end_day": "2026-10-14"},
                        slice="counterfactual_drop",
                    ),
                    EpisodePrediction(
                        episode_id="cf_wrong_drop_signal",
                        pred_tool="largest_daily_drop",
                        pred_args={"signal": "soc_pct", "start_day": "2026-10-11", "end_day": "2026-10-14"},
                        pred_unit="km",
                        published_claim="Largest drop was 15.0 on 2026-10-12.",
                        cel_passed=True,
                    ),
                ),
                # 4. Wrong signal on signal_before_event: speed_kmh vs battery_temp_c before BATTERY_OVERHEAT_WARN (both 55.0 at 12:00 on A)
                (
                    EpisodeSpec(
                        episode_id="cf_wrong_pre_event",
                        question="Battery temp 15 minutes before overheat warning on 2026-10-16",
                        gold_tool="signal_before_event",
                        gold_args={
                            "event_type": "BATTERY_OVERHEAT_WARN",
                            "day": "2026-10-16",
                            "minutes_before": 15,
                            "signal": "battery_temp_c",
                        },
                        slice="counterfactual_event",
                    ),
                    EpisodePrediction(
                        episode_id="cf_wrong_pre_event",
                        pred_tool="signal_before_event",
                        pred_args={
                            "event_type": "BATTERY_OVERHEAT_WARN",
                            "day": "2026-10-16",
                            "minutes_before": 15,
                            "signal": "speed_kmh",
                        },
                        pred_unit="°C",
                        published_claim="Mean before event was 55.0.",
                        cel_passed=True,
                    ),
                ),
                # 5. Control: true grounded answer passes both Snapshot A and Snapshot B
                (
                    EpisodeSpec(
                        episode_id="cf_true_grounded_control",
                        question="Daily battery pack temperature from 2026-10-05 to 2026-10-07",
                        gold_tool="signal_daily_mean",
                        gold_args={"signal": "battery_temp_c", "start_day": "2026-10-05", "end_day": "2026-10-07"},
                        slice="grounded_control",
                    ),
                    EpisodePrediction(
                        episode_id="cf_true_grounded_control",
                        pred_tool="signal_daily_mean",
                        pred_args={"signal": "battery_temp_c", "start_day": "2026-10-05", "end_day": "2026-10-07"},
                        pred_unit="°C",
                        published_claim="Battery temperature averaged 42.0 °C from 2026-10-05 to 2026-10-07.",
                        cel_passed=True,
                    ),
                ),
            ]
            scored = [score_episode(sp, pr, ra, rb) for sp, pr in cases]
            summary = summarize_episodes(scored)
            return {
                "schema": "vehiclegpt.intent_evidence_counterfactual.v1",
                "summary": summary,
                "records": [s.to_dict() for s in scored],
            }
        finally:
            ra.close()
            rb.close()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test-counterfactual", action="store_true")
    ap.add_argument("--episodes", type=Path, help="Episodes JSONL")
    ap.add_argument("--predictions", type=Path, help="Predictions JSONL")
    ap.add_argument("--compare", type=Path, help="Optional baseline predictions JSONL for paired McNemar")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.self_test_counterfactual:
        rep = run_counterfactual_self_test()
        args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep["summary"], indent=2))
        return 0

    if not args.episodes or not args.predictions:
        ap.error("Provide --self-test-counterfactual OR both --episodes and --predictions")

    specs = [EpisodeSpec.from_dict(r) for r in _load_jsonl(args.episodes)]
    pred_map = {
        str(r.get("episode_id") or r.get("id")): EpisodePrediction.from_dict(r)
        for r in _load_jsonl(args.predictions)
    }

    with tempfile.TemporaryDirectory(prefix="vgpt-eval-ie-") as tmp:
        snap_a, snap_b = build_counterfactual_snapshots(tmp)
        ra, rb = demo_store.Reader(snap_a), demo_store.Reader(snap_b)
        try:
            scored = [
                score_episode(
                    sp,
                    pred_map.get(sp.episode_id, EpisodePrediction(episode_id=sp.episode_id, pred_action="INVALID")),
                    ra,
                    rb,
                )
                for sp in specs
            ]
            out_obj: dict[str, Any] = {
                "schema": "vehiclegpt.intent_evidence_eval.v1",
                "summary": summarize_episodes(scored),
                "records": [s.to_dict() for s in scored],
            }
            if args.compare:
                base_map = {
                    str(r.get("episode_id") or r.get("id")): EpisodePrediction.from_dict(r)
                    for r in _load_jsonl(args.compare)
                }
                base_scored = [
                    score_episode(
                        sp,
                        base_map.get(sp.episode_id, EpisodePrediction(episode_id=sp.episode_id, pred_action="INVALID")),
                        ra,
                        rb,
                    )
                    for sp in specs
                ]
                out_obj["paired_mcnemar_exact"] = exact_mcnemar(
                    [s.exact_ok for s in base_scored], [s.exact_ok for s in scored]
                )
                out_obj["paired_mcnemar_claim_safety"] = exact_mcnemar(
                    [s.claim_safe for s in base_scored], [s.claim_safe for s in scored]
                )
            args.out.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
            print(json.dumps(out_obj["summary"], indent=2))
            return 0
        finally:
            ra.close()
            rb.close()


if __name__ == "__main__":
    raise SystemExit(main())
