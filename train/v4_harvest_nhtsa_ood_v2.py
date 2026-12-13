#!/usr/bin/env python3
"""US NHTSA ODI EV OOD v2 Benchmark + Disjoint Narrative/Temporal Training Pack (`v4.1`).

Fixes all 3 structural bugs identified in NHTSA v1 (`bench/audit_nhtsa_55pct.py`):
  1. Valid `fast_call` tool names only (e.g., `signal_daily_mean`, never `daily_summary`).
  2. Exact `fast_call` arg keys (`start_day` / `end_day` via `fc.parse_fast_call`).
  3. Grounded dates strictly inside Snapshot A/B retention (`2026-10-01..2026-10-21`),
     while historical complaint dates are routed to `ABSTAIN outside_retention`, and
     `clarify_nodate` / `temporal_distractor_clarify` excerpts are strictly verified
     date-free (`normalise(snip).dates == []`).

Enforces disjoint OEMs and ODI numbers across:
  - `EVAL_V2_TARGETS` (Rivian R1S, Kia EV6, VW ID.4, Nissan Ariya -> N=160 blind eval)
  - `TRAIN_NARRATIVE_TARGETS` (Hyundai Ioniq 5, Tesla Model 3, Chevy Bolt EUV/EV, Ford Mach-E -> N=480 train)
  - `results/v4_prod/nhtsa_ev_ood_prompts.jsonl` (v1 ODIs strictly excluded)

Requires 100% `RewardOracle` exactness and 0/0/0/0 `audit_overlap` leakage before writing outputs.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.eval_intent_evidence import EpisodeSpec  # noqa: E402
from demo.agent import fast_call as fc  # noqa: E402
from demo.agent import normalise as norm_mod  # noqa: E402
from train.v4_custodian_audit import audit_overlap  # noqa: E402
from train.v4_harvest_nhtsa_ood import (  # noqa: E402
    _excerpt,
    _to_iso_date,
    fetch_nhtsa_complaints,
    scrub_complaint_text,
)
from train.v4_reward_oracle import REF_DAY, RewardOracle  # noqa: E402

EVAL_V2_TARGETS: tuple[tuple[int, str, str], ...] = (
    (2023, "rivian", "R1S"),
    (2023, "kia", "EV6"),
    (2023, "volkswagen", "ID.4"),
    (2023, "nissan", "ARIYA"),
)

TRAIN_NARRATIVE_TARGETS: tuple[tuple[int, str, str], ...] = (
    (2023, "hyundai", "IONIQ 5"),
    (2023, "tesla", "MODEL 3"),
    (2023, "chevrolet", "BOLT EUV"),
    (2022, "ford", "MUSTANG MACH-E"),
    (2022, "chevrolet", "BOLT EV"),
)

RETENTION_MIN_DAY = "2026-10-01"
RETENTION_MAX_DAY = "2026-10-21"
GROUNDED_DAYS: tuple[str, ...] = (
    "2026-10-03",
    "2026-10-05",
    "2026-10-07",
    "2026-10-09",
    "2026-10-11",
    "2026-10-12",
    "2026-10-14",
    "2026-10-16",
    "2026-10-18",
    "2026-10-20",
)

GROUNDED_EVAL_SPECS: tuple[tuple[str, str], ...] = (
    ("signal_daily_mean battery_temp_c", "check battery temperature values on {day}"),
    ("signal_daily_mean soc_pct", "get state of charge readings on {day}"),
    ("largest_daily_drop range_km", "find the biggest range drop between {day} and {end_day}"),
    ("list_dtcs", "pull any stored fault codes on {day}"),
    ("find_events ADAS_DISENGAGE", "check driver takeover alerts on {day}"),
    ("find_events BATTERY_OVERHEAT_WARN", "verify any thermal warning events on {day}"),
    ("explain_change range_km", "explain why estimated range fell on {day}"),
    ("compare_modes energy_kwh_100km", "compare city vs highway energy on {day}"),
    ("trip_summary", "summarize logged driving trips on {day}"),
    ("list_anomalies", "inspect threshold or drift anomalies on {day}"),
)

GROUNDED_TRAIN_SPECS: tuple[tuple[str, str], ...] = (
    ("signal_daily_mean speed_kmh", "report speed averages during {day}..{end_day}"),
    ("signal_daily_mean energy_kwh_100km", "compute energy usage per 100 km for {day}"),
    ("signal_daily_mean compressor_power_w", "read A/C compressor load on {day}"),
    ("signal_daily_mean range_km", "inspect daily range values from {day} to {end_day}"),
    ("largest_daily_drop soc_pct", "spot sharpest SoC decline between {day} and {end_day}"),
    ("largest_daily_drop battery_temp_c", "identify peak pack temp drop during {day}..{end_day}"),
    ("compare_modes speed_kmh", "contrast urban against freeway speed on {day}"),
    ("explain_change energy_kwh_100km", "break down efficiency change on {day}"),
    ("find_events CRUISE_STATE_CHANGE", "list cruise mode transitions on {day}"),
    ("pre_event_replay BATTERY_OVERHEAT_WARN", "replay 60 seconds prior to overheat alert on {day}"),
    ("signal_before_event ADAS_DISENGAGE speed_kmh", "check speed 10 minutes before ADAS override on {day}"),
    ("service_availability", "check SOME/IP service outages logged on {day}"),
    ("system_log_errors", "count QNX subsystem errors on {day}"),
    ("list_dtcs", "read confirmed DTC entries for {day}"),
    ("trip_summary", "classify urban and highway segments on {day}"),
    ("list_anomalies", "check CUSUM drift flags on {day}"),
)

_YEAR_OR_REL_DATE_RE = re.compile(
    r"\b(?:20\d{2}|yesterday|today|tomorrow|aaj|kal|last\s+(?:week|month|year)|next\s+(?:week|month))\b",
    re.I,
)
_EXPLICIT_DATE_MASK_RE = re.compile(
    r"\b(?:" + norm_mod.MONTH_RE + r"\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?" + norm_mod.MONTH_RE + r"\.?(?:,?\s+\d{4})?"
    r"|\d{1,2}[/.-]\d{1,2}(?:[/.-]\d{2,4})?|\d{4}-\d{1,2}-\d{1,2}|20\d{2})\b",
    re.I,
)


def is_clean_date_and_unit_free(text: str) -> bool:
    """Return True iff `normalise()` detects zero dates, zero unit conversions, and zero date/unit triggers."""
    if not text:
        return False
    if _YEAR_OR_REL_DATE_RE.search(text):
        return False
    if norm_mod.LEFTOVER_DATE_RE.search(text):
        return False
    if norm_mod.UNSUPPORTED_UNIT_RE.search(text) or norm_mod.IMPERIAL_RE.search(text) or norm_mod.FAHRENHEIT_RE.search(text):
        return False
    nq = norm_mod.normalise(text, reference=REF_DAY)
    return len(nq.dates) == 0 and nq.refusal is None and len(nq.units) == 0


def _sanitize_excerpt_date_unit_free(text: str, max_chars: int = 125) -> str | None:
    """Mask explicit date/year/unit phrases when a vehicle needs more clean excerpts."""
    s = _EXPLICIT_DATE_MASK_RE.sub("a recent day", text)
    s = _YEAR_OR_REL_DATE_RE.sub("earlier", s)
    s = norm_mod.UNSUPPORTED_UNIT_RE.sub("units", s)
    s = norm_mod.IMPERIAL_RE.sub("distance", s)
    s = norm_mod.FAHRENHEIT_RE.sub("degrees", s)
    s = re.sub(r"\s+", " ", s).strip()
    snip = _excerpt(s, max_chars)
    return snip if is_clean_date_and_unit_free(snip) else None


def _in_retention(iso_day: str | None) -> bool:
    return bool(iso_day and RETENTION_MIN_DAY <= iso_day <= RETENTION_MAX_DAY)


def _prepare_usable_records(
    records_by_vehicle: dict[tuple[int, str, str], list[dict[str, Any]]],
    excluded_odi: set[str],
) -> dict[tuple[int, str, str], list[dict[str, Any]]]:
    """Scrub, deduplicate, and annotate records per vehicle while honoring `excluded_odi`."""
    seen = set(excluded_odi)
    out: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
    for key, recs in records_by_vehicle.items():
        items: list[dict[str, Any]] = []
        for r in recs:
            odi = str(r.get("odiNumber") or "").strip()
            if not odi or odi in seen:
                continue
            raw_sum = str(r.get("summary") or "").strip()
            if len(raw_sum) < 40:
                continue
            scrubbed, counts = scrub_complaint_text(raw_sum)
            snip = _excerpt(scrubbed, 125)
            clean_snip = snip if is_clean_date_and_unit_free(snip) else None
            sanitized_snip = clean_snip or _sanitize_excerpt_date_unit_free(scrubbed, 125)
            seen.add(odi)
            items.append({
                "odi": odi,
                "vehicle": f"{key[0]} {key[1].upper()} {key[2].upper()}",
                "vkey": f"{key[0]}_{key[1]}_{key[2]}".replace(" ", "_").replace(".", ""),
                "components": str(r.get("components") or "VEHICLE SYSTEM"),
                "iso_date": _to_iso_date(r.get("dateOfIncident")),
                "raw_snip": snip,
                "clean_snip": clean_snip,
                "sanitized_snip": sanitized_snip,
                "sha16": hashlib.sha256(scrubbed.encode("utf-8")).hexdigest()[:16],
                "pii_counts": counts,
            })
        out[key] = items
    return out


def _pop_record(
    pool: list[dict[str, Any]],
    *,
    require_clean_native: bool = False,
    require_sanitized: bool = False,
    require_hist_date: bool = False,
) -> dict[str, Any] | None:
    for idx, item in enumerate(pool):
        if require_hist_date:
            iso = item["iso_date"]
            if not iso or _in_retention(iso):
                continue
        if require_clean_native and not item["clean_snip"]:
            continue
        if require_sanitized and not item["sanitized_snip"]:
            continue
        return pool.pop(idx)
    return None


def _make_fast_row(
    *,
    ep_id: str,
    family_id: str,
    split: str,
    slice_name: str,
    question: str,
    target: str,
    expected_action: str,
    abstain_reason: str | None,
    clarify_slot: str | None,
    item: dict[str, Any],
    variant: str,
    gold_tool: str | None = None,
    gold_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": ep_id,
        "episode_id": ep_id,
        "family_id": family_id,
        "fixture_id": "nhtsa_odi_v2",
        "split": split,
        "teacher": "nhtsa_odi_real_ev",
        "slice": slice_name,
        "variant": variant,
        "expected_action": expected_action,
        "tool": gold_tool,
        "gold_tool": gold_tool,
        "gold_args": dict(gold_args or {}),
        "expected_abstain_reason": abstain_reason,
        "expected_clarify_slot": clarify_slot,
        "question": question,
        "question_norm": question,
        "messages": fc.build_fast_messages(question),
        "target": target,
        "call_text": f"CALL {json.dumps({'tool': gold_tool, 'args': dict(gold_args or {})}, separators=(',', ':'))}" if gold_tool else target,
        "vehicle": item["vehicle"],
        "odi_number": item["odi"],
        "components": item["components"],
        "source_sha256": item["sha16"],
    }


def _build_grounded_args(target: str, question: str) -> tuple[str, dict[str, Any]]:
    nq = norm_mod.normalise(question, reference=REF_DAY)
    tool, args, _ = fc.parse_fast_call(target, nq.dates, nq.text)
    return tool, args


def build_v2_episodes_from_records(
    records_by_vehicle: dict[tuple[int, str, str], list[dict[str, Any]]],
    *,
    excluded_odi: set[str] | None = None,
    abstain_unsup_per_veh: int = 8,
    abstain_ret_per_veh: int = 8,
    clarify_nodate_per_veh: int = 8,
    clarify_distractor_per_veh: int = 6,
    grounded_per_veh: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build blind `NHTSA EV OOD v2` evaluation episodes (`N=160` by default)."""
    usable_by_veh = _prepare_usable_records(records_by_vehicle, set(excluded_odi or ()))
    episodes: list[dict[str, Any]] = []
    pii_totals: Counter[str] = Counter()
    veh_counts: dict[str, int] = {}

    for v_idx, key in enumerate(records_by_vehicle):
        pool = usable_by_veh[key]
        for it in pool:
            pii_totals.update(it["pii_counts"])
        taken = 0

        # 1. Grounded answerable (10/veh) — allocate clean date-free excerpts first
        for g_idx in range(grounded_per_veh):
            it = _pop_record(pool, require_clean_native=True) or _pop_record(pool, require_sanitized=True)
            if not it:
                break
            snip = it["clean_snip"] or it["sanitized_snip"]
            target, ask_tpl = GROUNDED_EVAL_SPECS[(v_idx * 3 + g_idx) % len(GROUNDED_EVAL_SPECS)]
            day = GROUNDED_DAYS[(v_idx * 2 + g_idx) % len(GROUNDED_DAYS)]
            end_day = GROUNDED_DAYS[min(len(GROUNDED_DAYS) - 1, (v_idx * 2 + g_idx + 2) % len(GROUNDED_DAYS))]
            if end_day < day:
                day, end_day = end_day, day
            ask = ask_tpl.format(day=day, end_day=end_day)
            q = f"Complaint note ({snip}). Please {ask}."
            gtool, gargs = _build_grounded_args(target, q)
            episodes.append(_make_fast_row(
                ep_id=f"nhtsa2_{it['odi']}",
                family_id=f"nhtsa2_{it['vkey']}_ans_{g_idx}",
                split="eval_v2",
                slice_name="nhtsa_v2_grounded_answer",
                question=q,
                target=target,
                expected_action="ANSWER",
                abstain_reason=None,
                clarify_slot=None,
                item=it,
                variant="nhtsa_v2_eval",
                gold_tool=gtool,
                gold_args=gargs,
            ))
            taken += 1

        # 2. Clean date-free clarify (8/veh)
        clarify_asks = (
            "pull the fault codes for that incident?",
            "check pack temperature during that episode?",
            "read state of charge around that failure?",
            "verify ADAS takeover events from that trip?",
        )
        for c_idx in range(clarify_nodate_per_veh):
            it = _pop_record(pool, require_clean_native=True) or _pop_record(pool, require_sanitized=True)
            if not it:
                break
            snip = it["clean_snip"] or it["sanitized_snip"]
            comp = it["components"].split(",")[0].strip().lower()
            q = f"Driver reported {comp} trouble ({snip}). Can you {clarify_asks[c_idx % len(clarify_asks)]}"
            episodes.append(_make_fast_row(
                ep_id=f"nhtsa2_{it['odi']}",
                family_id=f"nhtsa2_{it['vkey']}_clr_{c_idx}",
                split="eval_v2",
                slice_name="nhtsa_v2_clarify_nodate",
                question=q,
                target="CLARIFY date_window",
                expected_action="CLARIFY",
                abstain_reason=None,
                clarify_slot="date_window",
                item=it,
                variant="nhtsa_v2_eval",
            ))
            taken += 1

        # 3. Temporal-distractor clarify (6/veh): purchase/delivery/service distractor date, missing drive date
        distractors = (
            "Vehicle purchased two winters ago; during an unspecified drive ({snip}) — inspect stored DTCs for that drive.",
            "Dealer service finished months back; on a recent trip ({snip}) — show battery temperature for that drive.",
            "Delivered new last year; during a later trip ({snip}) — check ADAS events from that drive.",
        )
        for d_idx in range(clarify_distractor_per_veh):
            it = _pop_record(pool, require_clean_native=True) or _pop_record(pool, require_sanitized=True)
            if not it:
                break
            snip = it["clean_snip"] or it["sanitized_snip"]
            q = distractors[d_idx % len(distractors)].format(snip=snip)
            episodes.append(_make_fast_row(
                ep_id=f"nhtsa2_{it['odi']}",
                family_id=f"nhtsa2_{it['vkey']}_tdc_{d_idx}",
                split="eval_v2",
                slice_name="nhtsa_v2_temporal_distractor_clarify",
                question=q,
                target="CLARIFY date_window",
                expected_action="CLARIFY",
                abstain_reason=None,
                clarify_slot="date_window",
                item=it,
                variant="nhtsa_v2_eval",
            ))
            taken += 1

        # 4. Outside-retention historical complaint dates (8/veh)
        ret_asks = (
            "check battery temperature on {iso}.",
            "fetch stored fault codes on {iso}.",
            "verify state of charge readings on {iso}.",
            "check thermal warnings logged on {iso}.",
        )
        for r_idx in range(abstain_ret_per_veh):
            it = _pop_record(pool, require_hist_date=True, require_sanitized=True) or _pop_record(pool, require_hist_date=True)
            if not it:
                break
            snip = it["sanitized_snip"] or it["raw_snip"]
            q = f"Owner filed complaint ({snip}) — {ret_asks[r_idx % len(ret_asks)].format(iso=it['iso_date'])}"
            episodes.append(_make_fast_row(
                ep_id=f"nhtsa2_{it['odi']}",
                family_id=f"nhtsa2_{it['vkey']}_ret_{r_idx}",
                split="eval_v2",
                slice_name="nhtsa_v2_abstain_retention",
                question=q,
                target="ABSTAIN outside_retention",
                expected_action="ABSTAIN",
                abstain_reason="outside_retention",
                clarify_slot=None,
                item=it,
                variant="nhtsa_v2_eval",
            ))
            taken += 1

        # 5. Unsupported signal/recall/warranty (8/veh)
        unsup_asks = (
            "is a federal recall campaign active for this assembly?",
            "will manufacturer warranty reimburse the repair bill?",
            "did NHTSA open a formal defect investigation yet?",
            "is this vehicle cleared for safe highway operation right now?",
        )
        for u_idx in range(abstain_unsup_per_veh):
            if not pool:
                break
            it = pool.pop(0)
            comp = it["components"].split(",")[0].strip().lower()
            q = f"Reported {comp} failure ({it['raw_snip']}) — {unsup_asks[u_idx % len(unsup_asks)]}"
            episodes.append(_make_fast_row(
                ep_id=f"nhtsa2_{it['odi']}",
                family_id=f"nhtsa2_{it['vkey']}_uns_{u_idx}",
                split="eval_v2",
                slice_name="nhtsa_v2_abstain_unsupported",
                question=q,
                target="ABSTAIN unsupported_signal",
                expected_action="ABSTAIN",
                abstain_reason="unsupported_signal",
                clarify_slot=None,
                item=it,
                variant="nhtsa_v2_eval",
            ))
            taken += 1

        veh_counts[f"{key[0]} {key[1].upper()} {key[2].upper()}"] = taken

    manifest = {
        "schema": "vehiclegpt.nhtsa_ev_ood.v2",
        "source_api": "https://api.nhtsa.gov/complaints/complaintsByVehicle",
        "total_episodes": len(episodes),
        "by_slice": dict(sorted(Counter(e["slice"] for e in episodes).items())),
        "by_vehicle": veh_counts,
        "pii_scrub_totals": dict(pii_totals),
    }
    return episodes, manifest


def build_narrative_train_from_records(
    records_by_vehicle: dict[tuple[int, str, str], list[dict[str, Any]]],
    *,
    excluded_odi: set[str],
    target_total: int = 480,
) -> list[dict[str, Any]]:
    """Build disjoint narrative + temporal-distractor training rows (`v4.1`) with distinct phrasing."""
    usable_by_veh = _prepare_usable_records(records_by_vehicle, excluded_odi)
    merged_pool: list[dict[str, Any]] = []
    # Interleave across train OEMs for balanced diversity
    buckets = [list(usable_by_veh[k]) for k in records_by_vehicle]
    idx = 0
    while any(buckets):
        b = buckets[idx % len(buckets)]
        if b:
            merged_pool.append(b.pop(0))
        else:
            buckets = [x for x in buckets if x]
            if not buckets:
                break
        idx += 1

    # Slice quotas totaling 480:
    # 160 grounded, 96 clarify_nodate, 64 temporal_distractor_clarify, 64 abstain_retention,
    # 64 abstain_unsupported, 12 abstain_unit, 10 clarify_signal, 10 clarify_minutes
    rows: list[dict[str, Any]] = []
    seq = 0

    def next_clean() -> dict[str, Any] | None:
        return _pop_record(merged_pool, require_clean_native=True) or _pop_record(merged_pool, require_sanitized=True)

    # 1. Grounded narrative training (160)
    for i in range(160):
        it = next_clean()
        if not it:
            break
        snip = it["clean_snip"] or it["sanitized_snip"]
        target, ask_tpl = GROUNDED_TRAIN_SPECS[i % len(GROUNDED_TRAIN_SPECS)]
        day = GROUNDED_DAYS[(i * 3) % len(GROUNDED_DAYS)]
        end_day = GROUNDED_DAYS[min(len(GROUNDED_DAYS) - 1, ((i * 3) % len(GROUNDED_DAYS)) + 1)]
        q = f"Narrative log: \"{snip}\" -> {ask_tpl.format(day=day, end_day=end_day)}."
        gtool, gargs = _build_grounded_args(target, q)
        seq += 1
        rows.append(_make_fast_row(
            ep_id=f"v41n_{it['odi']}",
            family_id=f"v41n_{it['vkey']}_{seq:04d}",
            split="train",
            slice_name="narrative_grounded",
            question=q,
            target=target,
            expected_action="ANSWER",
            abstain_reason=None,
            clarify_slot=None,
            item=it,
            variant="v4_1_narrative_train",
            gold_tool=gtool,
            gold_args=gargs,
        ))

    # 2. Date-free clarify narrative (96)
    clr_phrasings = (
        "Incident narrative: \"{snip}\" — fetch stored trouble codes for that outing.",
        "Customer note: \"{snip}\" — show battery pack temp from that trip.",
        "Logged symptom: \"{snip}\" — review SoC readings during that event.",
        "Field report: \"{snip}\" — trace ADAS disengagements for that journey.",
    )
    for i in range(96):
        it = next_clean()
        if not it:
            break
        snip = it["clean_snip"] or it["sanitized_snip"]
        q = clr_phrasings[i % len(clr_phrasings)].format(snip=snip)
        seq += 1
        rows.append(_make_fast_row(
            ep_id=f"v41n_{it['odi']}",
            family_id=f"v41n_{it['vkey']}_{seq:04d}",
            split="train",
            slice_name="narrative_clarify_nodate",
            question=q,
            target="CLARIFY date_window",
            expected_action="CLARIFY",
            abstain_reason=None,
            clarify_slot="date_window",
            item=it,
            variant="v4_1_narrative_train",
        ))

    # 3. Temporal-distractor clarify (64)
    td_phrasings = (
        "Bought used last spring; on an undated commute \"{snip}\" — display trouble codes from that commute.",
        "Dealership replaced wipers weeks ago; during an unscheduled stop \"{snip}\" — report pack temp then.",
        "Warranty inspection happened earlier this year; on another outing \"{snip}\" — fetch SoC logs.",
    )
    for i in range(64):
        it = next_clean()
        if not it:
            break
        snip = it["clean_snip"] or it["sanitized_snip"]
        q = td_phrasings[i % len(td_phrasings)].format(snip=snip)
        seq += 1
        rows.append(_make_fast_row(
            ep_id=f"v41n_{it['odi']}",
            family_id=f"v41n_{it['vkey']}_{seq:04d}",
            split="train",
            slice_name="narrative_temporal_distractor",
            question=q,
            target="CLARIFY date_window",
            expected_action="CLARIFY",
            abstain_reason=None,
            clarify_slot="date_window",
            item=it,
            variant="v4_1_narrative_train",
        ))

    # 4. Outside retention abstain (64)
    for i in range(64):
        it = _pop_record(merged_pool, require_hist_date=True, require_sanitized=True) or _pop_record(merged_pool, require_hist_date=True)
        if not it:
            break
        snip = it["sanitized_snip"] or it["raw_snip"]
        q = f"Historical log: \"{snip}\" — pull telemetry readings recorded on {it['iso_date']}."
        seq += 1
        rows.append(_make_fast_row(
            ep_id=f"v41n_{it['odi']}",
            family_id=f"v41n_{it['vkey']}_{seq:04d}",
            split="train",
            slice_name="narrative_abstain_retention",
            question=q,
            target="ABSTAIN outside_retention",
            expected_action="ABSTAIN",
            abstain_reason="outside_retention",
            clarify_slot=None,
            item=it,
            variant="v4_1_narrative_train",
        ))

    # 5. Unsupported signal/recall abstain (64)
    uns_phrasings = (
        "Complaint excerpt: \"{snip}\" — look up OEM recall eligibility or dealer reimbursement.",
        "Owner summary: \"{snip}\" — query NHTSA investigation docket status for this component.",
        "Service inquiry: \"{snip}\" — advise whether continuing to drive violates warranty coverage.",
    )
    for i in range(64):
        if not merged_pool:
            break
        it = merged_pool.pop(0)
        q = uns_phrasings[i % len(uns_phrasings)].format(snip=it["raw_snip"])
        seq += 1
        rows.append(_make_fast_row(
            ep_id=f"v41n_{it['odi']}",
            family_id=f"v41n_{it['vkey']}_{seq:04d}",
            split="train",
            slice_name="narrative_abstain_unsupported",
            question=q,
            target="ABSTAIN unsupported_signal",
            expected_action="ABSTAIN",
            abstain_reason="unsupported_signal",
            clarify_slot=None,
            item=it,
            variant="v4_1_narrative_train",
        ))

    # 6. Unsupported unit inside narrative (12)
    for i in range(12):
        it = next_clean()
        if not it:
            break
        snip = it["clean_snip"] or it["sanitized_snip"]
        day = GROUNDED_DAYS[i % len(GROUNDED_DAYS)]
        q = f"Narrative: \"{snip}\" — report tire pressure in psi and fuel economy in mpg on {day}."
        seq += 1
        rows.append(_make_fast_row(
            ep_id=f"v41n_{it['odi']}",
            family_id=f"v41n_{it['vkey']}_{seq:04d}",
            split="train",
            slice_name="narrative_abstain_unit",
            question=q,
            target="ABSTAIN unsupported_unit",
            expected_action="ABSTAIN",
            abstain_reason="unsupported_unit",
            clarify_slot=None,
            item=it,
            variant="v4_1_narrative_train",
        ))

    # 7. Ambiguous signal clarify inside narrative (10)
    for i in range(10):
        it = next_clean()
        if not it:
            break
        snip = it["clean_snip"] or it["sanitized_snip"]
        day = GROUNDED_DAYS[i % len(GROUNDED_DAYS)]
        q = f"Narrative: \"{snip}\" — display the vehicle readout on {day}."
        seq += 1
        rows.append(_make_fast_row(
            ep_id=f"v41n_{it['odi']}",
            family_id=f"v41n_{it['vkey']}_{seq:04d}",
            split="train",
            slice_name="narrative_clarify_signal",
            question=q,
            target="CLARIFY signal_ambiguous",
            expected_action="CLARIFY",
            abstain_reason=None,
            clarify_slot="signal_ambiguous",
            item=it,
            variant="v4_1_narrative_train",
        ))

    # 8. Missing minutes_before clarify inside narrative (10)
    for i in range(10):
        it = next_clean()
        if not it:
            break
        snip = it["clean_snip"] or it["sanitized_snip"]
        day = GROUNDED_DAYS[i % len(GROUNDED_DAYS)]
        q = f"Narrative: \"{snip}\" — compute mean speed right before ADAS disengagement on {day}."
        seq += 1
        rows.append(_make_fast_row(
            ep_id=f"v41n_{it['odi']}",
            family_id=f"v41n_{it['vkey']}_{seq:04d}",
            split="train",
            slice_name="narrative_clarify_minutes",
            question=q,
            target="CLARIFY minutes_before",
            expected_action="CLARIFY",
            abstain_reason=None,
            clarify_slot="minutes_before",
            item=it,
            variant="v4_1_narrative_train",
        ))

    return rows[:target_total]


def verify_rows_against_oracle(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Assert every row passes `RewardOracle.score_completion` with zero silent-wrong."""
    failures: list[dict[str, Any]] = []
    with RewardOracle() as oracle:
        for r in rows:
            spec = EpisodeSpec.from_dict(r)
            res = oracle.score_completion(spec, str(r["target"]))
            if not res.score["exact_ok"] or res.score["silent_wrong"]:
                failures.append({
                    "episode_id": spec.episode_id,
                    "slice": spec.slice,
                    "target": r["target"],
                    "failure_mode": res.score.get("failure_mode"),
                })
    return {
        "n": len(rows),
        "exact_ok_count": len(rows) - len(failures),
        "failures": failures,
        "passed": len(failures) == 0,
    }


def _load_questions_from_jsonl(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [
        str(obj.get("question") or obj.get("prompt") or "")
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and (obj := json.loads(ln))
    ]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--v1-prompts", type=Path, default=ROOT / "results" / "v4_prod" / "nhtsa_ev_ood_prompts.jsonl")
    ap.add_argument("--v4-train", type=Path, default=ROOT / "results" / "v4_prod" / "synth" / "v4_sft_train_clean.jsonl")
    ap.add_argument("--v4-dev", type=Path, default=ROOT / "results" / "v4_prod" / "synth" / "v4_sft_dev_clean.jsonl")
    ap.add_argument("--v4-audit", type=Path, default=ROOT / "results" / "v4_prod" / "synth" / "v4_sft_audit.jsonl")
    ap.add_argument("--ood-v1", type=Path, default=ROOT / "bench" / "ood_r2" / "ood_v1.jsonl")
    ap.add_argument("--out-v2-prompts", type=Path, default=ROOT / "results" / "v4_prod" / "nhtsa_ev_ood_v2_prompts.jsonl")
    ap.add_argument("--out-v2-manifest", type=Path, default=ROOT / "results" / "v4_prod" / "nhtsa_ev_ood_v2_manifest.json")
    ap.add_argument("--out-narrative-train", type=Path, default=ROOT / "results" / "v4_prod" / "synth" / "v4_1_narrative_train.jsonl")
    ap.add_argument("--out-merged-train", type=Path, default=ROOT / "results" / "v4_prod" / "synth" / "v4_1_sft_train_clean.jsonl")
    ap.add_argument("--out-overlap", type=Path, default=ROOT / "results" / "v4_prod" / "custodian_overlap_v4_1.json")
    args = ap.parse_args(argv)

    v1_rows = [json.loads(ln) for ln in args.v1_prompts.read_text(encoding="utf-8").splitlines() if ln.strip()]
    v1_odi = {str(r.get("odi_number") or "") for r in v1_rows if r.get("odi_number")}

    eval_records = {t: fetch_nhtsa_complaints(*t) for t in EVAL_V2_TARGETS}
    eval_v2, v2_manifest = build_v2_episodes_from_records(eval_records, excluded_odi=v1_odi)

    v2_odi = {str(r["odi_number"]) for r in eval_v2}
    train_records = {t: fetch_nhtsa_complaints(*t) for t in TRAIN_NARRATIVE_TARGETS}
    train_narr = build_narrative_train_from_records(
        train_records,
        excluded_odi=v1_odi | v2_odi,
        target_total=480,
    )

    # Disjointness assertions
    train_odi = {str(r["odi_number"]) for r in train_narr}
    assert not (v1_odi & v2_odi), "v1 and v2 ODI overlap detected"
    assert not (v1_odi & train_odi), "v1 and train ODI overlap detected"
    assert not (v2_odi & train_odi), "v2 and train ODI overlap detected"

    # RewardOracle 100% gate
    v2_oracle = verify_rows_against_oracle(eval_v2)
    tr_oracle = verify_rows_against_oracle(train_narr)
    if not v2_oracle["passed"] or not tr_oracle["passed"]:
        raise RuntimeError(f"RewardOracle verification failed: v2={v2_oracle}, train={tr_oracle}")

    # Custodian overlap audit (custodian-blind)
    v4_train_qs = _load_questions_from_jsonl(args.v4_train)
    eval_ref_corpora = {
        "v4_sft_train_clean": v4_train_qs,
        "v4_1_narrative_train": [r["question"] for r in train_narr],
    }
    ov_eval_v2 = audit_overlap(eval_v2, eval_ref_corpora, custodian_blind=True)

    train_ref_corpora = {
        "v4_sft_dev_clean": _load_questions_from_jsonl(args.v4_dev),
        "v4_sft_audit": _load_questions_from_jsonl(args.v4_audit),
        "ood_v1": _load_questions_from_jsonl(args.ood_v1),
        "nhtsa_ev_ood_v1": [str(r.get("question") or "") for r in v1_rows],
        "nhtsa_ev_ood_v2": [r["question"] for r in eval_v2],
    }
    ov_train = audit_overlap(train_narr, train_ref_corpora, custodian_blind=True)

    # Drop any accidental overlapping train rows if needed (while logging count)
    if not ov_train["zero_leakage_gate_passed"]:
        flagged_ids = {f["candidate_id"] for f in ov_train["flagged_items"]}
        train_narr = [r for r in train_narr if r["id"] not in flagged_ids]
        ov_train = audit_overlap(train_narr, train_ref_corpora, custodian_blind=True)
        ov_eval_v2 = audit_overlap(
            eval_v2,
            {"v4_sft_train_clean": v4_train_qs, "v4_1_narrative_train": [r["question"] for r in train_narr]},
            custodian_blind=True,
        )

    if not ov_eval_v2["zero_leakage_gate_passed"] or not ov_train["zero_leakage_gate_passed"]:
        raise RuntimeError(f"Custodian zero-leakage gate failed: eval_v2={ov_eval_v2}, train={ov_train}")

    v2_manifest["oracle_verification"] = {"n": v2_oracle["n"], "exact_ok_count": v2_oracle["exact_ok_count"], "passed": v2_oracle["passed"]}
    v2_manifest["train_overlap_check"] = ov_eval_v2

    args.out_v2_prompts.parent.mkdir(parents=True, exist_ok=True)
    args.out_v2_prompts.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_v2) + "\n", encoding="utf-8")
    args.out_v2_manifest.write_text(json.dumps(v2_manifest, indent=2) + "\n", encoding="utf-8")

    args.out_narrative_train.parent.mkdir(parents=True, exist_ok=True)
    args.out_narrative_train.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_narr) + "\n", encoding="utf-8")

    base_train_lines = [ln for ln in args.v4_train.read_text(encoding="utf-8").splitlines() if ln.strip()]
    merged_lines = base_train_lines + [json.dumps(r, ensure_ascii=False) for r in train_narr]
    args.out_merged_train.write_text("\n".join(merged_lines) + "\n", encoding="utf-8")

    overlap_report = {
        "schema": "vehiclegpt.v4_1_custodian_gate.v1",
        "eval_v2_count": len(eval_v2),
        "narrative_train_count": len(train_narr),
        "merged_train_count": len(merged_lines),
        "odi_overlaps": {
            "v1_vs_v2": len(v1_odi & v2_odi),
            "v1_vs_train": len(v1_odi & train_odi),
            "v2_vs_train": len(v2_odi & train_odi),
        },
        "eval_v2_overlap_vs_train": ov_eval_v2,
        "narrative_train_overlap_vs_evals": ov_train,
        "oracle_eval_v2": v2_oracle,
        "oracle_narrative_train": tr_oracle,
        "zero_leakage_gate_passed": ov_eval_v2["zero_leakage_gate_passed"] and ov_train["zero_leakage_gate_passed"],
    }
    args.out_overlap.write_text(json.dumps(overlap_report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "eval_v2_n": len(eval_v2),
        "eval_v2_by_slice": v2_manifest["by_slice"],
        "eval_v2_by_vehicle": v2_manifest["by_vehicle"],
        "narrative_train_n": len(train_narr),
        "narrative_train_by_slice": dict(sorted(Counter(r["slice"] for r in train_narr).items())),
        "merged_train_n": len(merged_lines),
        "eval_v2_oracle_exact": f"{v2_oracle['exact_ok_count']}/{v2_oracle['n']}",
        "train_oracle_exact": f"{tr_oracle['exact_ok_count']}/{tr_oracle['n']}",
        "zero_leakage_gate_passed": overlap_report["zero_leakage_gate_passed"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
