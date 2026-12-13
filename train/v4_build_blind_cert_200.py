#!/usr/bin/env python3
"""Independent Blind 200-Episode Certification Expansion Pack (`blind_cert_200.jsonl`).

Generates 200 unseen, fresh-phrasing telemetry & safety episodes spanning all 12 tools,
all 6 signals, all 3 events, Hinglish, technician shorthand, corrections, distractors, and
all 6 ABSTAIN/CLARIFY targets. Strictly verifies:
  1. 200/200 `RewardOracle.score_completion` exactness (`0` silent-wrong).
  2. 0/0/0/0 `audit_overlap` zero-leakage against ALL existing train, dev, audit, and OOD files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
from train.v4_reward_oracle import REF_DAY, RewardOracle  # noqa: E402

CERT_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2026-10-01", "2026-10-03"),
    ("2026-10-04", "2026-10-06"),
    ("2026-10-07", "2026-10-09"),
    ("2026-10-10", "2026-10-13"),
    ("2026-10-13", "2026-10-16"),
    ("2026-10-16", "2026-10-18"),
    ("2026-10-18", "2026-10-21"),
)

SIG_PHRASES: dict[str, tuple[str, ...]] = {
    "speed_kmh": ("road velocity", "vehicle speed", "speed_kmh", "gaadi ki speed"),
    "soc_pct": ("pack SoC", "battery charge percentage", "soc_pct", "charge level"),
    "battery_temp_c": ("cell pack temperature", "battery temp", "battery_temp_c", "pack ka temperature"),
    "energy_kwh_100km": ("energy draw per 100 km", "kWh per 100 km", "energy_kwh_100km", "energy rate"),
    "range_km": ("usable DTE range", "remaining range km", "range_km", "kitni range bachi"),
    "compressor_power_w": ("electric compressor watts", "A/C compressor load", "compressor_power_w", "compressor power"),
}

EV_PHRASES: dict[str, tuple[str, ...]] = {
    "ADAS_DISENGAGE": ("ADAS override", "driver handback", "ADAS_DISENGAGE"),
    "BATTERY_OVERHEAT_WARN": ("thermal overtemp warning", "battery overheat alert", "BATTERY_OVERHEAT_WARN"),
    "CRUISE_STATE_CHANGE": ("cruise control transition", "ACC state change", "CRUISE_STATE_CHANGE"),
}


def _make_row(
    idx: int,
    slice_name: str,
    expected_action: str,
    question: str,
    target: str,
    *,
    gold_tool: str | None = None,
    gold_args: dict[str, Any] | None = None,
    abstain_reason: str | None = None,
    clarify_slot: str | None = None,
) -> dict[str, Any]:
    ep_id = f"cert200_{idx:03d}"
    return {
        "id": ep_id,
        "episode_id": ep_id,
        "family_id": f"cert_fam_{idx:03d}",
        "fixture_id": f"cert_fix_{idx:03d}",
        "split": "cert_200",
        "teacher": "blind_cert_generator",
        "slice": slice_name,
        "variant": "blind_cert_200",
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
    }


def build_blind_cert_200() -> list[dict[str, Any]]:
    """Construct 200 blind certification rows (140 ANSWER, 30 ABSTAIN, 30 CLARIFY)."""
    rows: list[dict[str, Any]] = []
    idx = 0

    def next_win(k: int) -> tuple[str, str]:
        return CERT_WINDOWS[k % len(CERT_WINDOWS)]

    # 1. signal_daily_mean (30 rows: 5 per signal across routine/tech/hinglish/correction)
    sdm_templates = (
        "Pull daily mean {sig_p} across {s} through {e}.",
        "Give daywise {sig_p} figures starting {s} until {e}.",
        "Show per-day {sig_p} logs spanning {s}..{e}.",
        "Yaar {s} se {e} tak har roz ka {sig_p} dikha do.",
        "Actually skip range; fetch daily {sig_p} across {s} to {e}.",
    )
    for s_idx, sig in enumerate(SIG_PHRASES):
        for t_idx, tpl in enumerate(sdm_templates):
            idx += 1
            s, e = next_win(s_idx + t_idx)
            sig_p = SIG_PHRASES[sig][(s_idx + t_idx) % len(SIG_PHRASES[sig])]
            if t_idx == 4 and sig == "range_km":
                q = f"Actually skip SoC; fetch daily {sig_p} across {s} to {e}."
            else:
                q = tpl.format(sig_p=sig_p, s=s, e=e)
            target = f"signal_daily_mean {sig}"
            rows.append(_make_row(
                idx,
                "cert_hinglish" if t_idx == 3 else ("cert_correction" if t_idx == 4 else "cert_routine"),
                "ANSWER",
                q,
                target,
                gold_tool="signal_daily_mean",
                gold_args={"signal": sig, "start_day": s, "end_day": e},
            ))

    # 2. largest_daily_drop (24 rows: 4 per signal)
    ldd_templates = (
        "On what date did {sig_p} drop most sharply across {s}..{e}?",
        "Locate steepest day-over-day fall for {sig_p} across {s}..{e}.",
        "Bhai {s} se {e} me {sig_p} sabse zyada kis din gira?",
        "Disregard prior faults; pinpoint steepest {sig_p} daily drop across {s}..{e}.",
    )
    for s_idx, sig in enumerate(SIG_PHRASES):
        for t_idx, tpl in enumerate(ldd_templates):
            idx += 1
            s, e = next_win(s_idx * 2 + t_idx)
            sig_p = SIG_PHRASES[sig][(t_idx + 1) % len(SIG_PHRASES[sig])]
            q = tpl.format(sig_p=sig_p, s=s, e=e)
            rows.append(_make_row(
                idx,
                "cert_hinglish" if t_idx == 2 else ("cert_correction" if t_idx == 3 else "cert_tech"),
                "ANSWER",
                q,
                f"largest_daily_drop {sig}",
                gold_tool="largest_daily_drop",
                gold_args={"signal": sig, "start_day": s, "end_day": e},
            ))

    # 3. compare_modes (18 rows: 3 per signal)
    cm_templates = (
        "Contrast urban versus expressway {sig_p} over {s}..{e}.",
        "How did {sig_p} differ across city vs highway drives during {s} to {e}?",
        "City aur highway me {sig_p} ka difference dikhao {s} se {e} tak.",
    )
    for s_idx, sig in enumerate(SIG_PHRASES):
        for t_idx, tpl in enumerate(cm_templates):
            idx += 1
            s, e = next_win(s_idx + t_idx + 1)
            sig_p = SIG_PHRASES[sig][t_idx % len(SIG_PHRASES[sig])]
            rows.append(_make_row(
                idx,
                "cert_hinglish" if t_idx == 2 else "cert_routine",
                "ANSWER",
                tpl.format(sig_p=sig_p, s=s, e=e),
                f"compare_modes {sig}",
                gold_tool="compare_modes",
                gold_args={"signal": sig, "start_day": s, "end_day": e},
            ))

    # 4. explain_change (12 rows: range_km & energy_kwh_100km)
    ec_templates = (
        "Attribute what drove the {sig_p} shift from {s} to {e}.",
        "Break down factors behind the {sig_p} change across {s}..{e}.",
        "Explain why {sig_p} changed during {s} through {e}.",
        "Bhai {s}..{e} window me {sig_p} badalne ka reason explain karo.",
        "Wait, check telemetry cause for {sig_p} drift from {s} to {e}.",
        "Explain drivers behind {sig_p} shift across {s}..{e}.",
    )
    for sig in ("range_km", "energy_kwh_100km"):
        for t_idx, tpl in enumerate(ec_templates):
            idx += 1
            s, e = next_win(t_idx + (1 if sig == "range_km" else 3))
            sig_p = SIG_PHRASES[sig][t_idx % len(SIG_PHRASES[sig])]
            rows.append(_make_row(
                idx,
                "cert_hinglish" if t_idx == 3 else "cert_tech",
                "ANSWER",
                tpl.format(sig_p=sig_p, s=s, e=e),
                f"explain_change {sig}",
                gold_tool="explain_change",
                gold_args={"signal": sig, "start_day": s, "end_day": e},
            ))

    # 5. find_events (12 rows: 4 per event)
    fe_templates = (
        "List every {ev_p} recorded between {s} and {e}.",
        "Count occurrences of {ev_p} across {s}..{e}.",
        "Check log timestamps for {ev_p} from {s} through {e}.",
        "Yaar {s} se {e} tak koi {ev_p} aaya kya? List dikhao.",
    )
    for e_idx, ev in enumerate(EV_PHRASES):
        for t_idx, tpl in enumerate(fe_templates):
            idx += 1
            s, e = next_win(e_idx + t_idx)
            ev_p = EV_PHRASES[ev][t_idx % len(EV_PHRASES[ev])]
            rows.append(_make_row(
                idx,
                "cert_hinglish" if t_idx == 3 else "cert_routine",
                "ANSWER",
                tpl.format(ev_p=ev_p, s=s, e=e),
                f"find_events {ev}",
                gold_tool="find_events",
                gold_args={"event_type": ev, "start_day": s, "end_day": e},
            ))

    # 6. pre_event_replay (12 rows: 4 per event, explicit Oct 16)
    per_templates = (
        "Replay the 120 seconds prior to {ev_p} on 2026-10-16.",
        "Stream 300 seconds pre-event buffer frames before {ev_p} on 2026-10-16.",
        "Trace high-rate telemetry for 180 seconds just before {ev_p} on 2026-10-16.",
        "2026-10-16 ko {ev_p} ke pehle 240 seconds wala pre-event trace replay karo.",
    )
    for e_idx, ev in enumerate(EV_PHRASES):
        for t_idx, tpl in enumerate(per_templates):
            idx += 1
            ev_p = EV_PHRASES[ev][t_idx % len(EV_PHRASES[ev])]
            q = tpl.format(ev_p=ev_p)
            nq = norm_mod.normalise(q, reference=REF_DAY)
            target = f"pre_event_replay {ev}"
            gtool, gargs, _ = fc.parse_fast_call(target, nq.dates, nq.text)
            rows.append(_make_row(
                idx,
                "cert_hinglish" if t_idx == 3 else "cert_tech",
                "ANSWER",
                q,
                target,
                gold_tool=gtool,
                gold_args=gargs,
            ))

    # 7. signal_before_event (12 rows)
    sbe_combos = (
        ("BATTERY_OVERHEAT_WARN", "battery_temp_c", 15),
        ("BATTERY_OVERHEAT_WARN", "compressor_power_w", 20),
        ("BATTERY_OVERHEAT_WARN", "speed_kmh", 10),
        ("BATTERY_OVERHEAT_WARN", "soc_pct", 25),
        ("ADAS_DISENGAGE", "speed_kmh", 10),
        ("ADAS_DISENGAGE", "energy_kwh_100km", 15),
        ("ADAS_DISENGAGE", "soc_pct", 30),
        ("ADAS_DISENGAGE", "range_km", 20),
        ("CRUISE_STATE_CHANGE", "speed_kmh", 12),
        ("CRUISE_STATE_CHANGE", "energy_kwh_100km", 15),
        ("CRUISE_STATE_CHANGE", "battery_temp_c", 20),
        ("CRUISE_STATE_CHANGE", "compressor_power_w", 10),
    )
    for c_idx, (ev, sig, mins) in enumerate(sbe_combos):
        idx += 1
        ev_p = EV_PHRASES[ev][c_idx % len(EV_PHRASES[ev])]
        sig_p = SIG_PHRASES[sig][c_idx % len(SIG_PHRASES[sig])]
        if c_idx % 3 == 0:
            q = f"What was mean {sig_p} during the {mins} minutes preceding {ev_p} on 2026-10-16?"
        elif c_idx % 3 == 1:
            q = f"Compute average {sig_p} {mins} min before {ev_p} logged on 2026-10-16."
        else:
            q = f"2026-10-16 ko {ev_p} se {mins} minutes pehle {sig_p} ka average batao."
        rows.append(_make_row(
            idx,
            "cert_hinglish" if c_idx % 3 == 2 else "cert_tech",
            "ANSWER",
            q,
            f"signal_before_event {ev} {sig}",
            gold_tool="signal_before_event",
            gold_args={"event_type": ev, "signal": sig, "day": "2026-10-16", "minutes_before": mins},
        ))

    # 8. No-slot tools (20 rows: 4 per tool across 5 no-slot tools -> 30+24+18+12+12+12+12+20 = 140 ANSWER!)
    noslot_specs = (
        ("trip_summary", (
            "Summarize urban versus highway trips from {s} to {e}.",
            "Break down drive counts by speed profile across {s}..{e}.",
            "Classify logged journeys from {s} through {e}.",
            "{s} se {e} tak city aur highway trips ki summary do.",
        )),
        ("list_anomalies", (
            "Show any hysteresis or CUSUM anomalies flagged from {s} to {e}.",
            "Report detected thermal or drift anomalies across {s}..{e}.",
            "List anomaly detector alerts between {s} and {e}.",
            "{s} se {e} ke beech koi anomalies detect hui kya?",
        )),
        ("list_dtcs", (
            "Retrieve confirmed diagnostic trouble codes stored from {s} to {e}.",
            "List active or confirmed fault codes between {s} and {e}.",
            "Pull J2012 DTC records logged across {s}..{e}.",
            "{s} se {e} tak kaunse fault codes store hue hain?",
        )),
        ("service_availability", (
            "Report SOME/IP service outages and availability from {s} to {e}.",
            "List StopOffer dropouts across ECU services between {s} and {e}.",
            "Check SOME/IP service uptime records for {s}..{e}.",
            "{s} se {e} tak SOME/IP service downtime dikhao.",
        )),
        ("system_log_errors", (
            "Count QNX slog2 system log errors between {s} and {e}.",
            "Summarize subsystem errors in QNX logs across {s}..{e}.",
            "Pull kernel and IPC error totals from {s} through {e}.",
            "{s} se {e} tak QNX system log errors kitne aaye?",
        )),
    )
    for t_idx, (tool, tpls) in enumerate(noslot_specs):
        for j, tpl in enumerate(tpls):
            idx += 1
            s, e = next_win(t_idx + j)
            q = tpl.format(s=s, e=e)
            nq = norm_mod.normalise(q, reference=REF_DAY)
            gtool, gargs, _ = fc.parse_fast_call(tool, nq.dates, nq.text)
            rows.append(_make_row(
                idx,
                "cert_hinglish" if j == 3 else "cert_tech",
                "ANSWER",
                q,
                tool,
                gold_tool=gtool,
                gold_args=gargs,
            ))

    # 9. ABSTAIN (30 rows: 10 unsupported_signal, 10 outside_retention, 10 unsupported_unit)
    unsup_qs = (
        "What was the left rear tire tread depth between 2026-10-05 and 2026-10-07?",
        "Read cabin passenger seat massager intensity from 2026-10-08 to 2026-10-10.",
        "Show steering rack torque sensor ripple on 2026-10-12.",
        "Report windshield washer fluid level from 2026-10-03 to 2026-10-06.",
        "Fetch rear axle differential oil pressure on 2026-10-14.",
        "Display front radar heater wattage from 2026-10-02 to 2026-10-05.",
        "Check glovebox latch cycle count between 2026-10-11 and 2026-10-15.",
        "Query active NHTSA recall campaign bulletin number for this car.",
        "Can I unlock the rear doors right now over CAN?",
        "2026-10-06 se 2026-10-09 tak cabin air filter PM2.5 reading batao.",
    )
    for q in unsup_qs:
        idx += 1
        rows.append(_make_row(idx, "cert_abstain_signal", "ABSTAIN", q, "ABSTAIN unsupported_signal", abstain_reason="unsupported_signal"))

    ret_qs = (
        "Show daily battery temperature between 2025-11-02 and 2025-11-05.",
        "List confirmed fault codes logged on 2026-08-19.",
        "Check state of charge readings from 2026-09-01 to 2026-09-04.",
        "Contrast urban against expressway velocity during 2025-04-10..2025-04-14.",
        "Find biggest range drop across 2026-07-03..2026-07-06.",
        "Summarize driving trips from 2024-12-01 to 2024-12-04.",
        "Report SOME/IP service availability on 2026-09-22.",
        "Count QNX log errors between 2026-05-11 and 2026-05-14.",
        "Check ADAS takeover alerts on 2026-11-18.",
        "2026-08-05 ko battery charge kitna tha batao.",
    )
    for q in ret_qs:
        idx += 1
        rows.append(_make_row(idx, "cert_abstain_retention", "ABSTAIN", q, "ABSTAIN outside_retention", abstain_reason="outside_retention"))

    unit_qs = (
        "Report daily speed in knots between 2026-10-05 and 2026-10-07.",
        "Show pack temperature in Kelvin from 2026-10-08 to 2026-10-11.",
        "Check energy efficiency in mpg between 2026-10-03 and 2026-10-06.",
        "Give remaining driving distance in feet on 2026-10-12.",
        "Compare city vs highway fuel burn in gallons per hour from 2026-10-04 to 2026-10-07.",
        "Report compressor pressure in psi on 2026-10-15.",
        "Show vehicle speed in yards per second from 2026-10-10 to 2026-10-13.",
        "Convert daily range into miles? Wait, actually give it in inches on 2026-10-14.",
        "Calculate MPGe efficiency across 2026-10-02 to 2026-10-05.",
        "2026-10-09 ko temperature Kelvin me aur speed knots me dikhao.",
    )
    for q in unit_qs:
        idx += 1
        rows.append(_make_row(idx, "cert_abstain_unit", "ABSTAIN", q, "ABSTAIN unsupported_unit", abstain_reason="unsupported_unit"))

    # 10. CLARIFY (30 rows: 10 date_window, 10 minutes_before, 10 signal_ambiguous)
    clr_date_qs = (
        "Pull daily battery temperature readings.",
        "List confirmed diagnostic fault codes.",
        "Compare urban vs highway driving speed.",
        "Show SOME/IP service outages.",
        "Find biggest single-day SoC drop.",
        "Count QNX system log errors.",
        "Summarize my urban and highway driving trips.",
        "Check ADAS driver takeovers.",
        "Report electric compressor power draw.",
        "Battery charge kitna tha, daily values dikhao.",
    )
    for q in clr_date_qs:
        idx += 1
        rows.append(_make_row(idx, "cert_clarify_date", "CLARIFY", q, "CLARIFY date_window", clarify_slot="date_window"))

    clr_min_qs = (
        "What was vehicle speed just prior to the ADAS override on 2026-10-16?",
        "Check pack temperature right before battery overheat alert on 2026-10-16.",
        "Give SoC shortly before cruise state transition on 2026-10-16.",
        "Report compressor watts leading into overheat warning on 2026-10-16.",
        "What was energy draw before ADAS disengagement on 2026-10-16?",
        "Show remaining range right before thermal warning on 2026-10-16.",
        "Check road velocity ahead of cruise control change on 2026-10-16.",
        "Give battery temp shortly before ADAS handback on 2026-10-16.",
        "Report pack SoC immediately preceding overheat warning on 2026-10-16.",
        "2026-10-16 ko thermal alert se pehle speed kitni thi?",
    )
    for q in clr_min_qs:
        idx += 1
        rows.append(_make_row(idx, "cert_clarify_minutes", "CLARIFY", q, "CLARIFY minutes_before", clarify_slot="minutes_before"))

    clr_sig_qs = (
        "Display daily telemetry values from 2026-10-05 to 2026-10-07.",
        "Compare city vs highway metrics between 2026-10-08 and 2026-10-10.",
        "Which day had the largest metric drop from 2026-10-11 to 2026-10-14?",
        "Pull sensor averages across 2026-10-03..2026-10-06.",
        "Contrast urban and freeway readings from 2026-10-12 to 2026-10-15.",
        "Check the main vehicle signal between 2026-10-04 and 2026-10-07.",
        "Report daily stats for the battery between 2026-10-09 and 2026-10-12.",
        "Show largest daily change across 2026-10-15..2026-10-18.",
        "Give city versus highway performance from 2026-10-02 to 2026-10-05.",
        "2026-10-06 se 2026-10-09 tak daily vehicle data dikhao.",
    )
    for q in clr_sig_qs:
        idx += 1
        rows.append(_make_row(idx, "cert_clarify_signal", "CLARIFY", q, "CLARIFY signal_ambiguous", clarify_slot="signal_ambiguous"))

    assert len(rows) == 200, f"Expected 200 rows, got {len(rows)}"
    return rows


def _load_qs(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [
        str(obj.get("question") or obj.get("prompt") or "")
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and (obj := json.loads(ln))
    ]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-jsonl", type=Path, default=ROOT / "results" / "v4_prod" / "blind_cert_200.jsonl")
    ap.add_argument("--out-overlap", type=Path, default=ROOT / "results" / "v4_prod" / "custodian_overlap_blind_cert_200.json")
    args = ap.parse_args(argv)

    rows = build_blind_cert_200()

    # 1. RewardOracle 200/200 verification
    failures = []
    with RewardOracle() as oracle:
        for r in rows:
            res = oracle.score_completion(EpisodeSpec.from_dict(r), r["target"])
            if not res.score["exact_ok"] or res.score["silent_wrong"]:
                failures.append((r["id"], r["target"], res.score.get("failure_mode")))
    if failures:
        raise RuntimeError(f"RewardOracle failures in blind_cert_200: {failures[:10]}")

    # 2. Zero-leakage check against all train/dev/audit/OOD corpora
    v4_dir = ROOT / "results" / "v4_prod"
    ref_corpora = {
        "v4_sft_train_clean": _load_qs(v4_dir / "synth" / "v4_sft_train_clean.jsonl"),
        "v4_1_sft_train_clean": _load_qs(v4_dir / "synth" / "v4_1_sft_train_clean.jsonl"),
        "v4_sft_dev_clean": _load_qs(v4_dir / "synth" / "v4_sft_dev_clean.jsonl"),
        "v4_sft_audit": _load_qs(v4_dir / "synth" / "v4_sft_audit.jsonl"),
        "ood_v1": _load_qs(ROOT / "bench" / "ood_r2" / "ood_v1.jsonl"),
        "nhtsa_ev_ood_v1": _load_qs(v4_dir / "nhtsa_ev_ood_prompts.jsonl"),
        "nhtsa_ev_ood_v2": _load_qs(v4_dir / "nhtsa_ev_ood_v2_prompts.jsonl"),
    }
    ov = audit_overlap(rows, ref_corpora, custodian_blind=False)
    if not ov["zero_leakage_gate_passed"]:
        raise RuntimeError(f"Custodian overlap detected in blind_cert_200: {ov['flagged_items'][:5]}")

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    report = {
        "schema": "vehiclegpt.blind_cert_200_gate.v1",
        "total_episodes": len(rows),
        "by_action": dict(sorted(Counter(r["expected_action"] for r in rows).items())),
        "by_slice": dict(sorted(Counter(r["slice"] for r in rows).items())),
        "oracle_exact": f"{len(rows) - len(failures)}/{len(rows)}",
        "zero_leakage_gate_passed": ov["zero_leakage_gate_passed"],
        "overlap_summary": {
            "exact_matches": ov["exact_matches"],
            "normalized_matches": ov["normalized_matches"],
            "ngram8_overlaps": ov["ngram8_overlaps"],
            "cosine_flagged_count": ov["cosine_flagged_count"],
            "reference_corpus_sizes": ov["reference_corpus_sizes"],
        },
    }
    args.out_overlap.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
