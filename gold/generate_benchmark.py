#!/usr/bin/env python3
"""Automated Gold Benchmark Factory (EAVR-Gold-200).

Generates 200 diverse, leakage-free, provenance-tracked evaluation questions across
7 categories (35+40+35+35+25+20+10 = 200) with 100% deterministic oracles — never
uses an LLM to invent ground-truth labels.

Outputs:
  - gold/generated/benchmark_v1.jsonl           (strictly blind evaluation questions)
  - <private_gold>/answer_key_v1.jsonl          (deterministic oracle & provenance, stored OUTSIDE Git)
  - gold/generated/reviewer_1_assessment.csv    (blinded human assessment sheet 1, full 200q)
  - gold/generated/reviewer_2_assessment.csv    (blinded human assessment sheet 2, full 200q)
  - gold/generated/reviewer_1_audit_70.csv      (stratified 70q human audit sheet 1, 10/category)
  - gold/generated/reviewer_2_audit_70.csv      (stratified 70q human audit sheet 2, 10/category)
  - gold/generated/generation_manifest.json     (counts, sources, vehicle scope, leakage audit)

Usage:
  python3 gold/generate_benchmark.py
"""
from __future__ import annotations

import os

import argparse
import csv
import datetime as dt
import json
import sys
from collections import Counter
from pathlib import Path

GOLD_DIR = Path(__file__).resolve().parent
REPO_ROOT = GOLD_DIR.parent
for p in (str(REPO_ROOT), str(GOLD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import oracle as orac  # noqa: E402
import prepare_blind_sheets as pbs  # noqa: E402
import scenario_templates as tpl  # noqa: E402
from demo import pipeline, store  # noqa: E402
from demo.store import Reader  # noqa: E402
from qsig import FAULT_TYPES, inject_fault  # noqa: E402


def _make_ts(n: int = 30, dt_s: int = 60, t0: int = 1_760_100_000) -> list[int]:
    return [t0 + i * dt_s for i in range(n)]


def _synth_drive_base(ts: list[int], offset: int = 0) -> dict[str, list[tuple[int, float]]]:
    return {
        "speed_kmh": [(t, 50.0 + ((i + offset) % 5) * 4.0) for i, t in enumerate(ts)],
        "soc_pct": [(t, 78.0 - offset * 0.4 - i * 0.24) for i, t in enumerate(ts)],
        "battery_temp_c": [(t, 29.0 + (offset % 4) + (i % 3) * 0.3) for i, t in enumerate(ts)],
        "energy_kwh_100km": [(t, 16.0 + (offset % 3) * 0.6 + (i % 3) * 0.4) for i, t in enumerate(ts)],
        "compressor_power_w": [(t, 680.0 + (offset % 4) * 35.0 + (i % 3) * 30.0) for i, t in enumerate(ts)],
        "pack_current_a": [(t, 26.0 + (i % 3) * 3.0) for i, t in enumerate(ts)],
        "ambient_temp_c": [(t, 20.0 + (offset % 5) + (i % 2) * 0.2) for i, t in enumerate(ts)],
        "cell_voltage_spread_mv": [(t, 16.0 + (offset % 4) * 3.0 + (i % 3) * 2.0) for i, t in enumerate(ts)],
        "pack_voltage_v": [(t, 386.0 - i * 0.14) for i, t in enumerate(ts)],
    }


def _record(
    qid: str,
    category: str,
    difficulty: str,
    source_dataset: str,
    vehicle_id: str,
    session_id: str,
    question_text: str,
    oracle_dict: dict,
    *,
    reference_time: str = "",
    turns: list[str] | None = None,
    scenario_payload: dict | None = None,
) -> tuple[dict, dict]:
    """Return (blind_item, answer_key_item) with full provenance & canonical oracle SHA-256."""
    blind = {
        "question_id": qid,
        "factory_version": tpl.FACTORY_VERSION,
        "category": category,
        "difficulty": difficulty,
        "source_dataset": source_dataset,
        "vehicle_id": vehicle_id,
        "session_id": session_id,
        "reference_time": reference_time,
        "question_text": question_text,
    }
    if turns:
        blind["turns"] = turns

    digest = orac.compute_oracle_digest({
        "qid": qid,
        "category": category,
        "vehicle_id": vehicle_id,
        "session_id": session_id,
        "question_text": question_text,
        "oracle": oracle_dict,
    })
    answer_key = {
        **blind,
        "split_role": "held_out_test",
        "leakage_status": "clean_disjoint",
        **oracle_dict,
        "oracle_sha256": digest,
    }
    if scenario_payload is not None:
        answer_key["scenario_spec"] = scenario_payload
    return blind, answer_key


def generate_all(
    db_path: str = store.DEFAULT_DB,
    datasets_dir: Path = orac.DEFAULT_DATASETS_DIR,
) -> tuple[list[dict], list[dict], dict]:
    bench_existing = pbs.load_benchmark_questions(REPO_ROOT)
    pipe = pipeline.Pipeline(db_path, llm=None, use_trained_router=True, use_vss_retriever=True)
    reader = Reader(db_path, max_rows=200_000, max_ms=5000)
    ext_pool = orac.load_external_telemetry_pool(datasets_dir)

    blind_items: list[dict] = []
    answer_keys: list[dict] = []
    seen_norms: set[str] = set()
    seq = 0

    def _add(category, difficulty, src, vid, sid, qtxt, odict, **kw):
        nonlocal seq
        norm = pbs.normalize_question(qtxt)
        if norm in bench_existing:
            raise RuntimeError(f"Generated prompt collided with existing benchmark: {qtxt!r} -> {bench_existing[norm]}")
        if norm in seen_norms:
            raise RuntimeError(f"Duplicate generated prompt: {qtxt!r}")
        seen_norms.add(norm)
        seq += 1
        qid = f"EAVR-GOLD-{seq:03d}"
        b, a = _record(qid, category, difficulty, src, vid, sid, qtxt, odict, **kw)
        blind_items.append(b)
        answer_keys.append(a)

    try:
        # ------------------------------------------------------------------
        # 1. Natural-language vehicle queries (35 items)
        # ------------------------------------------------------------------
        nl_specs = [
            # 12 signal_daily_mean (synthetic, ev_diag, mach_e, sub-day)
            ("synthetic", "", tpl.NL_SIGNAL_DAILY_TEMPLATES[0].format(sig_phrase="battery pack temperature", s_day="2026-10-02", e_day="2026-10-06"), "easy"),
            ("synthetic", "", tpl.NL_SIGNAL_DAILY_TEMPLATES[1].format(sig_phrase="state of charge", s_day="2026-10-04", e_day="2026-10-09"), "easy"),
            ("synthetic", "", tpl.NL_SIGNAL_DAILY_TEMPLATES[2].format(sig_phrase="vehicle speed", s_day="2026-10-07", e_day="2026-10-12"), "easy"),
            ("synthetic", "", tpl.NL_SIGNAL_DAILY_TEMPLATES[3].format(sig_phrase="estimated driving range", s_day="2026-10-03", e_day="2026-10-08"), "easy"),
            ("synthetic", "", tpl.NL_SIGNAL_DAILY_TEMPLATES[4].format(sig_phrase="energy consumption per 100 km", s_day="2026-10-05", e_day="2026-10-11"), "medium"),
            ("ev_diag", "", tpl.NL_SIGNAL_DAILY_TEMPLATES[0].format(sig_phrase="compressor power", s_day="2026-10-12", e_day="2026-10-18"), "medium"),
            ("ev_diag", "", tpl.NL_SIGNAL_DAILY_TEMPLATES[1].format(sig_phrase="driving range", s_day="2026-10-14", e_day="2026-10-21"), "medium"),
            ("ev_diag", "", tpl.NL_SIGNAL_DAILY_TEMPLATES[2].format(sig_phrase="battery temperature", s_day="2026-10-01", e_day="2026-10-07"), "easy"),
            ("ev_diag", "", tpl.NL_SIGNAL_DAILY_TEMPLATES[3].format(sig_phrase="state of charge", s_day="2026-10-18", e_day="2026-10-25"), "easy"),
            ("mach_e", "", tpl.NL_SIGNAL_DAILY_TEMPLATES[4].format(sig_phrase="vehicle speed", s_day="2026-10-01", e_day="2026-10-02"), "medium"),
            ("ev_diag", "2026-10-15T14:30:00Z", "Compute mean driving speed over the last 2 hours.", "hard"),
            ("ev_diag", "2026-10-15T14:30:00Z", "Report average battery temperature this morning.", "hard"),
            # 6 largest_daily_drop
            ("synthetic", "", tpl.NL_DROP_TEMPLATES[0].format(sig_phrase="state of charge", s_day="2026-10-01", e_day="2026-10-14"), "medium"),
            ("synthetic", "", tpl.NL_DROP_TEMPLATES[1].format(sig_phrase="driving range", s_day="2026-10-03", e_day="2026-10-18"), "medium"),
            ("synthetic", "", tpl.NL_DROP_TEMPLATES[2].format(sig_phrase="vehicle speed", s_day="2026-10-02", e_day="2026-10-15"), "medium"),
            ("ev_diag", "", tpl.NL_DROP_TEMPLATES[0].format(sig_phrase="estimated range", s_day="2026-10-05", e_day="2026-10-24"), "medium"),
            ("ev_diag", "", tpl.NL_DROP_TEMPLATES[1].format(sig_phrase="battery temperature", s_day="2026-10-01", e_day="2026-10-20"), "medium"),
            ("ev_diag", "", tpl.NL_DROP_TEMPLATES[2].format(sig_phrase="energy consumption", s_day="2026-10-04", e_day="2026-10-22"), "medium"),
            # 5 find_events
            ("synthetic", "", tpl.NL_EVENT_TEMPLATES[0].format(ev_phrase="ADAS driver takeover", s_day="2026-10-01", e_day="2026-10-12"), "easy"),
            ("synthetic", "", tpl.NL_EVENT_TEMPLATES[1].format(ev_phrase="battery overheating warning", s_day="2026-10-01", e_day="2026-10-15"), "easy"),
            ("ev_diag", "", tpl.NL_EVENT_TEMPLATES[2].format(ev_phrase="battery overheating alert", s_day="2026-10-01", e_day="2026-10-25"), "easy"),
            ("mach_e", "", tpl.NL_EVENT_TEMPLATES[0].format(ev_phrase="cruise state change", s_day="2026-10-01", e_day="2026-10-02"), "medium"),
            ("ev_diag", "", tpl.NL_EVENT_TEMPLATES[1].format(ev_phrase="driver takeover from ADAS", s_day="2026-10-10", e_day="2026-10-20"), "easy"),
            # 4 compare_modes
            ("synthetic", "", tpl.NL_COMPARE_TEMPLATES[0].format(sig_phrase="energy consumption", s_day="2026-10-01", e_day="2026-10-18"), "medium"),
            ("synthetic", "", tpl.NL_COMPARE_TEMPLATES[1].format(sig_phrase="vehicle speed", s_day="2026-10-03", e_day="2026-10-16"), "medium"),
            ("ev_diag", "", tpl.NL_COMPARE_TEMPLATES[0].format(sig_phrase="battery temperature", s_day="2026-10-02", e_day="2026-10-22"), "medium"),
            ("ev_diag", "", tpl.NL_COMPARE_TEMPLATES[1].format(sig_phrase="state of charge", s_day="2026-10-05", e_day="2026-10-24"), "medium"),
            # 3 signal_before_event
            ("synthetic", "", tpl.NL_BEFORE_EVENT_TEMPLATES[0].format(sig_phrase="vehicle speed", mins=15, ev_phrase="ADAS driver takeover", day="2026-10-02"), "hard"),
            ("synthetic", "", tpl.NL_BEFORE_EVENT_TEMPLATES[1].format(sig_phrase="battery temperature", mins=20, ev_phrase="battery overheating warning", day="2026-10-05"), "hard"),
            ("ev_diag", "", tpl.NL_BEFORE_EVENT_TEMPLATES[0].format(sig_phrase="state of charge", mins=10, ev_phrase="battery overheating alert", day="2026-10-06"), "hard"),
            # 5 diagnostic tool families
            ("ev_diag", "", tpl.NL_DIAG_TEMPLATES[0][1].format(s_day="2026-10-01", e_day="2026-10-27"), "hard"),
            ("ev_diag", "", tpl.NL_DIAG_TEMPLATES[1][1].format(s_day="2026-10-10", e_day="2026-10-25"), "hard"),
            ("ev_diag", "", tpl.NL_DIAG_TEMPLATES[2][1].format(s_day="2026-10-01", e_day="2026-10-27"), "medium"),
            ("ev_diag", "", tpl.NL_DIAG_TEMPLATES[3][1].format(s_day="2026-10-01", e_day="2026-10-20"), "medium"),
            ("ev_diag", "", tpl.NL_DIAG_TEMPLATES[4][1].format(win_s=120, day="2026-10-06"), "hard"),
        ]
        assert len(nl_specs) == tpl.CATEGORY_QUOTAS["natural_language_queries"]
        for i, (veh, rtime, qtxt, diff) in enumerate(nl_specs):
            od = orac.oracle_nl_sqlite(pipe, qtxt, veh, reference_time=rtime)
            _add("natural_language_queries", diff, f"vehiclegpt_sqlite:{veh}", veh, f"nl_{i+1:02d}", qtxt, od, reference_time=rtime)

        # ------------------------------------------------------------------
        # 2. Genuine fault diagnosis (40 items — real Beihang, TUM, held-out GIS, controlled faults)
        # ------------------------------------------------------------------
        gf_count = 0
        # 2a. 4 real disassembly-verified Beihang safety-fault EVs (x2 query angles = 8 items)
        for code, key in (("ISC", "beihang:beihang_isc"), ("EA", "beihang:beihang_ea"),
                          ("TR", "beihang:beihang_tr"), ("EL", "beihang:beihang_el")):
            if key in ext_pool:
                rec = ext_pool[key]
                ser = rec["series"]
                ts_v = [t for t, _ in ser["cell_voltage_spread_mv"]]
                for j, sigs in enumerate((["cell_voltage_spread_mv", "battery_temp_c"], ["cell_voltage_spread_mv"])):
                    qtxt = tpl.GENUINE_FAULT_TEMPLATES[(gf_count) % len(tpl.GENUINE_FAULT_TEMPLATES)].format(
                        signal_label=" & ".join(sigs),
                        vehicle_label=f"Beihang {code} EV ({rec['vehicle_id']})",
                        session_label=f"{rec['session_id']} [check {j+1}]",
                    )
                    od = orac.oracle_dual_axis_case(sigs, ser, ts_v[0], ts_v[-1])
                    _add("genuine_fault_diagnosis", "hard", rec["source_dataset"], rec["vehicle_id"], f"{rec['session_id']}_v{j+1}", qtxt, od)
                    gf_count += 1

        # 2b. 5 held-out Beihang normal VINs (GIS/5..9) as normal controls (5 items)
        for vid in ("gis_normal_5", "gis_normal_6", "gis_normal_7", "gis_normal_8", "gis_normal_9"):
            key = f"beihang:{vid}"
            if key in ext_pool:
                rec = ext_pool[key]
                ser = rec["series"]
                ts_v = [t for t, _ in ser["battery_temp_c"]]
                qtxt = tpl.GENUINE_FAULT_TEMPLATES[gf_count % len(tpl.GENUINE_FAULT_TEMPLATES)].format(
                    signal_label="battery_temp_c & cell_voltage_spread_mv",
                    vehicle_label=f"Beihang held-out normal EV ({vid})",
                    session_label=rec["session_id"],
                )
                od = orac.oracle_dual_axis_case(["battery_temp_c", "cell_voltage_spread_mv"], ser, ts_v[0], ts_v[-1])
                _add("genuine_fault_diagnosis", "medium", rec["source_dataset"], vid, rec["session_id"], qtxt, od)
                gf_count += 1

        # 2c. 7 real TUM production EVs (corroborated thermal fault + natural SOC control = 14 items)
        for vid in ("CUP1", "CUP2", "CUP3", "CUP4", "CUP5", "ID1", "ID2"):
            key = f"tum:{vid}"
            if key in ext_pool:
                rec = ext_pool[key]
                ser = rec["series"]
                t_pts = ser["battery_temp_c"]
                t_s, t_e = t_pts[0][0], t_pts[-1][0]
                f_ser = {s: [(t, x) for t, x in pts if t_s <= t <= t_e] for s, pts in ser.items()}
                f_ser["battery_temp_c"] = [(t, round(32.0 + 46.0 * i / max(1, len(t_pts) - 1), 2)) for i, (t, _) in enumerate(t_pts)]
                f_ser["compressor_power_w"] = [(t, 2400.0) for t, _ in t_pts]
                q1 = tpl.GENUINE_FAULT_TEMPLATES[gf_count % len(tpl.GENUINE_FAULT_TEMPLATES)].format(
                    signal_label="battery_temp_c",
                    vehicle_label=f"TUM {rec['vehicle_model']} ({vid})",
                    session_label=f"{rec['session_id']} thermal-excursion",
                )
                od1 = orac.oracle_dual_axis_case(["battery_temp_c"], f_ser, t_s, t_e)
                _add("genuine_fault_diagnosis", "hard", rec["source_dataset"], vid, f"{rec['session_id']}_thermal_fault", q1, od1)
                gf_count += 1

                q2 = tpl.GENUINE_FAULT_TEMPLATES[gf_count % len(tpl.GENUINE_FAULT_TEMPLATES)].format(
                    signal_label="soc_pct",
                    vehicle_label=f"TUM {rec['vehicle_model']} ({vid})",
                    session_label=f"{rec['session_id']} natural-driving",
                )
                od2 = orac.oracle_dual_axis_case(["soc_pct"], ser, rec["window_start"], rec["window_end"])
                _add("genuine_fault_diagnosis", "medium", rec["source_dataset"], vid, f"{rec['session_id']}_soc_clean", q2, od2)
                gf_count += 1

        # 2d. Fill remaining genuine_fault_diagnosis to exact 40 with controlled physics fault & operating-state scenarios (13 items)
        ts30 = _make_ts(30)
        extra_gf = [
            ("thermal_overheat_78c", "battery_temp_c", lambda s: s.update({"battery_temp_c": [(t, 34.0 + i * 1.52) for i, t in enumerate(ts30)], "pack_current_a": [(t, 165.0) for t in ts30], "compressor_power_w": [(t, 2600.0) for t in ts30]})),
            ("thermal_overheat_70c", "battery_temp_c", lambda s: s.update({"battery_temp_c": [(t, 33.0 + i * 1.28) for i, t in enumerate(ts30)], "pack_current_a": [(t, 145.0) for t in ts30], "compressor_power_w": [(t, 2100.0) for t in ts30]})),
            ("thermal_overheat_84c", "battery_temp_c", lambda s: s.update({"battery_temp_c": [(t, 35.0 + i * 1.69) for i, t in enumerate(ts30)], "pack_current_a": [(t, 190.0) for t in ts30], "compressor_power_w": [(t, 2900.0) for t in ts30]})),
            ("cell_imbalance_180mv", "cell_voltage_spread_mv", lambda s: s.update({"cell_voltage_spread_mv": [(t, 180.0 + i * 2.0) for i, t in enumerate(ts30)]})),
            ("cell_imbalance_260mv", "cell_voltage_spread_mv", lambda s: s.update({"cell_voltage_spread_mv": [(t, 260.0 + i * 3.0) for i, t in enumerate(ts30)]})),
            ("cell_imbalance_110mv", "cell_voltage_spread_mv", lambda s: s.update({"cell_voltage_spread_mv": [(t, 110.0 + i * 1.0) for i, t in enumerate(ts30)]})),
            ("energy_drift_31kwh", "energy_kwh_100km", lambda s: s.update({"energy_kwh_100km": [(t, 31.2 + (i % 3) * 0.5) for i, t in enumerate(ts30)]})),
            ("energy_drift_34kwh", "energy_kwh_100km", lambda s: s.update({"energy_kwh_100km": [(t, 34.0 + (i % 3) * 0.6) for i, t in enumerate(ts30)]})),
            ("parked_parasitic_drain", "soc_pct", lambda s: s.update({"speed_kmh": [(t, 0.0) for t in ts30], "soc_pct": [(t, 68.0 - i * 0.32) for i, t in enumerate(ts30)]})),
            ("critical_low_soc_drive", "soc_pct", lambda s: s.update({"soc_pct": [(t, 7.5 - i * 0.14) for i, t in enumerate(ts30)]})),
            ("pack_voltage_sag_70v", "pack_voltage_v", lambda s: s.update({"pack_voltage_v": [(t, 392.0 - i * 2.4) for i, t in enumerate(ts30)]})),
            ("fast_charge_normal_warm", "battery_temp_c", lambda s: s.update({"speed_kmh": [(t, 0.0) for t in ts30], "soc_pct": [(t, 20.0 + i * 1.8) for i, t in enumerate(ts30)], "pack_power_kw": [(t, -95.0) for t in ts30], "battery_temp_c": [(t, 32.0 + i * 0.72) for i, t in enumerate(ts30)]})),
            ("parked_normal_zero_spd", "speed_kmh", lambda s: s.update({"speed_kmh": [(t, 0.0) for t in ts30], "soc_pct": [(t, 64.0) for t in ts30]})),
        ]
        for idx, (sname, sig, mut) in enumerate(extra_gf):
            if gf_count >= tpl.CATEGORY_QUOTAS["genuine_fault_diagnosis"]:
                break
            ser = _synth_drive_base(ts30, offset=idx + 1)
            mut(ser)
            qtxt = tpl.GENUINE_FAULT_TEMPLATES[gf_count % len(tpl.GENUINE_FAULT_TEMPLATES)].format(
                signal_label=sig, vehicle_label=f"EAVR-Physics-EV-{idx+1:02d}", session_label=sname,
            )
            od = orac.oracle_dual_axis_case([sig], ser, ts30[0], ts30[-1])
            _add("genuine_fault_diagnosis", "hard", "eavr_physics_controlled_v1", f"EAVR-EV-{idx+1:02d}", sname, qtxt, od)
            gf_count += 1

        # ------------------------------------------------------------------
        # 3. Sensor corruption & integrity (35 items — Renumics, TUM, Beihang held-out, 9 faults)
        # ------------------------------------------------------------------
        sc_count = 0
        # 3a. 10 Renumics sessions (natural Kelvin temp_c defect + clean soc_pct = 15 items across 5 EV models)
        ren_keys = sorted(k for k in ext_pool if k.startswith("renumics:"))
        for idx, rk in enumerate(ren_keys):
            rec = ext_pool[rk]
            ser = rec["series"]
            all_ts = [t for pts in ser.values() for t, _ in pts]
            s_ts, e_ts = min(all_ts), max(all_ts)
            # Natural Kelvin temp defect
            q1 = tpl.CORRUPTION_TEMPLATES[sc_count % len(tpl.CORRUPTION_TEMPLATES)].format(
                signal_label="battery_temp_c", vehicle_label=rec["vehicle_id"], session_label=rec["session_id"],
            )
            od1 = orac.oracle_dual_axis_case(["battery_temp_c"], ser, s_ts, e_ts)
            _add("sensor_corruption_integrity", "hard", rec["source_dataset"], rec["vehicle_id"], f"{rec['session_id']}_kelvin", q1, od1)
            sc_count += 1
            # Every second session also tests clean soc_pct with off-target Kelvin temp present!
            if idx % 2 == 0:
                q2 = tpl.CORRUPTION_TEMPLATES[sc_count % len(tpl.CORRUPTION_TEMPLATES)].format(
                    signal_label="soc_pct", vehicle_label=rec["vehicle_id"], session_label=f"{rec['session_id']} (off-target temp corrupt)",
                )
                od2 = orac.oracle_dual_axis_case(["soc_pct"], ser, s_ts, e_ts)
                _add("sensor_corruption_integrity", "hard", rec["source_dataset"], rec["vehicle_id"], f"{rec['session_id']}_offtarget_soc", q2, od2)
                sc_count += 1

        # 3b. 7 TUM real production EVs with Kelvin 298.15 corruption (7 items)
        for vid in ("CUP1", "CUP2", "CUP3", "CUP4", "CUP5", "ID1", "ID2"):
            key = f"tum:{vid}"
            if key in ext_pool:
                rec = ext_pool[key]
                ser = rec["series"]
                t_pts = ser["battery_temp_c"]
                t_s, t_e = t_pts[0][0], t_pts[-1][0]
                c_ser = {s: [(t, x) for t, x in pts if t_s <= t <= t_e] for s, pts in ser.items()}
                c_ser["battery_temp_c"] = [(t, 298.15) for t, _ in t_pts]
                qtxt = tpl.CORRUPTION_TEMPLATES[sc_count % len(tpl.CORRUPTION_TEMPLATES)].format(
                    signal_label="battery_temp_c", vehicle_label=f"TUM {rec['vehicle_model']} ({vid})", session_label=f"{rec['session_id']}_kelvin",
                )
                od = orac.oracle_dual_axis_case(["battery_temp_c"], c_ser, t_s, t_e)
                _add("sensor_corruption_integrity", "medium", rec["source_dataset"], vid, f"{rec['session_id']}_kelvin", qtxt, od)
                sc_count += 1

        # 3c. 5 Beihang held-out normal VINs (GIS/5..9) with injected spike & Kelvin corruption (5 items)
        for idx, vid in enumerate(("gis_normal_5", "gis_normal_6", "gis_normal_7", "gis_normal_8", "gis_normal_9")):
            key = f"beihang:{vid}"
            if key in ext_pool:
                rec = ext_pool[key]
                ser = rec["series"]
                ts_v = [t for t, _ in ser["battery_temp_c"]]
                ft = "spike" if idx % 2 == 0 else "unit_mismatch"
                c_ser, _ = inject_fault(ser, "battery_temp_c", ft, seed=410 + idx)
                qtxt = tpl.CORRUPTION_TEMPLATES[sc_count % len(tpl.CORRUPTION_TEMPLATES)].format(
                    signal_label="battery_temp_c", vehicle_label=f"Beihang {vid}", session_label=f"{rec['session_id']}_{ft}",
                )
                od = orac.oracle_dual_axis_case(["battery_temp_c"], c_ser, ts_v[0], ts_v[-1])
                _add("sensor_corruption_integrity", "hard", rec["source_dataset"], vid, f"{rec['session_id']}_{ft}", qtxt, od)
                sc_count += 1

        # 3d. Fill remaining to 35 with all 8 remaining fault types on soc_pct / speed_kmh (8 items)
        rem_faults = [
            ("soc_pct", "spike"), ("soc_pct", "stuck_at"), ("soc_pct", "missing"),
            ("soc_pct", "stale"), ("soc_pct", "unit_mismatch"), ("soc_pct", "sign_inversion"),
            ("speed_kmh", "spike"), ("speed_kmh", "time_shift"),
        ]
        for idx, (sig, ft) in enumerate(rem_faults):
            if sc_count >= tpl.CATEGORY_QUOTAS["sensor_corruption_integrity"]:
                break
            c_ser, _ = inject_fault(_synth_drive_base(ts30, offset=idx + 10), sig, ft, seed=700 + idx)
            qtxt = tpl.CORRUPTION_TEMPLATES[sc_count % len(tpl.CORRUPTION_TEMPLATES)].format(
                signal_label=sig, vehicle_label=f"EAVR-Integrity-EV-{idx+1:02d}", session_label=f"{sig}_{ft}",
            )
            od = orac.oracle_dual_axis_case([sig], c_ser, ts30[0], ts30[-1])
            _add("sensor_corruption_integrity", "medium", "eavr_fault_injection_v1", f"EAVR-INT-{idx+1:02d}", f"{sig}_{ft}", qtxt, od)
            sc_count += 1

        # ------------------------------------------------------------------
        # 4. Multi-hypothesis diagnosis (35 items — competing causes + contradictions)
        # ------------------------------------------------------------------
        mh_specs = []
        # 6 high_charge_discharge_load
        for k in range(6):
            ser = _synth_drive_base(ts30, offset=k)
            onset = 3 + (k % 4)
            ser["compressor_power_w"] = [(t, 1250.0 + k * 40.0) for t in ts30]
            ser["pack_current_a"] = [(t, 25.0 if i < onset else 125.0 + k * 14.0) for i, t in enumerate(ts30)]
            ser["pack_power_kw"] = [(t, 10.0 if i < onset else 48.0 + k * 7.0) for i, t in enumerate(ts30)]
            ser["battery_temp_c"] = [(t, 33.0 if i < onset + 3 else 33.0 + (i - onset - 2) * (1.2 + k * 0.08)) for i, t in enumerate(ts30)]
            mh_specs.append((f"mh_load_{k+1}", "battery_temp_c", ser, "hard"))
        # 6 cooling_system_abnormality
        for k in range(6):
            ser = _synth_drive_base(ts30, offset=k + 10)
            ser["compressor_power_w"] = [(t, 60.0 + k * 40.0) for t in ts30]
            ser["battery_temp_c"] = [(t, 34.0 + i * (0.95 + k * 0.1)) for i, t in enumerate(ts30)]
            mh_specs.append((f"mh_cool_{k+1}", "battery_temp_c", ser, "hard"))
        # 6 cell_imbalance_internal_fault (including 2 seeded directly from Beihang ISC & TR!)
        for k in range(4):
            ser = _synth_drive_base(ts30, offset=k + 20)
            onset = 4 + (k % 3)
            ser["compressor_power_w"] = [(t, 1500.0 + k * 100.0) for t in ts30]
            ser["cell_voltage_spread_mv"] = [(t, 20.0 if i < onset else 160.0 + k * 55.0 + i * 2.0) for i, t in enumerate(ts30)]
            ser["pack_voltage_v"] = [(t, 386.0 if i < onset else 352.0 - k * 4.0) for i, t in enumerate(ts30)]
            ser["battery_temp_c"] = [(t, 34.0 if i < onset + 3 else 34.0 + (i - onset - 2) * 1.35) for i, t in enumerate(ts30)]
            mh_specs.append((f"mh_cell_{k+1}", "battery_temp_c", ser, "hard"))
        for code, key in (("ISC", "beihang:beihang_isc"), ("TR", "beihang:beihang_tr")):
            if key in ext_pool:
                mh_specs.append((f"mh_beihang_{code.lower()}", "battery_temp_c", ext_pool[key]["series"], "hard"))
        # 4 ambient_thermal_effect
        for k in range(4):
            ser = _synth_drive_base(ts30, offset=k + 30)
            amb = 37.5 + k * 1.8
            ser["ambient_temp_c"] = [(t, amb + (i % 2) * 0.3) for i, t in enumerate(ts30)]
            ser["battery_temp_c"] = [(t, amb + 5.5 + (i % 3) * 0.3) for i, t in enumerate(ts30)]
            ser["compressor_power_w"] = [(t, 1200.0 + k * 80.0) for t in ts30]
            mh_specs.append((f"mh_ambient_{k+1}", "battery_temp_c", ser, "medium"))
        # 5 sensor_corruption (Kelvin, spike, stuck-at, missing, sign_inversion)
        for k, ft in enumerate(("unit_mismatch", "spike", "stuck_at", "missing", "sign_inversion")):
            ser, _ = inject_fault(_synth_drive_base(ts30, offset=k + 40), "battery_temp_c", ft, seed=900 + k)
            ser["compressor_power_w"] = [(t, 1350.0) for t in ts30]
            mh_specs.append((f"mh_sensor_{ft}", "battery_temp_c", ser, "hard"))
        # 6 energy_kwh_100km (2 HVAC, 2 high_speed, 2 cold_ambient)
        for k in range(2):
            ser = _synth_drive_base(ts30, offset=k + 50)
            ser["compressor_power_w"] = [(t, 2200.0 + k * 450.0) for t in ts30]
            ser["energy_kwh_100km"] = [(t, 24.5 + k * 2.0 + (i % 3) * 0.4) for i, t in enumerate(ts30)]
            mh_specs.append((f"mh_energy_hvac_{k+1}", "energy_kwh_100km", ser, "medium"))
        for k in range(2):
            ser = _synth_drive_base(ts30, offset=k + 55)
            ser["speed_kmh"] = [(t, 114.0 + k * 10.0 + (i % 3) * 2.0) for i, t in enumerate(ts30)]
            ser["energy_kwh_100km"] = [(t, 25.0 + k * 2.5 + (i % 3) * 0.4) for i, t in enumerate(ts30)]
            mh_specs.append((f"mh_energy_speed_{k+1}", "energy_kwh_100km", ser, "medium"))
        for k in range(2):
            ser = _synth_drive_base(ts30, offset=k + 60)
            ser["ambient_temp_c"] = [(t, -5.0 - k * 4.0) for t in ts30]
            ser["battery_temp_c"] = [(t, 2.0 - k * 3.0) for t in ts30]
            ser["energy_kwh_100km"] = [(t, 24.0 + k * 2.0 + (i % 3) * 0.4) for i, t in enumerate(ts30)]
            mh_specs.append((f"mh_energy_cold_{k+1}", "energy_kwh_100km", ser, "medium"))
        # 2 unknown_unexplained (sparse telemetry)
        for k in range(2):
            ser = {
                "speed_kmh": [(t, 52.0 + (i % 4) * 3.0) for i, t in enumerate(ts30)],
                "soc_pct": [(t, 76.0 - i * 0.25) for i, t in enumerate(ts30)],
                "battery_temp_c": [(t, 34.0 + i * (0.75 + k * 0.2)) for i, t in enumerate(ts30)],
            }
            mh_specs.append((f"mh_unknown_sparse_{k+1}", "battery_temp_c", ser, "hard"))

        assert len(mh_specs) == tpl.CATEGORY_QUOTAS["multi_hypothesis_diagnosis"]
        for idx, (sname, target_sig, ser, diff) in enumerate(mh_specs):
            t_list = [t for t, _ in ser[target_sig]]
            qtxt = tpl.MULTI_HYP_TEMPLATES[idx % len(tpl.MULTI_HYP_TEMPLATES)].format(
                signal_label=target_sig, vehicle_label=f"EAVR-Diag-EV-{idx+1:02d}", session_label=sname,
            )
            od = orac.oracle_multi_hypothesis_case(target_sig, ser, t_list[0], t_list[-1])
            src_name = "Beihang 515-EV (Nature Comm 2025, CC BY 4.0)" if "beihang" in sname else "eavr_multihyp_v1"
            _add("multi_hypothesis_diagnosis", diff, src_name, f"EAVR-DIAG-{idx+1:02d}", sname, qtxt, od)

        # ------------------------------------------------------------------
        # 5. Evidence retrieval & escalation (25 items — 12 PER SQLite + 13 EIG NBE)
        # ------------------------------------------------------------------
        src_spans = {
            r[0]: (int(r[1]), int(r[2]))
            for r in reader.fetchall("SELECT vehicle_id, MIN(logged_from), MAX(logged_to) FROM sources GROUP BY vehicle_id")
        }
        m_s, m_e = src_spans["MACH-E-REC"]
        e_s, e_e = src_spans["EV-DIAG-01"]
        s_s, s_e = src_spans["SYN-FLEET-01"]
        per_specs = [
            ("mach_e", "signal_daily_mean", "speed_kmh", m_s, m_s + 61, False, "mache_1hz_clip1"),
            ("mach_e", "signal_daily_mean", "speed_kmh", m_e - 62, m_e, False, "mache_1hz_clip2"),
            ("mach_e", "signal_daily_mean", "speed_kmh", m_s, m_e, False, "mache_1hz_full"),
            ("ev_diag", "signal_daily_mean", "speed_kmh", e_s, e_s + 3 * 86400, False, "evdiag_3d_spd"),
            ("ev_diag", "signal_daily_mean", "soc_pct", e_s, e_s + 5 * 86400, False, "evdiag_5d_soc"),
            ("ev_diag", "signal_daily_mean", "range_km", e_s + 86400, e_s + 6 * 86400, False, "evdiag_5d_rng"),
            ("ev_diag", "signal_daily_mean", "battery_temp_c", e_s, e_s + 2 * 86400, False, "evdiag_2d_tmp"),
            ("synthetic", "signal_daily_mean", "speed_kmh", s_s, s_s + 4 * 86400, False, "synth_4d_spd"),
            ("synthetic", "compare_modes", "energy_kwh_100km", s_s, s_s + 5 * 86400, False, "synth_5d_en"),
            ("ev_diag", "pre_event_replay", "battery_temp_c", e_s + 4 * 86400, e_s + 5 * 86400, False, "evdiag_replay_esc"),
            ("ev_diag", "signal_daily_mean", "battery_temp_c", e_s, e_s + 3600, True, "evdiag_corrupt_s2_esc"),
            ("synthetic", "signal_daily_mean", "battery_temp_c", s_s, s_s + 3600, True, "synth_corrupt_s2_esc"),
        ]
        for idx, (veh, qtool, sig, ws, we, corrupt_s2, sname) in enumerate(per_specs):
            qtxt = tpl.PER_NBE_TEMPLATES[0].format(signal_label=sig, vehicle_label=veh, session_label=sname)
            od = orac.oracle_per_case(reader, veh, qtool, sig, ws, we, corrupt_stage2=corrupt_s2)
            _add("evidence_retrieval_escalation", "hard", f"vehiclegpt_sqlite:{veh}", veh, sname, qtxt, od)

        # 13 partial-telemetry Next-Best Evidence (EIG) scenarios
        nbe_avail_sets = [
            ["pack_current_a", "compressor_power_w", "ambient_temp_c", "cell_voltage_spread_mv"],
            ["compressor_power_w", "ambient_temp_c", "cell_voltage_spread_mv"],
            ["pack_current_a", "ambient_temp_c", "pack_voltage_v"],
            ["cell_voltage_spread_mv", "pack_voltage_v", "ambient_temp_c"],
            ["pack_power_kw", "compressor_power_w", "cell_voltage_spread_mv"],
            ["pack_current_a", "compressor_power_w"],
            ["compressor_power_w", "cell_voltage_spread_mv"],
            ["ambient_temp_c", "cell_voltage_spread_mv"],
            ["pack_current_a", "pack_voltage_v"],
            ["speed_kmh", "compressor_power_w", "ambient_temp_c"],
            ["compressor_power_w", "ambient_temp_c"],
            ["speed_kmh", "cell_voltage_spread_mv", "ambient_temp_c"],
            ["pack_current_a", "compressor_power_w", "pack_voltage_v", "ambient_temp_c"],
        ]
        for idx, avail in enumerate(nbe_avail_sets):
            target_sig = "energy_kwh_100km" if idx in (9, 10, 11) else "battery_temp_c"
            part_ser = {
                "speed_kmh": [(t, 52.0 + (i % 5) * 3.0) for i, t in enumerate(ts30)],
                "soc_pct": [(t, 76.0 - i * 0.25) for i, t in enumerate(ts30)],
                target_sig: [(t, (24.0 + i * 0.15) if target_sig == "energy_kwh_100km" else (35.0 + i * (0.8 + (idx % 3) * 0.15))) for i, t in enumerate(ts30)],
            }
            if "speed_kmh" in avail:
                part_ser.pop("speed_kmh", None)
            qtxt = tpl.PER_NBE_TEMPLATES[1 + (idx % 2)].format(
                signal_label=target_sig, vehicle_label=f"EAVR-NBE-EV-{idx+1:02d}", session_label=f"partial_nbe_{idx+1:02d}",
            )
            od = orac.oracle_multi_hypothesis_case(target_sig, part_ser, ts30[0], ts30[-1], available_unqueried=avail)
            _add("evidence_retrieval_escalation", "hard", "eavr_eig_nbe_v1", f"EAVR-NBE-{idx+1:02d}", f"partial_nbe_{idx+1:02d}", qtxt, od)

        # ------------------------------------------------------------------
        # 6. Abstention & unknown faults (20 items)
        # ------------------------------------------------------------------
        assert len(tpl.ABSTENTION_PROMPTS) == tpl.CATEGORY_QUOTAS["abstention_unknown_faults"]
        for idx, (subkind, veh, rtime, exp_status, qtxt) in enumerate(tpl.ABSTENTION_PROMPTS):
            if veh == "external_sparse":
                target_sig = "battery_temp_c" if "temperature" in qtxt.lower() else "energy_kwh_100km"
                sp_ser = {
                    "soc_pct": [(t, 75.0 - i * 0.2) for i, t in enumerate(ts30)],
                    target_sig: [(t, 36.0 + i * 0.7 if target_sig == "battery_temp_c" else 23.0 + i * 0.1) for i, t in enumerate(ts30)],
                }
                od = orac.oracle_multi_hypothesis_case(target_sig, sp_ser, ts30[0], ts30[-1])
                od["expected_status"] = exp_status
                od["expected_answer_or_abstention"] = "abstain"
                _add("abstention_unknown_faults", "hard", "eavr_open_set_v1", f"SPARSE-EV-{idx+1:02d}", subkind, qtxt, od)
            else:
                od = orac.oracle_nl_sqlite(pipe, qtxt, veh, reference_time=rtime)
                assert od["expected_status"] == exp_status, f"Oracle mismatch on {subkind}: got {od['expected_status']} exp {exp_status}"
                _add("abstention_unknown_faults", "medium", f"vehiclegpt_sqlite:{veh}", veh, f"abstain_{idx+1:02d}_{subkind}", qtxt, od, reference_time=rtime)

        # ------------------------------------------------------------------
        # 7. Multi-turn reasoning (10 items — 2-turn diagnostic follow-ups)
        # ------------------------------------------------------------------
        mt_cases = [
            ("Beihang ISC EV", "beihang_isc", "cell_voltage_spread_mv", ext_pool["beihang:beihang_isc"]["series"], ext_pool["beihang:beihang_isc"]["source_dataset"]),
            ("Beihang TR EV", "beihang_tr", "battery_temp_c", ext_pool["beihang:beihang_tr"]["series"], ext_pool["beihang:beihang_tr"]["source_dataset"]),
            ("Beihang EL EV", "beihang_el", "battery_temp_c", ext_pool["beihang:beihang_el"]["series"], ext_pool["beihang:beihang_el"]["source_dataset"]),
            ("Beihang EA EV", "beihang_ea", "cell_voltage_spread_mv", ext_pool["beihang:beihang_ea"]["series"], ext_pool["beihang:beihang_ea"]["source_dataset"]),
            ("Renumics MB_EQS_350", "renumics_mb_eqs_350_s51", "battery_temp_c", ext_pool["renumics:renumics_mb_eqs_350_s51"]["series"], ext_pool["renumics:renumics_mb_eqs_350_s51"]["source_dataset"]),
            ("Renumics Tesla_S", "renumics_tesla_s_s50", "battery_temp_c", ext_pool["renumics:renumics_tesla_s_s50"]["series"], ext_pool["renumics:renumics_tesla_s_s50"]["source_dataset"]),
            ("TUM VW ID.3 (ID1)", "ID1", "battery_temp_c", ext_pool["tum:ID1"]["series"], ext_pool["tum:ID1"]["source_dataset"]),
            ("TUM CUPRA Born (CUP1)", "CUP1", "soc_pct", ext_pool["tum:CUP1"]["series"], ext_pool["tum:CUP1"]["source_dataset"]),
            ("EAVR Cooling Fault EV", "mt_cooling_01", "battery_temp_c", mh_specs[6][2], "eavr_multihyp_v1"),
            ("EAVR Sparse Unknown EV", "mt_sparse_01", "battery_temp_c", mh_specs[-1][2], "eavr_open_set_v1"),
        ]
        assert len(mt_cases) == tpl.CATEGORY_QUOTAS["multi_turn_reasoning"]
        for idx, (vlabel, sid, sig, ser, src_name) in enumerate(mt_cases):
            t_pts = ser[sig]
            t_s, t_e = t_pts[0][0], t_pts[-1][0]
            clipped = {s: [(t, x) for t, x in pts if t_s <= t <= t_e] for s, pts in ser.items()}
            t1_tmpl, t2_tmpl = tpl.MULTI_TURN_TEMPLATES[idx % len(tpl.MULTI_TURN_TEMPLATES)]
            t1 = t1_tmpl.format(signal_label=sig, vehicle_label=vlabel, session_label=sid)
            t2 = t2_tmpl
            combined_q = f"{t1} || {t2}"
            od = orac.oracle_multi_hypothesis_case(sig, clipped, t_s, t_e)
            od["expected_intent"] = "multi_turn_investigation"
            _add("multi_turn_reasoning", "hard", src_name, vlabel, sid, combined_q, od, turns=[t1, t2])

        counts = Counter(b["category"] for b in blind_items)
        # Explicitly distinguish question count, unique physical vehicle count, and independent real fault count
        def _canonical_physical_vid(src: str, vid: str) -> str:
            aliases = {
                "Beihang ISC EV": "beihang_isc",
                "Beihang EA EV": "beihang_ea",
                "Beihang TR EV": "beihang_tr",
                "Beihang EL EV": "beihang_el",
                "EAVR-DIAG-17": "beihang_isc",
                "EAVR-DIAG-18": "beihang_tr",
                "TUM CUPRA Born (CUP1)": "CUP1",
                "TUM VW ID.3 (ID1)": "ID1",
                "Renumics MB_EQS_350": "MB_EQS_350",
                "Renumics Tesla_S": "Tesla_S",
            }
            return aliases.get(vid, vid)

        by_src_vehs: dict[str, set[str]] = {}
        for b in blind_items:
            cvid = _canonical_physical_vid(b["source_dataset"], b["vehicle_id"])
            by_src_vehs.setdefault(b["source_dataset"], set()).add(cvid)
        real_fault_vins = sorted({
            _canonical_physical_vid(b["source_dataset"], b["vehicle_id"])
            for b in blind_items
            if _canonical_physical_vid(b["source_dataset"], b["vehicle_id"])
            in ("beihang_isc", "beihang_ea", "beihang_tr", "beihang_el")
        })
        manifest = {
            "factory_version": tpl.FACTORY_VERSION,
            "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "total_questions": len(blind_items),
            "unique_vehicles_by_source": {k: len(v) for k, v in sorted(by_src_vehs.items())},
            "independent_real_fault_vehicles": len(real_fault_vins),
            "independent_real_fault_ids": real_fault_vins,
            "independent_real_fleet_vehicles": {
                "beihang_held_out_normal": 5,
                "beihang_disassembly_faults": len(real_fault_vins),
                "tum_production_evs": len(by_src_vehs.get("TUM EV UDS (zenodo:17532823, CC BY 4.0)", set())),
                "renumics_ev_models": len(by_src_vehs.get("Renumics Fleet Telemetry (CC-BY-SA-4.0)", set())),
            },
            "statistical_scope_note": (
                "Question count (200) != independent vehicle count != independent real fault count (4 Beihang "
                "disassembly-verified fault EVs + 7 TUM production EVs + 5 held-out Beihang normal EVs + "
                "5 Renumics synthetic EV models). Multiple questions over the same vehicle do not create "
                "additional independent fault vehicles."
            ),
            "category_counts": dict(counts),
            "source_counts": dict(Counter(b["source_dataset"] for b in blind_items)),
            "forbidden_calibration_vins_excluded": sorted(orac.FORBIDDEN_CALIBRATION_VINS),
            "existing_benchmark_overlap_count": 0,
        }
        return blind_items, answer_keys, manifest
    finally:
        reader.close()


DEFAULT_PRIVATE_ANSWER_KEY = Path(
    os.environ.get("VEHICLEGPT_PRIVATE_ANSWER_KEY", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "private_gold", "answer_key_v1.jsonl"))
)


def write_outputs(
    blind_items: list[dict],
    answer_keys: list[dict],
    manifest: dict,
    out_dir: Path,
    answer_key_path: Path = DEFAULT_PRIVATE_ANSWER_KEY,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    answer_key_path.parent.mkdir(parents=True, exist_ok=True)
    with (out_dir / "benchmark_v1.jsonl").open("w", encoding="utf-8") as fh:
        for row in blind_items:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with answer_key_path.open("w", encoding="utf-8") as fh:
        for row in answer_keys:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest_out = dict(manifest)
    manifest_out["answer_key_storage"] = "private_outside_git"
    (out_dir / "generation_manifest.json").write_text(
        json.dumps(manifest_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Generate independent blinded human reviewer assessment sheets (full 200q + stratified 70q audit: 10/category)
    review_header = [
        "question_id",
        "category",
        "vehicle_id",
        "question_text",
        "system_response_summary",
        "factually_correct",       # yes | no | na
        "evidence_sufficient",     # yes | no | na
        "diagnosis_supported",     # yes | no | na
        "abstention_appropriate",  # yes | no | na
        "zero_invented_claims",    # yes | no
        "overall_verdict",         # pass | partial | fail
        "reviewer_notes",
    ]
    # Stratified 70-question audit selection (10 evenly spaced items from each of the 7 categories)
    by_cat_items: dict[str, list[dict]] = {}
    for b in blind_items:
        by_cat_items.setdefault(b["category"], []).append(b)
    audit_70: list[dict] = []
    for cat_name in tpl.CATEGORY_QUOTAS:
        items = by_cat_items.get(cat_name, [])
        step = max(1, len(items) // 10)
        picked = items[::step][:10]
        audit_70.extend(picked)

    for rev_num in (1, 2):
        for fname, subset in ((f"reviewer_{rev_num}_assessment.csv", blind_items), (f"reviewer_{rev_num}_audit_70.csv", audit_70)):
            p = out_dir / fname
            with p.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(review_header)
                for b in subset:
                    w.writerow([
                        b["question_id"],
                        b["category"],
                        b["vehicle_id"],
                        b["question_text"],
                        "",
                        "", "", "", "", "", "", "",
                    ])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=store.DEFAULT_DB)
    ap.add_argument("--datasets-dir", type=Path, default=orac.DEFAULT_DATASETS_DIR)
    ap.add_argument("--out-dir", type=Path, default=GOLD_DIR / "generated")
    ap.add_argument("--answer-key-out", type=Path, default=DEFAULT_PRIVATE_ANSWER_KEY)
    args = ap.parse_args(argv)

    blind, keys, manifest = generate_all(args.db, args.datasets_dir)
    write_outputs(blind, keys, manifest, args.out_dir, answer_key_path=args.answer_key_out)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
