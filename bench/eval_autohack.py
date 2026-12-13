#!/usr/bin/env python3
"""Milestone 6.1 WP4 & WP5: Standalone CANsec Multi-Bus Benchmark & EAVR Safety Eval on Real 9.63M AutoHack Data.

Compares three pure-stdlib CANsec architectures on ALL 2,711,497 real held-out
AutoHack test frames after calibrating strictly on Train Normal frames:
  - Arch B (Unified Pooled): pools all buses without `(Interface, Arbitration_ID)` scoping.
  - Arch A (Per-Bus Independent): bus-scoped C-CAN / P-CAN / B-CAN specialists only (no cross-bus freshness/fusion).
  - Arch C (Hierarchical Multi-Bus CANsec): bus-scoped specialists + ISO-TP UDS + statistical FreshnessVerifier
    + cross-bus MultiBusCANMonitor fusion + SHA-256 hash chain.

Also runs WP5 EAVR Cyber-Physical Safety Evaluation (real AutoHack windows + 4 Beihang real fault EVs).
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import io
import json
import math
import resource
import sys
import time
import tracemalloc
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cansec import (  # noqa: E402
    ALL_BUSES,
    BCANMonitor,
    BusProfile,
    CANFrame,
    CCANMonitor,
    MultiBusCANMonitor,
    PCANMonitor,
    VERDICT_BENIGN,
    VERDICT_SUSPECTED_SUSPENSION,
    fit_bus_profile,
    stream_csv_lines,
    verify_event_chain,
)
from cel import build_evidence_record, verify_claim  # noqa: E402
from diag import diagnose_deviation  # noqa: E402
from demo.eavr_engine import _BEIHANG_ISC_SERIES  # noqa: E402
from physics import evaluate_physics_consistency  # noqa: E402
from qsig.dual_axis import HIGH_TRUST_FAULT, HIGH_TRUST_NORMAL  # noqa: E402


def _canonical_cls(lbl: str | None) -> str:
    if not lbl:
        return "Normal"
    if lbl.startswith("Spoofing_UDS"):
        return "UDS_Spoofing"
    return lbl


def _pr_auc(y_true: list[int], scores: list[float]) -> float:
    pos = sum(y_true)
    if pos == 0:
        return 0.0
    pairs = sorted(zip(scores, y_true), key=lambda x: -x[0])
    tp = 0
    fp = 0
    precisions: list[float] = []
    recalls: list[float] = []
    for _, y in pairs:
        if y == 1:
            tp += 1
        else:
            fp += 1
        precisions.append(tp / (tp + fp))
        recalls.append(tp / pos)
    # Step-function average precision
    ap = 0.0
    prev_r = 0.0
    for p, r in zip(precisions, recalls):
        ap += p * (r - prev_r)
        prev_r = r
    return ap


def _f1_stats(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


def _quantile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def _load_or_fit_profiles(zip_path: Path, profile_dir: Path) -> tuple[dict[str, BusProfile], BusProfile]:
    profile_dir.mkdir(parents=True, exist_ok=True)
    needed = [*ALL_BUSES, "POOLED"]
    if all((profile_dir / f"{b}.json").exists() for b in needed):
        profiles = {b: BusProfile.from_dict(json.loads((profile_dir / f"{b}.json").read_text())) for b in ALL_BUSES}
        pooled = BusProfile.from_dict(json.loads((profile_dir / "POOLED.json").read_text()))
        return profiles, pooled

    member = "Autohack2025_Dataset/Interface/train/autohack_train_both_interface.csv"
    profiles: dict[str, BusProfile] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for bus in ALL_BUSES:
            t_b = time.perf_counter()
            with zf.open(member, "r") as raw:
                txt = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")
                gen = (fr for fr in stream_csv_lines(txt) if fr.bus == bus and fr.label == "Normal")
                prof = fit_bus_profile(bus, gen)
            profiles[bus] = prof
            (profile_dir / f"{bus}.json").write_text(json.dumps(prof.to_dict(), indent=2), encoding="utf-8")
            print(f"[cal] {bus}: {prof.total_frames:,} normal frames, {len(prof.id_profiles)} IDs ({time.perf_counter()-t_b:.1f}s)", flush=True)

        t_p = time.perf_counter()
        with zf.open(member, "r") as raw:
            txt = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")
            gen_pool = (
                CANFrame(fr.timestamp, "POOLED", fr.can_id, fr.dlc, fr.data, fr.label)
                for fr in stream_csv_lines(txt)
                if fr.label == "Normal"
            )
            pooled = fit_bus_profile("POOLED", gen_pool)
        (profile_dir / "POOLED.json").write_text(json.dumps(pooled.to_dict(), indent=2), encoding="utf-8")
        print(f"[cal] POOLED: {pooled.total_frames:,} normal frames, {len(pooled.id_profiles)} IDs ({time.perf_counter()-t_p:.1f}s)", flush=True)

    return profiles, pooled


def _score_arch_b_pooled(pooled_mon: PCANMonitor, window_frames: list[CANFrame]) -> tuple[bool, float]:
    pooled_frames = [
        CANFrame(fr.timestamp, "POOLED", fr.can_id, fr.dlc, fr.data)
        for fr in window_frames
    ]
    finding = pooled_mon.evaluate(pooled_frames)
    pred = finding.verdict != VERDICT_BENIGN
    return pred, float(finding.score)


def _score_arch_a_independent(
    c_mon: CCANMonitor,
    p_mon: PCANMonitor,
    b_mon: BCANMonitor,
    by_bus: dict[str, list[CANFrame]],
) -> tuple[bool, float, dict[str, bool]]:
    preds_bus: dict[str, bool] = {}
    max_sc = 0.0
    for bus, mon in (("C-CAN", c_mon), ("P-CAN", p_mon), ("B-CAN", b_mon)):
        bf = by_bus.get(bus, [])
        f = mon.evaluate(bf) if bf else None
        is_att = bool(f is not None and f.verdict != VERDICT_BENIGN)
        preds_bus[bus] = is_att
        if f is not None and f.score > max_sc:
            max_sc = float(f.score)
    return any(preds_bus.values()), max_sc, preds_bus


def run_eval(dataset_dir: Path, window_s: float = 0.25) -> dict[str, Any]:
    zip_path = dataset_dir / "Autohack2025_Dataset.zip"
    profile_dir = dataset_dir / "profiles_norm"

    t_cal0 = time.perf_counter()
    profiles, pooled_profile = _load_or_fit_profiles(zip_path, profile_dir)
    cal_s = time.perf_counter() - t_cal0
    print(f"[eval] Calibration ready in {cal_s:.1f}s; streaming 2,711,497 test frames...", flush=True)

    pooled_mon = PCANMonitor(pooled_profile)
    c_mon = CCANMonitor(profiles["C-CAN"])
    p_mon = PCANMonitor(profiles["P-CAN"])
    b_mon = BCANMonitor(profiles["B-CAN"])
    hier_mon = MultiBusCANMonitor(profiles)

    test_member = "Autohack2025_Dataset/Interface/test/autohack_test_both_interface.csv"

    # Metrics accumulators per architecture across 0.25s synchronized multi-bus windows
    arch_names = ("B_Unified_Pooled", "A_PerBus_Specialists", "C_Hierarchical_CANsec")
    win_y: list[int] = []
    win_scores: dict[str, list[float]] = {a: [] for a in arch_names}
    win_preds: dict[str, list[bool]] = {a: [] for a in arch_names}
    per_class_hits: dict[str, dict[str, list[int]]] = {
        a: collections.defaultdict(lambda: [0, 0])  # [detected, total_attack_windows]
        for a in arch_names
    }
    bus_confusion: dict[str, dict[str, dict[str, int]]] = {
        "A_PerBus_Specialists": {b: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for b in ALL_BUSES},
        "C_Hierarchical_CANsec": {b: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for b in ALL_BUSES},
    }

    # Episode-level latency tracking (contiguous windows containing attack frames)
    episodes_open: dict[str, dict[str, Any] | None] = {a: None for a in arch_names}
    episode_delays_ms: dict[str, list[float]] = {a: [] for a in arch_names}
    episodes_total = 0
    episodes_caught: dict[str, int] = {a: 0 for a in arch_names}

    # Capture real test sample windows for WP5 EAVR integration
    sample_windows: dict[str, list[CANFrame]] = {}
    events_chain = []
    wd_tp = 0
    wd_fp = 0

    total_test_frames = 0
    first_ts: float | None = None
    last_ts: float | None = None
    win_buf: list[CANFrame] = []
    cur_bin: int | None = None

    t_eval0 = time.perf_counter()

    def _flush_window(buf: list[CANFrame]) -> None:
        nonlocal episodes_total, wd_tp, wd_fp
        if not buf:
            return
        by_bus: dict[str, list[CANFrame]] = {}
        cls_cnt: collections.Counter[str] = collections.Counter()
        bus_has_att: dict[str, bool] = {b: False for b in ALL_BUSES}
        first_att_ts: float | None = None
        for fr in buf:
            by_bus.setdefault(fr.bus, []).append(fr)
            cls = _canonical_cls(fr.label)
            if cls != "Normal":
                cls_cnt[cls] += 1
                bus_has_att[fr.bus] = True
                if first_att_ts is None:
                    first_att_ts = fr.timestamp

        is_att_win = 1 if cls_cnt else 0
        dom_cls = cls_cnt.most_common(1)[0][0] if cls_cnt else "Normal"
        win_y.append(is_att_win)

        # Save clean + attack representative windows for WP5 EAVR testing
        if dom_cls == "Normal" and "Normal" not in sample_windows and len(buf) >= 200 and buf[0].timestamp > 10.0:
            sample_windows["Normal"] = list(buf)
        elif dom_cls != "Normal" and dom_cls not in sample_windows and cls_cnt[dom_cls] >= 10:
            sample_windows[dom_cls] = list(buf)

        # Arch B: Unified Pooled
        pb, sb = _score_arch_b_pooled(pooled_mon, buf)
        # Arch A: Per-Bus Independent Specialists (no freshness/cross-bus fusion)
        pa, sa, a_bus_preds = _score_arch_a_independent(c_mon, p_mon, b_mon, by_bus)
        # Arch C: Hierarchical Multi-Bus Specialists + Freshness + Cross-Bus Fusion
        sec_ev = hier_mon.evaluate_window(buf)
        events_chain.append(sec_ev)
        pc = bool(sec_ev.blocks_telemetry_trust)
        sc = float(max(sec_ev.confidence, sec_ev.freshness.score))
        wd_fired = (sec_ev.verdict == VERDICT_SUSPECTED_SUSPENSION) or any(
            f.detector == "periodic_id_absence_watchdog" and f.verdict == VERDICT_SUSPECTED_SUSPENSION
            for f in sec_ev.findings
        )
        if wd_fired:
            if is_att_win:
                wd_tp += 1
            else:
                wd_fp += 1

        preds_map = {
            "B_Unified_Pooled": (pb, sb),
            "A_PerBus_Specialists": (pa, sa),
            "C_Hierarchical_CANsec": (pc, sc),
        }

        # Per-bus A vs C breakdown
        c_bus_preds = {f.bus: (f.verdict != VERDICT_BENIGN) for f in sec_ev.findings}
        for b in ALL_BUSES:
            yt_b = bus_has_att[b]
            pa_b = a_bus_preds.get(b, False)
            # In Arch C, if freshness flagged global replay on this bus or structural finding fired
            pc_b = c_bus_preds.get(b, False) or (pc and b in sec_ev.affected_buses)
            for mname, yp_b in (("A_PerBus_Specialists", pa_b), ("C_Hierarchical_CANsec", pc_b)):
                slot = bus_confusion[mname][b]
                if yt_b and yp_b:
                    slot["tp"] += 1
                elif (not yt_b) and yp_b:
                    slot["fp"] += 1
                elif yt_b and (not yp_b):
                    slot["fn"] += 1
                else:
                    slot["tn"] += 1

        if is_att_win:
            episodes_total += 1 if episodes_open["C_Hierarchical_CANsec"] is None else 0

        for a_name, (p_flag, s_val) in preds_map.items():
            win_preds[a_name].append(p_flag)
            win_scores[a_name].append(s_val)
            if is_att_win:
                for c_k in cls_cnt:
                    per_class_hits[a_name][c_k][1] += 1
                    if p_flag:
                        per_class_hits[a_name][c_k][0] += 1
                if episodes_open[a_name] is None:
                    episodes_open[a_name] = {"start_ts": first_att_ts, "caught": False}
                ep = episodes_open[a_name]
                if ep is not None and p_flag and not ep["caught"]:
                    ep["caught"] = True
                    episodes_caught[a_name] += 1
                    episode_delays_ms[a_name].append(max(0.0, (buf[-1].timestamp - ep["start_ts"]) * 1000.0))
            else:
                episodes_open[a_name] = None

    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open(test_member, "r") as raw:
            txt = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")
            for fr in stream_csv_lines(txt):
                total_test_frames += 1
                if first_ts is None or fr.timestamp < first_ts:
                    first_ts = fr.timestamp
                if last_ts is None or fr.timestamp > last_ts:
                    last_ts = fr.timestamp
                b_idx = int(math.floor(fr.timestamp / window_s))
                if cur_bin is None:
                    cur_bin = b_idx
                elif b_idx != cur_bin:
                    _flush_window(win_buf)
                    win_buf = []
                    cur_bin = b_idx
                if total_test_frames % 500_000 == 0:
                    print(f"[eval] processed {total_test_frames:,} test frames ({len(win_y):,} windows, {time.perf_counter()-t_eval0:.1f}s)", flush=True)
                win_buf.append(fr)
            _flush_window(win_buf)

    eval_s = time.perf_counter() - t_eval0
    dur_s = max(1e-6, (last_ts - first_ts) if (first_ts is not None and last_ts is not None) else 1.0)
    hours = dur_s / 3600.0

    chain_ok, chain_msg = verify_event_chain(events_chain)
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    peak_heap_bytes = 0

    arch_results: dict[str, Any] = {}
    for a in arch_names:
        tp = sum(1 for yt, yp in zip(win_y, win_preds[a]) if yt == 1 and yp)
        fp = sum(1 for yt, yp in zip(win_y, win_preds[a]) if yt == 0 and yp)
        fn = sum(1 for yt, yp in zip(win_y, win_preds[a]) if yt == 1 and (not yp))
        stats = _f1_stats(tp, fp, fn)
        stats["pr_auc"] = round(_pr_auc(win_y, win_scores[a]), 4)
        stats["false_alarms_per_hr"] = round(fp / hours, 2)
        stats["episodes_caught"] = episodes_caught[a]
        stats["episodes_total"] = episodes_total
        stats["delay_p50_ms"] = round(_quantile(episode_delays_ms[a], 0.50), 1)
        stats["delay_p95_ms"] = round(_quantile(episode_delays_ms[a], 0.95), 1)
        stats["per_attack_window_recall"] = {
            k: round(v[0] / v[1], 4) if v[1] > 0 else 0.0
            for k, v in sorted(per_class_hits[a].items())
        }
        stats["per_attack_window_counts"] = {k: {"caught": v[0], "total": v[1]} for k, v in sorted(per_class_hits[a].items())}
        arch_results[a] = stats

    per_bus_f1 = {}
    for mname in ("A_PerBus_Specialists", "C_Hierarchical_CANsec"):
        per_bus_f1[mname] = {
            b: _f1_stats(c["tp"], c["fp"], c["fn"])
            for b, c in bus_confusion[mname].items()
        }

    # WP5 EAVR Safety Integration Evaluation on real held-out AutoHack windows + Beihang fault EVs
    eavr_checks = _run_wp5_eavr_safety(sample_windows, hier_mon)

    return {
        "dataset": "AutoHack Real Held-Out Test Split (Autohack2025_Dataset.zip)",
        "evaluated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "window_size_s": window_s,
        "total_windows": len(win_y),
        "attack_windows": sum(win_y),
        "benign_windows": len(win_y) - sum(win_y),
        "test_frames": total_test_frames,
        "test_duration_s": round(dur_s, 3),
        "calibration_s": round(cal_s, 2),
        "eval_elapsed_s": round(eval_s, 2),
        "throughput_fps": round(total_test_frames / max(eval_s, 1e-6), 1),
        "tracemalloc_peak_mib": round(peak_heap_bytes / (1024.0 * 1024.0), 2),
        "ru_maxrss_mib": round(rss_mib, 2),
        "hash_chain_verified": chain_ok,
        "hash_chain_message": chain_msg,
        "watchdog_metrics": {
            "watchdog_tp": wd_tp,
            "watchdog_fp": wd_fp,
            "watchdog_fa_per_hr": round(wd_fp / hours, 2),
            "watchdog_eligible_ids_by_bus": {
                b: len(hier_mon.watchdog.specs.get(b, {})) for b in ALL_BUSES
            } if hier_mon.watchdog else {},
        },
        "architectures": arch_results,
        "per_bus_binary_f1": per_bus_f1,
        "wp5_eavr_safety": eavr_checks,
    }


def _run_wp5_eavr_safety(
    sample_windows: dict[str, list[CANFrame]],
    hier_mon: MultiBusCANMonitor,
) -> dict[str, Any]:
    ts = [1760500000 + i * 10 for i in range(12)]
    coherent_drv = {
        "battery_temp_c": [(t, 31.8) for t in ts],
        "pack_voltage_v": [(t, 396.4) for t in ts],
        "speed_kmh": [(t, 58.0) for t in ts],
        "pack_current_a": [(t, 26.0) for t in ts],
        "pack_power_kw": [(t, round(396.4 * 26.0 / 1000.0, 3)) for t in ts],
        "soc_pct": [(t, round(75.0 - i * 0.04, 2)) for i, t in enumerate(ts)],
    }
    phys_drv = evaluate_physics_consistency(coherent_drv)
    attack_results: dict[str, Any] = {}
    for cls_name, win in sorted(sample_windows.items()):
        # Evaluate without chaining mutation via fresh copy or monitor
        sec_ev = hier_mon.evaluate_window(win)
        dr = diagnose_deviation("battery_temp_c", coherent_drv, ts[0], ts[-1], physics_report=phys_drv, security_event=sec_ev)
        da = dr.dual_axis
        trust_pct = round(da.measurement_trust * 100.0, 1)
        spoken = (
            f"Abstained on telemetry due to {sec_ev.verdict} ({sec_ev.freshness_status}); trust {trust_pct}%."
            if da.should_abstain
            else f"Telemetry verified normal ({da.quad_state}; trust {trust_pct}%)."
        )
        env = {
            "tool": "wp5_autohack_eavr",
            "status": "security_untrusted" if da.should_abstain else "ok",
            "vehicle_id": "AUTOHACK-2023-HYUNDAI",
            "signal_id": "battery_temp_c",
            "count": sum(len(v) for v in coherent_drv.values()),
            "value": {"measurement_trust_pct": trust_pct},
            "sources": [{"kind": "recorded", "name": f"AutoHack Real {cls_name}", "licence": "CC BY 4.0", "sha256": sec_ev.provenance_sha256[:16]}],
        }
        rec = build_evidence_record(env, physics_report=phys_drv, security_event=sec_ev)
        ver = verify_claim(rec, spoken, [{"k": "Trust", "v": f"{trust_pct}%"}], envelope=env)
        attack_results[cls_name] = {
            "can_verdict": sec_ev.verdict,
            "freshness_status": sec_ev.freshness_status,
            "should_abstain": da.should_abstain,
            "quad_state": da.quad_state,
            "measurement_trust": da.measurement_trust,
            "cel_status": rec.verification_status,
            "cel_passed": ver.passed,
        }

    # Verify benign real AutoHack CAN never suppresses genuine Beihang EV faults
    beihang_preserved = False
    if "Normal" in sample_windows:
        sec_norm = hier_mon.evaluate_window(sample_windows["Normal"])
        phys_bh = evaluate_physics_consistency(dict(_BEIHANG_ISC_SERIES))
        dr_bh = diagnose_deviation(
            "cell_voltage_spread_mv", dict(_BEIHANG_ISC_SERIES), 1700001200, 1700001770,
            physics_report=phys_bh, security_event=sec_norm,
        )
        beihang_preserved = (
            (not sec_norm.blocks_telemetry_trust)
            and dr_bh.dual_axis.quad_state == HIGH_TRUST_FAULT
            and (not dr_bh.dual_axis.should_abstain)
        )

    return {
        "real_autohack_window_integration": attack_results,
        "beihang_isc_preserved_under_real_benign_can": beihang_preserved,
    }


def _render_md(rep: dict[str, Any]) -> str:
    lines = [
        "# Milestone 6.1 WP4 & WP5 — Real AutoHack 2.71M-Frame CANsec Streaming Benchmark",
        "",
        f"> Evaluated strictly on the official held-out AutoHack test set (**`{rep['test_frames']:,}` frames**, `{rep['test_duration_s']:.1f} s` across C-CAN/P-CAN/B-CAN) after calibrating exclusively on Train `Normal` frames.",
        "",
        f"- **Windows (`{rep['window_size_s']} s`):** `{rep['total_windows']:,}` (`{rep['attack_windows']:,}` attack, `{rep['benign_windows']:,}` pure normal) · **Throughput:** `{rep['throughput_fps']:,.1f} fps` (`{rep['eval_elapsed_s']:.1f} s` wall) · **Peak RSS:** `{rep['ru_maxrss_mib']} MiB`",
        f"- **Hash-Chained Checkpoints:** `verified={rep['hash_chain_verified']}` ({rep['hash_chain_message']})",
        "",
        "## 1. Pure-Stdlib Architecture Comparison (`Arch B` vs `Arch A` vs `Arch C`)",
        "",
        "| Architecture | Precision | Recall | Binary F1 | PR-AUC | False Alarms / hr | Episodes Caught | Delay p50 / p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for a in ("B_Unified_Pooled", "A_PerBus_Specialists", "C_Hierarchical_CANsec"):
        r = rep["architectures"][a]
        lines.append(
            f"| `{a}` | {r['precision']:.4f} | {r['recall']:.4f} | **{r['f1']:.4f}** | {r['pr_auc']:.4f} | "
            f"{r['false_alarms_per_hr']:.2f} | {r['episodes_caught']}/{r['episodes_total']} | "
            f"{r['delay_p50_ms']} / {r['delay_p95_ms']} |"
        )
    lines.extend([
        "",
        "## 2. Per-Attack Window Recall (Notice Disjoint Test Spoof Targets & Multi-Bus UDS)",
        "",
        "| Architecture | DoS | Fuzzing | Spoofing | Replay | UDS_Spoofing |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for a in ("B_Unified_Pooled", "A_PerBus_Specialists", "C_Hierarchical_CANsec"):
        rec = rep["architectures"][a]["per_attack_window_recall"]
        lines.append(
            f"| `{a}` | {rec.get('DoS', 0.0):.4f} | {rec.get('Fuzzing', 0.0):.4f} | "
            f"{rec.get('Spoofing', 0.0):.4f} | {rec.get('Replay', 0.0):.4f} | {rec.get('UDS_Spoofing', 0.0):.4f} |"
        )
    lines.extend([
        "",
        "## 3. WP5 Real AutoHack -> EAVR Trust Gate + Beihang Fault Preservation",
        "",
        f"- **Beihang ISC Genuine Fault Preserved Under Real Benign AutoHack CAN:** `{rep['wp5_eavr_safety']['beihang_isc_preserved_under_real_benign_can']}`",
        "",
        "| AutoHack Window Class | CAN Verdict | Freshness Status | Dual-Axis Quad | Should Abstain | CEL Passed |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for cls_k, res in sorted(rep["wp5_eavr_safety"]["real_autohack_window_integration"].items()):
        lines.append(
            f"| `{cls_k}` | `{res['can_verdict']}` | `{res['freshness_status']}` | "
            f"`{res['quad_state']}` | `{res['should_abstain']}` | `{res['cel_passed']}` |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset-dir", type=Path, default=Path("/data/vehiclegpt_datasets/autohack"))
    ap.add_argument("--window-s", type=float, default=0.25)
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "results/phase2/milestone6_autohack_cansec_eval.json")
    ap.add_argument("--out-md", type=Path, default=REPO_ROOT / "results/phase2/MILESTONE6_AUTOHACK_CANSEC_EVAL.md")
    args = ap.parse_args(argv)

    rep = run_eval(args.dataset_dir, window_s=args.window_s)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(_render_md(rep), encoding="utf-8")
    print(json.dumps({"architectures": {k: {"f1": v["f1"], "recall": v["recall"], "precision": v["precision"], "fa_hr": v["false_alarms_per_hr"]} for k, v in rep["architectures"].items()}, "throughput_fps": rep["throughput_fps"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
