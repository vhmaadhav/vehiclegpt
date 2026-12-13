"""CAN-MIRGU (NDSS VehicleSec 2024) Real Moving-Vehicle CAN-IDS Evaluation Harness.

Supports two reproducible evaluation modes (strictly benign-only calibration; ZERO attack data):
  1. `phase_b1` (default): Phase B1 evaluation on `/data/vgpt-realdata/can_mirgu`
     (calibrates strictly on first 50% of Benign_day1_file1.log; evaluates held-out 50%
     benign + Break_and_fog_light_attack + Break_and_fog_light_masquerade_attack +
     ID_371_suspension_attack -> `results/phase_b/b1_can_mirgu_real.json`).
  2. `full_suite`: Full 13.78M-frame CAN-MIRGU evaluation via `cansec.MultiBusCANMonitor`
     calibrated strictly on `Benign_day1_file1.log` (10,000,000 benign frames), evaluating
     all 9 logs in `/data/vehiclegpt_datasets/can_mirgu/logs/` (+ optional untouched
     lockbox `lockbox/Benign_day3_file1.log`) -> updates
     `results/phase2/milestone7_wp15_can_mirgu_eval.json` and
     `results/phase2/MILESTONE6_CAN_MIRGU_EVAL.md`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import resource
import statistics
import sys
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.run_manifest import write_manifest  # noqa: E402
from cansec import (  # noqa: E402
    CANSEC_VERSION,
    VERDICT_BENIGN,
    VERDICT_SUSPECTED_MASQUERADE,
    VERDICT_SUSPECTED_SUSPENSION,
    BusProfile,
    CANFrame,
    MultiBusCANMonitor,
    ResidualMasqueradeMonitor,
    ResidualProfileBuilder,
    fit_bus_profile,
    stream_candump_lines,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_candump_line(line: str) -> tuple[float, str, bytes, int] | None:
    parts = line.strip().split()
    if len(parts) < 4:
        return None
    ts_s = parts[0]
    if not (ts_s.startswith("(") and ts_s.endswith(")")):
        return None
    try:
        ts = float(ts_s[1:-1])
        cid_hex, data_hex = parts[2].split("#", 1)
        payload = bytes.fromhex(data_hex) if data_hex else b""
        label = int(parts[3])
    except Exception:
        return None
    return ts, cid_hex, payload, label


def hamming_bytes(a: bytes, b: bytes) -> int:
    if len(a) != len(b):
        return 8 * max(len(a), len(b))
    return sum((x ^ y).bit_count() for x, y in zip(a, b))


class DeterministicCanIDS:
    """Per-ID timing, heartbeat, and benign-calibrated residual masquerade detector."""

    def __init__(self) -> None:
        self.id_profiles: dict[str, dict[str, Any]] = {}
        self.periodic_ids: set[str] = set()
        self.residual_profile = None

    def fit_benign(self, frames: list[tuple[float, str, bytes, int]]) -> dict[str, Any]:
        last_ts: dict[str, float] = {}
        last_pay: dict[str, bytes] = {}
        iats: dict[str, list[float]] = defaultdict(list)
        dlcs: dict[str, set[int]] = defaultdict(set)
        bit_or: dict[str, list[int]] = {}
        bit_and: dict[str, list[int]] = {}
        hammings: dict[str, list[int]] = defaultdict(list)
        counts: dict[str, int] = defaultdict(int)
        res_builder = ResidualProfileBuilder("can0")

        for ts, cid, pay, _ in frames:
            counts[cid] += 1
            dlcs[cid].add(len(pay))
            cid_int = int(cid, 16)
            res_builder.update(CANFrame(ts, "can0", cid_int, len(pay), pay))
            if cid in last_ts:
                dt_s = ts - last_ts[cid]
                if dt_s >= 0:
                    iats[cid].append(dt_s)
            if cid in last_pay and len(last_pay[cid]) == len(pay):
                hammings[cid].append(hamming_bytes(last_pay[cid], pay))
            if cid not in bit_or and pay:
                bit_or[cid] = list(pay)
                bit_and[cid] = list(pay)
            elif cid in bit_or and len(pay) == len(bit_or[cid]):
                bo = bit_or[cid]
                ba = bit_and[cid]
                for i, b in enumerate(pay):
                    bo[i] |= b
                    ba[i] &= b
            last_ts[cid] = ts
            last_pay[cid] = pay

        periodic_int_ids: set[int] = set()
        for cid, cnt in counts.items():
            if cnt < 20 or not iats[cid]:
                continue
            med_iat = statistics.median(iats[cid])
            min_iat = min(iats[cid])
            max_iat = max(iats[cid])
            bo = bit_or.get(cid, [])
            ba = bit_and.get(cid, [])
            max_ham = max(hammings[cid]) if hammings[cid] else 0
            is_periodic = max_iat <= 0.25 and med_iat <= 0.15
            if is_periodic:
                self.periodic_ids.add(cid)
            # Periodic for residual invariants includes 1Hz status beacons (med_iat <= 1.25s)
            if med_iat <= 1.25 and max_iat <= max(2.5 * med_iat, 0.5):
                periodic_int_ids.add(int(cid, 16))
            self.id_profiles[cid] = {
                "count": cnt,
                "dlcs": sorted(dlcs[cid]),
                "med_iat": med_iat,
                "min_iat": min_iat,
                "max_iat": max_iat,
                "bit_or": bo,
                "bit_and": ba,
                "max_hamming": max_ham,
                "is_periodic": is_periodic,
            }
        self.residual_profile = res_builder.build(periodic_ids=periodic_int_ids)
        return {
            "n_calibration_frames": len(frames),
            "n_profiled_ids": len(self.id_profiles),
            "n_periodic_ids": len(self.periodic_ids),
            "n_residual_id_specs": len(self.residual_profile.id_specs),
            "n_residual_cross_id_edges": len(self.residual_profile.cross_id_edges),
        }

    def score_stream(
        self,
        path: Path,
        *,
        start_fraction: float = 0.0,
        end_fraction: float = 1.0,
        window_s: float = 1.0,
    ) -> dict[str, Any]:
        t_start_wall = time.perf_counter()
        if start_fraction > 0.0 or end_fraction < 1.0:
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                all_lines_count = sum(1 for _ in f)
            lo_idx = int(all_lines_count * start_fraction)
            hi_idx = int(all_lines_count * end_fraction)
        else:
            lo_idx, hi_idx = 0, 10**12

        res_mon = (
            ResidualMasqueradeMonitor({"can0": self.residual_profile})
            if self.residual_profile is not None
            else None
        )

        last_ts: dict[str, float] = {}
        last_pay: dict[str, bytes] = {}
        window_flags: dict[int, set[str]] = defaultdict(set)
        window_gt_attack: dict[int, bool] = defaultdict(bool)
        window_frames: dict[int, int] = defaultdict(int)
        win_buf: list[CANFrame] = []

        t0: float | None = None
        t_end: float = 0.0
        n_frames = 0
        n_attack_frames = 0
        first_attack_ts: float | None = None
        first_detect_after_attack_ts: float | None = None
        reason_counts: dict[str, int] = defaultdict(int)

        def _flush_residual(w_idx: int, frames_w: list[CANFrame]) -> None:
            nonlocal first_detect_after_attack_ts
            if res_mon is None or not frames_w:
                return
            finding = res_mon.evaluate_bus("can0", frames_w)
            if finding.verdict == VERDICT_SUSPECTED_MASQUERADE:
                for cid_h in finding.can_ids or ("residual",):
                    window_flags[w_idx].add(f"masquerade:{cid_h}")
                reason_counts["masquerade_residual"] += 1
                if (
                    first_attack_ts is not None
                    and finding.timestamp_end >= first_attack_ts
                    and first_detect_after_attack_ts is None
                ):
                    first_detect_after_attack_ts = max(first_attack_ts, finding.timestamp_start)

        current_win = 0
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for idx, line in enumerate(f):
                if idx < lo_idx:
                    continue
                if idx >= hi_idx:
                    break
                parsed = parse_candump_line(line)
                if parsed is None:
                    continue
                ts, cid, pay, lbl = parsed
                if t0 is None:
                    t0 = ts
                t_end = ts
                n_frames += 1
                win = int((ts - t0) // window_s)
                window_frames[win] += 1
                if lbl != 0:
                    n_attack_frames += 1
                    window_gt_attack[win] = True
                    if first_attack_ts is None:
                        first_attack_ts = ts

                if win > current_win:
                    _flush_residual(current_win, win_buf)
                    win_buf = []
                    for w_chk in range(current_win, win):
                        w_end_ts = t0 + (w_chk + 1) * window_s
                        if w_chk >= 2:
                            for pid in self.periodic_ids:
                                prof = self.id_profiles[pid]
                                ls = last_ts.get(pid)
                                if ls is None:
                                    continue
                                gap = w_end_ts - ls
                                thresh = max(1.0, 5.0 * prof["max_iat"])
                                if gap > thresh:
                                    window_flags[w_chk].add(f"suspension:{pid}")
                                    reason_counts["suspension"] += 1
                                    if (
                                        first_attack_ts is not None
                                        and w_end_ts >= first_attack_ts
                                        and first_detect_after_attack_ts is None
                                    ):
                                        first_detect_after_attack_ts = w_end_ts
                    current_win = win

                win_buf.append(CANFrame(ts, "can0", int(cid, 16), len(pay), pay))

                prof = self.id_profiles.get(cid)
                if prof is not None:
                    if len(pay) not in prof["dlcs"]:
                        window_flags[win].add(f"dlc:{cid}")
                        reason_counts["dlc"] += 1
                    if cid in last_ts and prof["med_iat"] >= 0.005:
                        dt_s = ts - last_ts[cid]
                        if dt_s < min(0.35 * prof["med_iat"], 0.6 * prof["min_iat"]):
                            window_flags[win].add(f"iat_short:{cid}")
                            reason_counts["iat_short"] += 1
                            if (
                                first_attack_ts is not None
                                and ts >= first_attack_ts
                                and first_detect_after_attack_ts is None
                            ):
                                first_detect_after_attack_ts = ts

                last_ts[cid] = ts
                last_pay[cid] = pay

        _flush_residual(current_win, win_buf)

        all_wins = sorted(window_frames.keys())
        tp = fp = fn = tn = 0
        for w in all_wins:
            pred = bool(window_flags.get(w))
            gt = bool(window_gt_attack.get(w, False))
            if gt and pred:
                tp += 1
            elif not gt and pred:
                fp += 1
            elif gt and not pred:
                fn += 1
            else:
                tn += 1

        prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if tp == 0 and fp == 0 else 0.0)
        rec = tp / (tp + fn) if (tp + fn) > 0 else None
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        det_lat = (
            round(first_detect_after_attack_ts - first_attack_ts, 3)
            if (first_attack_ts is not None and first_detect_after_attack_ts is not None)
            else None
        )
        return {
            "file": path.name,
            "sha256": sha256_file(path),
            "frames": n_frames,
            "attack_frames": n_attack_frames,
            "duration_s": round((t_end - (t0 or 0.0)), 2),
            "window_s": window_s,
            "windows_total": len(all_wins),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4) if rec is not None else None,
            "fpr": round(fpr, 4),
            "first_detection_latency_s": det_lat,
            "reason_counts": dict(reason_counts),
            "elapsed_s": round(time.perf_counter() - t_start_wall, 2),
        }


def _evaluate_mirgu_log_cansec(
    log_path: Path,
    profiles: dict[str, BusProfile],
    *,
    window_s: float = 0.25,
) -> dict[str, Any]:
    """Stream one CAN-MIRGU candump log through `MultiBusCANMonitor` at `window_s` windows."""
    mon = MultiBusCANMonitor(profiles)
    wd_eligible = len(mon.watchdog.specs.get("can0", {})) if mon.watchdog else 0

    total_frames = 0
    windows = 0
    first_ts: float | None = None
    last_ts: float | None = None
    cur_bin: int | None = None
    buf: list[CANFrame] = []

    tp = fp = fn = tn = 0
    wd_tp = wd_fp = 0
    res_tp = res_fp = 0
    first_att_ts: float | None = None
    first_det_ts: float | None = None
    first_wd_det_ts: float | None = None
    first_res_det_ts: float | None = None
    verdict_counts: dict[str, int] = defaultdict(int)
    eval_compute_s = 0.0

    def _flush(frames_w: list[CANFrame]) -> None:
        nonlocal windows, tp, fp, fn, tn, wd_tp, wd_fp, res_tp, res_fp
        nonlocal first_att_ts, first_det_ts, first_wd_det_ts, first_res_det_ts, eval_compute_s
        if not frames_w:
            return
        windows += 1
        win_att = False
        win_first_att: float | None = None
        for fr in frames_w:
            if fr.label not in (None, "0"):
                win_att = True
                if win_first_att is None:
                    win_first_att = fr.timestamp
        if win_att and first_att_ts is None:
            first_att_ts = win_first_att

        t_e0 = time.perf_counter()
        ev = mon.evaluate_window(frames_w)
        eval_compute_s += time.perf_counter() - t_e0

        pred = bool(ev.blocks_telemetry_trust)
        verdict_counts[ev.verdict] += 1
        wd_hit = (ev.verdict == VERDICT_SUSPECTED_SUSPENSION) or any(
            f.detector == "periodic_id_absence_watchdog" and f.verdict == VERDICT_SUSPECTED_SUSPENSION
            for f in ev.findings
        )
        res_hit = (ev.verdict == VERDICT_SUSPECTED_MASQUERADE) or any(
            f.detector == "residual_masquerade_monitor" and f.verdict == VERDICT_SUSPECTED_MASQUERADE
            for f in ev.findings
        )

        win_t_end = frames_w[-1].timestamp
        if win_att and pred:
            tp += 1
            if first_det_ts is None and first_att_ts is not None:
                first_det_ts = max(first_att_ts, win_t_end)
        elif (not win_att) and pred:
            fp += 1
        elif win_att and (not pred):
            fn += 1
        else:
            tn += 1

        if wd_hit:
            if win_att:
                wd_tp += 1
                if first_wd_det_ts is None and first_att_ts is not None:
                    first_wd_det_ts = max(first_att_ts, win_t_end)
            else:
                wd_fp += 1

        if res_hit:
            if win_att:
                res_tp += 1
                if first_res_det_ts is None and first_att_ts is not None:
                    first_res_det_ts = max(first_att_ts, win_t_end)
            else:
                res_fp += 1

    t_wall0 = time.perf_counter()
    with log_path.open("r", encoding="utf-8", errors="replace") as fh:
        for fr in stream_candump_lines(fh, default_bus="can0"):
            total_frames += 1
            if first_ts is None or fr.timestamp < first_ts:
                first_ts = fr.timestamp
            if last_ts is None or fr.timestamp > last_ts:
                last_ts = fr.timestamp
            b_idx = int(math.floor(fr.timestamp / window_s))
            if cur_bin is None:
                cur_bin = b_idx
            elif b_idx != cur_bin:
                _flush(buf)
                buf = []
                cur_bin = b_idx
            buf.append(fr)
        _flush(buf)
    wall_s = time.perf_counter() - t_wall0

    dur_s = max(1e-6, (last_ts - first_ts) if (first_ts is not None and last_ts is not None) else 0.0)
    dur_hr = dur_s / 3600.0
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fa_hr = (fp / dur_hr) if dur_hr > 0 else 0.0
    wd_fa_hr = (wd_fp / dur_hr) if dur_hr > 0 else 0.0
    res_fa_hr = (res_fp / dur_hr) if dur_hr > 0 else 0.0
    det_ms = round((first_det_ts - first_att_ts) * 1000.0, 1) if (first_det_ts is not None and first_att_ts is not None) else None
    wd_det_ms = round((first_wd_det_ts - first_att_ts) * 1000.0, 1) if (first_wd_det_ts is not None and first_att_ts is not None) else None
    res_det_ms = round((first_res_det_ts - first_att_ts) * 1000.0, 1) if (first_res_det_ts is not None and first_att_ts is not None) else None
    eval_fps = (total_frames / eval_compute_s) if eval_compute_s > 0 else 0.0

    return {
        "file": log_path.name,
        "frames": total_frames,
        "duration_s": round(dur_s, 2),
        "windows": windows,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fa_per_hr": round(fa_hr, 2),
        "detection_delay_ms": det_ms,
        "watchdog_tp": wd_tp,
        "watchdog_fp": wd_fp,
        "watchdog_fa_per_hr": round(wd_fa_hr, 2),
        "watchdog_detection_delay_ms": wd_det_ms,
        "watchdog_eligible_ids": wd_eligible,
        "residual_tp": res_tp,
        "residual_fp": res_fp,
        "residual_fa_per_hr": round(res_fa_hr, 2),
        "residual_detection_delay_ms": res_det_ms,
        "verdict_counts": dict(verdict_counts),
        "monitor_eval_s": round(eval_compute_s, 3),
        "monitor_throughput_fps": round(eval_fps, 1),
        "wall_s": round(wall_s, 2),
    }


def _render_mirgu_markdown(rep: dict[str, Any]) -> str:
    lines = [
        "# Milestone 6.2 / R2 — Independent Secondary Dataset Evaluation (`CAN-MIRGU`, `cansec-v1.4`)",
        "",
        f"> Calibrated strictly on `{rep['calibration_file']}` (`{rep['calibration_frames']:,}` benign frames, `{rep['calibration_unique_ids']}` CAN IDs; **ZERO attack data in calibration**) · Zero AutoHack training overlap · Evaluated across `{rep['total_eval_frames']:,}` moving-vehicle CAN frames (`{rep['window_size_s']} s` windows) · Throughput `{rep['aggregate_monitor_throughput_fps']:,.1f} fps` · Residual monitor state overhead `{rep['residual_overhead_mb']:.3f} MB`.",
        "",
        "| Log File | Frames | Duration (s) | Recall | F1 | FA / hr | Detection Delay (ms) | Watchdog FA / hr | Watchdog Delay (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rep["logs"]:
        d_ms = f"{row['detection_delay_ms']:.1f}" if row["detection_delay_ms"] is not None else "n/a"
        wd_ms = f"{row['watchdog_detection_delay_ms']:.1f}" if row["watchdog_detection_delay_ms"] is not None else "n/a"
        lines.append(
            f"| `{row['file']}` | {row['frames']:,} | {row['duration_s']:.1f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['fa_per_hr']:.2f} | {d_ms} | {row['watchdog_fa_per_hr']:.2f} | {wd_ms} |"
        )
    lb = rep.get("lockbox_benign_day3")
    if lb:
        lines.extend([
            "",
            "## Held-Out Benign Lockbox (`Benign_day3_file1.log`)",
            "",
            f"- **Frames:** `{lb['frames']:,}` (`{lb['duration_s']:.2f} s`, `{lb['windows']:,}` windows) — **FP windows:** `{lb['fp']}` (`{lb['fa_per_hr']:.2f} FA/hr`, residual FP: `{lb['residual_fp']}`, watchdog FP: `{lb['watchdog_fp']}`).",
        ])
    return "\n".join(lines) + "\n"


def run_full_suite(args: argparse.Namespace) -> dict[str, Any]:
    logs_dir: Path = args.mirgu_logs_dir
    cal_path = logs_dir / "Benign_day1_file1.log"

    print(f"[mirgu] Calibrating strictly on {cal_path} (ZERO attack data)...", flush=True)
    t_cal0 = time.perf_counter()
    with cal_path.open("r", encoding="utf-8", errors="replace") as fh:
        prof = fit_bus_profile(
            "can0",
            (fr for fr in stream_candump_lines(fh, default_bus="can0") if fr.label in (None, "0")),
        )
    cal_s = time.perf_counter() - t_cal0

    # Measure compact residual profile + runtime monitor RAM overhead (isolated from 10M calibration loop)
    res_dict = prof.residual_profile.to_dict() if prof.residual_profile else None
    res_dict_bytes = len(json.dumps(res_dict).encode("utf-8")) if res_dict is not None else 0
    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()
    if res_dict is not None:
        from cansec import ResidualBusProfile

        rebuilt_rprof = ResidualBusProfile.from_dict(res_dict)
        res_mon_probe = ResidualMasqueradeMonitor({"can0": rebuilt_rprof})
    else:
        rebuilt_rprof = None
        res_mon_probe = None
    snap_after = tracemalloc.take_snapshot()
    diff_stats = snap_after.compare_to(snap_before, "lineno")
    residual_ram_bytes = max(0, sum(s.size_diff for s in diff_stats if s.size_diff > 0))
    residual_overhead_mb = round((residual_ram_bytes + res_dict_bytes) / (1024.0 * 1024.0), 4)
    del res_mon_probe, rebuilt_rprof
    tracemalloc.stop()

    profiles = {"can0": prof}
    rprof = prof.residual_profile
    n_l1a = sum(1 for s in rprof.id_specs.values() if s.invariants) if rprof else 0
    n_l1b = sum(1 for s in rprof.id_specs.values() if s.all_bytes_static) if rprof else 0
    n_l2 = len(rprof.cross_id_edges) if rprof else 0
    print(
        f"[mirgu] Calibrated {prof.total_frames:,} frames, {len(prof.id_profiles)} IDs in {cal_s:.1f}s "
        f"(L1A_inv={n_l1a}, L1B_static={n_l1b}, L2_edges={n_l2}, residual_overhead={residual_overhead_mb:.4f} MB)",
        flush=True,
    )

    eval_files = [
        "Benign_day2_file1.log",
        "Break_warning_masquerade_attack.log",
        "DoS_attack.log",
        "EMS_replay_attack.log",
        "Fuzzing_random_IDs.log",
        "Fuzzing_valid_IDs.log",
        "ID_07F_suspension_attack.log",
        "Steering_angle_attack.log",
        "Steering_angle_replay.log",
    ]
    log_results: list[dict[str, Any]] = []
    tot_frames = 0
    tot_compute_s = 0.0
    for fname in eval_files:
        p = logs_dir / fname
        if not p.exists():
            continue
        res = _evaluate_mirgu_log_cansec(p, profiles, window_s=args.window_s)
        log_results.append(res)
        tot_frames += res["frames"]
        tot_compute_s += res["monitor_eval_s"]
        print(
            f"[mirgu] {fname:38s}: frames={res['frames']:10,d} R={res['recall']:.4f} "
            f"F1={res['f1']:.4f} FA/hr={res['fa_per_hr']:6.2f} delay={res['detection_delay_ms']}ms "
            f"res_tp={res['residual_tp']} res_fp={res['residual_fp']} fps={res['monitor_throughput_fps']:,.0f}",
            flush=True,
        )

    lockbox_res = None
    if args.include_lockbox and args.lockbox_path.exists():
        print(f"[mirgu] Evaluating untouched lockbox {args.lockbox_path}...", flush=True)
        lockbox_res = _evaluate_mirgu_log_cansec(args.lockbox_path, profiles, window_s=args.window_s)
        print(
            f"[mirgu] LOCKBOX {args.lockbox_path.name}: frames={lockbox_res['frames']:,d} "
            f"FP={lockbox_res['fp']} ({lockbox_res['fa_per_hr']:.2f} FA/hr) "
            f"res_fp={lockbox_res['residual_fp']} wd_fp={lockbox_res['watchdog_fp']} "
            f"fps={lockbox_res['monitor_throughput_fps']:,.0f}",
            flush=True,
        )

    peak_rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    agg_fps = round(tot_frames / max(tot_compute_s, 1e-6), 1)
    rep: dict[str, Any] = {
        "dataset": "CAN-MIRGU Moving-Vehicle CAN Attack Dataset (UCI 1035 / NDSS VehicleSec '24)",
        "cansec_version": CANSEC_VERSION,
        "evaluated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "calibration_file": cal_path.name,
        "calibration_frames": prof.total_frames,
        "calibration_unique_ids": len(prof.id_profiles),
        "calibration_s": round(cal_s, 2),
        "calibration_zero_attack_data": True,
        "residual_layer1a_invariant_ids": n_l1a,
        "residual_layer1b_static_ids": n_l1b,
        "residual_layer2_cross_id_edges": n_l2,
        "residual_profile_json_bytes": res_dict_bytes,
        "residual_overhead_mb": residual_overhead_mb,
        "window_size_s": args.window_s,
        "total_eval_frames": tot_frames,
        "aggregate_monitor_throughput_fps": agg_fps,
        "peak_rss_mib": peak_rss_mib,
        "logs": log_results,
    }
    if lockbox_res is not None:
        rep["lockbox_benign_day3"] = lockbox_res

    args.full_out_json.parent.mkdir(parents=True, exist_ok=True)
    args.full_out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    if args.full_out_md:
        args.full_out_md.parent.mkdir(parents=True, exist_ok=True)
        args.full_out_md.write_text(_render_mirgu_markdown(rep), encoding="utf-8")
    return rep


def run_phase_b1(args: argparse.Namespace) -> dict[str, Any]:
    benign_path = args.data_dir / "Benign_day1_file1.log"
    with benign_path.open("r", encoding="utf-8", errors="ignore") as f:
        total_benign = sum(1 for _ in f)
    cal_limit = total_benign // 2
    cal_frames: list[tuple[float, str, bytes, int]] = []
    with benign_path.open("r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if i >= cal_limit:
                break
            parsed = parse_candump_line(line)
            if parsed is not None:
                cal_frames.append(parsed)

    ids = DeterministicCanIDS()
    cal_stats = ids.fit_benign(cal_frames)

    results: dict[str, Any] = {
        "dataset": "CAN-MIRGU (NDSS VehicleSec 2024, sampathrajapaksha/CAN-MIRGU)",
        "licence": "CC BY 4.0",
        "cansec_version": CANSEC_VERSION,
        "calibration": cal_stats,
        "heldout_benign": ids.score_stream(benign_path, start_fraction=0.5, end_fraction=1.0),
        "attacks": {},
    }
    for fname in [
        "Break_and_fog_light_attack.log",
        "Break_and_fog_light_masquerade_attack.log",
        "ID_371_suspension_attack.log",
    ]:
        p = args.data_dir / fname
        if p.exists():
            results["attacks"][fname] = ids.score_stream(p)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if not args.skip_manifest:
        write_manifest(
            args.out.with_suffix(".run-manifest.json"),
            harness_path=Path(__file__),
            extra={
                "stage": "phase_b1_can_mirgu_real",
                "dataset": "CAN-MIRGU",
                "licence": "CC BY 4.0",
                "n_calibration_frames": cal_stats["n_calibration_frames"],
            },
        )
    print(json.dumps(results, indent=2))
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("phase_b1", "full_suite"), default="phase_b1")
    ap.add_argument("--data-dir", type=Path, default=Path("/data/vgpt-realdata/can_mirgu"))
    ap.add_argument("--out", type=Path, default=Path("results/phase_b/b1_can_mirgu_real.json"))
    ap.add_argument("--skip-manifest", action="store_true")
    ap.add_argument("--mirgu-logs-dir", type=Path, default=Path("/data/vehiclegpt_datasets/can_mirgu/logs"))
    ap.add_argument(
        "--lockbox-path",
        type=Path,
        default=Path("/data/vehiclegpt_datasets/can_mirgu/lockbox/Benign_day3_file1.log"),
    )
    ap.add_argument("--include-lockbox", action="store_true")
    ap.add_argument("--window-s", type=float, default=0.25)
    ap.add_argument(
        "--full-out-json",
        type=Path,
        default=Path("results/phase2/milestone7_wp15_can_mirgu_eval.json"),
    )
    ap.add_argument(
        "--full-out-md",
        type=Path,
        default=Path("results/phase2/MILESTONE6_CAN_MIRGU_EVAL.md"),
    )
    args = ap.parse_args()

    if args.mode == "full_suite":
        run_full_suite(args)
    else:
        run_phase_b1(args)


if __name__ == "__main__":
    main()
