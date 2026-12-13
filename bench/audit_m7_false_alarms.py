#!/usr/bin/env python3
"""Milestone 7 WP1: Read-Only Forensic False-Alarm Investigation.

Audits EVERY benign false-positive window across:
  1. AutoHack Real Held-Out Test Split (2,711,497 frames -> 62 benign FP windows)
  2. CAN-MIRGU Held-Out Benign Day 2 (10,110,000 frames -> 188 benign FP windows)

Zero detector modifications — runs the exact frozen Milestone 6.2 `MultiBusCANMonitor`
and attributes every FP window to its originating detector(s), bus(es), CAN ID(s),
normalized cue category, calibrated profile stats, operating regime, temporal offset,
distance to nearest attack episode (AutoHack), and incident-level episode clusters.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import io
import json
import math
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cansec import (  # noqa: E402
    ALL_BUSES,
    FRESHNESS_STATISTICAL_REPLAY_SUSPECTED,
    VERDICT_BENIGN,
    BusProfile,
    CANFrame,
    MultiBusCANMonitor,
    fit_bus_profile,
    stream_candump_lines,
    stream_csv_lines,
)


def _categorize_cue(cue: str) -> str:
    c = cue.lower()
    if "orphaned iso-tp flowcontrol" in c:
        return "orphaned_isotp_flowcontrol"
    if "delayed iso-tp flowcontrol" in c:
        return "delayed_isotp_flowcontrol"
    if "sessionless_readdid" in c:
        return "sessionless_uds_0x22"
    if "readdid_unseen_id" in c:
        return "unseen_id_uds_0x22"
    if "iso-tp/uds anomaly" in c:
        if "orphaned" in c:
            return "orphaned_isotp_flowcontrol"
        if "delayed" in c:
            return "delayed_isotp_flowcontrol"
        if "sessionless" in c:
            return "sessionless_uds_0x22"
        return "bcan_uds_anomaly"
    if "unknown arbitration ids" in c or "unknown can ids" in c or "unknown non-uds ids" in c:
        return "unknown_can_id"
    if "dlc mismatch" in c or "dlc violation" in c or "invalid dlc" in c:
        return "dlc_mismatch"
    if "cadence collision" in c or "inter-arrival collision" in c or "periodic collision" in c:
        return "bus_periodic_cadence_collision"
    if "rolling counter discontinuity" in c or "counter discontinuity" in c:
        return "bus_counter_discontinuity"
    if "hamming spike" in c:
        return "bus_payload_hamming_spike"
    if "rapid injection burst" in c or "rapid-fire injection burst" in c:
        return "bus_rapid_injection_burst"
    if "periodic timing beat collision" in c:
        return "freshness_beat_collision"
    if "rolling counter rollback/discontinuity" in c:
        return "freshness_counter_discontinuity"
    if "verbatim non-constant" in c:
        return "freshness_verbatim_ngram"
    if "timestamp regression" in c:
        return "freshness_timestamp_regression"
    if "cross-bus capture start skew" in c:
        return "freshness_cross_bus_skew"
    if "periodic timeout" in c:
        return "watchdog_periodic_timeout"
    if "dos flood" in c or "bus flood" in c or "rate flood" in c:
        return "bus_rate_dos_flood"
    return "other"


def _cluster_episodes(fp_records: list[dict[str, Any]], max_gap_s: float) -> list[dict[str, Any]]:
    if not fp_records:
        return []
    episodes: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = [fp_records[0]]
    for rec in fp_records[1:]:
        prev = cur[-1]
        if (rec["t0"] - prev["t1"]) <= max_gap_s:
            cur.append(rec)
        else:
            episodes.append(_summarize_episode(cur, len(episodes)))
            cur = [rec]
    episodes.append(_summarize_episode(cur, len(episodes)))
    return episodes


def _summarize_episode(recs: list[dict[str, Any]], ep_idx: int) -> dict[str, Any]:
    det_cnt: collections.Counter[str] = collections.Counter()
    cue_cnt: collections.Counter[str] = collections.Counter()
    id_cnt: collections.Counter[str] = collections.Counter()
    bus_cnt: collections.Counter[str] = collections.Counter()
    verdict_cnt: collections.Counter[str] = collections.Counter()
    for r in recs:
        verdict_cnt[r["verdict"]] += 1
        for d in r["firing_detectors"]:
            det_cnt[d] += 1
        for c in r["cue_categories"]:
            cue_cnt[c] += 1
        for cid in r["affected_can_ids"]:
            id_cnt[cid] += 1
        for b in r["affected_buses"]:
            bus_cnt[b] += 1
    return {
        "episode_idx": ep_idx,
        "window_count": len(recs),
        "t_start": recs[0]["t0"],
        "t_end": recs[-1]["t1"],
        "rel_t_start_s": recs[0]["rel_t_s"],
        "duration_s": round(max(0.25, recs[-1]["t1"] - recs[0]["t0"]), 3),
        "dominant_verdict": verdict_cnt.most_common(1)[0][0],
        "detectors": dict(det_cnt),
        "cue_categories": dict(cue_cnt),
        "buses": dict(bus_cnt),
        "top_can_ids": dict(id_cnt.most_common(8)),
    }


def _profile_snapshot(profiles: dict[str, BusProfile], buses: list[str], can_id_hex: str) -> dict[str, Any] | None:
    try:
        cid = int(can_id_hex, 16)
    except ValueError:
        return None
    for b in buses:
        p = profiles.get(b)
        if p and cid in p.id_profiles:
            ip = p.id_profiles[cid]
            return {
                "bus": b,
                "can_id": can_id_hex,
                "frame_count": ip.frame_count,
                "is_periodic": ip.is_periodic,
                "dt_p05": round(ip.dt_p05, 6),
                "dt_p50": round(ip.dt_p50, 6),
                "dt_p95": round(ip.dt_p95, 6),
                "dt_p99": round(ip.dt_p99, 6),
                "dt_max": round(ip.dt_max, 6),
                "p99_hamming_step": round(ip.p99_hamming_step, 2),
                "counter_nibbles": [list(x) for x in ip.counter_nibbles],
                "benign_uds_sids": list(ip.benign_uds_sids),
            }
    return None


def _summarize_dataset(
    name: str,
    total_frames: int,
    total_windows: int,
    benign_windows: int,
    duration_s: float,
    fp_records: list[dict[str, Any]],
    profiles: dict[str, BusProfile],
) -> dict[str, Any]:
    hours = max(duration_s / 3600.0, 1e-9)
    det_hist: collections.Counter[str] = collections.Counter()
    verdict_hist: collections.Counter[str] = collections.Counter()
    cue_hist: collections.Counter[str] = collections.Counter()
    bus_hist: collections.Counter[str] = collections.Counter()
    id_hist: collections.Counter[str] = collections.Counter()
    det_combo_hist: collections.Counter[str] = collections.Counter()

    for r in fp_records:
        verdict_hist[r["verdict"]] += 1
        det_combo_hist[" + ".join(sorted(r["firing_detectors"]))] += 1
        for d in r["firing_detectors"]:
            det_hist[d] += 1
        for c in r["cue_categories"]:
            cue_hist[c] += 1
        for b in r["affected_buses"]:
            bus_hist[b] += 1
        for cid in r["affected_can_ids"]:
            id_hist[cid] += 1

    ep_05 = _cluster_episodes(fp_records, max_gap_s=0.50)
    ep_50 = _cluster_episodes(fp_records, max_gap_s=5.00)

    top_id_profiles = {}
    for cid_hex, cnt in id_hist.most_common(20):
        snap = _profile_snapshot(profiles, list(profiles.keys()), cid_hex)
        top_id_profiles[cid_hex] = {"fp_windows": cnt, "profile": snap}

    # Temporal distribution in 10% capture deciles
    deciles: collections.Counter[str] = collections.Counter()
    for r in fp_records:
        frac = min(0.9999, max(0.0, r["rel_t_s"] / max(duration_s, 1e-6)))
        d_idx = int(frac * 10)
        deciles[f"{d_idx*10:02d}-{(d_idx+1)*10:02d}%"] += 1

    return {
        "dataset": name,
        "total_frames": total_frames,
        "total_windows": total_windows,
        "benign_windows": benign_windows,
        "duration_s": round(duration_s, 3),
        "duration_hr": round(hours, 4),
        "fp_windows": len(fp_records),
        "window_fa_per_hr": round(len(fp_records) / hours, 2),
        "episodes_gap_0_5s": len(ep_05),
        "incident_fa_per_hr_0_5s": round(len(ep_05) / hours, 2),
        "episodes_gap_5_0s": len(ep_50),
        "incident_fa_per_hr_5_0s": round(len(ep_50) / hours, 2),
        "verdict_counts": dict(verdict_hist.most_common()),
        "detector_counts": dict(det_hist.most_common()),
        "detector_combo_counts": dict(det_combo_hist.most_common()),
        "cue_category_counts": dict(cue_hist.most_common()),
        "bus_counts": dict(bus_hist.most_common()),
        "top_can_ids": dict(id_hist.most_common(20)),
        "top_can_id_profiles": top_id_profiles,
        "temporal_deciles": dict(sorted(deciles.items())),
        "episodes_0_5s_detail": ep_05,
        "episodes_5_0s_detail": ep_50,
        "fp_windows_detail": fp_records,
    }


def _extract_fp_record(
    win_idx: int,
    buf: list[CANFrame],
    ev: Any,
    first_ts: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = buf[0].timestamp
    t1 = buf[-1].timestamp
    dur = max(0.05, t1 - t0)
    firing_dets: list[str] = []
    raw_cues: list[str] = []
    cue_cats: set[str] = set()
    for f in ev.findings:
        if f.verdict != VERDICT_BENIGN:
            firing_dets.append(f.detector)
            for c in f.cues:
                raw_cues.append(f"[{f.detector}] {c}")
                cue_cats.add(_categorize_cue(c))
    if ev.freshness.status == FRESHNESS_STATISTICAL_REPLAY_SUSPECTED:
        firing_dets.append("freshness_verifier")
        for c in ev.freshness.cues:
            raw_cues.append(f"[freshness_verifier] {c}")
            cue_cats.add(_categorize_cue(c))

    rec: dict[str, Any] = {
        "window_idx": win_idx,
        "t0": round(t0, 6),
        "t1": round(t1, 6),
        "rel_t_s": round(t0 - first_ts, 3),
        "frame_count": len(buf),
        "bus_fps": round(len(buf) / dur, 1),
        "verdict": ev.verdict,
        "confidence": ev.confidence,
        "freshness_status": ev.freshness_status,
        "firing_detectors": sorted(set(firing_dets)),
        "cue_categories": sorted(cue_cats),
        "raw_cues": raw_cues,
        "affected_buses": list(ev.affected_buses),
        "affected_can_ids": list(ev.affected_can_ids),
    }
    if extra:
        rec.update(extra)
    return rec


def audit_autohack(dataset_dir: Path, window_s: float = 0.25) -> dict[str, Any]:
    t0_wall = time.perf_counter()
    zip_path = dataset_dir / "Autohack2025_Dataset.zip"
    prof_dir = dataset_dir / "profiles_norm"
    profiles = {b: BusProfile.from_dict(json.loads((prof_dir / f"{b}.json").read_text())) for b in ALL_BUSES}
    mon = MultiBusCANMonitor(profiles)

    test_member = "Autohack2025_Dataset/Interface/test/autohack_test_both_interface.csv"
    total_frames = 0
    total_windows = 0
    benign_windows = 0
    first_ts: float | None = None
    last_ts: float | None = None
    cur_bin: int | None = None
    buf: list[CANFrame] = []
    fp_records: list[dict[str, Any]] = []
    attack_window_times: list[tuple[float, float, str]] = []

    def _flush(frames: list[CANFrame]) -> None:
        nonlocal total_windows, benign_windows
        if not frames:
            return
        win_idx = total_windows
        total_windows += 1
        att_labels = [f.label for f in frames if f.label and f.label != "Normal"]
        has_att = len(att_labels) > 0
        ev = mon.evaluate_window(frames)
        if has_att:
            dom = collections.Counter(att_labels).most_common(1)[0][0]
            attack_window_times.append((frames[0].timestamp, frames[-1].timestamp, dom))
            return
        benign_windows += 1
        if ev.blocks_telemetry_trust:
            by_bus_fps = {}
            for b in ALL_BUSES:
                bf = [f for f in frames if f.bus == b]
                if bf:
                    bdur = max(0.05, bf[-1].timestamp - bf[0].timestamp)
                    by_bus_fps[b] = round(len(bf) / bdur, 1)
            fp_records.append(
                _extract_fp_record(
                    win_idx, frames, ev, first_ts or frames[0].timestamp,
                    extra={"per_bus_fps": by_bus_fps},
                )
            )

    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open(test_member, "r") as raw:
            txt = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")
            for fr in stream_csv_lines(txt):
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

    # Annotate each AutoHack FP with proximity to nearest attack window
    near_attack_2s = 0
    isolated_benign = 0
    for r in fp_records:
        prev_gap = None
        prev_cls = None
        next_gap = None
        next_cls = None
        for at0, at1, acls in attack_window_times:
            if at1 <= r["t0"]:
                g = r["t0"] - at1
                if prev_gap is None or g < prev_gap:
                    prev_gap = g
                    prev_cls = acls
            elif at0 >= r["t1"]:
                g = at0 - r["t1"]
                if next_gap is None or g < next_gap:
                    next_gap = g
                    next_cls = acls
        r["prev_attack_gap_s"] = round(prev_gap, 3) if prev_gap is not None else None
        r["prev_attack_class"] = prev_cls
        r["next_attack_gap_s"] = round(next_gap, 3) if next_gap is not None else None
        r["next_attack_class"] = next_cls
        if (prev_gap is not None and prev_gap <= 2.0) or (next_gap is not None and next_gap <= 2.0):
            r["regime"] = "ATTACK_BOUNDARY_<=2s"
            near_attack_2s += 1
        else:
            r["regime"] = "ISOLATED_BENIGN"
            isolated_benign += 1

    dur_s = max(1e-6, (last_ts - first_ts) if (first_ts is not None and last_ts is not None) else 1.0)
    summary = _summarize_dataset(
        "AutoHack Real Held-Out Test Split (2.71M frames)",
        total_frames, total_windows, benign_windows, dur_s, fp_records, profiles,
    )
    summary["attack_boundary_fps_le_2s"] = near_attack_2s
    summary["isolated_benign_fps"] = isolated_benign
    summary["elapsed_s"] = round(time.perf_counter() - t0_wall, 2)
    print(
        f"[forensics] AutoHack done in {summary['elapsed_s']}s: "
        f"{summary['fp_windows']} FP windows ({summary['window_fa_per_hr']} FA/hr), "
        f"{summary['episodes_gap_0_5s']} episodes@0.5s ({summary['incident_fa_per_hr_0_5s']} inc/hr), "
        f"{summary['episodes_gap_5_0s']} episodes@5s ({summary['incident_fa_per_hr_5_0s']} inc/hr)",
        flush=True,
    )
    return summary


def audit_can_mirgu(logs_dir: Path, window_s: float = 0.25) -> dict[str, Any]:
    t0_wall = time.perf_counter()
    cal_path = logs_dir / "Benign_day1_file1.log"
    eval_path = logs_dir / "Benign_day2_file1.log"

    with cal_path.open("r", encoding="utf-8", errors="replace") as fh:
        prof = fit_bus_profile("can0", (fr for fr in stream_candump_lines(fh, default_bus="can0") if fr.label in (None, "0")))
    profiles = {"can0": prof}
    mon = MultiBusCANMonitor(profiles)

    total_frames = 0
    total_windows = 0
    first_ts: float | None = None
    last_ts: float | None = None
    cur_bin: int | None = None
    buf: list[CANFrame] = []
    fp_records: list[dict[str, Any]] = []

    def _flush(frames: list[CANFrame]) -> None:
        nonlocal total_windows
        if not frames:
            return
        win_idx = total_windows
        total_windows += 1
        ev = mon.evaluate_window(frames)
        if ev.blocks_telemetry_trust:
            fp_records.append(
                _extract_fp_record(
                    win_idx, frames, ev, first_ts or frames[0].timestamp,
                    extra={"regime": "PURE_BENIGN_DAY2"},
                )
            )

    with eval_path.open("r", encoding="utf-8", errors="replace") as fh:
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

    dur_s = max(1e-6, (last_ts - first_ts) if (first_ts is not None and last_ts is not None) else 1.0)
    summary = _summarize_dataset(
        "CAN-MIRGU Held-Out Benign Day 2 (10.11M frames)",
        total_frames, total_windows, total_windows, dur_s, fp_records, profiles,
    )
    summary["elapsed_s"] = round(time.perf_counter() - t0_wall, 2)
    print(
        f"[forensics] CAN-MIRGU Day 2 done in {summary['elapsed_s']}s: "
        f"{summary['fp_windows']} FP windows ({summary['window_fa_per_hr']} FA/hr), "
        f"{summary['episodes_gap_0_5s']} episodes@0.5s ({summary['incident_fa_per_hr_0_5s']} inc/hr), "
        f"{summary['episodes_gap_5_0s']} episodes@5s ({summary['incident_fa_per_hr_5_0s']} inc/hr)",
        flush=True,
    )
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--autohack-dir", type=Path, default=Path("/data/vehiclegpt_datasets/autohack"))
    ap.add_argument("--mirgu-dir", type=Path, default=Path("/data/vehiclegpt_datasets/can_mirgu/logs"))
    ap.add_argument("--window-s", type=float, default=0.25)
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "results/phase2/milestone7_false_alarm_forensics.json")
    args = ap.parse_args(argv)

    ah = audit_autohack(args.autohack_dir, window_s=args.window_s)
    cm = audit_can_mirgu(args.mirgu_dir, window_s=args.window_s)

    report = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": "M7_WP1_READ_ONLY_FALSE_ALARM_FORENSICS_ZERO_DETECTOR_CHANGES",
        "window_size_s": args.window_s,
        "autohack": ah,
        "can_mirgu_day2": cm,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[forensics] Wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
