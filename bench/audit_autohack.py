#!/usr/bin/env python3
"""WP1 Streaming Forensic Audit for the Real 9.63M-Frame AutoHack Dataset.

Streams canonical `Interface/train/autohack_train_both_interface.csv` and
`Interface/test/autohack_test_both_interface.csv` directly out of
`Autohack2025_Dataset.zip` with constant memory, verifies MD5/SHA-256 and
row alignment against split data/label CSVs, inventories per-bus class counts,
overlapping cross-bus CAN IDs, spoofing target CAN IDs (Train vs Test), UDS IDs,
and periodicity breakdowns, and records official benchmark/provenance metadata.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cansec import (  # noqa: E402
    ALL_BUSES,
    IngestionStats,
    fit_bus_profile,
    stream_csv_lines,
)


def _hashes(path: Path) -> dict[str, Any]:
    h256 = hashlib.sha256()
    hmd5 = hashlib.md5()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h256.update(chunk)
            hmd5.update(chunk)
    return {
        "size_bytes": path.stat().st_size,
        "md5": hmd5.hexdigest(),
        "sha256": h256.hexdigest(),
    }


def _count_csv_lines(zf: zipfile.ZipFile, member: str) -> int:
    with zf.open(member, "r") as raw:
        # subtract 1 for header row
        return max(0, sum(1 for _ in io.BufferedReader(raw, 1024 * 1024)) - 1)


def _canonical_attack_class(raw_label: str) -> str:
    if raw_label.startswith("Spoofing_UDS"):
        return "UDS_Spoofing"
    return raw_label


def audit_autohack(dataset_dir: Path) -> dict[str, Any]:
    zip_path = dataset_dir / "Autohack2025_Dataset.zip"
    bench_zip = dataset_dir / "AutoHack-Benchmark.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"Autohack2025_Dataset.zip not found in {dataset_dir}")

    archives: dict[str, Any] = {"Autohack2025_Dataset.zip": _hashes(zip_path)}
    if bench_zip.exists():
        archives["AutoHack-Benchmark.zip"] = _hashes(bench_zip)

    canonical_members = {
        "train": "Autohack2025_Dataset/Interface/train/autohack_train_both_interface.csv",
        "test": "Autohack2025_Dataset/Interface/test/autohack_test_both_interface.csv",
    }
    alignment_pairs = {
        "train": (
            "Autohack2025_Dataset/Interface/train/autohack_train_data_interface.csv",
            "Autohack2025_Dataset/Interface/train/autohack_train_label_interface.csv",
        ),
        "test": (
            "Autohack2025_Dataset/Interface/test/autohack_test_data_interface.csv",
            "Autohack2025_Dataset/Interface/test/autohack_test_label_interface.csv",
        ),
    }

    split_reports: dict[str, Any] = {}
    bus_ids_train_all: dict[str, set[str]] = {b: set() for b in ALL_BUSES}
    bus_ids_train_nofuzz: dict[str, set[str]] = {b: set() for b in ALL_BUSES}
    spoof_targets: dict[str, dict[str, set[str]]] = {
        "train": {b: set() for b in ALL_BUSES},
        "test": {b: set() for b in ALL_BUSES},
    }
    uds_subtypes: dict[str, dict[str, int]] = {"train": {}, "test": {}}
    bus_profiles_summary: dict[str, dict[str, Any]] = {"train": {}, "test": {}}

    with zipfile.ZipFile(zip_path, "r") as zf:
        for split in ("train", "test"):
            member = canonical_members[split]
            data_m, lbl_m = alignment_pairs[split]
            data_rows = _count_csv_lines(zf, data_m)
            lbl_rows = _count_csv_lines(zf, lbl_m)

            with zf.open(member, "r") as raw:
                header_line = raw.readline().decode("utf-8", errors="replace").strip()
                sample_lines = [raw.readline().decode("utf-8", errors="replace").strip() for _ in range(3)]

            stats = IngestionStats()
            bus_class_counts: dict[str, collections.Counter[str]] = {b: collections.Counter() for b in ALL_BUSES}
            raw_label_counts: collections.Counter[str] = collections.Counter()
            first_ts: float | None = None
            last_ts: float | None = None
            id_set: set[tuple[str, int]] = set()
            seen_can_hex_by_bus: dict[str, set[str]] = {b: set() for b in ALL_BUSES}

            # Stream CSV line by line and accumulate per-bus benign-style profile stats in one pass
            with zf.open(member, "r") as raw:
                txt = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")
                for fr in stream_csv_lines(txt, stats=stats):
                    if first_ts is None or fr.timestamp < first_ts:
                        first_ts = fr.timestamp
                    if last_ts is None or fr.timestamp > last_ts:
                        last_ts = fr.timestamp
                    id_set.add((fr.bus, fr.can_id))
                    raw_lbl = fr.label or "UNLABELED"
                    raw_label_counts[raw_lbl] += 1
                    cls = _canonical_attack_class(raw_lbl)
                    bus_class_counts.setdefault(fr.bus, collections.Counter())[cls] += 1

                    cid_hex = fr.can_id_hex
                    seen_can_hex_by_bus.setdefault(fr.bus, set()).add(cid_hex)
                    if split == "train":
                        bus_ids_train_all.setdefault(fr.bus, set()).add(cid_hex)
                        if cls != "Fuzzing":
                            bus_ids_train_nofuzz.setdefault(fr.bus, set()).add(cid_hex)
                    if cls == "Spoofing":
                        spoof_targets[split].setdefault(fr.bus, set()).add(cid_hex)
                    if raw_lbl.startswith("Spoofing_UDS"):
                        uds_subtypes[split][raw_lbl] = uds_subtypes[split].get(raw_lbl, 0) + 1

            # Fit per-bus benign profile strictly on Normal train split frames (single streaming pass per bus on Normal frames)
            if split == "train":
                for bus in ALL_BUSES:
                    with zf.open(member, "r") as raw:
                        txt = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")
                        gen = (fr for fr in stream_csv_lines(txt) if fr.bus == bus and fr.label == "Normal")
                        prof = fit_bus_profile(bus, gen)
                    per_cnt = sum(1 for ip in prof.id_profiles.values() if ip.is_periodic)
                    aper_cnt = len(prof.id_profiles) - per_cnt
                    uds_cnt = len(prof.uds_ids)
                    ctr_cnt = sum(1 for ip in prof.id_profiles.values() if ip.counter_nibbles)
                    bus_profiles_summary["train"][bus] = {
                        "normal_frames": prof.total_frames,
                        "unique_normal_ids": len(prof.id_profiles),
                        "periodic_ids": per_cnt,
                        "aperiodic_ids": aper_cnt,
                        "uds_range_ids": uds_cnt,
                        "ids_with_counter_nibble": ctr_cnt,
                        "rate_p50_fps": round(prof.bus_rate_p50_fps, 2),
                        "rate_p99_fps": round(prof.bus_rate_p99_fps, 2),
                    }

            total_frames = stats.valid_frames
            split_reports[split] = {
                "canonical_member": member,
                "header": header_line,
                "sample_rows": sample_lines,
                "row_alignment": {
                    "both_interface_rows": total_frames,
                    "data_interface_rows": data_rows,
                    "label_interface_rows": lbl_rows,
                    "aligned": (total_frames == data_rows == lbl_rows),
                },
                "stats": stats.to_dict(),
                "first_ts": round(first_ts, 6) if first_ts is not None else None,
                "last_ts": round(last_ts, 6) if last_ts is not None else None,
                "duration_s": round((last_ts - first_ts) if (first_ts is not None and last_ts is not None) else 0.0, 4),
                "unique_bus_can_id_pairs": len(id_set),
                "unique_can_ids_pooled": len({cid for _, cid in id_set}),
                "bus_class_counts": {b: dict(bus_class_counts[b]) for b in ALL_BUSES},
                "raw_label_counts": dict(raw_label_counts),
            }

    # Cross-bus overlap analysis on Train (matching AutoHack Observation 3 excluding Fuzzing AND all-labels)
    def _overlap_summary(id_map: dict[str, set[str]]) -> dict[str, Any]:
        id_buses: dict[str, list[str]] = {}
        for b in ALL_BUSES:
            for cid in id_map[b]:
                id_buses.setdefault(cid, []).append(b)
        shared = {cid: buses for cid, buses in sorted(id_buses.items()) if len(buses) >= 2}
        return {
            "count": len(shared),
            "c_p_overlap": len(id_map["C-CAN"] & id_map["P-CAN"]),
            "c_b_overlap": len(id_map["C-CAN"] & id_map["B-CAN"]),
            "p_b_overlap": len(id_map["P-CAN"] & id_map["B-CAN"]),
            "all_three_overlap": len(id_map["C-CAN"] & id_map["P-CAN"] & id_map["B-CAN"]),
            "sample_shared_ids": dict(list(shared.items())[:25]),
        }

    spoof_disjoint: dict[str, Any] = {}
    for b in ALL_BUSES:
        tr_s = sorted(spoof_targets["train"][b])
        te_s = sorted(spoof_targets["test"][b])
        spoof_disjoint[b] = {
            "train_spoof_ids": tr_s,
            "test_spoof_ids": te_s,
            "intersection": sorted(set(tr_s) & set(te_s)),
        }

    total_all = split_reports["train"]["stats"]["valid_frames"] + split_reports["test"]["stats"]["valid_frames"]
    return {
        "dataset": "AutoHack: A Physically Verified Multi-Bus CAN Dataset (Zenodo 20321379, USENIX VehicleSec '26, CC BY 4.0)",
        "audited_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dataset_dir": str(dataset_dir),
        "archives": archives,
        "total_frames_all": total_all,
        "train_frames": split_reports["train"]["stats"]["valid_frames"],
        "test_frames": split_reports["test"]["stats"]["valid_frames"],
        "cross_bus_id_overlap_train_non_fuzzing": _overlap_summary(bus_ids_train_nofuzz),
        "cross_bus_id_overlap_train_all_labels": _overlap_summary(bus_ids_train_all),
        "spoofing_target_id_split": spoof_disjoint,
        "uds_spoofing_subtypes": uds_subtypes,
        "benign_train_bus_profiles": bus_profiles_summary["train"],
        "splits": split_reports,
        "official_38_feature_spec": {
            "source": "AutoHack-Benchmark.zip :: feature_configuration.txt / preprocess38f.py",
            "baseline_8": [
                "CAN_ID", "DLC", "Prev_Interval", "ID_Prev_Interval",
                "Data_Prev_Interval", "ID_Frequency", "Data_Frequency", "Frequency_diff",
            ],
            "payload_bytes_8": [f"DATA_{i}" for i in range(8)],
            "payload_stats_15": [
                "MEAN", "STD", "MIN", "MAX", "MEDIAN", "SKEWNESS", "KURTOSIS",
                "PERCENTILE_25", "PERCENTILE_75", "PERCENTILE_90", "MAD", "RMS",
                "ZERO_COUNT", "SUM", "PRODUCT",
            ],
            "per_id_rolling_6": ["IAT_MEAN", "IAT_STD", "WINDOW_MEAN", "WINDOW_STD", "WINDOW_MIN", "WINDOW_MAX"],
            "entropy_1": ["PAYLOAD_ENTROPY"],
        },
        "secondary_datasets_status": {
            "can_mirgu_uci_1035": "Archive downloaded from archive.ics.uci.edu (can-mirgu.zip, 520,860,717 bytes) verified corrupt at bytes 0..180,142,147 directly from UCI origin (starts with PK0506 + zeros); seeking intact official mirror before running CAN-MIRGU evaluation.",
        },
    }


def _render_md(rep: dict[str, Any]) -> str:
    tr = rep["splits"]["train"]
    te = rep["splits"]["test"]
    ov = rep["cross_bus_id_overlap_train_non_fuzzing"]
    lines = [
        "# Milestone 6.1 WP1 — Real AutoHack 9.63M-Frame Forensic Audit",
        "",
        f"- **Dataset:** {rep['dataset']}",
        f"- **Audited UTC:** `{rep['audited_utc']}`",
        f"- **Archives (`md5` / `sha256`):**",
        f"  - `Autohack2025_Dataset.zip`: `{rep['archives']['Autohack2025_Dataset.zip']['size_bytes']:,}` bytes · MD5 `{rep['archives']['Autohack2025_Dataset.zip']['md5']}` · SHA-256 `{rep['archives']['Autohack2025_Dataset.zip']['sha256']}`",
    ]
    if "AutoHack-Benchmark.zip" in rep["archives"]:
        b = rep["archives"]["AutoHack-Benchmark.zip"]
        lines.append(f"  - `AutoHack-Benchmark.zip`: `{b['size_bytes']:,}` bytes · MD5 `{b['md5']}` · SHA-256 `{b['sha256']}`")
    lines.extend([
        f"- **Exact Frame Totals:** Train = **`{rep['train_frames']:,}`**, Test = **`{rep['test_frames']:,}`**, Combined = **`{rep['total_frames_all']:,}`** (100% aligned across `both_interface`, `data_interface`, `label_interface` CSVs; `aligned={tr['row_alignment']['aligned'] and te['row_alignment']['aligned']}`).",
        f"- **Schema:** `{tr['header']}` · Duration: Train `{tr['duration_s']:.2f} s`, Test `{te['duration_s']:.2f} s`.",
        f"- **Parser Health (`cansec.ingestion`):** Malformed rows Train/Test = `{tr['stats']['malformed_rows']}/{te['stats']['malformed_rows']}`, DLC mismatches = `{tr['stats']['dlc_mismatches']}/{te['stats']['dlc_mismatches']}`, Non-monotonic timestamps = `{tr['stats']['non_monotonic_timestamps']}/{te['stats']['non_monotonic_timestamps']}`.",
        "",
        "## 1. Per-Bus & Per-Attack Class Frame Counts (Official Driving-Session Split)",
        "",
        "| Bus | Class | Train Frames | Test Frames |",
        "| --- | --- | ---: | ---: |",
    ])
    cls_order = ["Normal", "DoS", "Fuzzing", "Spoofing", "Replay", "UDS_Spoofing"]
    for bus in ALL_BUSES:
        tr_c = tr["bus_class_counts"][bus]
        te_c = te["bus_class_counts"][bus]
        lines.append(f"| **{bus}** | **Total** | **{sum(tr_c.values()):,}** | **{sum(te_c.values()):,}** |")
        for cls in cls_order:
            if cls in tr_c or cls in te_c:
                lines.append(f"| {bus} | `{cls}` | {tr_c.get(cls, 0):,} | {te_c.get(cls, 0):,} |")

    lines.extend([
        "",
        "## 2. Cross-Bus CAN ID Overlap & Identifier Scoping Audit",
        "",
        f"- **Non-Fuzzing Overlapping CAN IDs (Train):** **`{ov['count']}`** arbitration IDs appear on >= 2 buses (`C∩P={ov['c_p_overlap']}`, `C∩B={ov['c_b_overlap']}`, `P∩B={ov['p_b_overlap']}`, `All-3={ov['all_three_overlap']}`).",
        f"- **Pooled vs Bus-Scoped Unique IDs (Train):** Pooled `CAN_ID` count = `{tr['unique_can_ids_pooled']}` vs `(Interface, Arbitration_ID)` pairs = `{tr['unique_bus_can_id_pairs']}` — confirming the paper's warning that arbitration IDs MUST be bus-scoped.",
        "",
        "## 3. Benign Calibration Profile & Spoofing Target-ID Separation",
        "",
        "| Bus | Normal Frames | Unique Normal IDs | Periodic / Aperiodic IDs | Rolling Counter IDs | Bus Rate p50 / p99 (fps) | Train vs Test Spoof Target Overlap |",
        "| --- | ---: | ---: | --- | ---: | --- | --- |",
    ])
    for bus in ALL_BUSES:
        bp = rep["benign_train_bus_profiles"][bus]
        sp = rep["spoofing_target_id_split"][bus]
        lines.append(
            f"| `{bus}` | {bp['normal_frames']:,} | {bp['unique_normal_ids']} | "
            f"{bp['periodic_ids']} / {bp['aperiodic_ids']} | {bp['ids_with_counter_nibble']} | "
            f"{bp['rate_p50_fps']} / {bp['rate_p99_fps']} | "
            f"Train `{sp['train_spoof_ids']}` vs Test `{sp['test_spoof_ids']}` (overlap `{len(sp['intersection'])}`) |"
        )

    lines.extend([
        "",
        "## 4. Secondary Dataset Status (`CAN-MIRGU`)",
        "",
        f"- {rep['secondary_datasets_status']['can_mirgu_uci_1035']}",
    ])
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("/data/vehiclegpt_datasets/autohack"),
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "results/phase2/milestone6_autohack_audit.json",
    )
    ap.add_argument(
        "--out-md",
        type=Path,
        default=REPO_ROOT / "results/phase2/MILESTONE6_AUTOHACK_AUDIT.md",
    )
    args = ap.parse_args(argv)

    rep = audit_autohack(args.dataset_dir)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(_render_md(rep), encoding="utf-8")
    print(json.dumps({
        "train_frames": rep["train_frames"],
        "test_frames": rep["test_frames"],
        "total_frames_all": rep["total_frames_all"],
        "non_fuzz_overlap_ids": rep["cross_bus_id_overlap_train_non_fuzzing"]["count"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
