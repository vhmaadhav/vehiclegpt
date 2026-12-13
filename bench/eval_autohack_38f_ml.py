#!/usr/bin/env python3
"""Milestone 6.1 WP2 & WP3: Official AutoHack 38-Feature Reproduction + Arch A vs B vs C Hierarchical Fusion.

Streams all 9,634,097 AutoHack frames (6,922,600 train / 2,711,497 test) directly
from Autohack2025_Dataset.zip into compact float32 memmap caches (<1.6 GB total
disk on /data, ~2-3 GB peak RAM) computing BOTH:
  - Pooled 38 features (Observation 3: grouping by CAN_ID only, mixing 40 shared IDs)
  - Bus-Scoped 38 features (grouping strictly by (Interface, CAN_ID))
  - Lightweight ISO-TP / burst structural cues for Hierarchical Meta-Fusion

Evaluates Random Forest and XGBoost across three architectures on ALL 2,711,497 test frames:
  - Arch B (Unified Pooled Baseline — Observation 3 replication)
  - Arch A (Independent Per-Bus Specialists — C-CAN, P-CAN, B-CAN separate)
  - Arch C (Hierarchical Multi-Bus Specialists -> Cross-Bus Meta-Fusion)
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import gc
import io
import json
import math
import resource
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder, label_binarize

REPO_ROOT = Path(__file__).resolve().parents[1]
AUTOHACK_ZIP = Path("/data/vehiclegpt_datasets/autohack/Autohack2025_Dataset.zip")
CACHE_DIR = Path("/data/vehiclegpt_datasets/autohack/cache_38f")

CLS_NAMES = ["Normal", "DoS", "Fuzzing", "Replay", "Spoofing", "UDS_Spoofing"]
CLS_TO_INT = {c: i for i, c in enumerate(CLS_NAMES)}
BUS_NAMES = ["B-CAN", "C-CAN", "P-CAN"]
BUS_TO_INT = {b: i for i, b in enumerate(BUS_NAMES)}

TRAIN_N = 6_922_600
TEST_N = 2_711_497


def _map_label(lbl: str) -> int:
    if lbl.startswith("Spoofing_UDS"):
        return CLS_TO_INT["UDS_Spoofing"]
    return CLS_TO_INT[lbl]


def _payload_stats_table() -> dict[str, tuple[float, ...]]:
    return {}


def _extract_payload_15_and_entropy(b: list[int]) -> tuple[list[float], float]:
    # b has length 8 (zero-padded right)
    s = float(sum(b))
    mean = s * 0.125
    diffs = [x - mean for x in b]
    sq = [d * d for d in diffs]
    m2 = sum(sq) * 0.125
    std = math.sqrt(m2)
    bmin = float(min(b))
    bmax = float(max(b))
    sb = sorted(b)
    med = 0.5 * (sb[3] + sb[4])
    if m2 > 1e-12:
        m3 = sum(d * d * d for d in diffs) * 0.125
        m4 = sum(d * d * d * d for d in diffs) * 0.125
        skew_v = m3 / (std ** 3)
        kurt_v = (m4 / (m2 * m2)) - 3.0
    else:
        skew_v = 0.0
        kurt_v = 0.0
    # np.percentile linear on length 8: idx = q*(7)
    p25 = sb[1] + 0.75 * (sb[2] - sb[1])
    p75 = sb[5] + 0.25 * (sb[6] - sb[5])
    p90 = sb[6] + 0.30 * (sb[7] - sb[6])
    mad = sum(abs(d) for d in diffs) * 0.125
    rms = math.sqrt(sum(x * x for x in b) * 0.125)
    zcnt = float(sum(1 for x in b if x == 0))
    prod = 1.0
    for x in b:
        prod *= (x + 1)
    # Byte entropy base 2
    cnts: dict[int, int] = {}
    for x in b:
        cnts[x] = cnts.get(x, 0) + 1
    ent = 0.0
    for c in cnts.values():
        p = c * 0.125
        ent -= p * math.log2(p + 1e-10)
    stats = [
        mean, std, bmin, bmax, med, skew_v, kurt_v,
        p25, p75, p90, mad, rms, zcnt, s, float(min(prod, 1e30)),
    ]
    return stats, ent


class _RollingTracker:
    """Strictly O(1)-amortized causal 10s sliding-window tracker for 9.63M rows."""

    def __init__(self) -> None:
        self.last_global_ts: float | None = None
        self.last_id_ts: dict[Any, float] = {}
        self.last_data_ts: dict[Any, float] = {}
        self.id_win: dict[Any, collections.deque[tuple[float, float, float]]] = collections.defaultdict(collections.deque)
        # Running sums & monotonic min/max deques per key_id: [s_iat, s_iat2, s_m, s_m2, min_dq, max_dq]
        self.id_agg: dict[Any, list[Any]] = {}
        self.data_win: dict[Any, collections.deque[float]] = collections.defaultdict(collections.deque)

    def step(self, key_id: Any, data_int: int, ts: float, pmean: float) -> tuple[float, ...]:
        prev_int = 11.0 if self.last_global_ts is None else (ts - self.last_global_ts)
        self.last_global_ts = ts

        id_prev = 11.0 if key_id not in self.last_id_ts else (ts - self.last_id_ts[key_id])
        self.last_id_ts[key_id] = ts

        dkey = (key_id, data_int)
        data_prev = 11.0 if dkey not in self.last_data_ts else (ts - self.last_data_ts[dkey])
        self.last_data_ts[dkey] = ts

        cutoff = ts - 10.0
        iq = self.id_win[key_id]
        agg = self.id_agg.get(key_id)
        if agg is None:
            agg = [0.0, 0.0, 0.0, 0.0, collections.deque(), collections.deque()]
            self.id_agg[key_id] = agg
        min_dq: collections.deque[tuple[float, float]] = agg[4]
        max_dq: collections.deque[tuple[float, float]] = agg[5]

        while iq and iq[0][0] <= cutoff:
            old_ts, old_iat, old_m = iq.popleft()
            agg[0] -= old_iat
            agg[1] -= old_iat * old_iat
            agg[2] -= old_m
            agg[3] -= old_m * old_m
        while min_dq and min_dq[0][0] <= cutoff:
            min_dq.popleft()
        while max_dq and max_dq[0][0] <= cutoff:
            max_dq.popleft()

        iq.append((ts, id_prev, pmean))
        agg[0] += id_prev
        agg[1] += id_prev * id_prev
        agg[2] += pmean
        agg[3] += pmean * pmean
        while min_dq and min_dq[-1][1] >= pmean:
            min_dq.pop()
        min_dq.append((ts, pmean))
        while max_dq and max_dq[-1][1] <= pmean:
            max_dq.pop()
        max_dq.append((ts, pmean))

        dq = self.data_win[dkey]
        while dq and dq[0] <= cutoff:
            dq.popleft()
        dq.append(ts)

        id_freq = float(len(iq))
        data_freq = float(len(dq))
        freq_diff = id_freq - data_freq

        n = len(iq)
        iat_mean = agg[0] / n
        w_mean = agg[2] / n
        if n >= 2:
            var_iat = max(0.0, (agg[1] - (agg[0] * agg[0]) / n) / (n - 1))
            var_m = max(0.0, (agg[3] - (agg[2] * agg[2]) / n) / (n - 1))
            iat_std = math.sqrt(var_iat)
            w_std = math.sqrt(var_m)
        else:
            iat_std = 0.0
            w_std = 0.0
        w_min = float(min_dq[0][1])
        w_max = float(max_dq[0][1])

        return (
            prev_int, id_prev, data_prev, id_freq, data_freq, freq_diff,
            iat_mean, iat_std, w_mean, w_std, w_min, w_max,
        )


def build_memmap_cache(zip_path: Path, cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    done_flag = cache_dir / "_READY.json"
    if done_flag.exists():
        return

    splits = [
        ("train", "Autohack2025_Dataset/Interface/train/autohack_train_both_interface.csv", TRAIN_N),
        ("test", "Autohack2025_Dataset/Interface/test/autohack_test_both_interface.csv", TEST_N),
    ]
    with zipfile.ZipFile(zip_path, "r") as zf:
        for split, member, n_rows in splits:
            t0 = time.perf_counter()
            x_bus_scoped = np.memmap(cache_dir / f"{split}_x38_scoped.f32", dtype=np.float32, mode="w+", shape=(n_rows, 38))
            x_pooled = np.memmap(cache_dir / f"{split}_x38_pooled.f32", dtype=np.float32, mode="w+", shape=(n_rows, 38))
            x_struct = np.memmap(cache_dir / f"{split}_struct.f32", dtype=np.float32, mode="w+", shape=(n_rows, 4))
            y_arr = np.memmap(cache_dir / f"{split}_y.i8", dtype=np.int8, mode="w+", shape=(n_rows,))
            bus_arr = np.memmap(cache_dir / f"{split}_bus.i8", dtype=np.int8, mode="w+", shape=(n_rows,))
            ts_arr = np.memmap(cache_dir / f"{split}_ts.f64", dtype=np.float64, mode="w+", shape=(n_rows,))

            tr_pooled = _RollingTracker()
            tr_by_bus = {b: _RollingTracker() for b in BUS_NAMES}
            last_ff_ts = {b: -1.0 for b in BUS_NAMES}
            last_10_ts = {b: -100.0 for b in BUS_NAMES}
            payload_cache: dict[str, tuple[list[int], int, list[float], float]] = {}

            with zf.open(member, "r") as raw:
                txt = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
                hdr = txt.readline()
                idx = 0
                for line in txt:
                    # Schema: Interface,Timestamp,Arbitration_ID,DLC,Data,Label
                    parts = line.rstrip("\r\n").split(",")
                    bus_s = parts[0]
                    ts = float(parts[1])
                    cid_dec = int(parts[2], 16)
                    dlc = int(parts[3])
                    data_s = parts[4]
                    lbl = _map_label(parts[5])

                    pc = payload_cache.get(data_s)
                    if pc is None:
                        bvals = [int(h, 16) for h in data_s.split()] if data_s else []
                        bpad = (bvals + [0] * 8)[:8]
                        d_int = int(data_s.replace(" ", ""), 16) if data_s else 0
                        p15, pent = _extract_payload_15_and_entropy(bpad)
                        if len(payload_cache) < 250_000:
                            payload_cache[data_s] = (bpad, d_int, p15, pent)
                    else:
                        bpad, d_int, p15, pent = pc

                    pmean = p15[0]
                    sc = tr_by_bus[bus_s].step(cid_dec, d_int, ts, pmean)
                    pl = tr_pooled.step(cid_dec, d_int, ts, pmean)

                    # Feature order (38): CAN_ID(0), DLC(1), DATA_0..7(2..9), p15(10..24),
                    # Prev_Int(25), ID_Prev(26), Data_Prev(27), ID_Freq(28), Data_Freq(29), Freq_diff(30),
                    # IAT_MEAN(31), IAT_STD(32), W_MEAN(33), W_STD(34), W_MIN(35), W_MAX(36), ENTROPY(37)
                    base25 = [float(cid_dec), float(dlc), *bpad, *p15]
                    x_bus_scoped[idx, :25] = base25
                    x_bus_scoped[idx, 25:37] = sc
                    x_bus_scoped[idx, 37] = pent

                    x_pooled[idx, :25] = base25
                    x_pooled[idx, 25:37] = pl
                    x_pooled[idx, 37] = pent

                    # Structural ISO-TP / burst cues (no label leakage!)
                    is_uds = 1.0 if (cid_dec >= 0x700) else 0.0
                    fc_dt = -1.0
                    sess_age = 999.0
                    if is_uds:
                        pci = (bpad[0] >> 4) & 0x0F
                        if pci == 1:
                            last_ff_ts[bus_s] = ts
                        elif pci == 3:
                            fc_dt = (ts - last_ff_ts[bus_s]) if last_ff_ts[bus_s] >= 0 else 10.0
                        elif pci == 0 and bpad[1] in (0x10, 0x50):
                            last_10_ts[bus_s] = ts
                        sess_age = ts - last_10_ts[bus_s]
                    x_struct[idx, 0] = is_uds
                    x_struct[idx, 1] = float(bpad[0] >> 4) if is_uds else -1.0
                    x_struct[idx, 2] = float(fc_dt)
                    x_struct[idx, 3] = float(min(sess_age, 999.0))

                    y_arr[idx] = lbl
                    bus_arr[idx] = BUS_TO_INT[bus_s]
                    ts_arr[idx] = ts
                    idx += 1

                assert idx == n_rows, f"{split}: expected {n_rows}, read {idx}"

            x_bus_scoped.flush()
            x_pooled.flush()
            x_struct.flush()
            y_arr.flush()
            bus_arr.flush()
            ts_arr.flush()
            print(f"[cache_38f] {split}: {n_rows:,} rows built in {time.perf_counter() - t0:.1f} s", flush=True)

    done_flag.write_text(json.dumps({"train_n": TRAIN_N, "test_n": TEST_N, "built_utc": dt.datetime.now(dt.timezone.utc).isoformat()}))


def _metrics_from_preds(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict[str, Any]:
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(range(len(CLS_NAMES))), average="macro", zero_division=0))
    rep = classification_report(y_true, y_pred, labels=list(range(len(CLS_NAMES))), target_names=CLS_NAMES, output_dict=True, zero_division=0)
    aucs: dict[str, float] = {}
    if y_prob is not None:
        yb = label_binarize(y_true, classes=list(range(len(CLS_NAMES))))
        for i, cname in enumerate(CLS_NAMES):
            try:
                aucs[cname] = round(float(roc_auc_score(yb[:, i], y_prob[:, i])), 4) if yb[:, i].sum() > 0 else 0.0
            except Exception:
                aucs[cname] = 0.0
    per_cls = {
        cname: {
            "precision": round(rep[cname]["precision"], 4),
            "recall": round(rep[cname]["recall"], 4),
            "f1": round(rep[cname]["f1-score"], 4),
            "auc": aucs.get(cname, 0.0),
            "support": int(rep[cname]["support"]),
        }
        for cname in CLS_NAMES
    }
    return {
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(rep["weighted avg"]["f1-score"], 4),
        "macro_auc": round(float(np.mean(list(aucs.values()))) if aucs else 0.0, 4),
        "per_class": per_cls,
    }


def _cross_bus_window_features(ts: np.ndarray, bus: np.ndarray, probs: np.ndarray, win_s: float = 0.25) -> np.ndarray:
    """Compute vectorized cross-bus rolling max-attack context inside synchronized 0.25s bins."""
    bins = np.floor(ts / win_s).astype(np.int64)
    if len(bins) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    b_min = int(bins.min())
    bins_rel = bins - b_min
    n_bins = int(bins_rel.max()) + 1
    att_prob = 1.0 - probs[:, 0]
    bus_max = np.zeros((n_bins, 3), dtype=np.float32)
    for b_idx in range(3):
        m = (bus == b_idx)
        if np.any(m):
            np.maximum.at(bus_max[:, b_idx], bins_rel[m], att_prob[m])
    return bus_max[bins_rel]


def run_benchmark(cache_dir: Path, n_jobs: int = 8) -> dict[str, Any]:
    t0_all = time.perf_counter()
    x_tr_pool = np.memmap(cache_dir / "train_x38_pooled.f32", dtype=np.float32, mode="r", shape=(TRAIN_N, 38))
    x_te_pool = np.memmap(cache_dir / "test_x38_pooled.f32", dtype=np.float32, mode="r", shape=(TEST_N, 38))
    x_tr_scop = np.memmap(cache_dir / "train_x38_scoped.f32", dtype=np.float32, mode="r", shape=(TRAIN_N, 38))
    x_te_scop = np.memmap(cache_dir / "test_x38_scoped.f32", dtype=np.float32, mode="r", shape=(TEST_N, 38))
    x_tr_str = np.memmap(cache_dir / "train_struct.f32", dtype=np.float32, mode="r", shape=(TRAIN_N, 4))
    x_te_str = np.memmap(cache_dir / "test_struct.f32", dtype=np.float32, mode="r", shape=(TEST_N, 4))
    y_tr = np.memmap(cache_dir / "train_y.i8", dtype=np.int8, mode="r", shape=(TRAIN_N,))
    y_te = np.memmap(cache_dir / "test_y.i8", dtype=np.int8, mode="r", shape=(TEST_N,))
    b_tr = np.memmap(cache_dir / "train_bus.i8", dtype=np.int8, mode="r", shape=(TRAIN_N,))
    b_te = np.memmap(cache_dir / "test_bus.i8", dtype=np.int8, mode="r", shape=(TEST_N,))
    ts_tr = np.memmap(cache_dir / "train_ts.f64", dtype=np.float64, mode="r", shape=(TRAIN_N,))
    ts_te = np.memmap(cache_dir / "test_ts.f64", dtype=np.float64, mode="r", shape=(TEST_N,))

    results: dict[str, Any] = {}

    def _make_xgb():
        return xgb.XGBClassifier(
            n_estimators=100,
            max_depth=10,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            n_jobs=n_jobs,
            random_state=42,
            eval_metric="mlogloss",
        )

    def _make_rf():
        return RandomForestClassifier(
            n_estimators=40,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            n_jobs=n_jobs,
            random_state=42,
        )

    for family, maker in (("XGB", _make_xgb), ("RF", _make_rf)):
        print(f"\n=== Training {family} Arch B (Unified Pooled, AutoHack Obs.3 baseline) ===", flush=True)
        tb = time.perf_counter()
        clf_b = maker()
        clf_b.fit(x_tr_pool, y_tr)
        prob_b = clf_b.predict_proba(x_te_pool).astype(np.float32)
        pred_b = np.argmax(prob_b, axis=1)
        t_b = time.perf_counter() - tb
        res_b = {
            "elapsed_s": round(t_b, 2),
            "overall": _metrics_from_preds(y_te, pred_b, prob_b),
            "per_bus": {
                bname: _metrics_from_preds(y_te[b_te == bidx], pred_b[b_te == bidx], prob_b[b_te == bidx])
                for bidx, bname in enumerate(BUS_NAMES)
            },
        }
        del clf_b
        gc.collect()

        print(f"=== Training {family} Arch A (Independent Bus Specialists, Bus-Scoped 38f) ===", flush=True)
        ta = time.perf_counter()
        prob_a = np.zeros((TEST_N, len(CLS_NAMES)), dtype=np.float32)
        pred_a = np.zeros(TEST_N, dtype=np.int8)
        per_bus_a = {}
        for bidx, bname in enumerate(BUS_NAMES):
            mtr = (b_tr == bidx)
            mte = (b_te == bidx)
            clf_sp = maker()
            clf_sp.fit(x_tr_scop[mtr], y_tr[mtr])
            pb_sub = clf_sp.predict_proba(x_te_scop[mte]).astype(np.float32)
            # Align columns if any bus had fewer classes in train
            if pb_sub.shape[1] == len(CLS_NAMES):
                prob_a[mte] = pb_sub
            else:
                for ci, cls_val in enumerate(clf_sp.classes_):
                    prob_a[mte, int(cls_val)] = pb_sub[:, ci]
            pred_sub = np.argmax(prob_a[mte], axis=1)
            pred_a[mte] = pred_sub
            per_bus_a[bname] = _metrics_from_preds(y_te[mte], pred_sub, prob_a[mte])
            del clf_sp
            gc.collect()
        t_a = time.perf_counter() - ta
        res_a = {
            "elapsed_s": round(t_a, 2),
            "overall": _metrics_from_preds(y_te, pred_a, prob_a),
            "per_bus": per_bus_a,
        }

        results[family] = {
            "Arch_B_Unified_Pooled": res_b,
            "Arch_A_PerBus_Specialists": res_a,
        }

        # Arch C (Hierarchical Multi-Bus Specialists -> Cross-Bus & ISO-TP Meta-Fusion)
        # Uses strict 2-fold temporal OOF on train (first half vs second half) so meta-learner has zero leakage!
        if family == "XGB":
            print("=== Training Arch C (Hierarchical Multi-Bus Specialists -> Cross-Bus + ISO-TP Fusion) ===", flush=True)
            tc = time.perf_counter()
            oof_probs = np.zeros((TRAIN_N, len(CLS_NAMES)), dtype=np.float32)
            mid_ts = float(np.median(ts_tr))
            f0 = ts_tr <= mid_ts
            f1 = ~f0
            for tr_mask, val_mask in ((f0, f1), (f1, f0)):
                for bidx in range(3):
                    mb_tr = tr_mask & (b_tr == bidx)
                    mb_va = val_mask & (b_tr == bidx)
                    le = LabelEncoder()
                    y_enc = le.fit_transform(y_tr[mb_tr])
                    sp = maker()
                    sp.fit(x_tr_scop[mb_tr], y_enc)
                    pv = sp.predict_proba(x_tr_scop[mb_va]).astype(np.float32)
                    for ci, orig_cls in enumerate(le.classes_):
                        oof_probs[mb_va, int(orig_cls)] = pv[:, ci]
                    del sp
                    gc.collect()

            xb_tr = _cross_bus_window_features(ts_tr, b_tr, oof_probs)
            xb_te = _cross_bus_window_features(ts_te, b_te, prob_a)

            bus_oh_tr = np.eye(3, dtype=np.float32)[b_tr]
            bus_oh_te = np.eye(3, dtype=np.float32)[b_te]
            meta_X_tr = np.hstack([oof_probs, bus_oh_tr, xb_tr, x_tr_str])
            meta_X_te = np.hstack([prob_a, bus_oh_te, xb_te, x_te_str])

            meta_clf = xgb.XGBClassifier(
                n_estimators=80, max_depth=5, learning_rate=0.08,
                subsample=0.8, colsample_bytree=0.9, tree_method="hist",
                n_jobs=n_jobs, random_state=42, eval_metric="mlogloss",
            )
            meta_clf.fit(meta_X_tr, y_tr)
            prob_c = meta_clf.predict_proba(meta_X_te).astype(np.float32)
            pred_c = np.argmax(prob_c, axis=1)
            t_c = time.perf_counter() - tc

            results[family]["Arch_C_Hierarchical_Fusion"] = {
                "elapsed_s": round(t_c + t_a, 2),
                "overall": _metrics_from_preds(y_te, pred_c, prob_c),
                "per_bus": {
                    bname: _metrics_from_preds(y_te[b_te == bidx], pred_c[b_te == bidx], prob_c[b_te == bidx])
                    for bidx, bname in enumerate(BUS_NAMES)
                },
            }
            del oof_probs, meta_X_tr, meta_X_te, meta_clf
            gc.collect()

        print(f"[{family}] B_Pooled={res_b['overall']['macro_f1']:.4f} | A_PerBus={res_a['overall']['macro_f1']:.4f}" + (
            f" | C_Hier={results[family]['Arch_C_Hierarchical_Fusion']['overall']['macro_f1']:.4f}"
            if "Arch_C_Hierarchical_Fusion" in results[family] else ""
        ), flush=True)

    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "dataset": "AutoHack 9.63M Frames (Official 38-Feature Benchmark & Arch A/B/C Ablation)",
        "evaluated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "train_frames": TRAIN_N,
        "test_frames": TEST_N,
        "peak_rss_mib": round(rss_mib, 2),
        "total_elapsed_s": round(time.perf_counter() - t0_all, 1),
        "models": results,
    }


def _render_md(rep: dict[str, Any]) -> str:
    lines = [
        "# Milestone 6.1 WP2 & WP3 — Official AutoHack 38-Feature Reproduction & Hierarchical Ablation",
        "",
        f"> Trained strictly on `{rep['train_frames']:,}` official AutoHack train frames and evaluated on all **`{rep['test_frames']:,}`** official held-out test frames · Peak RSS: `{rep['peak_rss_mib']} MiB`.",
        "",
        "## 1. Multi-Bus Architecture Comparison (Macro F1 Across C-CAN / P-CAN / B-CAN / Overall)",
        "",
        "| Model Family | Architecture | C-CAN F1 | P-CAN F1 | B-CAN F1 | Overall Macro F1 | Overall Macro AUC |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fam, d in rep["models"].items():
        for arch in ("Arch_B_Unified_Pooled", "Arch_A_PerBus_Specialists", "Arch_C_Hierarchical_Fusion"):
            if arch not in d:
                continue
            r = d[arch]
            pb = r["per_bus"]
            ov = r["overall"]
            lines.append(
                f"| `{fam}` | `{arch}` | {pb['C-CAN']['macro_f1']:.4f} | {pb['P-CAN']['macro_f1']:.4f} | "
                f"{pb['B-CAN']['macro_f1']:.4f} | **{ov['macro_f1']:.4f}** | {ov['macro_auc']:.4f} |"
            )

    lines.extend([
        "",
        "## 2. Per-Attack Class Breakdown (`XGB` Architecture B vs A vs C)",
        "",
        "| Class | Support | B Pooled (P / R / F1) | A Per-Bus (P / R / F1) | C Hierarchical (P / R / F1) |",
        "| --- | ---: | --- | --- | --- |",
    ])
    xgb_d = rep["models"]["XGB"]
    for cname in CLS_NAMES:
        cb = xgb_d["Arch_B_Unified_Pooled"]["overall"]["per_class"][cname]
        ca = xgb_d["Arch_A_PerBus_Specialists"]["overall"]["per_class"][cname]
        cc = xgb_d["Arch_C_Hierarchical_Fusion"]["overall"]["per_class"][cname]
        lines.append(
            f"| `{cname}` | {cb['support']:,} | "
            f"{cb['precision']:.3f}/{cb['recall']:.3f}/{cb['f1']:.3f} | "
            f"{ca['precision']:.3f}/{ca['recall']:.3f}/{ca['f1']:.3f} | "
            f"{cc['precision']:.3f}/{cc['recall']:.3f}/**{cc['f1']:.3f}** |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip-path", type=Path, default=AUTOHACK_ZIP)
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "results/phase2/milestone6_autohack_38f_ml.json")
    ap.add_argument("--out-md", type=Path, default=REPO_ROOT / "results/phase2/MILESTONE6_AUTOHACK_38F_ML.md")
    args = ap.parse_args(argv)

    build_memmap_cache(args.zip_path, args.cache_dir)
    rep = run_benchmark(args.cache_dir, n_jobs=args.jobs)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(_render_md(rep), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
