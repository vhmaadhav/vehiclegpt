"""Lightweight offline intent router (TF-IDF + Dual Ridge linear classifier).

Trained strictly on curated development paraphrases (never on held-out test questions).
Covers all 5 bench families plus the 4 diagnostic families:
  signal_daily_mean, largest_daily_drop, find_events, signal_before_event, compare_modes,
  explain_change, pre_event_replay, list_anomalies, trip_summary

100% pure Python stdlib (zero external dependencies); runs in <0.5 ms per query on CPU.

Evaluate against the 200 bench questions:
  python3 -m demo.intent_router --eval
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(ROOT, "bench")
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

import router as rule_router  # noqa: E402

# Curated development training phrases ONLY (distinct from bench/make_dataset.py TEMPLATES).
TRAIN_EXAMPLES: dict[str, tuple[str, ...]] = {
    "signal_daily_mean": (
        "What was the average speed per day from DATE to DATE?",
        "Report daily mean battery temperature between DATE and DATE.",
        "Daily state of charge values from DATE through DATE.",
        "How did estimated range vary each day between DATE and DATE?",
        "Plot daily energy usage per 100 km from DATE to DATE.",
        "Mean pack temperature on DATE.",
        "Daily battery level last week.",
        "Average compressor power yesterday.",
        "Show the daily average speed over the last 5 days.",
        "Show speed from DATE to DATE.",
        "Show battery temperature from DATE to DATE.",
        "Show state of charge between DATE and DATE.",
        "Show range from DATE to DATE.",
        "What were the day by day soc_pct readings between DATE and DATE?",
        "Give daily mean range_km from DATE to DATE.",
        "What was the daily average energy_kwh_100km from DATE to DATE?",
    ),
    "largest_daily_drop": (
        "On which date did state of charge fall the most between DATE and DATE?",
        "Biggest day-over-day decline in driving range from DATE to DATE.",
        "When was the steepest drop in battery level from DATE to DATE?",
        "Find the largest daily decrease in speed between DATE and DATE.",
        "Which day saw the sharpest decline in pack temperature between DATE and DATE?",
        "Worst daily drop in range_km from DATE to DATE.",
        "When did soc_pct fall fastest between DATE and DATE?",
        "Largest single-day drop in energy usage between DATE and DATE.",
        "Which date had the biggest range drop last week?",
        "Peak daily decline in battery_temp_c from DATE to DATE.",
    ),
    "find_events": (
        "Find all ADAS disengagements between DATE and DATE.",
        "List every driver takeover from DATE to DATE.",
        "List every ADAS_DISENGAGE that happened from DATE to DATE.",
        "List every driver takeovers from ADAS between DATE and DATE.",
        "Count battery overheating warnings from DATE and DATE.",
        "Were there any overheat alerts between DATE and DATE?",
        "Show every BATTERY_OVERHEAT_WARN between DATE and DATE.",
        "Show all cruise state changes from DATE to DATE.",
        "Any driver takeovers yesterday?",
        "List every overheating alert that occurred between DATE and DATE.",
        "When did ADAS disengage between DATE and DATE?",
        "When did the system hand control back to the driver between DATE and DATE?",
        "List every driver handoff or takeover from DATE to DATE.",
        "Find all thermal warnings last week.",
    ),
    "signal_before_event": (
        "What was the mean speed N min before the first ADAS disengagement on DATE?",
        "Average battery level in the N minutes prior to the overheating alert on DATE.",
        "Pack temperature during the N minutes leading up to the takeover on DATE.",
        "Give the energy usage N minutes preceding the overheat warning on DATE.",
        "State of charge in the N minutes before the first ADAS_DISENGAGE on DATE.",
        "Mean speed_kmh in the N minutes before BATTERY_OVERHEAT_WARN on DATE.",
        "Average soc_pct for the N minutes prior to the cruise change on DATE.",
        "What was range_km in the N minutes leading up to the first alert on DATE?",
    ),
    "compare_modes": (
        "Contrast energy usage on city streets versus highway driving between DATE and DATE.",
        "City vs highway comparison for speed from DATE to DATE.",
        "Is state of charge different in city vs highway trips between DATE and DATE?",
        "How do urban and highway averages differ for range_km from DATE to DATE?",
        "Compare city and highway battery temperature between DATE and DATE.",
        "Difference between city and highway driving for energy_kwh_100km from DATE to DATE.",
        "City versus highway pack temperature from DATE to DATE.",
        "How does soc_pct differ for city versus highway trips between DATE and DATE?",
    ),
    "explain_change": (
        "Why did my range drop between DATE and DATE?",
        "Why did driving range fall last week?",
        "Explain why energy consumption increased from DATE to DATE.",
        "What caused the range decline between DATE and DATE?",
        "Why is my estimated range lower lately between DATE and DATE?",
        "Break down the causes of the range drop.",
        "Attribute the change in range_km from DATE to DATE.",
        "Why did my EV lose range in the second half of October?",
        "Explain the drop in driving range.",
        "Why did energy usage go up between DATE and DATE?",
    ),
    "pre_event_replay": (
        "What happened in the N seconds before the battery overheating warning on DATE?",
        "Replay the pre-event buffer before the overheat alert on DATE.",
        "Show the high-rate telemetry leading up to the overheating warning on DATE.",
        "Pre-event buffer replay for BATTERY_OVERHEAT_WARN on DATE.",
        "Trace battery temperature right before the warning on DATE.",
        "Replay N seconds before the cruise state change on DATE.",
        "What happened right before the overheating alert on DATE?",
        "Show the 1 Hz trace before the thermal fault on DATE.",
    ),
    "list_anomalies": (
        "Show detected anomalies from DATE to DATE.",
        "List any threshold or drift anomalies between DATE and DATE.",
        "Did the anomaly detector flag any faults or drift?",
        "Show hysteresis and CUSUM anomalies from DATE to DATE.",
        "Any efficiency drift or thermal faults detected between DATE and DATE?",
        "Check for detected anomalies last week.",
        "Report all battery anomalies and energy drift.",
    ),
    "trip_summary": (
        "Summarize highway and urban trips from DATE to DATE.",
        "How many highway-like and urban-like trips were logged between DATE and DATE?",
        "Break down trips by speed profile last week.",
        "Give a trip segmentation summary from DATE to DATE.",
        "List trip counts by speed class between DATE and DATE.",
        "Summarize my driving trips.",
    ),
    "list_dtcs": (
        "List the diagnostic trouble codes set between DATE and DATE.",
        "Which DTCs are active on the car right now?",
        "Show the fault codes stored from DATE to DATE.",
        "Any confirmed faults between DATE and DATE?",
        "What trouble codes did the vehicle log last week?",
        "Give me the DTC list with freeze frame data for DATE.",
        "Which diagnostic codes are still active?",
        "Read out the stored error codes between DATE and DATE.",
    ),
    "service_availability": (
        "Which SOME/IP services went down between DATE and DATE?",
        "How long was the battery management service unavailable from DATE to DATE?",
        "Show the service outages and StopOffer events between DATE and DATE.",
        "Did any SOME/IP service lose its offer last week?",
        "Report the service availability for the chassis control service on DATE.",
        "List network service down events from DATE to DATE and their duration.",
    ),
    "system_log_errors": (
        "How many QNX errors were logged between DATE and DATE?",
        "Show the system log error lines from DATE to DATE.",
        "What were the top error messages in the QNX log on DATE?",
        "Count the warnings and errors per subsystem between DATE and DATE.",
        "Any IPC errors in the system log last week?",
        "Give me the slog2 error summary for DATE.",
    ),
}

_DATE_PAT = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_NUM_PAT = re.compile(r"\b\d+\b")
_TOKEN_PAT = re.compile(r"[a-z0-9_]+")


def _normalize(text: str) -> str:
    s = text.lower().strip()
    s = _DATE_PAT.sub(" DATE ", s)
    s = _NUM_PAT.sub(" N ", s)
    return re.sub(r"\s+", " ", s)


def _featurize(text: str) -> list[str]:
    norm = _normalize(text)
    words = _TOKEN_PAT.findall(norm)
    feats = list(words)
    feats.extend(f"{a}_{b}" for a, b in zip(words, words[1:]))
    padded = f"^{norm}$"
    for n in (3, 4, 5):
        if len(padded) >= n:
            feats.extend(f"c{n}:{padded[i:i + n]}" for i in range(len(padded) - n + 1))
    return feats


def _sparse_dot(a: dict[int, float], b: dict[int, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b[k] for k, v in a.items() if k in b)


def _solve_multi_rhs(M_in: list[list[float]], B_in: list[list[float]]) -> list[list[float]]:
    """Solve M * X = B for small square M using Gauss-Jordan with partial pivoting."""
    n = len(M_in)
    c = len(B_in[0])
    aug = [M_in[i][:] + B_in[i][:] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        inv = 1.0 / aug[col][col]
        for j in range(col, n + c):
            aug[col][j] *= inv
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                f = aug[r][col]
                for j in range(col, n + c):
                    aug[r][j] -= f * aug[col][j]
    return [row[n:] for row in aug]


class TrainedRouter:
    """TF-IDF + Dual Ridge multi-class linear intent classifier (pure Python)."""

    def __init__(self, examples: dict[str, tuple[str, ...]] = TRAIN_EXAMPLES, alpha: float = 0.8):
        self.labels = sorted(examples.keys())
        n_cls = len(self.labels)
        docs: list[list[str]] = []
        y_idx: list[int] = []
        for idx, label in enumerate(self.labels):
            for text in examples[label]:
                docs.append(_featurize(text))
                y_idx.append(idx)

        df: Counter[str] = Counter()
        for tok_list in docs:
            for tok in set(tok_list):
                df[tok] += 1

        sorted_toks = sorted(df)
        self.vocab = {tok: i for i, tok in enumerate(sorted_toks)}
        n_docs = len(docs)
        self.idf = [
            math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0
            for tok in sorted_toks
        ]

        doc_vecs = [self._encode_one(d) for d in docs]

        # Dual Ridge: (X X^T + alpha I) A = Y, then primal weights W = X^T A (sparse rows by token idx)
        K = [[0.0] * n_docs for _ in range(n_docs)]
        for i in range(n_docs):
            K[i][i] = _sparse_dot(doc_vecs[i], doc_vecs[i]) + alpha
            for j in range(i + 1, n_docs):
                val = _sparse_dot(doc_vecs[i], doc_vecs[j])
                K[i][j] = val
                K[j][i] = val

        Y = [[0.0] * n_cls for _ in range(n_docs)]
        for i, c in enumerate(y_idx):
            Y[i][c] = 1.0

        A = _solve_multi_rhs(K, Y)
        self.weights: dict[int, list[float]] = {}
        for i, vec in enumerate(doc_vecs):
            ai = A[i]
            for tid, val in vec.items():
                row = self.weights.get(tid)
                if row is None:
                    row = [0.0] * n_cls
                    self.weights[tid] = row
                for c in range(n_cls):
                    row[c] += val * ai[c]

    def _encode_one(self, tokens: list[str]) -> dict[int, float]:
        vec: dict[int, float] = {}
        counts = Counter(tokens)
        norm_sq = 0.0
        for tok, cnt in counts.items():
            idx = self.vocab.get(tok)
            if idx is not None:
                w = (1.0 + math.log(cnt)) * self.idf[idx]
                vec[idx] = w
                norm_sq += w * w
        if norm_sq > 0.0:
            inv = 1.0 / math.sqrt(norm_sq)
            for idx in vec:
                vec[idx] *= inv
        return vec

    def _scores(self, question: str) -> list[float]:
        vec = self._encode_one(_featurize(question))
        n_cls = len(self.labels)
        scores = [0.0] * n_cls
        for tid, val in vec.items():
            wrow = self.weights.get(tid)
            if wrow is not None:
                for c in range(n_cls):
                    scores[c] += val * wrow[c]
        return scores

    def predict(self, question: str) -> tuple[str, float]:
        scores = self._scores(question)
        m = max(scores)
        exps = [math.exp((s - m) * 4.0) for s in scores]
        total = sum(exps)
        best = max(range(len(scores)), key=lambda i: scores[i])
        return self.labels[best], round(exps[best] / total, 4)

    def rank(self, question: str, k: int = 3) -> list[tuple[str, float]]:
        """The top ``k`` labels with their softmax confidence over all labels (as ``predict``)."""
        scores = self._scores(question)
        m = max(scores)
        exps = [math.exp((s - m) * 4.0) for s in scores]
        total = sum(exps)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.labels[i], round(exps[i] / total, 4)) for i in order]

    def route_with_diagnostics(
        self,
        question: str,
        *,
        allowed: tuple[str, ...] | None = None,
        min_confidence: float = 0.35,
        min_margin: float = 0.08,
        min_raw_score: float = 0.15,
    ) -> tuple[str, str, float, float, float]:
        """Return (family, source, confidence, margin, max_raw_score).

        Falls back to the rule router when softmax confidence, top1-top2 margin,
        or raw linear score indicates low-confidence / out-of-distribution input.
        """
        scores = self._scores(question)
        if allowed is not None:
            allowed_set = set(allowed)
            idxs = [i for i, lbl in enumerate(self.labels) if lbl in allowed_set]
        else:
            idxs = list(range(len(self.labels)))

        m = max(scores[i] for i in idxs)
        exps = {i: math.exp((scores[i] - m) * 4.0) for i in idxs}
        total = sum(exps.values())
        ranked = sorted(idxs, key=lambda i: scores[i], reverse=True)
        best = ranked[0]
        conf = exps[best] / total
        second_conf = (exps[ranked[1]] / total) if len(ranked) > 1 else 0.0
        margin = conf - second_conf
        max_raw = scores[best]
        pred = self.labels[best]
        if conf < min_confidence or margin < min_margin or max_raw < min_raw_score:
            return (
                rule_router.route(question),
                "rules_fallback",
                round(conf, 4),
                round(margin, 4),
                round(max_raw, 4),
            )
        return pred, "trained_ridge", round(conf, 4), round(margin, 4), round(max_raw, 4)

    def route(
        self,
        question: str,
        *,
        allowed: tuple[str, ...] | None = None,
        min_confidence: float = 0.35,
        min_margin: float = 0.08,
        min_raw_score: float = 0.15,
    ) -> tuple[str, str, float]:
        """Return (family, source, confidence). Falls back to rule router when low-confidence."""
        pred, src, conf, _margin, _raw = self.route_with_diagnostics(
            question,
            allowed=allowed,
            min_confidence=min_confidence,
            min_margin=min_margin,
            min_raw_score=min_raw_score,
        )
        return pred, src, conf


_DEFAULT_ROUTER: TrainedRouter | None = None


def get_router() -> TrainedRouter:
    global _DEFAULT_ROUTER
    if _DEFAULT_ROUTER is None:
        _DEFAULT_ROUTER = TrainedRouter()
    return _DEFAULT_ROUTER


def evaluate_bench(queries_path: str) -> dict:
    with open(queries_path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    tr = get_router()
    bench_families = ("signal_daily_mean", "largest_daily_drop", "find_events",
                      "signal_before_event", "compare_modes")
    rule_ok = 0
    trained_ok = 0
    all_families_ok = 0
    t0 = time.perf_counter()
    misses = []
    for r in rows:
        gold = r["family"]
        if rule_router.route(r["question"]) == gold:
            rule_ok += 1
        pred, _src, conf = tr.route(r["question"], allowed=bench_families)
        if pred == gold:
            trained_ok += 1
        else:
            misses.append({"id": r["id"], "gold": gold, "pred": pred, "conf": conf, "q": r["question"]})
        # every label the router knows (the service tools included), to see interference
        if tr.route(r["question"])[0] == gold:
            all_families_ok += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "n": len(rows),
        "rule_ok": rule_ok,
        "trained_ok": trained_ok,
        "trained_all_labels_ok": all_families_ok,
        "per_query_ms": round(dt_ms / max(1, len(rows)), 3),
        "misses": misses,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval", action="store_true", help="Evaluate on data/queries.jsonl and data/why_queries.jsonl")
    args = ap.parse_args(argv)
    if args.eval:
        bench_path = os.path.join(ROOT, "data", "queries.jsonl")
        res = evaluate_bench(bench_path)
        print(f"Bench 200q: rule_router={res['rule_ok']}/{res['n']} "
              f"({res['rule_ok']/res['n']*100:.1f}%) -> "
              f"trained_router={res['trained_ok']}/{res['n']} "
              f"({res['trained_ok']/res['n']*100:.1f}%), {res['per_query_ms']} ms/q")
        print(f"Bench 200q with all labels (incl. service tools): {res['trained_all_labels_ok']}/{res['n']}")
        if res["misses"]:
            print("Bench misses:", res["misses"])
        why_path = os.path.join(ROOT, "data", "why_queries.jsonl")
        if os.path.exists(why_path):
            with open(why_path, encoding="utf-8") as fh:
                wrows = [json.loads(line) for line in fh if line.strip()]
            tr = get_router()
            wok = sum(1 for r in wrows if tr.predict(r["question"])[0] == r["family"])
            print(f"Why/Diag {len(wrows)}q: trained_router={wok}/{len(wrows)} "
                  f"({wok/len(wrows)*100:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
