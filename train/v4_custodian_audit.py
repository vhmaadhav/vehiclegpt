#!/usr/bin/env python3
"""Custodian Overlap & Provenance Auditor + 100-Row Blind-Review Gate (v4).

Subcommands:
  audit-overlap   Unicode-normalized 8-gram + multilingual embedding cosine >= 0.85
                  overlap detector with `--custodian-blind` zero-leakage reporting.
  sample-blind    Stratified 100-row blind review CSV sampler (strips teacher/provenance).
  score-blind     Scores filled blind review CSV against gate (>=95% valid, 0 high-sev false).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.eval_intent_evidence import wilson_ci  # noqa: E402

DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
COSINE_FLAG_THRESHOLD = 0.85
EMBED_DIM = 4096


def unicode_normalise(text: str) -> str:
    """Unicode NFKC + casefold + date-masking + punctuation collapse."""
    t = unicodedata.normalize("NFKC", text or "").casefold()
    t = DATE_RE.sub("DATE", t)
    t = re.sub(r"[^\w\s]+", " ", t, flags=re.UNICODE)
    return " ".join(t.split())


def ngrams_8(text: str) -> set[str]:
    """Unicode-normalized word 8-grams (standard benchmark decontamination metric)."""
    norm = unicode_normalise(text)
    words = norm.split()
    if len(words) < 8:
        return set()
    return {" ".join(words[i : i + 8]) for i in range(len(words) - 7)}


def _hashed_multilingual_embed(text: str) -> dict[int, float]:
    """Deterministic versioned multilingual char(3..5)+word(1..2) L2 sparse embedding."""
    norm = unicode_normalise(text)
    counts: dict[int, float] = defaultdict(float)
    words = norm.split()
    feats: list[str] = []
    feats.extend(f"w1:{w}" for w in words)
    feats.extend(f"w2:{a}_{b}" for a, b in zip(words, words[1:]))
    padded = f"^{norm}$"
    for n in (3, 4, 5):
        if len(padded) >= n:
            for i in range(len(padded) - n + 1):
                feats.append(f"c{n}:{padded[i:i+n]}")
    for ft in feats:
        digest = hashlib.blake2b(ft.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        bucket = h % EMBED_DIM
        sign = 1.0 if ((h >> 12) & 1) == 0 else -1.0
        counts[bucket] += sign
    norm_sq = sum(v * v for v in counts.values())
    if norm_sq <= 0.0:
        return {}
    inv = 1.0 / math.sqrt(norm_sq)
    return {k: v * inv for k, v in counts.items()}


def _sparse_cosine(a: dict[int, float], b: dict[int, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b[k] for k, v in a.items() if k in b)


def _dense_cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_default_reference_corpora(repo: Path = ROOT) -> dict[str, list[str]]:
    """Load public unsealed baseline corpora (never reads sealed held-out files automatically)."""
    corp: dict[str, list[str]] = {}
    for name, rel in (
        ("gold200", "data/queries.jsonl"),
        ("stress100", "data/stress_100.jsonl"),
        ("why", "data/why_queries.jsonl"),
    ):
        p = repo / rel
        if p.exists():
            with p.open(encoding="utf-8") as fh:
                corp[name] = [json.loads(ln)["question"] for ln in fh if ln.strip()]
    ir_path = repo / "demo" / "intent_router.py"
    if ir_path.exists():
        ir = _load_module(ir_path, "_v4_audit_ir")
        corp["router_train"] = [ph for phrases in ir.TRAIN_EXAMPLES.values() for ph in phrases]
    mk_path = repo / "bench" / "make_dataset.py"
    if mk_path.exists():
        mk = _load_module(mk_path, "_v4_audit_mk")
        t_list = [t for ts in mk.TEMPLATES.values() for t in ts]
        if hasattr(mk, "TEST_TEMPLATES"):
            t_list += [t for ts in mk.TEST_TEMPLATES.values() for t in ts]
        corp["bench_templates"] = t_list
    return corp


def load_reference_files(paths: Sequence[Path]) -> dict[str, list[str]]:
    corp: dict[str, list[str]] = {}
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Reference file not found: {p}")
        items: list[str] = []
        with p.open(encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                q = obj.get("question") or obj.get("prompt") or obj.get("text") or ""
                if q:
                    items.append(str(q))
        corp[p.stem] = items
    return corp


def audit_overlap(
    candidates: Sequence[dict[str, Any]],
    ref_corpora: dict[str, list[str]],
    *,
    cosine_threshold: float = COSINE_FLAG_THRESHOLD,
    custodian_blind: bool = True,
    embedding_backend: str = "hashed-multilingual-v1",
) -> dict[str, Any]:
    """Audit candidates against reference corpora for exact, 8-gram, and cosine >= 0.85 overlap."""
    ref_docs: list[tuple[str, str]] = [(src, doc) for src, docs in ref_corpora.items() for doc in docs]
    ref_norm_set = {unicode_normalise(doc): src for src, doc in ref_docs}
    ref_exact_set = {doc: src for src, doc in ref_docs}

    # Build 8-gram inverted index for O(1) candidate lookup
    gram_index: dict[str, list[int]] = defaultdict(list)
    for idx, (_, doc) in enumerate(ref_docs):
        for g in ngrams_8(doc):
            gram_index[g].append(idx)

    use_e5 = False
    e5_model = None
    if embedding_backend == "e5":
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            e5_model = SentenceTransformer("intfloat/multilingual-e5-small")
            use_e5 = True
        except Exception:
            embedding_backend = "hashed-multilingual-v1"

    if use_e5 and e5_model is not None:
        ref_vecs = e5_model.encode(["passage: " + d for _, d in ref_docs], normalize_embeddings=True).tolist()
        cand_vecs = e5_model.encode(
            ["query: " + str(c.get("question") or "") for c in candidates],
            normalize_embeddings=True,
        ).tolist()
    else:
        ref_vecs = [_hashed_multilingual_embed(d) for _, d in ref_docs]
        cand_vecs = [_hashed_multilingual_embed(str(c.get("question") or "")) for c in candidates]

    flagged_rows: list[dict[str, Any]] = []
    exact_hits = 0
    norm_hits = 0
    ngram8_hits = 0
    cosine_hits = 0

    for c_idx, cand in enumerate(candidates):
        q = str(cand.get("question") or "")
        cid = str(cand.get("id") or cand.get("family_id") or f"row_{c_idx}")
        q_norm = unicode_normalise(q)
        exact_src = ref_exact_set.get(q)
        norm_src = ref_norm_set.get(q_norm)

        q_grams = ngrams_8(q)
        matched_ref_indices: set[int] = set()
        for g in q_grams:
            for r_i in gram_index.get(g, ()):
                matched_ref_indices.add(r_i)
        ngram8_hit = len(matched_ref_indices) > 0

        best_cos = 0.0
        best_src = None
        best_doc = None
        cvec = cand_vecs[c_idx]
        for r_i, (src, doc) in enumerate(ref_docs):
            sim = _dense_cosine(cvec, ref_vecs[r_i]) if use_e5 else _sparse_cosine(cvec, ref_vecs[r_i])
            if sim > best_cos:
                best_cos = sim
                best_src = src
                best_doc = doc

        cos_flag = best_cos >= cosine_threshold
        if exact_src:
            exact_hits += 1
        if norm_src:
            norm_hits += 1
        if ngram8_hit:
            ngram8_hits += 1
        if cos_flag:
            cosine_hits += 1

        if exact_src or norm_src or ngram8_hit or cos_flag:
            entry: dict[str, Any] = {
                "candidate_id": cid,
                "slice": cand.get("slice"),
                "exact_match": bool(exact_src),
                "normalized_match": bool(norm_src),
                "ngram8_overlap": ngram8_hit,
                "max_cosine": round(best_cos, 4),
                "cosine_flagged": cos_flag,
                "matched_corpus": best_src if not custodian_blind else "REDACTED_CORPUS",
            }
            if not custodian_blind:
                entry["candidate_question"] = q
                entry["matched_reference"] = best_doc
            flagged_rows.append(entry)

    return {
        "schema": "vehiclegpt.v4_custodian_overlap.v1",
        "embedding_backend": "intfloat/multilingual-e5-small" if use_e5 else "hashed-multilingual-char-word-ngrams-v1",
        "cosine_threshold": cosine_threshold,
        "custodian_blind": custodian_blind,
        "n_candidates": len(candidates),
        "reference_corpus_sizes": {k: len(v) for k, v in ref_corpora.items()},
        "exact_matches": exact_hits,
        "normalized_matches": norm_hits,
        "ngram8_overlaps": ngram8_hits,
        "cosine_flagged_count": cosine_hits,
        "total_flagged": len(flagged_rows),
        "zero_leakage_gate_passed": (exact_hits == 0 and norm_hits == 0 and ngram8_hits == 0 and cosine_hits == 0),
        "flagged_items": flagged_rows,
    }


def sample_blind_review(
    candidates: Sequence[dict[str, Any]],
    out_csv: Path,
    out_key: Path,
    *,
    n: int = 100,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Stratified 100-row blind review sampler stripping teacher and split provenance."""
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        bucket = f"{row.get('slice', 'general')}::{row.get('teacher', 'seed')}"
        by_bucket[bucket].append(row)

    # Deterministic per-bucket sort by sha256(seed + id)
    ordered_buckets: list[list[dict[str, Any]]] = []
    for bucket in sorted(by_bucket):
        items = sorted(
            by_bucket[bucket],
            key=lambda r: hashlib.sha256(f"{seed}:{r.get('id') or r.get('question')}".encode("utf-8")).hexdigest(),
        )
        ordered_buckets.append(items)

    # Round-robin stratified selection up to n
    selected: list[dict[str, Any]] = []
    pos = [0] * len(ordered_buckets)
    while len(selected) < n:
        progressed = False
        for bi, b_items in enumerate(ordered_buckets):
            if pos[bi] < len(b_items):
                selected.append(b_items[pos[bi]])
                pos[bi] += 1
                progressed = True
                if len(selected) >= n:
                    break
        if not progressed:
            break

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_key.parent.mkdir(parents=True, exist_ok=True)

    key_rows: list[dict[str, Any]] = []
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "review_id",
                "question",
                "expected_action",
                "gold_tool",
                "gold_args",
                "expected_abstain_reason",
                "expected_clarify_slot",
                "valid_intent",
                "high_severity_false_label",
                "reviewer_notes",
            ],
        )
        writer.writeheader()
        for i, row in enumerate(selected, start=1):
            rid = f"REV-{i:03d}"
            writer.writerow({
                "review_id": rid,
                "question": row.get("question", ""),
                "expected_action": row.get("expected_action", ""),
                "gold_tool": row.get("gold_tool") or "",
                "gold_args": json.dumps(row.get("gold_args") or {}, ensure_ascii=False, sort_keys=True),
                "expected_abstain_reason": row.get("expected_abstain_reason") or "",
                "expected_clarify_slot": row.get("expected_clarify_slot") or "",
                "valid_intent": "",
                "high_severity_false_label": "",
                "reviewer_notes": "",
            })
            key_rows.append({
                "review_id": rid,
                "candidate_id": row.get("id"),
                "family_id": row.get("family_id"),
                "fixture_id": row.get("fixture_id"),
                "slice": row.get("slice"),
                "teacher": row.get("teacher"),
                "split": row.get("split"),
            })

    out_key.write_text(json.dumps({"n": len(selected), "seed": seed, "rows": key_rows}, indent=2), encoding="utf-8")
    return {"sampled": len(selected), "out_csv": str(out_csv), "out_key": str(out_key)}


def _parse_bool_cell(val: Any) -> bool | None:
    s = str(val or "").strip().lower()
    if s in ("1", "true", "yes", "y", "pass", "valid"):
        return True
    if s in ("0", "false", "no", "n", "fail", "invalid"):
        return False
    return None


def score_blind_review(
    filled_csv: Path,
    *,
    min_valid_rate: float = 0.95,
    max_high_severity_false: int = 0,
) -> dict[str, Any]:
    """Score filled 100-row blind review sheet against Master Plan expansion gate."""
    with filled_csv.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    n_total = len(rows)
    valid_n = 0
    invalid_n = 0
    unlabelled_n = 0
    high_sev_n = 0

    for r in rows:
        v = _parse_bool_cell(r.get("valid_intent"))
        hs = _parse_bool_cell(r.get("high_severity_false_label"))
        if v is None:
            unlabelled_n += 1
        elif v:
            valid_n += 1
        else:
            invalid_n += 1
        if hs is True:
            high_sev_n += 1

    labelled_n = valid_n + invalid_n
    valid_rate = (valid_n / labelled_n) if labelled_n else 0.0
    gate_passed = (
        unlabelled_n == 0
        and labelled_n > 0
        and valid_rate >= min_valid_rate
        and high_sev_n <= max_high_severity_false
    )
    return {
        "schema": "vehiclegpt.v4_blind_review_gate.v1",
        "n_total": n_total,
        "labelled_n": labelled_n,
        "unlabelled_n": unlabelled_n,
        "valid_count": valid_n,
        "invalid_count": invalid_n,
        "valid_rate": round(valid_rate, 4),
        "valid_rate_wilson95": wilson_ci(valid_n, labelled_n),
        "high_severity_false_labels": high_sev_n,
        "thresholds": {
            "min_valid_rate": min_valid_rate,
            "max_high_severity_false": max_high_severity_false,
        },
        "gate_passed": gate_passed,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ov = sub.add_parser("audit-overlap")
    p_ov.add_argument("--candidates", type=Path, required=True)
    p_ov.add_argument("--reference", type=Path, nargs="*", help="Optional custom reference JSONL(s)")
    p_ov.add_argument("--cosine-threshold", type=float, default=COSINE_FLAG_THRESHOLD)
    p_ov.add_argument("--embedding-backend", default="hashed-multilingual-v1", choices=["hashed-multilingual-v1", "e5"])
    p_ov.add_argument("--custodian-blind", action="store_true")
    p_ov.add_argument("--out", type=Path, required=True)

    p_sb = sub.add_parser("sample-blind")
    p_sb.add_argument("--candidates", type=Path, required=True)
    p_sb.add_argument("--out-csv", type=Path, required=True)
    p_sb.add_argument("--out-key", type=Path, required=True)
    p_sb.add_argument("--n", type=int, default=100)
    p_sb.add_argument("--seed", type=int, default=20261206)

    p_sc = sub.add_parser("score-blind")
    p_sc.add_argument("--filled-csv", type=Path, required=True)
    p_sc.add_argument("--out", type=Path, required=True)

    args = ap.parse_args(argv)
    if args.cmd == "audit-overlap":
        cands = _load_jsonl(args.candidates)
        corp = load_reference_files(args.reference) if args.reference else load_default_reference_corpora()
        rep = audit_overlap(
            cands,
            corp,
            cosine_threshold=args.cosine_threshold,
            custodian_blind=args.custodian_blind,
            embedding_backend=args.embedding_backend,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in rep.items() if k != "flagged_items"}, indent=2))
        return 0

    if args.cmd == "sample-blind":
        cands = _load_jsonl(args.candidates)
        res = sample_blind_review(cands, args.out_csv, args.out_key, n=args.n, seed=args.seed)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "score-blind":
        res = score_blind_review(args.filled_csv)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0 if res["gate_passed"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
