"""Overlap check: held-out questions vs Gold-200, stress-100 and all router training text.

Three comparisons per question: exact string match, normalised match (lower case, punctuation
and whitespace removed, ISO dates replaced by DATE), and TF-IDF cosine (stdlib, word unigrams
and bigrams of the date-masked text). Questions with cosine >= 0.80 must be rewritten.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
REWRITE_AT = 0.80
REPORT_AT = 0.60


def _load_jsonl_questions(path: str, key: str = "question") -> list[str]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line)[key])
    return out


def _load_module(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def corpus(repo: str = REPO) -> dict[str, list[str]]:
    """Return named corpora. Router training text comes from the router's curated phrases and
    the bench templates; both are data read from source, nothing is executed from the product."""
    ir = _load_module(os.path.join(repo, "demo", "intent_router.py"), "_ho_intent_router_text")
    train = [p for phrases in ir.TRAIN_EXAMPLES.values() for p in phrases]
    mk = _load_module(os.path.join(repo, "bench", "make_dataset.py"), "_ho_make_dataset_text")
    templates = [t for ts in mk.TEMPLATES.values() for t in ts]
    templates += [t for ts in getattr(mk, "TEST_TEMPLATES", {}).values() for t in ts] if hasattr(mk, "TEST_TEMPLATES") else []
    return {
        "gold200": _load_jsonl_questions(os.path.join(repo, "data", "queries.jsonl")),
        "stress100": _load_jsonl_questions(os.path.join(repo, "data", "stress_100.jsonl")),
        "why": _load_jsonl_questions(os.path.join(repo, "data", "why_queries.jsonl")),
        "router_train": train,
        "bench_templates": templates,
    }


def normalise(text: str) -> str:
    t = DATE_RE.sub("DATE", text.lower())
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return " ".join(t.split())


def _tokens(text: str) -> list[str]:
    # similarity is measured on date-masked text: the same template with other dates is a match
    t = normalise(text).split()
    return t + [a + "_" + b for a, b in zip(t, t[1:])]


class Tfidf:
    def __init__(self, docs: list[str]):
        self.df: Counter = Counter()
        toks = [Counter(_tokens(d)) for d in docs]
        for c in toks:
            self.df.update(c.keys())
        self.n = len(docs)
        self.vecs = [self._vec(c) for c in toks]

    def _vec(self, counts: Counter) -> dict[str, float]:
        v = {}
        for tok, c in counts.items():
            idf = math.log((1 + self.n) / (1 + self.df.get(tok, 0))) + 1.0
            v[tok] = c * idf
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {k: x / norm for k, x in v.items()}

    def query(self, text: str) -> dict[str, float]:
        return self._vec(Counter(_tokens(text)))


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(k, 0.0) for k, x in a.items())


def check(questions: list[str], corp: dict[str, list[str]] | None = None) -> dict:
    corp = corp or corpus()
    all_docs = [(name, d) for name, docs in corp.items() for d in docs]
    tf = Tfidf([d for _, d in all_docs])
    norm_index: dict[str, str] = {}
    for name, d in all_docs:
        norm_index.setdefault(normalise(d), name)
    exact = {d for _, d in all_docs}
    rows = []
    for q in questions:
        vq = tf.query(q)
        best, best_src, best_doc = 0.0, None, None
        for (name, d), vd in zip(all_docs, tf.vecs):
            s = cosine(vq, vd)
            if s > best:
                best, best_src, best_doc = s, name, d
        rows.append({
            "question": q,
            "exact_match": q in exact,
            "normalised_match": normalise(q) in norm_index,
            "max_cosine": round(best, 4),
            "max_source": best_src,
            "max_doc": best_doc,
        })
    sims = [r["max_cosine"] for r in rows]
    return {
        "n_questions": len(questions),
        "corpus_sizes": {k: len(v) for k, v in corp.items()},
        "max_similarity": round(max(sims), 4) if sims else 0.0,
        "mean_similarity": round(sum(sims) / len(sims), 4) if sims else 0.0,
        "count_above_0_60": sum(1 for s in sims if s > REPORT_AT),
        "count_at_or_above_0_80": sum(1 for s in sims if s >= REWRITE_AT),
        "exact_matches": sum(r["exact_match"] for r in rows),
        "normalised_matches": sum(r["normalised_match"] for r in rows),
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps({k: v for k, v in check(_load_jsonl_questions(os.path.join(REPO, "data", "queries.jsonl"))).items() if k != "rows"}, indent=1))
