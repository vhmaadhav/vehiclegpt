"""Blinded 50-item rating sheets for two human raters.

Stratified sample: items are allocated to categories in proportion to category size (largest
remainder), then drawn at random with a fixed seed. Sheets carry no route, model, version,
category or status. Both raters get byte-identical content (CSV and HTML). The join key that maps
item_id back to the answer key is written to data/private/sample_key.json.

Usage: python3 bench/heldout_r2/make_rating_sheets.py [--results results.jsonl]
If --results is given, each sheet row shows that run's answer and evidence snippet; the
snippet is the envelope's window and value (or count), never the route.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import os
import random
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_SIZE = 50
SEED = 5050
COLUMNS = ["item_id", "question", "answer", "evidence_snippet",
           "factual_correctness", "numerical_correctness", "evidence_support",
           "appropriate_uncertainty", "relevance", "notes"]


def allocate(sizes: dict[str, int], total: int) -> dict[str, int]:
    n = sum(sizes.values())
    raw = {c: total * s / n for c, s in sizes.items()}
    base = {c: int(v) for c, v in raw.items()}
    left = total - sum(base.values())
    for c in sorted(raw, key=lambda c: raw[c] - base[c], reverse=True)[:left]:
        base[c] += 1
    return base


def snippet(env: dict | None, status: str | None) -> str:
    env = env or {}
    parts = [f"status={status or 'none'}"]
    req = env.get("requested")
    if req:
        parts.append(f"window {req.get('start')} to {req.get('end')}")
    val = env.get("value")
    if isinstance(val, (int, float)):
        parts.append(f"value {round(val, 3)}")
    elif isinstance(val, dict):
        parts.append("value " + json.dumps(val, sort_keys=True)[:120])
    elif isinstance(val, list):
        parts.append(f"{len(val)} rows")
    if env.get("count") is not None:
        parts.append(f"count {env.get('count')}")
    return "; ".join(parts)[:240]


def build(keys: list[dict], results: dict[str, dict] | None, seed: int = SEED):
    rng = random.Random(seed)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for k in keys:
        by_cat[k["category"]].append(k)
    alloc = allocate({c: len(v) for c, v in by_cat.items()}, SAMPLE_SIZE)
    chosen = []
    for c in sorted(by_cat):
        chosen += rng.sample(by_cat[c], alloc[c])
    rng.shuffle(chosen)
    qtext = {}
    qpath = os.path.join(HERE, "data", "questions.jsonl")
    for line in open(qpath, encoding="utf-8"):
        row = json.loads(line)
        qtext[row["id"]] = row["question"]
    sheet = []
    key_map = {}
    for i, k in enumerate(chosen, start=1):
        item_id = f"S{i:02d}"
        res = (results or {}).get(k["id"], {})
        sheet.append({"item_id": item_id, "question": qtext[k["id"]],
                      "answer": (res.get("answer") or "").replace("\n", " "),
                      "evidence_snippet": snippet(res.get("envelope"), res.get("status")),
                      "factual_correctness": "", "numerical_correctness": "", "evidence_support": "",
                      "appropriate_uncertainty": "", "relevance": "", "notes": ""})
        key_map[item_id] = {"id": k["id"], "category": k["category"]}
    return sheet, key_map, alloc


def write_sheets(sheet: list[dict], out_dir: str) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for rater in ("rater_A", "rater_B"):
        csv_path = os.path.join(out_dir, f"{rater}.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(sheet)
        html_path = os.path.join(out_dir, f"{rater}.html")
        rows = []
        for r in sheet:
            rows.append("<tr>" + "".join(f"<td>{html.escape(str(r[c]))}</td>" for c in COLUMNS[:4]) +
                        "<td></td>" * 6 + "</tr>")
        head = "".join(f"<th>{html.escape(c)}</th>" for c in COLUMNS)
        doc = ("<!doctype html><meta charset='utf-8'><title>Rating sheet</title>"
               "<style>body{font-family:sans-serif;margin:16px}table{border-collapse:collapse}"
               "td,th{border:1px solid #999;padding:4px;vertical-align:top;font-size:13px}</style>"
               f"<h2>Rating sheet ({rater})</h2><p>Rate each row using rubric.json. Do not guess.</p>"
               f"<table><tr>{head}</tr>" + "".join(rows) + "</table>")
        with open(html_path, "w", encoding="utf-8") as fh:
            fh.write(doc)
        paths += [csv_path, html_path]
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=os.environ.get("VEHICLEGPT_PRIVATE_ANSWER_KEY", os.path.join(HERE, "data", "private", "answer_key.jsonl")))
    ap.add_argument("--results", default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "ratings"))
    ap.add_argument("--private-dir", default=os.path.join(HERE, "data", "private"))
    args = ap.parse_args(argv)
    keys = [json.loads(line) for line in open(args.key, encoding="utf-8") if line.strip()]
    results = None
    if args.results:
        results = {}
        for line in open(args.results, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                results[r["id"]] = r
    sheet, key_map, alloc = build(keys, results)
    paths = write_sheets(sheet, args.out)
    with open(os.path.join(args.private_dir, "sample_key.json"), "w", encoding="utf-8") as fh:
        json.dump({"allocation": alloc, "items": key_map}, fh, indent=1)
    print(json.dumps({"sheets": paths, "allocation": alloc}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
