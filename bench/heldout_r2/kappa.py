"""Agreement statistics for the blinded human rating of the held-out sample (stdlib only).

  cohen_kappa(a, b)               chance-corrected agreement between two label lists
  rater_vs_ai(human, ai)          agreement of one rater with the automatic score
  adjudicate(a, b, adjudication)  final label: the common label, else the adjudicator's label

CLI: python3 kappa.py --a ratings/rater_A_labels.csv --b ratings/rater_B_labels.csv
     --ai ai_scores.csv [--adjudication adjudication.csv] --column factual_correctness
Input CSVs have columns item_id and the rating column. Rows must match on item_id.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter


def cohen_kappa(a: list, b: list) -> dict:
    if len(a) != len(b):
        raise ValueError("label lists differ in length")
    n = len(a)
    if n == 0:
        raise ValueError("no labels")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    labels = set(ca) | set(cb)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    kappa = 1.0 if pe == 1.0 else (po - pe) / (1 - pe)
    return {"n": n, "observed_agreement": round(po, 4), "expected_agreement": round(pe, 4),
            "kappa": round(kappa, 4)}


def rater_vs_ai(human: list, ai: list) -> dict:
    return cohen_kappa(human, ai)


def adjudicate(a: list, b: list, adjudication: list) -> list:
    out = []
    for x, y, adj in zip(a, b, adjudication):
        if x == y:
            out.append(x)
        elif adj is None or adj == "":
            raise ValueError("disagreement without adjudicated label")
        else:
            out.append(adj)
    return out


def _read(path: str, column: str) -> dict[str, str]:
    with open(path, encoding="utf-8") as fh:
        return {r["item_id"]: r[column] for r in csv.DictReader(fh)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--ai", required=True)
    ap.add_argument("--adjudication", default=None)
    ap.add_argument("--column", default="factual_correctness")
    args = ap.parse_args(argv)
    A, B, AI = _read(args.a, args.column), _read(args.b, args.column), _read(args.ai, args.column)
    ids = sorted(set(A) & set(B) & set(AI))
    if not ids:
        raise SystemExit("no shared item_id across inputs")
    rep = {"rater_agreement_A_B": cohen_kappa([A[i] for i in ids], [B[i] for i in ids]),
           "A_vs_AI": rater_vs_ai([A[i] for i in ids], [AI[i] for i in ids]),
           "B_vs_AI": rater_vs_ai([B[i] for i in ids], [AI[i] for i in ids])}
    if args.adjudication:
        adj = _read(args.adjudication, args.column)
        final = adjudicate([A[i] for i in ids], [B[i] for i in ids], [adj.get(i) for i in ids])
        rep["adjudicated_labels"] = dict(Counter(final))
        rep["adjudicated_vs_AI"] = rater_vs_ai(final, [AI[i] for i in ids])
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
