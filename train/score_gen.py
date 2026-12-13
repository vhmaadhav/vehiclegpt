#!/usr/bin/env python3
"""Score generated CALL and ANSWER text against gold items (same harness for base and FT).

Usage: score_gen.py <items.jsonl> <preds.jsonl> <out.json>
  preds rows: {id, call, answer} from eval_gen.py (greedy, unconstrained decode).
  call_exact: parsed tool and canonical args equal the gold CALL (parse failure = wrong).
  verified:   demo/agent/verify.py passes on the answer (FACTS of the gold call, as in the runtime).
  silent_wrong: a VERIFIED answer that was produced from a wrong CALL. A failed verification falls back
              to the template and is logged, so it is not silent.
"""
import json
import os
import sys
from collections import defaultdict

REPO = "/home/maadhav/Documents/Development/vsl-wt-int"
sys.path.insert(0, REPO)
from demo.agent import loop as loop_mod, verify as verify_mod  # noqa: E402


def canon(call_text):
    tool, args, _ = loop_mod.parse_call(call_text)
    return tool, json.dumps(args, sort_keys=True)


def main(items_path, preds_path, out_path):
    items = {}
    for l in open(items_path):
        it = json.loads(l)
        items[it["id"]] = it
    preds = {}
    for l in open(preds_path):
        p = json.loads(l)
        preds[p["id"]] = p
    rows = []
    for iid, it in items.items():
        p = preds.get(iid)
        if p is None:
            continue
        gt, ga = canon(it["call_text"])
        try:
            pt, pa, _ = loop_mod.parse_call(p["call"])
            call_ok = pt == gt and json.dumps(pa, sort_keys=True) == ga
            tool_ok = pt == gt
        except loop_mod.CallError:
            call_ok = tool_ok = False
        ans = (p.get("answer") or "").strip()
        v = verify_mod.verify_answer(ans, it["facts"], has_data=it["has_data"], units=it.get("units") or None)
        rows.append({"id": iid, "variant": it["variant"], "tool": gt, "call_ok": call_ok, "tool_ok": tool_ok,
                     "verified": v.passed, "silent_wrong": bool(v.passed and not call_ok),
                     "reasons": v.reasons, "answer": ans})
    n = len(rows)
    grp = defaultdict(list)
    for r in rows:
        grp[r["variant"]].append(r)

    def agg(rs):
        m = len(rs)
        return {"n": m, "call_exact": round(sum(r["call_ok"] for r in rs) / m, 4),
                "tool_acc": round(sum(r["tool_ok"] for r in rs) / m, 4),
                "verifier_pass": round(sum(r["verified"] for r in rs) / m, 4),
                "silent_wrong": round(sum(r["silent_wrong"] for r in rs) / m, 4)}
    summary = {"overall": agg(rows), "by_variant": {k: agg(v) for k, v in sorted(grp.items())}, "missing": len(items) - n}
    json.dump({"summary": summary, "rows": rows}, open(out_path, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summary["overall"]), "missing", summary["missing"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
