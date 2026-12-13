#!/usr/bin/env python3
"""Dev eval through a llama-server (the runtime's own endpoints and grammar).

Usage: eval_dev.py <llama-server url> <dev_items.jsonl> <out.json> [limit]
  CALL: apply-template (thinking off) + /completion with the GBNF grammar from demo/agent/grammar.py;
        exact match on tool and canonical args against the gold CALL.
  ANSWER: the gold CALL and its FACTS (so answer quality is scored on the same facts for base and FT);
        greedy /completion, then demo/agent/verify.py.
"""
import json
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, "/home/maadhav/Documents/Development/vsl-wt-int")
from demo import llm as llmlib  # noqa: E402
from demo.agent import grammar as gram, loop as loop_mod, prompt as prompt_mod, verify as verify_mod  # noqa: E402


def fix_gbnf(text):
    """llama.cpp GBNF rule names allow letters, digits and '-' only; the demo grammar uses '_'.
    Rename identifiers outside string literals and character classes. Same language."""
    import re
    tok = re.compile(r'"(?:\\.|[^"\\])*"|\[[^\]]*\]|[A-Za-z_][A-Za-z0-9_]*')
    return tok.sub(lambda m: m.group(0).replace("_", "-") if m.group(0)[0].isalpha() or m.group(0)[0] == "_" else m.group(0), text)


def canon(call_text):
    tool, args, _ = loop_mod.parse_call(call_text)
    return tool, json.dumps(args, sort_keys=True)


def main(url, path, out, limit=None):
    cli = llmlib.LlamaClient(url, timeout=120)
    rows = [json.loads(l) for l in open(path)]
    if limit:
        rows = rows[:limit]
    grammar = fix_gbnf(gram.build_gbnf())
    res = []
    t0 = time.time()
    for r in rows:
        gold_tool, gold_args = canon(r["call_text"])
        prompt = cli.apply_template(r["messages"])
        raw, _ = cli.complete(prompt, grammar, 60)
        try:
            tool, args, _ = loop_mod.parse_call(raw)
            call_ok = tool == gold_tool and json.dumps(args, sort_keys=True) == gold_args
            tool_ok = tool == gold_tool
        except loop_mod.CallError:
            call_ok = tool_ok = False
        msgs2 = r["messages"] + [prompt_mod.call_turn(r["call_text"]), prompt_mod.facts_turn(r["facts"])]
        ans_prompt = cli.apply_template(msgs2)
        ans, _ = cli.complete(ans_prompt, "", 90)
        ans = ans.strip()
        v = verify_mod.verify_answer(ans, r["facts"], has_data=r["has_data"], units=r.get("units") or None)
        res.append({"id": r["id"], "variant": r["variant"], "tool": gold_tool, "call_ok": call_ok,
                    "tool_ok": tool_ok, "pred_raw": raw, "answer": ans, "verified": v.passed,
                    "reasons": v.reasons, "has_data": r["has_data"]})
    n = len(res)
    summary = {"n": n, "call_exact": sum(x["call_ok"] for x in res) / n,
               "tool_acc": sum(x["tool_ok"] for x in res) / n,
               "verifier_pass": sum(x["verified"] for x in res) / n, "seconds": round(time.time() - t0, 1)}
    grp = defaultdict(list)
    for x in res:
        grp[x["variant"]].append(x)
    summary["by_variant"] = {k: {"n": len(v), "call_exact": round(sum(x["call_ok"] for x in v) / len(v), 3),
                                  "verifier_pass": round(sum(x["verified"] for x in v) / len(v), 3)}
                             for k, v in grp.items()}
    json.dump({"summary": summary, "rows": res}, open(out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else None)
