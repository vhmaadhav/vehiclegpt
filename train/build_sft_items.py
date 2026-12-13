#!/usr/bin/env python3
"""Turn question items into runtime-identical SFT rows (LLM_CONTRACT.md, demo/agent).

For each item in /data/vgpt-train/data/{train,dev}_questions.jsonl:
  * the question is normalised with demo.agent.normalise exactly as the loop does (the model sees
    normalised text inside <q>);
  * the prior turns are the loop's own Session records (normalised question, tool, args);
  * the CALL is validated with loop.parse_call (canonical text, same as runtime);
  * the window rule is the loop's: CALL dates must come from the question or the inherited window;
  * FACTS come from the real tool (loop.default_run_tool) + convert_envelope + facts.render;
  * messages are built with prompt.build_messages.
Rows with a normalise refusal, an invalid CALL, or a CALL date outside the window are dropped and
counted. Output: /data/vgpt-train/data/{train,dev}_items.jsonl.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from demo.agent import facts as facts_mod, loop as loop_mod, normalise as norm_mod, prompt as prompt_mod  # noqa: E402

DATA = "/data/vgpt-train/data"
DB = os.path.join(REPO, "demo", "data", "vehicle_demo.sqlite")
VEH = "synthetic"
# diagnostics / logs / services only have rows in the brief5 replay store
DIAG_TOOLS = {"list_dtcs", "service_availability", "system_log_errors"}
DIAG_DB = os.path.join(REPO, "demo", "data", "brief5_demo.sqlite")
DIAG_VEH = "brief5"


def run_items(name: str, run_main, run_diag) -> dict:
    src = "robust_eval.jsonl" if name == "robust" else f"{name}_questions.jsonl"
    rows = [json.loads(l) for l in open(os.path.join(DATA, src))]
    ref = dt.date(2026, 10, 21)
    now_main = loop_mod.default_now_iso(VEH)
    now_diag = loop_mod.default_now_iso(DIAG_VEH)
    out, drops = [], Counter()
    for it in rows:
        sess = loop_mod.Session()
        for p in it["prev"]:
            pn = norm_mod.normalise(p["q"], reference=ref)
            a = p["args"]
            sess.record(loop_mod.Turn(pn.text, p["tool"], a, a.get("start_day") or a.get("day"),
                                      a.get("end_day") or a.get("day")))
        n = norm_mod.normalise(it["question"], reference=ref)
        if n.refusal:
            drops["normalise_refusal"] += 1; continue
        call = it["call"]
        if call is None:
            drops["no_call_target"] += 1; continue
        try:
            tool, clean, call_text = loop_mod.parse_call(
                "CALL " + json.dumps({"tool": call["tool"], "args": call["arguments"]}, ensure_ascii=False))
        except loop_mod.CallError:
            drops["invalid_call"] += 1; continue
        used = set(loop_mod._days_of(clean))
        allowed = set(n.dates)
        last = sess.last()
        if not n.dates and last is not None and last.start_day:
            allowed |= {d for d in (last.start_day, last.end_day) if d}
        if not used <= allowed:
            drops["dates_outside_window"] += 1; continue
        env = (run_diag if tool in DIAG_TOOLS else run_main)(tool, clean)
        now = now_diag if tool in DIAG_TOOLS else now_main
        _, view = norm_mod.convert_envelope(env, n.units)
        ftext = facts_mod.render(env, now, unit_view=view)
        msgs = prompt_mod.build_messages(n.text, sess.prev_turns())
        out.append({
            "id": f"{name}-{len(out):05d}", "variant": it["variant"], "tool": tool,
            "question_raw": it["question"], "question_norm": n.text,
            "messages": msgs, "call_text": call_text, "facts": ftext,
            "has_data": facts_mod.has_data(env), "units": n.units, "status": env.get("status"),
            "prev": [{"q": s["q"], "tool": s["tool"]} for s in it["prev"]],
        })
    return {"rows": out, "drops": dict(drops), "n_in": len(rows)}


def main():
    run_main = loop_mod.default_run_tool(DB, VEH)
    run_diag = loop_mod.default_run_tool(DIAG_DB, DIAG_VEH)
    summary = {}
    for name in ("dev", "train", "robust"):
        res = run_items(name, run_main, run_diag)
        with open(os.path.join(DATA, f"{name}_items.jsonl"), "w") as f:
            for r in res["rows"]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary[name] = {"in": res["n_in"], "kept": len(res["rows"]), "drops": res["drops"],
                         "has_data": sum(r["has_data"] for r in res["rows"]),
                         "variants": dict(Counter(r["variant"] for r in res["rows"]))}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
