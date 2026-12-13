#!/usr/bin/env python3
"""Colab VM job: teacher paraphrases + embedding near-dup check (Step 2, run detached).

Runs INSIDE the Colab VM (no tokens on the VM; public models pulled anonymously):
  1. Paraphrase each augmentation item twice with Qwen/Qwen2.5-7B-Instruct-AWQ (Apache-2.0)
     via vLLM. The prompt forces: same intent, same register, ISO dates verbatim,
     no new questions, output exactly two lines.
  2. Embed every candidate question (template originals + paraphrases) and every
     bench/ood_r2/ood_v1.jsonl question with sentence-transformers all-MiniLM-L6-v2
     (Apache-2.0); flag candidates with cosine similarity >= 0.90 against any
     ood_v1 question (near-duplicate check; flagged rows are dropped later, on the
     laptop, with the counts reported).

Inputs (uploaded):  /content/aug_train_items.jsonl, /content/ood_v1.jsonl
Outputs (download): /content/paraphrases_raw.jsonl, /content/near_dup.json, /content/para_stats.json
Usage: setsid nohup python3 colab_weak_para_job.py > /content/job.log 2>&1 &
"""
from __future__ import annotations

import json
import re
import time

from sentence_transformers import SentenceTransformer
from vllm import LLM, SamplingParams

MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SIM_THRESHOLD = 0.90

SYS = (
    "You paraphrase vehicle-telemetry questions for training data. Rewrite the question "
    "in the SAME register (technician jargon stays technician jargon; Hinglish stays Hinglish; "
    "an everyday phrasing stays everyday). Keep every ISO date EXACTLY as written "
    "(YYYY-MM-DD). Keep the same intent: the same signal, event, window, and the same kind of "
    "request. Never answer the question, never add a second question, never add facts. "
    "Output EXACTLY two lines; each line is one paraphrase, nothing else."
)


def main() -> int:
    items = [json.loads(l) for l in open("/content/aug_train_items.jsonl", encoding="utf-8") if l.strip()]
    print(f"items={len(items)}", flush=True)

    llm = LLM(model=MODEL, quantization="awq", dtype="float16", gpu_memory_utilization=0.85,
              max_model_len=2048, enforce_eager=False)
    sp = SamplingParams(temperature=0.0, max_tokens=160)
    t0 = time.time()
    out_rows = []
    with open("/content/paraphrases_raw.jsonl", "w", encoding="utf-8") as fh:
        for b in range(0, len(items), 256):
            part = items[b:b + 256]
            convs = [[{"role": "system", "content": SYS},
                      {"role": "user", "content": "Question: " + it["question"]}] for it in part]
            outs = llm.chat(convs, sp, use_tqdm=False)
            for it, o in zip(part, outs):
                lines = [ln.strip("-* \t") for ln in o.outputs[0].text.strip().splitlines() if ln.strip()]
                lines = [ln for ln in lines if len(ln) > 10][:2]
                fh.write(json.dumps({"id": it["id"], "vtype": it["vtype"],
                                     "gold_tool": it["gold_tool"], "gold_args": it["gold_args"],
                                     "question": it["question"], "paraphrases": lines},
                                    ensure_ascii=False) + "\n")
            fh.flush()
            print(f"{b + len(part)}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    out_rows = [json.loads(l) for l in open("/content/paraphrases_raw.jsonl", encoding="utf-8")]

    # ---- embedding near-duplicate check vs ood_v1 -------------------------------
    ood = [json.loads(l) for l in open("/content/ood_v1.jsonl", encoding="utf-8") if l.strip()]
    ood_qs = []
    for r in ood:
        q = r.get("question") or r.get("q") or ""
        if isinstance(q, str) and q.strip():
            ood_qs.append(q.strip())
    cand = []  # (kind, id, question)
    for it in items:
        cand.append(("template", it["id"], it["question"]))
    for r in out_rows:
        for k, p in enumerate(r["paraphrases"]):
            cand.append(("paraphrase", f"{r['id']}::p{k+1}", p))
    emb = SentenceTransformer(EMB_MODEL)
    import numpy as np
    cq = np.asarray([c[2] for c in cand], dtype=object)
    vecs_c = emb.encode(cq.tolist(), normalize_embeddings=True, show_progress_bar=False)
    vecs_o = emb.encode(ood_qs, normalize_embeddings=True, show_progress_bar=False)
    sim = vecs_c @ vecs_o.T
    flagged = {}
    for i, c in enumerate(cand):
        j = int(sim[i].max()) if sim.shape[1] else -1
        if sim.shape[1] and sim[i, j] >= SIM_THRESHOLD:
            flagged[c[1]] = {"kind": c[0], "max_sim": round(float(sim[i, j]), 4),
                             "ood_index": j}
    stats = {"n_items": len(items), "n_paraphrase_rows": len(out_rows),
             "n_paraphrases": sum(len(r["paraphrases"]) for r in out_rows),
             "n_candidates": len(cand), "n_ood": len(ood_qs), "threshold": SIM_THRESHOLD,
             "n_flagged": len(flagged), "flagged_by_kind": {}}
    for v in flagged.values():
        stats["flagged_by_kind"][v["kind"]] = stats["flagged_by_kind"].get(v["kind"], 0) + 1
    json.dump(flagged, open("/content/near_dup.json", "w", encoding="utf-8"), indent=1)
    json.dump(stats, open("/content/para_stats.json", "w", encoding="utf-8"), indent=2)
    print(json.dumps(stats, indent=2), flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
