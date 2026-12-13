#!/usr/bin/env python3
"""Greedy generation on Colab for one prefix file (base or a LoRA adapter). Scoring is local.

Usage (Colab): python3 eval_gen.py <adapter_dir|none> <prefix.jsonl> <out_preds.jsonl>
Writes {id, call, answer} per row; the same decode settings as sft.py (CALL <=60, ANSWER <=90 tokens).
"""
import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "openbmb/MiniCPM5-1B"


@torch.no_grad()
def predict(model, tok, prompts, max_new):
    out = []
    for i in range(0, len(prompts), 16):
        chunk = prompts[i:i + 16]
        e = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        g = model.generate(**e, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id,
                           eos_token_id=[tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id])
        for j in range(len(chunk)):
            out.append(tok.decode(g[j, e["input_ids"].shape[1]:], skip_special_tokens=True).strip())
    return out


def main(adapter, prefix_path, out_path):
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16).cuda()
    if adapter != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    rows = [json.loads(l) for l in open(prefix_path)]
    calls = predict(model, tok, [r["p_call"] for r in rows], 60)
    answers = predict(model, tok, [r["p_answer"] for r in rows], 90)
    with open(out_path, "w") as f:
        for r, c, a in zip(rows, calls, answers):
            f.write(json.dumps({"id": r["id"], "call": c, "answer": a}, ensure_ascii=False) + "\n")
    print("EVAL_GEN DONE", out_path, len(rows), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
