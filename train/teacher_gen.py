#!/usr/bin/env python3
"""Teacher ANSWER generation on a Colab GPU (run remotely, detached).

Model: Qwen/Qwen2.5-7B-Instruct (Apache-2.0) loaded in 4-bit NF4 via bitsandbytes (fits a T4). Greedy decoding, <=70 new tokens.
Input:  teacher_in.jsonl  {id, prompt_system, prompt_user}
Output: teacher_out.jsonl {id, answer}
Usage (on Colab): python3 teacher_gen.py /content/teacher_in.jsonl /content/teacher_out.jsonl
"""
import json
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-7B-Instruct"
BATCH = 24
MAX_NEW = 70


def main(src, dst):
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    from transformers import BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="cuda")
    model.eval()
    rows = [json.loads(l) for l in open(src)]
    # resumable: ids already written to dst are skipped (a Colab session can end mid-run)
    done = set()
    try:
        done = {json.loads(l)["id"] for l in open(dst)}
    except FileNotFoundError:
        pass
    rows = [r for r in rows if r["id"] not in done]
    print("todo", len(rows), "done", len(done), flush=True)
    texts = [tok.apply_chat_template([{"role": "system", "content": r["prompt_system"]},
                                      {"role": "user", "content": r["prompt_user"]}],
                                     tokenize=False, add_generation_prompt=True) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    t0 = time.time()
    with open(dst, "a") as f:
        for b in range(0, len(order), BATCH):
            idx = order[b:b + BATCH]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
            for j, i in enumerate(idx):
                ans = tok.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                f.write(json.dumps({"id": rows[i]["id"], "answer": ans}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{b + len(idx)}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
