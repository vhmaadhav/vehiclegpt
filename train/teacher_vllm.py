#!/usr/bin/env python3
"""Teacher ANSWER generation with vLLM (Colab, run detached). Resumable, flushes every chunk.

Model: Qwen/Qwen2.5-7B-Instruct-AWQ (Apache-2.0), greedy, max_tokens 70, max_model_len 2048.
Input:  teacher_in.jsonl  {id, prompt_system, prompt_user}
Output: teacher_out.jsonl {id, answer}   (ids already present are skipped)
Usage:  python3 teacher_vllm.py /content/teacher_in.jsonl /content/teacher_out.jsonl
"""
import json
import sys
import time

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
CHUNK = 512


def main(src, dst):
    rows = [json.loads(l) for l in open(src)]
    try:
        done = {json.loads(l)["id"] for l in open(dst)}
    except FileNotFoundError:
        done = set()
    todo = [r for r in rows if r["id"] not in done]
    print("todo", len(todo), "done", len(done), flush=True)
    llm = LLM(model=MODEL, quantization="awq", dtype="float16", gpu_memory_utilization=0.85,
              max_model_len=2048, enforce_eager=False)
    sp = SamplingParams(temperature=0.0, max_tokens=70)
    t0 = time.time()
    with open(dst, "a") as f:
        for b in range(0, len(todo), CHUNK):
            part = todo[b:b + CHUNK]
            convs = [[{"role": "system", "content": r["prompt_system"]},
                      {"role": "user", "content": r["prompt_user"]}] for r in part]
            outs = llm.chat(convs, sp, use_tqdm=False)
            for r, o in zip(part, outs):
                f.write(json.dumps({"id": r["id"], "answer": o.outputs[0].text.strip()}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{b + len(part)}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
