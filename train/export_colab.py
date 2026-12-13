#!/usr/bin/env python3
"""Merge LoRA -> HF -> GGUF (pinned llama.cpp) -> Q4_0 and Q4_K_M, all on Colab.

Usage (Colab): python3 export_colab.py <adapter_dir>
Steps: merge_and_unload on the fp16 base; clone llama.cpp at 184862801a8747ca9fc0a84501419581aa9d37aa;
convert_hf_to_gguf.py --outtype f16; build llama-quantize at that commit; quantize Q4_0 and Q4_K_M;
write sha256SUMS. Outputs under /content/gguf/.
"""
import hashlib
import os
import subprocess
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PIN = "184862801a8747ca9fc0a84501419581aa9d37aa"
BASE = "openbmb/MiniCPM5-1B"
OUT = "/content/gguf"
os.makedirs(OUT, exist_ok=True)


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(adapter):
    tok = AutoTokenizer.from_pretrained(BASE)
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    model.save_pretrained("/content/merged", safe_serialization=True)
    tok.save_pretrained("/content/merged")
    if not os.path.isdir("/content/llama.cpp"):
        sh(f"git clone -q https://github.com/ggml-org/llama.cpp /content/llama.cpp && cd /content/llama.cpp && git checkout -q {PIN}")
    sh(f"cd /content/llama.cpp && git rev-parse HEAD | grep -q {PIN}")
    sh(f"python3 /content/llama.cpp/convert_hf_to_gguf.py /content/merged --outtype f16 --outfile {OUT}/ft-f16.gguf")
    sh("cd /content/llama.cpp && cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF > /content/cmake.log 2>&1 "
       "&& cmake --build build --target llama-quantize -j4 > /content/build_q.log 2>&1")
    qbin = "/content/llama.cpp/build/bin/llama-quantize"
    sh(f"{qbin} {OUT}/ft-f16.gguf {OUT}/ft-Q4_0.gguf Q4_0")
    sh(f"{qbin} {OUT}/ft-f16.gguf {OUT}/ft-Q4_K_M.gguf Q4_K_M")
    with open(f"{OUT}/SHA256SUMS", "w") as f:
        for name in ("ft-f16.gguf", "ft-Q4_0.gguf", "ft-Q4_K_M.gguf"):
            f.write(f"{sha(os.path.join(OUT, name))}  {name}\n")
    print(open(f"{OUT}/SHA256SUMS").read(), flush=True)
    print("EXPORT DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
