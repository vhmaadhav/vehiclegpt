#!/usr/bin/env bash
# Install llama.cpp CUDA binaries and download candidate GGUFs on the test box.
# Run on predator:  bash setup_predator.sh   (idempotent; safe to re-run)
set -euo pipefail
ROOT="${ROOT:-$HOME/vehicle-information-slm}"
mkdir -p "$ROOT"/{bin/upstream,bin/prism,models,results/raw,results/logs}
cd "$ROOT"

fetch() { # url dest
  local url="$1" dest="$2"
  if [[ -s "$dest" ]]; then echo "have $dest"; return 0; fi
  echo "fetch $(basename "$dest")"
  curl -fL --retry 3 -C - -o "$dest.part" "$url" && mv "$dest.part" "$dest"
}

# 1. Upstream llama.cpp b11819, Linux x64 CUDA 12.8 (+ cudart runtime libs)
UP_TAG=b11819
fetch "https://github.com/ggml-org/llama.cpp/releases/download/$UP_TAG/llama-$UP_TAG-bin-ubuntu-cuda-12.8-x64.tar.gz" bin/upstream/llama.tgz
fetch "https://github.com/ggml-org/llama.cpp/releases/download/$UP_TAG/cudart-llama-$UP_TAG-bin-ubuntu-cuda-12.8-x64.tar.gz" bin/upstream/cudart.tgz

# 2. PrismML fork, pinned release (needed for PQ2_0 / PTQ1_0 / Q1_0 Bonsai packings)
PR_TAG=prism-b10787-73bfe6c
fetch "https://github.com/PrismML-Eng/llama.cpp/releases/download/$PR_TAG/llama-$PR_TAG-bin-linux-cuda-12.8-x64.tar.gz" bin/prism/llama.tgz

for d in upstream prism; do
  for t in bin/$d/*.tgz; do
    marker="${t%.tgz}.extracted"
    if [[ ! -f "$marker" ]]; then tar xzf "$t" -C "bin/$d" && touch "$marker"; fi
  done
  srv=$(find "bin/$d" -type f -name llama-server | head -1)
  [[ -n "$srv" ]] || { echo "llama-server not found in bin/$d"; exit 1; }
  ln -sfn "$(cd "$(dirname "$srv")" && pwd)/llama-server" "bin/$d/llama-server"
  echo "bin/$d/llama-server -> $(readlink "bin/$d/llama-server")"
done

# 3. Models (repo filename pairs). Sizes in GB from the HF tree API.
HF=https://huggingface.co
fetch "$HF/openbmb/MiniCPM5-1B-GGUF/resolve/main/MiniCPM5-1B-Q4_K_M.gguf" models/MiniCPM5-1B-Q4_K_M.gguf
fetch "$HF/openbmb/MiniCPM5-1B-GGUF/resolve/main/MiniCPM5-1B-Q8_0.gguf"   models/MiniCPM5-1B-Q8_0.gguf
fetch "$HF/openbmb/MiniCPM5-2B-GGUF/resolve/main/MiniCPM5-2B-Q4_K_M.gguf" models/MiniCPM5-2B-Q4_K_M.gguf
fetch "$HF/prism-ml/Bonsai-1.7B-gguf/resolve/main/Bonsai-1.7B-Q1_0.gguf"  models/Bonsai-1.7B-Q1_0.gguf
fetch "$HF/prism-ml/Ternary-Bonsai-2-2B-gguf/resolve/main/Ternary-Bonsai-2-2B-PQ2_0.gguf" models/Ternary-Bonsai-2-2B-PQ2_0.gguf
fetch "$HF/prism-ml/Ternary-Bonsai-2-2B-gguf/resolve/main/Ternary-Bonsai-2-2B-Q2_0.gguf"  models/Ternary-Bonsai-2-2B-Q2_0.gguf
fetch "$HF/prism-ml/Ternary-Bonsai-2-4B-gguf/resolve/main/Ternary-Bonsai-2-4B-PQ2_0.gguf" models/Ternary-Bonsai-2-4B-PQ2_0.gguf

echo "--- done"
du -sh models bin | cat
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
