# Additional small models on the Ryzen CPU

This extension benchmarks new families with the original vehicle task. It preserves
the dataset, question order, prompts, schemas, validators, scoring, temperature 0,
disabled thinking, 4096-token context, one slot, and token caps (A: 320 per attempt,
one retry; B/C: 160). No fine-tuning or prompt changes are made.

The source experiment has seven variants: MiniCPM5 1B/2B and Bonsai 1.7B/2B/4B.
Its CPU comparison uses the first 50 of the 200 questions and A/B/C. The new pass
uses the same 50, adding the cheap R baseline. The first-50 family counts are
10 daily means, 12 largest drops, 11 event lists, 7 before-event queries, and
10 city/highway comparisons. The unchanged router chooses the wrong tool for four
questions, imposing a 92% tool-choice ceiling on arm C. It must not be compared to the old
200-question GPU accuracy as if the sample and hardware were equal.

## Research and selection

Sources checked on 2026-10-22. Weights come from model authors' repositories.
Sizes below are actual GGUF file bytes expressed in decimal MB, **not RAM estimates**.
Full revisions, SHA-256 values and URLs are in `bench/cpu_candidates.json`.

| Candidate | Quantization | File MB | Reason to measure | Source |
|---|---|---:|---|---|
| Qwen2.5 0.5B Instruct | Q4_K_M | 491.4 | Small instruction model; test structured argument extraction | [Official GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) |
| Qwen3 0.6B | Q8_0 | 639.4 | Newer Qwen comparison, with thinking disabled as in the existing harness | [Official GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) |
| SmolLM2 360M Instruct | Q8_0 | 386.4 | Very small English instruction baseline, with little quantization loss | [Official GGUF](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF), [model card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) |
| LFM2 350M | Q4_K_M | 229.3 | Small hybrid architecture aimed at edge inference | [Official GGUF](https://huggingface.co/LiquidAI/LFM2-350M-GGUF), [model card](https://huggingface.co/LiquidAI/LFM2-350M) |
| LFM2 1.2B | Q4_K_M | 730.9 | Within-family scale comparison with the 350M candidate | [Official GGUF](https://huggingface.co/LiquidAI/LFM2-1.2B-GGUF) |

Q8_0 is the available variant in the selected official Qwen3 and SmolLM2 GGUF
repositories. This is a deployment-configuration comparison, not a controlled
experiment isolating model size, architecture or quantization. Qwen and SmolLM2
cards list Apache-2.0; LFM2 lists its separate LFM license. See the upstream terms
before deployment.

The [LFM2 model card](https://huggingface.co/LiquidAI/LFM2-350M) recommends narrow
task fine-tuning and documents native tool calls in a Python-like format using
special tool tokens. This experiment instead asks for the original application's
JSON shape, without native tool definitions or fine-tuning. It measures suitability
for this fixed harness, not each model's best possible native function-calling
performance. Likewise, the SmolLM2 card specifically associates additional
function-calling training with the 1.7B model; the 360M candidate is a small
instruction baseline, not a dedicated function-calling checkpoint. Qwen3's card
suggests sampling for non-thinking use; temperature 0 is retained here to match
the original benchmark rather than optimize each candidate separately.

Useful next candidates are [LFM2.5 350M](https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF)
(listed as the newer version on the LFM2 350M GGUF card),
[LFM2.5 1.2B Instruct Q4_K_M](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/tree/main)
(731 MB) and [Qwen3.5 0.8B](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF)
(text-only path; check runtime and memory before expanding). They are researched
follow-ups, not measured results in this initial five-model matrix. The existing
MiniCPM5 1B Q4 would also be a useful same-host anchor for cross-machine comparisons.

## Enforced environment

- Actual machine: AMD Ryzen AI 7 350, x86-64, 8 physical cores / 16 threads.
  This is **not ARM**. The GPU and NPU are not used.
- A fresh Docker cgroup for each model: `memory.max=2147483648` (2 GiB),
  `memory.swap.max=0`. This is 2,147,483,648 bytes, rather than decimal 2 GB.
- CPU affinity 0,1, verified to belong to distinct physical cores. Both token
  generation and prompt processing use two threads (`-t 2 -tb 2`). Host tasks
  may still share those cores; this is not exclusive CPU isolation or an ARM emulator.
- Same [llama.cpp b11819](https://github.com/ggml-org/llama.cpp/releases/tag/b11819)
  as the original upstream runs, using its Linux x64 CPU archive.
- The harness's `--no-mmap` option passes `--load-mode none` to b11819, copying
  weights into anonymous process memory. This intentionally
  differs from the upstream mmap default so host-cached weight pages cannot hide
  model allocations from the cgroup. Peak cgroup memory includes server startup,
  Python, weights, KV/work buffers, and file pages charged to the container.
- The 2 GiB budget covers the benchmark application/container, not a complete
  target-board operating system. The kernel, desktop and other host applications
  remain outside it. It is a memory-budget proxy, not proof of target-board fit.
- No external network or GPU devices inside inference containers. Model downloads
  and checksums happen on the host before the timed run.

Each model has raw per-question JSONL, an upstream-style server log, stdout, and
metadata recording the limit, peak, OOM events, affinity, dataset hashes, command,
and start/finish time. `host.json` records CPU details, runtime version/checksum
and the actual Docker image ID. RAM usage in the summary is MiB.

## Reproduce

Requires Python 3.11+, Docker daemon access, internet for setup, and sufficient
disk space. No global Python installation changes are needed.

```bash
python3 bench/setup_cpu.py
python3 -m unittest discover -s tests -v
python3 bench/run_cpu_proxy.py
# Optionally select a model:
python3 bench/run_cpu_proxy.py --models LFM2-350M-Q4_K_M
python3 bench/run_cpu_proxy.py --report-only
```

Use `--cpus` to select two logical CPUs belonging to different physical cores on
another machine. The worker refuses unbounded memory, enabled swap, or an affinity
with more/fewer than two CPUs. A zero `--limit` selects all 200 questions; archive
the initial result directory first to retain both sample sizes. Completed matching
runs are skipped; incomplete runs are rerun. Per-question data is flushed as it is
produced, and only successful full runs receive a completion summary.

Read `results/ryzen-2g/summary.md` and `summary.csv` for the measured comparison.
Accuracy is computed from deterministic SQLite tool results, not judged generated
explanations. Some wrong calls can return the same result (including `None`), so
inspect tool and argument accuracy alongside answer accuracy. There is one pass
per configuration and a small synthetic sample; this does not establish real-log
quality, repeat-run latency variance, or ARM performance.
