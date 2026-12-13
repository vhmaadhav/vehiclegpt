# Five additional vehicle-assistant models: Ryzen results

Measured on 22 October 2026. All five new configurations completed successfully: **50 original questions × four methods × five models = 1,000 scored records**. This includes 750 LLM evaluations (plus retries) and 250 executions of the repeated rules baseline.

## Best candidates from this pass

**Qwen3 0.6B Q8_0 with the hybrid method (C) is the strongest candidate to carry forward.** It answered 41/50 questions correctly (82%) with 100% valid calls, a 1.985-second median and a 2.265-second 95th percentile. Its measured peak container memory was 1,201 MiB. It narrowly meets the original ≥80% accuracy and <2-second median goals on this AMD proxy; repeat measurements are needed before treating that small latency margin as stable.

LFM2 1.2B Q4_K_M also reached 41/50 correct, using less peak memory (1,017 MiB), but its hybrid median was 4.187 seconds. Qwen2.5 0.5B Q4_K_M was the fastest hybrid candidate (1.034 seconds, 70% correct). LFM2 350M Q4_K_M used the least peak memory (590 MiB, 68% correct).

## Hybrid method: router plus per-tool schema (C)

Every configuration produced 100% valid calls in C. Memory is the peak across the complete A/B/C/R run, including model loading, rather than an arm-specific measurement.

| Model | Correct / 50 | Answer accuracy | Median s | p95 s | Peak container MiB |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B-Q8_0 | 41 | 82% | 1.985 | 2.265 | 1201.2 |
| LFM2-1.2B-Q4_K_M | 41 | 82% | 4.187 | 7.096 | 1017.0 |
| Qwen2.5-0.5B-Instruct-Q4_K_M | 35 | 70% | 1.034 | 1.985 | 732.8 |
| LFM2-350M-Q4_K_M | 34 | 68% | 1.293 | 1.656 | 590.3 |
| SmolLM2-360M-Instruct-Q8_0 | 31 | 62% | 1.412 | 1.611 | 750.1 |

## Answer accuracy across decoding methods

A = free JSON with one retry; B = one union schema; C = rule router plus a per-tool schema; R = rules only. Schema-valid JSON can still contain incompatible or incorrect arguments.

| Model | A correct % | B correct % | C correct % | R correct % |
|---|---:|---:|---:|---:|
| Qwen3-0.6B-Q8_0 | 82 | 74 | 82 | 32 |
| LFM2-1.2B-Q4_K_M | 34 | 44 | 82 | 32 |
| Qwen2.5-0.5B-Instruct-Q4_K_M | 34 | 34 | 70 | 32 |
| LFM2-350M-Q4_K_M | 0 | 22 | 68 | 32 |
| SmolLM2-360M-Instruct-Q8_0 | 6 | 14 | 62 | 32 |

## What was held constant

- Same dataset, question order, prompts, tool functions, validators, scoring and model token caps as the source repository. The sample is the original CPU first 50 questions, not the full 200-question GPU set.
- Temperature 0, thinking disabled, 4,096-token context, one inference slot, CPU only, two generation threads and two prompt threads. The runtime is the original upstream llama.cpp b11819 CPU build.
- AMD Ryzen AI 7 350, x86-64, with CPU affinity restricted to two distinct physical cores. This processor is not ARM. No GPU or NPU acceleration was used.
- Hard **2 GiB (2,147,483,648 bytes)** application/container memory budget; swap disabled. All five runs recorded zero OOM events. Peak usage ranged from 590 to 1,201 MiB.
- Weights loaded into anonymous process memory rather than mmap, so host file-cache ownership cannot conceal model allocations from the cgroup budget. This loading choice is documented as a difference from the original experiment.

## Interpretation and limits

The unchanged router selects the wrong tool on four of the 50 questions. C therefore has 92% tool-choice accuracy for every model. The hybrid improves valid argument generation, but it cannot correct a tool family chosen by that router.

This is one pass on synthetic data. The first 50 contain 10 daily-mean, 12 largest-drop, 11 event-list, 7 before-event and 10 city/highway questions. Accuracy changes in two-percentage-point steps. Model quantizations differ; the comparison measures candidate configurations rather than isolating architecture or parameter count.

The LFM2 cards document a native Python-like tool-call format and recommend task fine-tuning. Here they receive the fixed JSON application prompt. The SmolLM2 card associates extra function-calling training with its 1.7B version, while the tested version is 360M. These results establish behavior with this harness, not each model’s maximum native tool-use capability.

A 2 GiB container budget is not a full 2 GiB target-board operating system, and CPU affinity does not emulate ARM. Original Intel/GPU timings should not be ranked directly against these AMD timings. The Qwen3 p95 exceeds two seconds even though its median is just below two seconds.

## Suggested next experiments

1. Run Qwen3 0.6B Q8 and the best lower-memory option on all 200 questions, with repeated latency passes on the same host. Keep this 50-question result directory intact.
2. Run an original MiniCPM5 configuration on this host under the same cap as a comparison anchor.
3. Try the researched LFM2.5 350M / 1.2B Instruct and Qwen3.5 0.8B candidates, with verified runtime support. Treat native tool calling or fine-tuning as separate experiments.
4. If the intended deployment board is ARM, measure on that board before making ARM performance claims.

## Saved evidence and reproduction

- [Complete metrics](summary.md) and [CSV](summary.csv)
- [Per-question records](raw/) and [runtime logs](logs/)
- [Validation](VALIDATION.txt), [host information](host.json), and one metadata JSON per model
- [Candidate research, sources and exact protocol](../../docs/CPU_PROXY.md)
- [Pinned model revisions, file sizes, checksums and URLs](../../bench/cpu_candidates.json)

All 41 tests passed. The result audit checks all 1,000 records against the unchanged questions, recomputes their tool scores and summary metrics, verifies weight and dataset checksums, and checks the two-core, no-swap, 2 GiB limits and zero OOM events. The original source results are preserved separately.
