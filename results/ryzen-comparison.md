# Ryzen comparison: original seven and additional five variants

Completed: 12/12. Failed attempts: 0. Pending: 0.

All measured rows use the same Ryzen AI 7 350 x86-64 host, two physical cores, two inference/prompt threads, context 4096, temperature 0, thinking disabled, CPU-only inference, 2 GiB memory and no swap. These are not ARM timings. Each matrix uses the same original first 50 synthetic questions, prompts and scoring, with A/B/C/R in the same order. The matrices were run sequentially, not interleaved; a single pass does not establish latency stability.

## Hybrid method C (router plus per-tool schema)

Peak memory is across the full A/B/C/R run, including loading. Failures have no accuracy or latency result; a dash is not zero accuracy. Original indicates the seven variants selected by Sachin; Additional indicates the five new configurations.

| Model | Set | Valid % | Answer % | Median s | p95 s | Peak MiB | Outcome |
|---|---|---:|---:|---:|---:|---:|---|
| MiniCPM5-2B-Q4_K_M | Original | 100.0 | 92.0 | 3.181 | 3.537 | 2048.0 | complete |
| Ternary-Bonsai-2-4B-PQ2_0 | Original | 100.0 | 92.0 | 15.710 | 16.394 | 1878.1 | complete |
| Ternary-Bonsai-2-2B-PQ2_0 | Original | 100.0 | 86.0 | 6.342 | 6.606 | 989.3 | complete |
| Ternary-Bonsai-2-2B-Q2_0 | Original | 100.0 | 86.0 | 12.092 | 12.474 | 880.6 | complete |
| MiniCPM5-1B-Q8_0 | Original | 100.0 | 82.0 | 1.737 | 2.288 | 1436.6 | complete |
| Qwen3-0.6B-Q8_0 | Additional | 100.0 | 82.0 | 1.985 | 2.265 | 1201.2 | complete |
| LFM2-1.2B-Q4_K_M | Additional | 100.0 | 82.0 | 4.187 | 7.096 | 1017.0 | complete |
| MiniCPM5-1B-Q4_K_M | Original | 100.0 | 76.0 | 1.371 | 1.640 | 1067.4 | complete |
| Bonsai-1.7B-Q1_0 | Original | 100.0 | 74.0 | 2.220 | 2.431 | 1425.7 | complete |
| Qwen2.5-0.5B-Instruct-Q4_K_M | Additional | 100.0 | 70.0 | 1.034 | 1.985 | 732.8 | complete |
| LFM2-350M-Q4_K_M | Additional | 100.0 | 68.0 | 1.293 | 1.656 | 590.3 | complete |
| SmolLM2-360M-Instruct-Q8_0 | Additional | 100.0 | 62.0 | 1.412 | 1.611 | 750.1 | complete |

The unchanged router misroutes four questions, so C tool-choice accuracy is 92% for every completed model. Correct-answer scoring uses deterministic tool results; consult tool and argument accuracy in the full matrices as well.

The Prism models require a separate pinned runtime (prism-b10787-73bfe6c); the others use upstream b11819. All use CPU-only artifacts and `--load-mode none`. A 2 GiB application/container budget does not include a complete target-board operating system.

## Original CPU numbers and this rerun

The source CPU rows also use the first 50 questions. Their latency was measured on Sachin's Intel laptop and without this enforced memory budget, so the values below are historical context, not a controlled CPU speedup comparison.

| Original variant | Sachin C answer % | Ryzen C answer % | Ryzen outcome |
|---|---:|---:|---|
| MiniCPM5-2B-Q4_K_M | 92 | 92 | complete |
| Ternary-Bonsai-2-4B-PQ2_0 | 92 | 92 | complete |
| Ternary-Bonsai-2-2B-PQ2_0 | not measured | 86 | complete |
| Ternary-Bonsai-2-2B-Q2_0 | 86 | 86 | complete |
| MiniCPM5-1B-Q8_0 | 82 | 82 | complete |
| MiniCPM5-1B-Q4_K_M | 74 | 76 | complete |
| Bonsai-1.7B-Q1_0 | 74 | 74 | complete |

## Evidence and reproduction

- [Additional five: all methods](ryzen-2g/summary.md)
- [Original seven rerun: all methods and failure outcomes](ryzen-2g-sachin/summary.md)
- [Original seven protocol](../docs/SACHIN_RERUN.md)
- [Additional candidates and protocol](../docs/CPU_PROXY.md)
- Per-question records, runtime logs, worker metadata and container inspection records are retained alongside each matrix.

Regenerate this comparison with `python3 bench/compare_cpu_runs.py`. No existing measurement is overwritten by the comparison generator.
