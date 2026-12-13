# Hybrid C latency breakdown

Prompt-processing and generation timings are matched to the last 50 model requests of each completed A/B/C/R run. Their sums are checked against the recorded HTTP latencies (within 0.5 seconds). Each column is independently median-aggregated, so the two medians need not sum to the reported end-to-end median.

| Model | Median prompt s | Median decode s | Median prompt tokens | Median decode tokens | Prompt >=300 tokens /50 | Large prefill after family change |
|---|---:|---:|---:|---:|---:|---:|
| Ternary-Bonsai-2-4B-PQ2_0 | 11.362 | 4.392 | 390 | 53 | 40 | 40/40 |
| Ternary-Bonsai-2-2B-Q2_0 | 10.000 | 2.109 | 390 | 53 | 40 | 40/40 |
| Ternary-Bonsai-2-2B-PQ2_0 | 4.411 | 1.966 | 390 | 53 | 40 | 40/40 |
| LFM2-1.2B-Q4_K_M | 2.763 | 1.568 | 401 | 53 | 40 | 40/40 |
| LFM2-350M-Q4_K_M | 0.818 | 0.486 | 401 | 58 | 40 | 40/40 |
| Bonsai-1.7B-Q1_0 | 0.806 | 1.417 | 50 | 53 | 0 | 0/40 |
| MiniCPM5-2B-Q4_K_M | 0.715 | 2.454 | 44 | 47 | 0 | 0/40 |
| Qwen3-0.6B-Q8_0 | 0.500 | 1.457 | 50 | 53 | 0 | 0/40 |
| SmolLM2-360M-Instruct-Q8_0 | 0.375 | 1.011 | 50 | 63 | 0 | 0/40 |
| MiniCPM5-1B-Q8_0 | 0.374 | 1.343 | 44 | 47 | 0 | 0/40 |
| MiniCPM5-1B-Q4_K_M | 0.328 | 1.036 | 44 | 48 | 0 | 0/40 |
| Qwen2.5-0.5B-Instruct-Q4_K_M | 0.251 | 0.799 | 46 | 53 | 0 | 0/40 |

These are observed runtime timings. The benchmark's C prompt appends the routed family to the system message, and successive questions can change family. Testing a stable system prompt or a different prefix-cache/checkpoint policy is a separate optimization experiment; neither is applied to this baseline rerun.

Regenerate with `python3 bench/analyze_cpu_prefill.py`. Incomplete runs are excluded.
