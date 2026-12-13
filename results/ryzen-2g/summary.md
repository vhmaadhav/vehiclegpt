# Ryzen CPU proxy: 2 GiB, no swap

CPU-only; two distinct physical cores, two inference and prompt threads; context 4096; temperature 0; thinking disabled. Same questions, prompts, schemas and scoring as upstream. Weights copied into anonymous memory (`--no-mmap`) so cached host file pages cannot hide the weights from the container budget. Peak includes load and warmup, Python, server and charged file cache. RSS is sampled after server readiness, as upstream.

One pass, original first 50 questions unless stated otherwise; latency includes first requests and cache effects. Memory is per model across all arms. Rules-only latency excludes inference, but its memory column shares that model's run. These are AMD x86-64 measurements, not ARM timings or a complete 2 GiB operating-system simulation.

| Model | Arm | n | Valid % | Tool % | Args % | Answer % | p50 s | p95 s | Server MiB | Container MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| LFM2-1.2B-Q4_K_M | A | 50 | 50.0 | 38.0 | 46.0 | 34.0 | 3.467 | 10.627 | 902.4 | 1017.0 |
| LFM2-1.2B-Q4_K_M | B | 50 | 62.0 | 48.0 | 58.0 | 44.0 | 1.914 | 2.931 | 902.4 | 1017.0 |
| LFM2-1.2B-Q4_K_M | C | 50 | 100.0 | 92.0 | 82.0 | 82.0 | 4.187 | 7.096 | 902.4 | 1017.0 |
| LFM2-1.2B-Q4_K_M | R | 50 | 32.0 | 32.0 | 32.0 | 32.0 | 0.000 | 0.000 | 902.4 | 1017.0 |
| LFM2-350M-Q4_K_M | A | 50 | 2.0 | 0.0 | 0.0 | 0.0 | 3.033 | 6.859 | 576.8 | 590.3 |
| LFM2-350M-Q4_K_M | B | 50 | 32.0 | 22.0 | 28.0 | 22.0 | 0.679 | 1.119 | 576.8 | 590.3 |
| LFM2-350M-Q4_K_M | C | 50 | 100.0 | 92.0 | 68.0 | 68.0 | 1.293 | 1.656 | 576.8 | 590.3 |
| LFM2-350M-Q4_K_M | R | 50 | 32.0 | 32.0 | 32.0 | 32.0 | 0.000 | 0.000 | 576.8 | 590.3 |
| Qwen2.5-0.5B-Instruct-Q4_K_M | A | 50 | 36.0 | 34.0 | 34.0 | 34.0 | 2.639 | 10.615 | 718.6 | 732.8 |
| Qwen2.5-0.5B-Instruct-Q4_K_M | B | 50 | 64.0 | 34.0 | 34.0 | 34.0 | 1.115 | 1.843 | 718.6 | 732.8 |
| Qwen2.5-0.5B-Instruct-Q4_K_M | C | 50 | 100.0 | 92.0 | 70.0 | 70.0 | 1.034 | 1.985 | 718.6 | 732.8 |
| Qwen2.5-0.5B-Instruct-Q4_K_M | R | 50 | 32.0 | 32.0 | 32.0 | 32.0 | 0.000 | 0.000 | 718.6 | 732.8 |
| Qwen3-0.6B-Q8_0 | A | 50 | 88.0 | 88.0 | 82.0 | 82.0 | 1.442 | 2.816 | 1183.6 | 1201.2 |
| Qwen3-0.6B-Q8_0 | B | 50 | 80.0 | 80.0 | 74.0 | 74.0 | 1.520 | 2.128 | 1183.6 | 1201.2 |
| Qwen3-0.6B-Q8_0 | C | 50 | 100.0 | 92.0 | 82.0 | 82.0 | 1.985 | 2.265 | 1183.6 | 1201.2 |
| Qwen3-0.6B-Q8_0 | R | 50 | 32.0 | 32.0 | 32.0 | 32.0 | 0.000 | 0.000 | 1183.6 | 1201.2 |
| SmolLM2-360M-Instruct-Q8_0 | A | 50 | 6.0 | 6.0 | 6.0 | 6.0 | 2.619 | 8.004 | 719.7 | 750.1 |
| SmolLM2-360M-Instruct-Q8_0 | B | 50 | 34.0 | 14.0 | 16.0 | 14.0 | 1.030 | 1.517 | 719.7 | 750.1 |
| SmolLM2-360M-Instruct-Q8_0 | C | 50 | 100.0 | 92.0 | 62.0 | 62.0 | 1.412 | 1.611 | 719.7 | 750.1 |
| SmolLM2-360M-Instruct-Q8_0 | R | 50 | 32.0 | 32.0 | 32.0 | 32.0 | 0.000 | 0.000 | 719.7 | 750.1 |
