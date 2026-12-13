# Ryzen CPU proxy: 2 GiB, no swap

CPU-only; two distinct physical cores, two inference and prompt threads; context 4096; temperature 0; thinking disabled. Same questions, prompts, schemas and scoring as upstream. Weights copied into anonymous memory (`--no-mmap`) so cached host file pages cannot hide the weights from the container budget. Peak includes load and warmup, Python, server and charged file cache. RSS is sampled after server readiness, as upstream.

One pass, original first 50 questions unless stated otherwise; latency includes first requests and cache effects. Memory is per model across all arms. Rules-only latency excludes inference, but its memory column shares that model's run. These are AMD x86-64 measurements, not ARM timings or a complete 2 GiB operating-system simulation.

| Model | Arm | n | Valid % | Tool % | Args % | Answer % | p50 s | p95 s | Server MiB | Container MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| Bonsai-1.7B-Q1_0 | A | 50 | 70.0 | 70.0 | 60.0 | 60.0 | 2.296 | 24.607 | 1405.8 | 1425.7 |
| Bonsai-1.7B-Q1_0 | B | 50 | 64.0 | 64.0 | 56.0 | 56.0 | 2.074 | 2.959 | 1405.8 | 1425.7 |
| Bonsai-1.7B-Q1_0 | C | 50 | 100.0 | 92.0 | 74.0 | 74.0 | 2.220 | 2.431 | 1405.8 | 1425.7 |
| Bonsai-1.7B-Q1_0 | R | 50 | 32.0 | 32.0 | 32.0 | 32.0 | 0.000 | 0.000 | 1405.8 | 1425.7 |
| MiniCPM5-1B-Q4_K_M | A | 50 | 50.0 | 22.0 | 44.0 | 22.0 | 4.330 | 19.235 | 1036.5 | 1067.4 |
| MiniCPM5-1B-Q4_K_M | B | 50 | 76.0 | 62.0 | 64.0 | 52.0 | 1.501 | 2.048 | 1036.5 | 1067.4 |
| MiniCPM5-1B-Q4_K_M | C | 50 | 100.0 | 92.0 | 76.0 | 76.0 | 1.371 | 1.640 | 1036.5 | 1067.4 |
| MiniCPM5-1B-Q4_K_M | R | 50 | 32.0 | 32.0 | 32.0 | 32.0 | 0.000 | 0.000 | 1036.5 | 1067.4 |
| MiniCPM5-1B-Q8_0 | A | 50 | 82.0 | 72.0 | 70.0 | 62.0 | 1.768 | 5.187 | 1327.3 | 1436.6 |
| MiniCPM5-1B-Q8_0 | B | 50 | 86.0 | 72.0 | 70.0 | 62.0 | 1.837 | 2.370 | 1327.3 | 1436.6 |
| MiniCPM5-1B-Q8_0 | C | 50 | 100.0 | 92.0 | 82.0 | 82.0 | 1.737 | 2.288 | 1327.3 | 1436.6 |
| MiniCPM5-1B-Q8_0 | R | 50 | 32.0 | 32.0 | 32.0 | 32.0 | 0.000 | 0.000 | 1327.3 | 1436.6 |
| MiniCPM5-2B-Q4_K_M | A | 50 | 100.0 | 100.0 | 94.0 | 94.0 | 2.965 | 3.353 | 1785.1 | 2048.0 |
| MiniCPM5-2B-Q4_K_M | B | 50 | 92.0 | 92.0 | 86.0 | 86.0 | 2.894 | 3.233 | 1785.1 | 2048.0 |
| MiniCPM5-2B-Q4_K_M | C | 50 | 100.0 | 92.0 | 92.0 | 92.0 | 3.181 | 3.537 | 1785.1 | 2048.0 |
| MiniCPM5-2B-Q4_K_M | R | 50 | 32.0 | 32.0 | 32.0 | 32.0 | 0.000 | 0.000 | 1785.1 | 2048.0 |
| Ternary-Bonsai-2-2B-PQ2_0 | A | 50 | 82.0 | 80.0 | 80.0 | 78.0 | 4.670 | 6.844 | 974.0 | 989.3 |
| Ternary-Bonsai-2-2B-PQ2_0 | B | 50 | 62.0 | 62.0 | 62.0 | 62.0 | 2.531 | 2.745 | 974.0 | 989.3 |
| Ternary-Bonsai-2-2B-PQ2_0 | C | 50 | 100.0 | 92.0 | 86.0 | 86.0 | 6.342 | 6.606 | 974.0 | 989.3 |
| Ternary-Bonsai-2-2B-PQ2_0 | R | 50 | 32.0 | 32.0 | 32.0 | 32.0 | 0.000 | 0.000 | 974.0 | 989.3 |
| Ternary-Bonsai-2-2B-Q2_0 | A | 50 | 82.0 | 80.0 | 80.0 | 78.0 | 5.692 | 9.049 | 858.8 | 880.6 |
| Ternary-Bonsai-2-2B-Q2_0 | B | 50 | 62.0 | 62.0 | 62.0 | 62.0 | 3.322 | 3.643 | 858.8 | 880.6 |
| Ternary-Bonsai-2-2B-Q2_0 | C | 50 | 100.0 | 92.0 | 86.0 | 86.0 | 12.092 | 12.474 | 858.8 | 880.6 |
| Ternary-Bonsai-2-2B-Q2_0 | R | 50 | 32.0 | 32.0 | 32.0 | 32.0 | 0.000 | 0.000 | 858.8 | 880.6 |
| Ternary-Bonsai-2-4B-PQ2_0 | A | 50 | 100.0 | 98.0 | 100.0 | 98.0 | 5.855 | 6.395 | 1821.6 | 1878.1 |
| Ternary-Bonsai-2-4B-PQ2_0 | B | 50 | 86.0 | 84.0 | 86.0 | 84.0 | 5.805 | 6.505 | 1821.6 | 1878.1 |
| Ternary-Bonsai-2-4B-PQ2_0 | C | 50 | 100.0 | 92.0 | 92.0 | 92.0 | 15.710 | 16.394 | 1821.6 | 1878.1 |
| Ternary-Bonsai-2-4B-PQ2_0 | R | 50 | 32.0 | 32.0 | 32.0 | 32.0 | 0.000 | 0.000 | 1821.6 | 1878.1 |
