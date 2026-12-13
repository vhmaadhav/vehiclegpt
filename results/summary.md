# Results summary

## GPU (RTX 4060 Laptop, 200 queries)

| Model | Arm | n | Valid % | Correct tool % | Correct args % | Correct answer % | p50 latency s | p95 latency s | Mean retries | Peak RSS MB | Peak GPU MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniCPM5-1B-Q4_K_M | A free+retry | 200 | 45.5 | 26.5 | 32.5 | 25.0 | 0.58 | 2.18 | 0.79 | 1482 | 819 |
| MiniCPM5-1B-Q4_K_M | B union schema | 200 | 72.5 | 64.0 | 61.5 | 55.5 | 0.19 | 0.23 | 0.00 | 1482 | 819 |
| MiniCPM5-1B-Q4_K_M | C router+schema | 200 | 100.0 | 95.5 | 77.5 | 77.5 | 0.19 | 0.23 | 0.00 | 1482 | 819 |
| MiniCPM5-1B-Q4_K_M | R rules only | 200 | 29.5 | 29.5 | 29.5 | 29.5 | nan | nan | 0.00 | 1482 | 819 |
| MiniCPM5-1B-Q8_0 | A free+retry | 200 | 77.5 | 72.5 | 68.5 | 64.5 | 0.24 | 0.52 | 0.23 | 742 | 1165 |
| MiniCPM5-1B-Q8_0 | B union schema | 200 | 80.0 | 74.0 | 68.5 | 64.5 | 0.24 | 0.27 | 0.00 | 742 | 1165 |
| MiniCPM5-1B-Q8_0 | C router+schema | 200 | 100.0 | 95.5 | 83.5 | 83.5 | 0.24 | 0.29 | 0.00 | 742 | 1165 |
| MiniCPM5-1B-Q8_0 | R rules only | 200 | 29.5 | 29.5 | 29.5 | 29.5 | nan | nan | 0.00 | 742 | 1165 |
| MiniCPM5-2B-Q4_K_M | A free+retry | 200 | 100.0 | 98.0 | 98.0 | 96.0 | 0.36 | 0.41 | 0.00 | 684 | 1705 |
| MiniCPM5-2B-Q4_K_M | B union schema | 200 | 84.0 | 82.0 | 82.0 | 80.0 | 0.35 | 0.38 | 0.00 | 684 | 1705 |
| MiniCPM5-2B-Q4_K_M | C router+schema | 200 | 100.0 | 95.5 | 94.5 | 94.5 | 0.36 | 0.41 | 0.00 | 684 | 1705 |
| MiniCPM5-2B-Q4_K_M | R rules only | 200 | 29.5 | 29.5 | 29.5 | 29.5 | nan | nan | 0.00 | 684 | 1705 |
| Bonsai-1.7B-Q1_0 | A free+retry | 200 | 69.0 | 69.0 | 55.0 | 55.0 | 0.19 | 1.91 | 0.31 | 2990 | 867 |
| Bonsai-1.7B-Q1_0 | B union schema | 200 | 59.5 | 59.5 | 51.5 | 51.5 | 0.17 | 0.31 | 0.00 | 2990 | 867 |
| Bonsai-1.7B-Q1_0 | C router+schema | 200 | 100.0 | 95.5 | 72.0 | 72.0 | 0.17 | 0.19 | 0.00 | 2990 | 867 |
| Bonsai-1.7B-Q1_0 | R rules only | 200 | 29.5 | 29.5 | 29.5 | 29.5 | nan | nan | 0.00 | 2990 | 867 |
| Ternary-Bonsai-2-2B-PQ2_0 | A free+retry | 200 | 77.0 | 76.0 | 74.5 | 73.5 | 0.45 | 0.62 | 0.23 | 1134 | 753 |
| Ternary-Bonsai-2-2B-PQ2_0 | B union schema | 200 | 58.0 | 58.0 | 57.5 | 57.5 | 0.24 | 0.35 | 0.00 | 1134 | 753 |
| Ternary-Bonsai-2-2B-PQ2_0 | C router+schema | 200 | 100.0 | 95.5 | 87.5 | 87.5 | 0.28 | 0.32 | 0.00 | 1134 | 753 |
| Ternary-Bonsai-2-2B-PQ2_0 | R rules only | 200 | 29.5 | 29.5 | 29.5 | 29.5 | nan | nan | 0.00 | 1134 | 753 |
| Ternary-Bonsai-2-2B-Q2_0 | A free+retry | 200 | 76.5 | 75.5 | 74.0 | 73.0 | 0.51 | 0.70 | 0.23 | 1098 | 793 |
| Ternary-Bonsai-2-2B-Q2_0 | B union schema | 200 | 58.0 | 58.0 | 57.5 | 57.5 | 0.27 | 0.37 | 0.00 | 1098 | 793 |
| Ternary-Bonsai-2-2B-Q2_0 | C router+schema | 200 | 100.0 | 95.5 | 87.5 | 87.5 | 0.31 | 0.35 | 0.00 | 1098 | 793 |
| Ternary-Bonsai-2-2B-Q2_0 | R rules only | 200 | 29.5 | 29.5 | 29.5 | 29.5 | nan | nan | 0.00 | 1098 | 793 |
| Ternary-Bonsai-2-4B-PQ2_0 | A free+retry | 200 | 100.0 | 99.5 | 100.0 | 99.5 | 0.43 | 0.46 | 0.00 | 1093 | 1493 |
| Ternary-Bonsai-2-4B-PQ2_0 | B union schema | 200 | 80.0 | 79.5 | 80.0 | 79.5 | 0.42 | 0.46 | 0.00 | 1093 | 1493 |
| Ternary-Bonsai-2-4B-PQ2_0 | C router+schema | 200 | 100.0 | 95.5 | 95.5 | 95.5 | 0.52 | 0.55 | 0.00 | 1093 | 1493 |
| Ternary-Bonsai-2-4B-PQ2_0 | R rules only | 200 | 29.5 | 29.5 | 29.5 | 29.5 | nan | nan | 0.00 | 1093 | 1493 |

## 2-thread CPU proxy (first 50 queries, arms A/B/C)

| Model | Arm | n | Valid % | Correct tool % | Correct args % | Correct answer % | p50 latency s | p95 latency s | Mean retries | Peak RSS MB | Peak GPU MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniCPM5-1B-Q4_K_M | A free+retry | 50 | 38.0 | 18.0 | 32.0 | 16.0 | 4.02 | 17.35 | 0.80 | 1451 |  |
| MiniCPM5-1B-Q4_K_M | B union schema | 50 | 80.0 | 66.0 | 68.0 | 56.0 | 1.35 | 1.66 | 0.00 | 1451 |  |
| MiniCPM5-1B-Q4_K_M | C router+schema | 50 | 100.0 | 92.0 | 74.0 | 74.0 | 1.34 | 1.57 | 0.00 | 1451 |  |
| MiniCPM5-1B-Q8_0 | A free+retry | 50 | 82.0 | 72.0 | 72.0 | 64.0 | 2.06 | 4.37 | 0.20 | 1690 |  |
| MiniCPM5-1B-Q8_0 | B union schema | 50 | 86.0 | 74.0 | 72.0 | 64.0 | 1.90 | 2.51 | 0.00 | 1690 |  |
| MiniCPM5-1B-Q8_0 | C router+schema | 50 | 100.0 | 92.0 | 82.0 | 82.0 | 2.12 | 3.07 | 0.00 | 1690 |  |
| MiniCPM5-2B-Q4_K_M | A free+retry | 50 | 100.0 | 100.0 | 92.0 | 92.0 | 3.22 | 4.04 | 0.00 | 2169 |  |
| MiniCPM5-2B-Q4_K_M | B union schema | 50 | 90.0 | 90.0 | 82.0 | 82.0 | 3.08 | 3.57 | 0.00 | 2169 |  |
| MiniCPM5-2B-Q4_K_M | C router+schema | 50 | 100.0 | 92.0 | 92.0 | 92.0 | 3.06 | 3.48 | 0.00 | 2169 |  |
| Bonsai-1.7B-Q1_0 | A free+retry | 50 | 68.0 | 68.0 | 58.0 | 58.0 | 1.86 | 26.25 | 0.32 | 1884 |  |
| Bonsai-1.7B-Q1_0 | B union schema | 50 | 62.0 | 62.0 | 54.0 | 54.0 | 1.73 | 2.67 | 0.00 | 1884 |  |
| Bonsai-1.7B-Q1_0 | C router+schema | 50 | 100.0 | 92.0 | 74.0 | 74.0 | 1.73 | 1.88 | 0.00 | 1884 |  |
| Ternary-Bonsai-2-2B-Q2_0 | A free+retry | 50 | 82.0 | 80.0 | 80.0 | 78.0 | 5.08 | 7.78 | 0.18 | 1342 |  |
| Ternary-Bonsai-2-2B-Q2_0 | B union schema | 50 | 62.0 | 62.0 | 62.0 | 62.0 | 2.48 | 2.71 | 0.00 | 1342 |  |
| Ternary-Bonsai-2-2B-Q2_0 | C router+schema | 50 | 100.0 | 92.0 | 86.0 | 86.0 | 2.65 | 3.01 | 0.00 | 1342 |  |
| Ternary-Bonsai-2-4B-PQ2_0 | A free+retry | 50 | 100.0 | 98.0 | 100.0 | 98.0 | 6.29 | 6.83 | 0.00 | 2230 |  |
| Ternary-Bonsai-2-4B-PQ2_0 | B union schema | 50 | 86.0 | 84.0 | 86.0 | 84.0 | 6.36 | 6.92 | 0.00 | 2230 |  |
| Ternary-Bonsai-2-4B-PQ2_0 | C router+schema | 50 | 100.0 | 92.0 | 92.0 | 92.0 | 6.90 | 7.45 | 0.00 | 2230 |  |

