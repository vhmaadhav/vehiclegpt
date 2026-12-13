# Calibrated <50 ms Routine Bypass Router & Low-Margin Second Look

- **Calibrated on `dev_clean` (`n=328`):** `min_confidence=0.35`, `min_margin=0.05`, `min_raw_score=0.15` -> **`65/328` (`19.8%`) bypassed with `0` wrong accepts**.

| Split | N | Bypassed (`k/N`) | Bypass Exact | Router Wrong (`W`) | Bypass Precision | Router `p50/p95` (ms) | Projected Pi 5 Mix `p50` (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dev_clean` | 328 | 64/328 (19.5%) | 64 | 0 | 100.00% | 0.667 / 1.287 | 1353.87 |
| `audit_holdout` | 256 | 47/256 (18.4%) | 47 | 0 | 100.00% | 0.706 / 1.176 | 1353.87 |
| `queries_200_routine` | 200 | 149/200 (74.5%) | 149 | 0 | 100.00% | 0.947 / 1.307 | 4.56 |
| `carbench_mit` | 75 | 0/75 (0.0%) | 0 | 0 | — | 0.003 / 0.377 | 1353.87 |
| `nhtsa_ev_ood_v2` | 160 | 0/160 (0.0%) | 0 | 0 | — | 0.001 / 0.001 | 1353.87 |
| `ood_v1_synthetic` | 60 | 11/60 (18.3%) | 11 | 0 | 100.00% | 0.609 / 1.046 | 1353.87 |
