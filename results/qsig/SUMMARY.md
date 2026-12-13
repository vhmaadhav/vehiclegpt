# Q-SIG & CEL Ablation Study (`qsig-faults-v1`)

- **Cases:** 227 total (37 clean, 126 on-target faults across 9 fault types, 64 off-target query-irrelevant faults)

## Signal Integrity Comparison (Experiments E2 & E3)

| Method | Precision | Recall | F1 | Clean FAR | Off-Target FAR | Brier | ECE | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `simple_range_rules` | 1.000 | 0.214 | **0.353** | 0.000 | 0.000 | 0.4359 | 0.4360 | 0.05 | 0.09 |
| `statistical_anomaly` | 0.537 | 0.524 | **0.530** | 0.460 | 0.625 | 0.5182 | 0.5247 | 0.27 | 0.39 |
| `generic_kg` | 0.000 | 0.000 | **0.000** | 0.000 | 0.000 | 0.4727 | 0.4751 | 0.00 | 0.00 |
| `non_query_conditioned` | 0.661 | 0.960 | **0.783** | 0.000 | 0.969 | 0.2728 | 0.2315 | 44.37 | 46.89 |
| `qsig_full` | 1.000 | 0.936 | **0.967** | 0.000 | 0.000 | 0.1299 | 0.2461 | 5.29 | 12.07 |

## Q-SIG Per-Fault Recall (All 9 WP2.3 Faults)

| Fault | `simple_range_rules` | `statistical_anomaly` | `non_query_conditioned` | `qsig_full` |
|---|---|---|---|---|
| `spike` | 0/15 | 15/15 | 15/15 | **15/15** |
| `drift` | 0/9 | 0/9 | 6/9 | **6/9** |
| `stuck_at` | 0/15 | 0/15 | 15/15 | **15/15** |
| `missing` | 0/15 | 7/15 | 15/15 | **12/15** |
| `stale` | 0/15 | 15/15 | 15/15 | **15/15** |
| `unit_mismatch` | 12/15 | 8/15 | 15/15 | **15/15** |
| `sign_inversion` | 15/15 | 8/15 | 15/15 | **15/15** |
| `time_shift` | 0/15 | 8/15 | 15/15 | **15/15** |
| `contradiction` | 0/12 | 5/12 | 10/12 | **10/12** |

## CEL Claim Verification (Experiment E4)

- **Clean Support Rate:** 8/8 (100.0%)
- **Adversarial Tamper Detection Rate:** 10/10 (100.0%) — `{'numeric_fabrication': 8, 'direction_contradiction': 1, 'abstained_leak': 1}`
