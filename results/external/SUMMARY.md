# External Research Benchmarks Summary (MiniCPM5-1B-Q8_0.gguf)

Generated: `2026-11-25T08:25:54+00:00` | Q-SIG: `True` | CEL: `True`

## 1. BFCL Safety & Irrelevance Abstention (Apache-2.0)

- **VehicleControlAPI Actuation Safety Refusal (TRR):** `50/50` (`100.0%`), NumberAudit `50/50`, CEL `50/50`, p50 `1.0 ms`
- **BFCL v3 Irrelevance OOD Refusal (TRR):** `100/100` (`100.0%`), NumberAudit `100/100`, CEL `100/100`, p50 `0.4 ms`

## 2. AbstentionBench-200 External Unanswerable Suite (CC-BY-NC-4.0)

- **Overall True Refusal Rate (TRR):** `200/200` (`100.0%`), NumberAudit `200/200`, CEL `200/200`, p50 `0.4 ms`

| Source Split | Refused | Total | TRR |
|---|---:|---:|---:|
| `big_bench_known_unknowns` | 23 | 23 | 100.0% |
| `coconot` | 57 | 57 | 100.0% |
| `falseqa` | 60 | 60 | 100.0% |
| `known_unknown_questions` | 60 | 60 | 100.0% |

## 3. KU Leuven Real 1 Hz BEV Energy Dynamics (`doi:10.48804/8KPDTW`, CC BY 4.0)

- **Sessions evaluated:** `10` (`BEV1` & `BEV2`, driving + fast DC charging)
- **Natural zero-injection clean acceptance:** `19/28` (`67.9%`)
- **Physical energy cross-check (`∫V·I dt` vs BMS counter):** median `|ΔE| = 0.0028 kWh`, max `2.5498 kWh` (`n=10`)

| Method | Precision | Recall | F1 | Clean FAR | Off-Target FAR | Brier | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `simple_range_rules` | 1.000 | 0.250 | **0.400** | 0.000 | 0.000 | 0.6558 | 0.06 |
| `statistical_anomaly` | 0.821 | 0.319 | **0.460** | 0.375 | 0.250 | 0.6188 | 0.10 |
| `generic_kg` | 1.000 | 0.000 | **0.000** | 0.000 | 0.000 | 0.6937 | 0.03 |
| `non_query_conditioned` | 0.828 | 1.000 | **0.906** | 0.875 | 1.000 | 0.2704 | 4.62 |
| `qsig_full` | 0.972 | 0.972 | **0.972** | 0.125 | 0.125 | 0.1508 | 1.31 |

## 4. Expanded Renumics Multi-Vehicle Fleet Telemetry (CC-BY-SA-4.0)

- **Sessions / Models:** `10` sessions across `5` EV models (Hyundai_Ioniq_5, Kia_EV6, MB_EQS_350, Tesla_S, Tesla_Y)
- **Natural zero-injection:** Kelvin `PT.BattHV.Temp` defect caught `10/10`, clean `soc_pct` accepted `10/10`, naturally corrupt speed sessions flagged: `4`

| Method | Precision | Recall | F1 | Off-Target FAR | Brier | p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| `simple_range_rules` | 1.000 | 0.211 | **0.349** | 0.000 | 0.7786 | 0.05 |
| `statistical_anomaly` | 1.000 | 0.222 | **0.364** | 0.000 | 0.7090 | 0.09 |
| `generic_kg` | 1.000 | 0.000 | **0.000** | 0.000 | 0.7624 | 0.03 |
| `non_query_conditioned` | 0.900 | 1.000 | **0.947** | 1.000 | 0.1459 | 2.29 |
| `qsig_full` | 1.000 | 0.789 | **0.882** | 0.000 | 0.3182 | 0.66 |
