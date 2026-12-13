# Phase 2 EAVR Experiments Summary (E2 Dual-Axis, E3 PER, TUM 7-EV UDS)

Generated: `2026-11-25T08:57:58+00:00`

## Experiment E2 — Dual-Axis Q-SIG (`T_i` Trust vs `A_i` Vehicle Abnormality)

- **4-Regime Quad-State Exact Accuracy:** `20/20` (`100.0%`)
- **Normal Operating Regimes Accepted (Drive / Fast-Charge / Parked):** Single-Axis `4/6` → Dual-Axis **`6/6`**
- **Genuine Corroborated Vehicle Faults Preserved (NOT suppressed):** Single-Axis `3/6` → Dual-Axis **`6/6`**
- **Sensor Corruption & Ambiguous High-Risk Abstained:** Single-Axis `8/8` → Dual-Axis **`8/8`**

## Experiment E3 — Progressive Evidence Retrieval (5-Mode Ablation)

| Mode | Raw Rows | Raw Reduction | Total Bytes | Bytes Reduction | Escalations | Corrupt Caught | Mean Agreement | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_resolution` | 3726 | **0.0%** | 419520 | 0.0% | 12/12 | 1/1 | 12/12 (100.0%) | 2.72 |
| `coarse_only` | 0 | **100.0%** | 831648 | -98.2% | 0/12 | 0/1 | 11/11 (100.0%) | 3.72 |
| `fixed_escalation` | 3601 | **3.4%** | 1234960 | -194.4% | 11/12 | 1/1 | 11/11 (100.0%) | 5.73 |
| `qsig_escalation` | 125 | **96.6%** | 845648 | -101.6% | 2/12 | 1/1 | 11/11 (100.0%) | 3.51 |
| `per_qsig_cel` | 125 | **96.6%** | 845648 | -101.6% | 2/12 | 1/1 | 11/11 (100.0%) | 3.57 |

## External Real-EV Validation — TUM 7-EV UDS (2× VW ID.3 + 5× CUPRA Born, CC BY 4.0)

- **Production EVs evaluated:** `7`
- **Natural zero-injection clean acceptance:** `8/14`
- **Genuine corroborated thermal faults preserved (`HIGH_TRUST_FAULT`):** **`5/7`**
- **Kelvin sensor corruption abstained (`LOW_TRUST_SENSOR_FAULT`):** **`7/7`**
