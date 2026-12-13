# EAVR Milestone 5 (WP2 & WP3) — Cross-Vehicle Generalisation & False-Alarm Reduction

Generated: `2026-11-26T08:03:23+00:00` · Pure Python stdlib · Strict Zero-Shot vs Few-Shot separation.

## 1. Zero-Shot Leave-One-Vehicle-Out (0 Target-Vehicle Calibration Samples)

| Strategy | TUM + Held-Out Clean Normal | Clean False-Alarm Rate | Corruption Detected | Beihang Real Faults (4 EVs) | Renumics Kelvin (10 Sessions) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `A_global` | 4/7 | 42.9% | 17/17 | 4/4 | 10/10 |
| `B_vehicle` | 4/7 | 42.9% | 17/17 | 4/4 | 10/10 |
| `C_op_state` | 4/7 | 42.9% | 17/17 | 4/4 | 10/10 |
| `D_trust_gated_adaptive` | 4/7 | 42.9% | 17/17 | 4/4 | 10/10 |
| `E_hybrid_hierarchical` | 4/7 | 42.9% | 17/17 | 4/4 | 10/10 |

## 2. Few-Shot Chronological Leave-One-Vehicle-Out (Initial Healthy Slice -> Unseen Later Window)

| Strategy | TUM + Beihang Clean Normal | Clean False-Alarm Rate | Personalized Fault Shift Detected | Corruption Detected |
| --- | ---: | ---: | ---: | ---: |
| `A_global` | 8/12 | 33.3% | 0/5 (0.0%) | 7/7 |
| `B_vehicle` | 8/12 | 33.3% | 2/5 (40.0%) | 7/7 |
| `C_op_state` | 8/12 | 33.3% | 2/5 (40.0%) | 7/7 |
| `D_trust_gated_adaptive` | 8/12 | 33.3% | 2/5 (40.0%) | 7/7 |
| `E_hybrid_hierarchical` | 8/12 | 33.3% | 2/5 (40.0%) | 7/7 |

## 3. Slow-Baseline-Poisoning Defense Verification

- **Adversarial Trajectory:** `+0.65 °C/window` over 10 consecutive windows (reaching `+6.5 °C` drift under unchanged low load).
- **Initial vs Final Baseline Median:** `22.3 °C` -> `22.675 °C` (max absorbed drift: **`0.375 °C`**, `< 1.5 °C` bound).
- **Quarantined / Frozen Steps:** `5/10` · **Poisoning Resisted:** **`True`**.


## 4. Heterogeneous Op-State & Conformal Calibration Comparison (`UNSEEN-ARCTIC-EV`)

| Strategy | Score (Normal Drive + Normal Fast-Charge + Arctic Drive Fault) |
| --- | ---: |
| `A_global` | `2/3` |
| `B_vehicle` | `2/3` |
| `C_op_state` | `2/3` |
| `D_trust_gated_adaptive` | `2/3` |
| `E_hybrid_hierarchical` | `2/3` |

## 5. Conformal Calibration Assumption Caveat

- Nonconformity scoring a(x) = |x - median(B)| / (MAD(B) + eps) (empirical `alpha=0.05`, calibrated threshold `2.8`) is evaluated empirically here. Because consecutive CAN/UDS telemetry windows are temporally correlated and grouped by vehicle, strict finite-sample exchangeable conformal coverage guarantees do **not** hold automatically (`exchangeability_holds=False`).
