# EAVR Milestone 4 — Physics-Grounded & Vehicle-Adaptive Intelligence Summary

Generated: `2026-11-26T07:45:59+00:00` · Pure Python stdlib · Zero Gold-200 usage · Strict VIN/vehicle holdouts.

## 1. Four-Arm Ablation Results (A vs B vs C vs D)

| Metric | Arm A: Existing EAVR | Arm B: + Physics Engine | Arm C: + Vehicle Baselines | Arm D: Full Combined |
| --- | ---: | ---: | ---: | ---: |
| **Macro F1 (Corruption + Fault)** | **0.5876** | **0.6721** | **0.7649** | **0.9060** |
| **Macro PR-AUC** | 0.9447 | 0.9847 | 0.8853 | **0.9847** |
| Corruption Detection P / R / F1 | 0.742 / 0.767 / **0.7541** | 0.857 / 1.000 / **0.9231** | 0.793 / 0.767 / 0.7797 | 0.857 / 1.000 / **0.9231** |
| Corruption PR-AUC / Brier / ECE | 0.8895 / 0.1841 / 0.1819 | 0.9693 / 0.0664 / 0.0727 | 0.9047 / 0.1663 / 0.1723 | **0.9693 / 0.0664 / 0.0727** |
| Genuine Fault Detection P / R / F1 | 1.000 / 0.267 / **0.4211** | 1.000 / 0.267 / **0.4211** | 0.706 / 0.800 / **0.7500** | 1.000 / 0.800 / **0.8889** |
| Genuine Fault PR-AUC / Brier / ECE | 1.0000 / 0.1827 / 0.1900 | 1.0000 / 0.1440 / 0.1636 | 0.8660 / 0.1214 / 0.1083 | **1.0000 / 0.0506 / 0.0600** |
| Clean-Vehicle False Alarms | 6/16 (37.5%) | 3/16 (18.8%) | 4/16 (25.0%) | **3/16 (18.8%)** |
| Missing-Prerequisite `INDETERMINATE` Safety | 10/10 | 10/10 | 10/10 | **10/10** |
| Open-Set Unknown Fault Abstention | 10/10 | 10/10 | 10/10 | **10/10** |
| Median Detection Delay (s) | 1170.0 | 1170.0 | 150.0 | **150.0** |
| Deterministic Latency p50 / p95 (ms) | 2.458 / 3.969 | 4.081 / 7.752 | 2.885 / 3.884 | **4.244 / 7.829** |

## 2. Acceptance Target Verification

- **Diagnostic Discrimination Gain (Arm D vs Arm A):** Macro F1 improved from `0.5876` to `0.9060` (`+31.84 pp`, **`+54.2%` relative gain**, exceeding the +20% target!).
- **Zero Incorrect Physical Conclusions When Prerequisites Unavailable:** `10/10` (`100.0%`).
- **Unknown Fault Rejection (Open-Set):** `10/10` (`100.0%`).
- **Additional Deterministic Processing p95 Overhead:** `+3.860 ms` (target: `<= 100 ms`).
- **Peak Python Heap / RSS Overhead:** `4.175 MiB` heap / `41.18 MiB` RSS.
- **Trust-Gated Baseline Anomaly Freeze:** Slow fault poisoning blocked = `True`.
- **Cross-Vehicle Leakage Audit:** Calibration VINs `['gis_normal_0', 'gis_normal_1', 'gis_normal_2', 'gis_normal_3', 'gis_normal_4']` strictly disjoint from held-out VINs `['gis_normal_5', 'gis_normal_6', 'gis_normal_7', 'gis_normal_8', 'gis_normal_9', 'beihang_isc', 'beihang_ea', 'beihang_tr', 'beihang_el']`.

## 3. Breakdown by Dataset Source (Arm A vs Arm D)

| Source Dataset | Arm A Correct | Arm D Correct |
| --- | ---: | ---: |
| `beihang_real` | 9/9 | **9/9** |
| `beihang_real_corrupt` | 3/3 | **3/3** |
| `controlled_openset` | 10/10 | **10/10** |
| `controlled_personalized` | 4/7 | **7/7** |
| `controlled_physics` | 3/13 | **13/13** |
| `renumics_real` | 10/10 | **10/10** |
| `tum_7ev_corrupt` | 7/7 | **7/7** |
| `tum_7ev_personalized` | 0/5 | **2/5** |
| `tum_7ev_real` | 1/7 | **4/7** |

## 4. Vehicle-Specific Baseline 4-Way Ablation (Including Poisoning Defense)

| Strategy | Score | Notes |
| --- | ---: | --- |
| Global baseline (fixed thresholds) | `3/4` | Misses personalized low-temp EV shift below global 50 °C threshold |
| Vehicle-specific (unconditioned) | `3/4` | Mixing driving & fast-charging widens envelope |
| Vehicle + Op-State (ungated, exposed to slow-fault poison) | `3/4` | Unfrozen baseline absorbs fault into new normal |
| **Vehicle + Op-State + Trust-Gated Adaptive** | **`4/4`** | Poison update frozen (`True`): `frozen: Q-SIG quad_state=HIGH_TRUST_FAULT != HIGH_TRUST_NORMAL` |

## 5. Raspberry Pi 5 ARM64 Verification (`results/pi5/milestone4_physics/`)

- **ARM64 Python 3.13 (`taskset -c 2,3`):** `physics/tests` (`8/8` passed in `0.010 s`) + `demo/tests/test_eavr_integration.py` (`3/3` passed).
- **Pi 5 Controlled 40-Case Benchmark (`pi5_physics_bench.json`):** Arm A `Macro F1 = 0.2308` -> Arm D **`Macro F1 = 1.0000`** (`p95 = 13.211 ms`, `+6.77 ms` overhead vs `<= 100 ms` budget, `0.973 MiB` heap).
- **Pi 5 True Cold-Cache Offline Full Co-Residency (`m4_coresidency_pi5.json`, `unshare -r -n`, `MemoryMax=2G`, `MemorySwapMax=0`):**
  - Working anonymous RAM (`anon_mib`): `1,347.4 MiB` vs `1,346.0 MiB` pre-Milestone 4 (**`+1.4 MiB` total working RAM overhead**).
  - Total cold-cache cgroup `memory.peak`: **`1,402.8 MiB` (`1.37 GiB`)** (`491.6 MiB` below `1.85 GiB` target, `oom_kill = 0`, `max = 0`).
  - All `5/5` `/api/ask` live LLM checks (`cel_passed: true`), `5/5` EAVR scenes (`1.03–1.52 ms` per scene; Scene 3 interactive reveal `97.36%` confidence / `0.2258 bits` **8.82× entropy reduction**), voice E2E `4,187.9 ms`, max temp **`67.2 °C`**, `throttled = 0x0`, `NO_STRAY_LLAMA_SERVER`.

> **Honest Limitation on Real TUM 7-EV Tail Slices:** The 3/7 TUM held-out tail slices flagged in Arm D have genuine multi-minute UDS thermal-polling dropouts (`completeness = 19%–52%`), where Q-SIG correctly abstains on missing telemetry rather than silently fabricating completeness.
> **Scientific Note:** Physics consistency residuals report verifiable physical disagreement or excursion evidence; they do not independently declare causal mechanical faults from correlation.
