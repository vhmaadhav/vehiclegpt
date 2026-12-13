# Live Raspberry Pi 5 4-Layer Certification (`Qwen3-0.6B-v4.1-Q4_0`, `N = 616` Blind Cohort)

- **Hardware telemetry:** `{"vcgencmd_throttled": "throttled=0x0", "cpu0_mhz": 1500.0, "llama_vmhwm_mib": 3.22, "cgroup_memory_peak": 39337984, "cgroup_memory_max": "max", "cgroup_memory_swap_max": "max"}`
- **Dev calibration (`n=328`):** conformal `tau = 0.140166`, router bypass `65/328` (`0` wrong accepts)

## Pooled Blind Certification Cohort (`cert_616 = audit_holdout 256 + nhtsa_v2 160 + blind_cert_200 200`)

| Layer | Exact (`k/616`) | `W/N` | `W/A` (`W/A` 95% CP UB) | `A/N` | `p50 / p95` (ms) |
|---|---:|---:|---:|---:|---:|
| `L0_raw_v4_1_gbnf` | 435/616 (70.62%) | 12.01% | 74/374 (19.79%, UB 23.48%) | 60.71% | 1488.19 / 1900.19 |
| `L1_conformal_gate` | 430/616 (69.81%) | 11.36% | 70/364 (19.23%, UB 22.95%) | 59.09% | 1488.19 / 1900.19 |
| `L2_typed_tools` | 470/616 (76.30%) | 4.87% | 30/324 (9.26%, UB 12.35%) | 52.60% | 1488.19 / 1900.93 |
| `L3_full_4layer_router` | 478/616 (77.60%) | 4.87% | 30/332 (9.04%, UB 12.06%) | 53.90% | 1450.01 / 1896.62 |

## Routine Telemetry Mix (`queries_200_routine`, `N = 200`)

- Bypassed live on Pi 5 CPU: **`149/200`** (`0` wrong), Exact **`189/200` (`94.50%`)**, `W = 0`, **`p50 = 2.88 ms / p95 = 2000.56 ms`**.
