# Live Raspberry Pi 5 4-Layer Certification (`Qwen3-0.6B-v4.1-Q4_0`, `N = 616` Blind Cohort)

- **Hardware telemetry:** `{"vcgencmd_throttled": "throttled=0x0", "cpu0_mhz": 1600.0, "llama_pid": 4728, "llama_comm": "llama-server", "llama_vmhwm_mib": 934.61, "llama_vmrss_mib": 934.61, "cgroup_path": "/user.slice/user-1000.slice/user@1000.service/app.slice/run-p4728-i4729.scope", "cgroup_memory_peak": 610942976, "cgroup_memory_peak_mib": 582.64, "cgroup_memory_current": 609632256, "cgroup_memory_max": 2147483648, "cgroup_memory_swap_max": 0}`
- **Dev calibration (`n=328`):** conformal `tau = 0.140166`, router bypass `65/328` (`0` wrong accepts)

## Pooled Blind Certification Cohort (`cert_616 = audit_holdout 256 + nhtsa_v2 160 + blind_cert_200 200`)

| Layer | Exact (`k/616`) | `W/N` | `W/A` (`W/A` 95% CP UB) | `A/N` | `p50 / p95` (ms) |
|---|---:|---:|---:|---:|---:|
| `L0_raw_v4_1_gbnf` | 435/616 (70.62%) | 12.01% | 74/374 (19.79%, UB 23.48%) | 60.71% | 1382.9 / 1779.13 |
| `L1_conformal_gate` | 430/616 (69.81%) | 11.36% | 70/364 (19.23%, UB 22.95%) | 59.09% | 1382.9 / 1779.13 |
| `L2_typed_tools` | 470/616 (76.30%) | 4.87% | 30/324 (9.26%, UB 12.35%) | 52.60% | 1382.9 / 1779.13 |
| `L3_full_4layer_router` | 479/616 (77.76%) | 4.71% | 29/332 (8.73%, UB 11.72%) | 53.90% | 1357.53 / 1778.16 |

## Routine Telemetry Mix (`queries_200_routine`, `N = 200`)

- Bypassed live on Pi 5 CPU: **`149/200`** (`0` wrong), Exact **`189/200` (`94.50%`)**, `W = 0`, **`p50 = 2.69 ms / p95 = 1864.52 ms`**.
