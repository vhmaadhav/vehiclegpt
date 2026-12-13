# Milestone 6.1 WP4 & WP5 — Real AutoHack 2.71M-Frame CANsec Streaming Benchmark

> Evaluated strictly on the official held-out AutoHack test set (**`2,711,497` frames**, `583.2 s` across C-CAN/P-CAN/B-CAN) after calibrating exclusively on Train `Normal` frames.

- **Windows (`0.25 s`):** `2,333` (`1,480` attack, `853` pure normal) · **Throughput:** `48,242.9 fps` (`56.2 s` wall) · **Peak RSS:** `436.67 MiB`
- **Hash-Chained Checkpoints:** `verified=True` (verified 2333 hash-chained SecurityEvent(s))

## 1. Pure-Stdlib Architecture Comparison (`Arch B` vs `Arch A` vs `Arch C`)

| Architecture | Precision | Recall | Binary F1 | PR-AUC | False Alarms / hr | Episodes Caught | Delay p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `B_Unified_Pooled` | 0.8557 | 0.9574 | **0.9037** | 0.7764 | 1475.43 | 26/26 | 201.5 / 306.1 |
| `A_PerBus_Specialists` | 0.9979 | 0.9534 | **0.9751** | 0.9884 | 18.52 | 26/26 | 201.5 / 306.1 |
| `C_Hierarchical_CANsec` | 0.9972 | 0.9534 | **0.9748** | 0.9884 | 24.69 | 26/26 | 201.5 / 306.1 |

## 2. Per-Attack Window Recall (Notice Disjoint Test Spoof Targets & Multi-Bus UDS)

| Architecture | DoS | Fuzzing | Spoofing | Replay | UDS_Spoofing |
| --- | ---: | ---: | ---: | ---: | ---: |
| `B_Unified_Pooled` | 1.0000 | 1.0000 | 0.9969 | 0.9902 | 0.8893 |
| `A_PerBus_Specialists` | 1.0000 | 1.0000 | 0.9969 | 0.9902 | 0.8782 |
| `C_Hierarchical_CANsec` | 1.0000 | 1.0000 | 0.9969 | 0.9902 | 0.8782 |

## 3. WP5 Real AutoHack -> EAVR Trust Gate + Beihang Fault Preservation

- **Beihang ISC Genuine Fault Preserved Under Real Benign AutoHack CAN:** `True`

| AutoHack Window Class | CAN Verdict | Freshness Status | Dual-Axis Quad | Should Abstain | CEL Passed |
| --- | --- | --- | --- | --- | --- |
| `DoS` | `SUSPECTED_DOS` | `FRESHNESS_UNVERIFIABLE` | `LOW_TRUST_SENSOR_FAULT` | `True` | `True` |
| `Fuzzing` | `SUSPECTED_FUZZING` | `FRESHNESS_UNVERIFIABLE` | `LOW_TRUST_SENSOR_FAULT` | `True` | `True` |
| `Normal` | `BENIGN` | `FRESHNESS_UNVERIFIABLE` | `HIGH_TRUST_NORMAL` | `False` | `True` |
| `Replay` | `BENIGN` | `FRESHNESS_UNVERIFIABLE` | `HIGH_TRUST_NORMAL` | `False` | `True` |
| `Spoofing` | `SUSPECTED_UDS_SPOOFING` | `FRESHNESS_UNVERIFIABLE` | `LOW_TRUST_SENSOR_FAULT` | `True` | `True` |
