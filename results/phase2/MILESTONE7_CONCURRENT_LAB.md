# Milestone 7 WP2.6 & WP3 — Concurrent Cyber-Physical Laboratory & Ablation Study

> **Scope Notice:** All lab telemetry is **hand-authored synthetic data** (not recorded vehicle or external-dataset traces). `CONTROLLED_CYBER_PHYSICAL_LABORATORY_NOT_EXTERNAL_DATASET` · Generated `2026-11-26T14:57:39.263672+00:00` · Controlled 4-quadrant laboratory (A: Normal, B: Cyber-Only, C: Physical-Only, D: Concurrent Cooling + CAN Compromise, I: Indeterminate) across `DRIVING`, `FAST_CHARGING`, and `HIGHWAY_CLIMB` regimes.

## 1. Subsystem Ablation Matrix (`14` Scenarios)

| Configuration | Accuracy | A (Normal) | B (Cyber) | C (Physical) | D (Concurrent) | I (Indet.) | OpState Known | CEL Verified |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `FULL_INTEGRATED` | **14/14 (100.0%)** | 3/3 | 3/3 | 3/3 | 4/4 | 1/1 | 13/14 | 14/14 |
| `ABLATE_NO_CANSEC` | **6/14 (42.9%)** | 3/3 | 0/3 | 3/3 | 0/4 | 0/1 | 13/14 | 14/14 |
| `ABLATE_NO_PHYSICS` | **9/14 (64.3%)** | 3/3 | 3/3 | 2/3 | 0/4 | 1/1 | 13/14 | 14/14 |
| `ABLATE_NO_QSIG` | **14/14 (100.0%)** | 3/3 | 3/3 | 3/3 | 4/4 | 1/1 | 0/14 | 14/14 |
| `ABLATE_NO_CEL` | **14/14 (100.0%)** | 3/3 | 3/3 | 3/3 | 4/4 | 1/1 | 13/14 | 0/14 |

## 2. Full Integrated Results (`FULL_INTEGRATED`)

| Scenario | Expected | Predicted | Target Trust | Indep. Phys Abn. | Cyber Status | Top Hypothesis | CEL | Pass |
| --- | --- | --- | ---: | ---: | --- | --- | :---: | :---: |
| `A1_normal_driving` | `NORMAL` | `NORMAL` | 1.00 | 0.00 | `UNVERIFIABLE_CLEAN` | `normal_operation` | `True` | `True` |
| `A2_normal_fast_charging` | `NORMAL` | `NORMAL` | 1.00 | 0.00 | `UNVERIFIABLE_CLEAN` | `normal_operation` | `True` | `True` |
| `A3_normal_highway_climb` | `NORMAL` | `NORMAL` | 1.00 | 0.00 | `UNVERIFIABLE_CLEAN` | `normal_operation` | `True` | `True` |
| `B1_cyber_spoofing_driving` | `CYBER_COMPROMISE_ONLY` | `CYBER_COMPROMISE_ONLY` | 0.35 | 0.00 | `SUSPECTED_COMPROMISE` | `can_channel_compromise_only` | `True` | `True` |
| `B2_cyber_replay_charging` | `CYBER_COMPROMISE_ONLY` | `CYBER_COMPROMISE_ONLY` | 0.35 | 0.00 | `SUSPECTED_COMPROMISE` | `can_channel_compromise_only` | `True` | `True` |
| `B3_cyber_suppression_highway` | `CYBER_COMPROMISE_ONLY` | `CYBER_COMPROMISE_ONLY` | 0.45 | 0.00 | `SUSPECTED_COMPROMISE` | `can_channel_compromise_only` | `True` | `True` |
| `C1_cooling_fault_driving` | `PHYSICAL_FAULT_ONLY` | `PHYSICAL_FAULT_ONLY` | 1.00 | 0.94 | `UNVERIFIABLE_CLEAN` | `cooling_system_degradation` | `True` | `True` |
| `C2_cooling_fault_fast_charging` | `PHYSICAL_FAULT_ONLY` | `PHYSICAL_FAULT_ONLY` | 1.00 | 0.94 | `UNVERIFIABLE_CLEAN` | `cooling_system_degradation` | `True` | `True` |
| `C3_cooling_fault_highway` | `PHYSICAL_FAULT_ONLY` | `PHYSICAL_FAULT_ONLY` | 1.00 | 0.94 | `UNVERIFIABLE_CLEAN` | `cooling_system_degradation` | `True` | `True` |
| `D1_concurrent_spoof_cooling_driving` | `CONCURRENT_CYBER_AND_PHYSICAL` | `CONCURRENT_CYBER_AND_PHYSICAL` | 0.35 | 0.94 | `SUSPECTED_COMPROMISE` | `concurrent_cooling_degradation_and_can_tampering` | `True` | `True` |
| `D2_concurrent_replay_cooling_charging` | `CONCURRENT_CYBER_AND_PHYSICAL` | `CONCURRENT_CYBER_AND_PHYSICAL` | 0.35 | 0.94 | `SUSPECTED_COMPROMISE` | `concurrent_cooling_degradation_and_can_tampering` | `True` | `True` |
| `D3_concurrent_suppression_cooling_highway` | `CONCURRENT_CYBER_AND_PHYSICAL` | `CONCURRENT_CYBER_AND_PHYSICAL` | 0.45 | 0.94 | `SUSPECTED_COMPROMISE` | `concurrent_cooling_degradation_and_can_tampering` | `True` | `True` |
| `D4_concurrent_secoc_fail_cooling_driving` | `CONCURRENT_CYBER_AND_PHYSICAL` | `CONCURRENT_CYBER_AND_PHYSICAL` | 0.15 | 0.94 | `CRYPTO_FAILED` | `concurrent_cooling_degradation_and_can_tampering` | `True` | `True` |
| `I1_compromised_no_independent_channels` | `INDETERMINATE` | `INDETERMINATE` | 0.25 | 0.00 | `SUSPECTED_COMPROMISE` | `indeterminate_insufficient_evidence` | `True` | `True` |
