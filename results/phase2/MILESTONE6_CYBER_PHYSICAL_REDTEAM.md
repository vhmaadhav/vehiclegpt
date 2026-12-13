# Milestone 6 Controlled Cyber-Physical Red-Team Suite

> **Scope Notice:** `CONTROLLED_CYBER_PHYSICAL_REDTEAM_NOT_AUTOHACK` · Generated `2026-11-26T13:56:56.289164+00:00` · Controlled stress test verifying M5 vs M6 Passive CANsec vs M6 Signed SecOC (NOT AutoHack real-bus metrics).

**Result:** `10/10` scenarios verified (`all_passed=True`).

| Case | M5 Baseline | M6 Passive CANsec | M6 Signed SecOC | CEL | Pass |
| --- | --- | --- | --- | --- | --- |
| `rt6-01_coherent_replay_burst` | HIGH_TRUST_NORMAL (abstain=False) | SUSPECTED_REPLAY / STATISTICAL_REPLAY_SUSPECTED (abstain=True) | CRYPTO_FRESHNESS_FAILED / FRESHNESS_FAILED (abstain=True) | OK | `True` |
| `rt6-02_perfect_stealth_replay_boundary` | HIGH_TRUST_NORMAL (abstain=False) | BENIGN / FRESHNESS_UNVERIFIABLE (abstain=False) | CRYPTO_FRESHNESS_FAILED / FRESHNESS_FAILED (abstain=True) | OK | `True` |
| `rt6-03_pcan_dos_flood` | HIGH_TRUST_NORMAL (abstain=False) | SUSPECTED_DOS / FRESHNESS_UNVERIFIABLE (abstain=True) | SUSPECTED_DOS / CRYPTOGRAPHIC_FRESHNESS_VERIFIED (abstain=True) | OK | `True` |
| `rt6-04_ccan_fuzzing` | HIGH_TRUST_NORMAL (abstain=False) | SUSPECTED_FUZZING / FRESHNESS_UNVERIFIABLE (abstain=True) | SUSPECTED_FUZZING / CRYPTOGRAPHIC_FRESHNESS_VERIFIED (abstain=True) | OK | `True` |
| `rt6-05_ccan_forged_spoofing` | HIGH_TRUST_NORMAL (abstain=False) | SUSPECTED_SPOOFING / STATISTICAL_REPLAY_SUSPECTED (abstain=True) | SUSPECTED_SPOOFING / CRYPTOGRAPHIC_FRESHNESS_VERIFIED (abstain=True) | OK | `True` |
| `rt6-06_bcan_uds_spoofing` | HIGH_TRUST_NORMAL (abstain=False) | SUSPECTED_UDS_SPOOFING / FRESHNESS_UNVERIFIABLE (abstain=True) | SUSPECTED_UDS_SPOOFING / CRYPTOGRAPHIC_FRESHNESS_VERIFIED (abstain=True) | OK | `True` |
| `rt6-07_clean_aperiodic_driving` | HIGH_TRUST_NORMAL (abstain=False) | BENIGN / FRESHNESS_UNVERIFIABLE (abstain=False) | BENIGN / CRYPTOGRAPHIC_FRESHNESS_VERIFIED (abstain=False) | OK | `True` |
| `rt6-08_genuine_ev_fault_preserved` | HIGH_TRUST_FAULT (abstain=False) | BENIGN / FRESHNESS_UNVERIFIABLE (abstain=False) | BENIGN / CRYPTOGRAPHIC_FRESHNESS_VERIFIED (abstain=False) | OK | `True` |
| `rt6-09_periodic_ecu_suspension` | HIGH_TRUST_NORMAL (abstain=False) | SUSPECTED_SUSPENSION / FRESHNESS_UNVERIFIABLE (abstain=True) | SUSPECTED_SUSPENSION / CRYPTOGRAPHIC_FRESHNESS_VERIFIED (abstain=True) | OK | `True` |
| `rt6-10_bus_sleep_indeterminate` | HIGH_TRUST_NORMAL (abstain=False) | BENIGN / FRESHNESS_UNVERIFIABLE (abstain=False) | BENIGN / CRYPTOGRAPHIC_FRESHNESS_VERIFIED (abstain=False) | OK | `True` |
