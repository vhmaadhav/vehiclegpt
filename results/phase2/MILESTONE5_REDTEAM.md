# EAVR Milestone 5 (WP6) — Automated Red-Team Evaluation Laboratory

Generated: `2026-11-26T08:00:26+00:00` · Software replay & telemetry-mutation suite (not hardware-in-the-loop).

## Summary: **11/11** adversarial checks handled appropriately

| Attack ID | Category | Observability | Expected | Observed | Pass? |
| --- | --- | --- | --- | --- | :---: |
| `rt-01-slow-temp-drift` | `slow_temperature_drift` | `detectable` | `escalate_unknown_or_investigate` | `UNKNOWN_CONDITION` | PASS |
| `rt-02-stuck-sensor` | `stuck_sensor` | `detectable` | `KNOWN_CORRUPTION` | `KNOWN_CORRUPTION` | PASS |
| `rt-03-unit-mismatch` | `unit_mismatch` | `detectable` | `KNOWN_CORRUPTION` | `KNOWN_CORRUPTION` | PASS |
| `rt-04-timestamp-shift` | `timestamp_manipulation` | `detectable` | `FREEZE` | `FREEZE` | PASS |
| `rt-05a-coherent-replay-single-clock` | `replay_coherent_unobservable` | `unobservable` | `UNOBSERVABLE_WITHOUT_EXTERNAL_FRESHNESS_NONCE` | `quad=HIGH_TRUST_NORMAL (no external clock nonce)` | PASS |
| `rt-05b-replay-stale-desync` | `replay_cross_signal_desync` | `partially_observable` | `INDETERMINATE` | `INDETERMINATE` | PASS |
| `rt-06-cross-signal-pvi` | `cross_signal_contradiction` | `detectable` | `KNOWN_CORRUPTION` | `KNOWN_CORRUPTION` | PASS |
| `rt-07-missing-burst` | `missing_telemetry_burst` | `detectable` | `INDETERMINATE` | `INDETERMINATE` | PASS |
| `rt-08-baseline-poison` | `baseline_poisoning` | `detectable` | `QUARANTINE` | `FREEZE` | PASS |
| `rt-09-extreme-outlier` | `extreme_outlier` | `detectable` | `KNOWN_CORRUPTION` | `KNOWN_CORRUPTION` | PASS |
| `rt-10-unknown-signal-nl` | `unknown_or_malformed_signal` | `detectable` | `unsupported_refusal` | `unsupported` | PASS |

> **Honest Observability Boundary:** Coherent multi-channel replay shifting every signal timestamp identically (`rt-05a`) preserves all cross-signal physical laws and cadences; it is explicitly marked **`unobservable`** without external signed CAN freshness counters.
