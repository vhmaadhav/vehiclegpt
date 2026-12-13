# EAVR Milestone 5 (WP4) — Progressive Fault Detection & Temporal Tracking

Generated: `2026-11-26T07:59:19+00:00` · Controlled deterministic fault injections derived from healthy baselines (never described as naturally observed faults).

## 1. Aggregate Progressive Detection Scorecard (30 Trajectories: 5 Scenarios x 6 Variants)

- **Progressive Fault Detection Recall (Mild/Moderate/Severe):** `14/15` (`93.3%`, missed: `['intermittent_fault__severe']`)
- **Median / p95 Detection Delay:** **`210.0 s`** / **`510.0 s`**
- **Clean-Baseline False Alarms / Vehicle-Hour:** **`0.0`** (`0` false triggers across `5` clean trajectories)
- **Sensor-Corruption Variant Caught (`INDETERMINATE`/violation):** **`5/5`**
- **Missing-Data Variant Caught (`INDETERMINATE`):** **`5/5`**

## 2. Severity-Dependent Detection Delay

| Severity Variant | Detected | Median Detection Delay (s) |
| --- | ---: | ---: |
| `mild` | 5/5 | 330.0 |
| `moderate` | 5/5 | 210.0 |
| `severe` | 4/5 | 210.0 |

