# Milestone 6.2 / R2 — Independent Secondary Dataset Evaluation (`CAN-MIRGU`, `cansec-v1.4`)

> Calibrated strictly on `Benign_day1_file1.log` (`10,000,000` benign frames, `56` CAN IDs; **ZERO attack data in calibration**) · Zero AutoHack training overlap · Evaluated across `13,782,543` moving-vehicle CAN frames (`0.25 s` windows) · Throughput `117,298.2 fps` · Residual monitor state overhead `0.019 MB`.

| Log File | Frames | Duration (s) | Recall | F1 | FA / hr | Detection Delay (ms) | Watchdog FA / hr | Watchdog Delay (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Benign_day2_file1.log` | 10,110,000 | 5305.1 | 0.0000 | 0.0000 | 0.00 | n/a | 0.00 | n/a |
| `Break_warning_masquerade_attack.log` | 574,886 | 302.4 | 1.0000 | 1.0000 | 0.00 | 109.8 | 0.00 | n/a |
| `DoS_attack.log` | 341,787 | 173.9 | 1.0000 | 1.0000 | 0.00 | 54.1 | 0.00 | n/a |
| `EMS_replay_attack.log` | 324,147 | 166.4 | 1.0000 | 1.0000 | 0.00 | 138.5 | 0.00 | n/a |
| `Fuzzing_random_IDs.log` | 729,007 | 377.6 | 1.0000 | 1.0000 | 0.00 | 40.9 | 0.00 | n/a |
| `Fuzzing_valid_IDs.log` | 257,413 | 134.0 | 1.0000 | 1.0000 | 0.00 | 189.4 | 0.00 | n/a |
| `ID_07F_suspension_attack.log` | 599,865 | 314.4 | 0.9795 | 0.9869 | 34.36 | 2991.7 | 34.36 | 2991.7 |
| `Steering_angle_attack.log` | 369,630 | 190.3 | 1.0000 | 1.0000 | 0.00 | 169.0 | 0.00 | n/a |
| `Steering_angle_replay.log` | 475,808 | 243.8 | 1.0000 | 0.9988 | 14.76 | 196.7 | 0.00 | n/a |

## Held-Out Benign Lockbox (`Benign_day3_file1.log`)

- **Frames:** `9,807,445` (`5170.88 s`, `20,684` windows) — **FP windows:** `4` (`2.78 FA/hr`, residual FP: `1`, watchdog FP: `0`).
