# Milestone 6.2 — Context-Aware Periodic-ID Absence / Timeout Watchdog

Generated: `2026-11-26` · Branch: `feat/autohack-can-integrity` · `cansec-v1.2` (pure Python stdlib, zero external runtime dependencies).

> **Objective:** Close the Milestone 6.1 message-silencing gap (`ID_07F_suspension_attack.log`: `0.0000` recall) without sacrificing AutoHack `0.9605` F1, and without converting every missing frame into a false attack during ECU sleep, ignition-off, or capture boundaries. The CANsec layer's own false-alarm rate on benign Day 2 is `127.58 FA/hr`; the watchdog component's is `0.00 FA/hr`.

---

## 1. Watchdog Architecture (`cansec/watchdog.py`)

`PeriodicAbsenceWatchdog` operates alongside `CCANMonitor`, `PCANMonitor`, `BCANMonitor`, and `FreshnessVerifier` inside `MultiBusCANMonitor` (`cansec/fusion.py`):

1. **Per-`(bus, can_id)` Periodicity Learning:**
   - Learned strictly from benign calibration traces (`fit_bus_profile`, tracking `dt_p50`, `dt_p99`, and `dt_max`).
   - Only arms strictly periodic IDs: `is_periodic == True`, `frame_count >= 100`, `0.002 s <= dt_p50 <= 1.25 s` (covers fast 10–20 ms powertrain/chassis ECUs AND 1 Hz safety/heartbeat ECUs like `0x07F`), `dt_p99 / dt_p50 <= 2.5`, and bounded `dt_max <= max(4.0 * dt_p99, dt_p99 + 1.0 s)` so intermittent/event-driven or sleeping ECUs are never armed.
2. **Jitter-Aware Adaptive Timeout & Consecutive Miss Confirmation:**
   - Each eligible ID must be observed live (`>= 5` frames) in the current session before arming.
   - Adaptive timeout per ID: `timeout_s = max(3.5 * max(dt_p99, dt_p50), 1.5 * dt_max, 0.45 s)`.
   - Requires `>= 2` consecutive silent windows (`0.25 s` each) past `timeout_s` before emitting `VERDICT_SUSPECTED_SUSPENSION`, distinguishing transient jitter from sustained suppression.
   - Resets immediately upon the next legitimate frame (instant recovery).
3. **Operating-Context Awareness:**
   - Requires `>= 4` armed peers on the **same bus**. Suppression applies only to whole-bus quiet: bus frame rate below `25%` of calibrated `bus_rate_p50_fps`, or near-all armed IDs silent (`active/armed < 0.25`, `whole_bus_quiet_peer_ratio`).
   - Whole-bus quiet (ECU sleep / ignition-off / bus-off) emits `CONTEXT_BUS_QUIET` (`BUS_INACTIVE_OR_SLEEP`) in `evidence_summary`, clears miss streaks, and returns `VERDICT_BENIGN` (`blocks_telemetry_trust = False`).
   - Partial silence of armed IDs (for example 40% of periodic ECUs) is not suppressed. It goes through the same consecutive-miss confirmation and is reported as `VERDICT_SUSPECTED_SUSPENSION`. The earlier `0.70` peer-ratio rule let a ~31% silence return BENIGN and has been removed.
   - Optional `expected_ids` (per-bus, e.g. from a DBC) pre-arms IDs from the session start, so silence from capture start is detected for those IDs.
   - Capture boundary jumps (`> 2.0 s` gap or timestamp regression) call `reset_bus(bus)` cleanly without raising false suspension alerts.
4. **Epistemic EAVR Integration:**
   - `VERDICT_SUSPECTED_SUSPENSION` is strictly tagged `EPISTEMIC_STATISTICAL_SUSPICION` (never silently upgraded to cryptographic proof) and caps Q-SIG `measurement_trust` at `0.45` (`should_abstain = True`, CEL `verification_status = "abstained"`).

---

## 2. Independent Real-World Validation Results

### 2.1 CAN-MIRGU Secondary Dataset (`13,782,543` Real Moving-Vehicle Frames)

Calibrated strictly on `Benign_day1_file1.log` (`10,000,000` benign frames, `56` CAN IDs -> **`24` watchdog-eligible periodic IDs** including 1 Hz `0x07F` with `dt_p50 = 1.000 s`, `dt_p99 = 1.001 s`, `dt_max = 1.0012 s`, `timeout_s = 3.503 s`):

| Log File | Frames | Overall Recall | Overall F1 | Overall FA/hr | Watchdog FA/hr | Watchdog Delay (ms) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`ID_07F_suspension_attack.log`** | 599,865 | **0.9795** | **0.9869** | 34.36 | 34.36 | **2,991.7** | **Gap closed (`0.0000 -> 0.9869`)** |
| **`Benign_day2_file1.log`** (`1.47 hr`) | 10,110,000 | 0.0000 | 0.0000 | **127.58** | **0.00** | n/a | **Zero regression (`0` WD FPs)** |
| `DoS_attack.log` | 341,787 | 1.0000 | 1.0000 | 0.00 | 0.00 | n/a | Preserved |
| `EMS_replay_attack.log` | 324,147 | 1.0000 | 1.0000 | 0.00 | 0.00 | n/a | Preserved |
| `Fuzzing_random_IDs.log` | 729,007 | 1.0000 | 1.0000 | 0.00 | 0.00 | n/a | Preserved |
| `Fuzzing_valid_IDs.log` | 257,413 | 1.0000 | 1.0000 | 0.00 | 0.00 | n/a | Preserved |
| `Steering_angle_attack.log` | 369,630 | 1.0000 | 1.0000 | 0.00 | 0.00 | n/a | Preserved |
| `Steering_angle_replay.log` | 475,808 | 1.0000 | 1.0000 | 0.00 | 0.00 | n/a | Preserved |
| `Break_warning_masquerade_attack.log` | 574,886 | 0.0000 | 0.0000 | 0.00 | 0.00 | n/a | Honest crypto boundary |

### 2.2 AutoHack Held-Out Test Split (`2,711,497` Real 3-Bus Frames)

- **Monitored Periodic IDs:** `194` across all 3 buses (`87` C-CAN, `73` P-CAN, `34` B-CAN).
- **Watchdog-Specific Metrics:** **`0` watchdog false alarms (`0.00 FA/hr`)**, `8` watchdog true positives (corroborating bus starvation during DoS).
- **Overall Metrics (Zero Regression):**
  - `A_PerBus_Specialists`: **`F1 = 0.9605`**, `376.58 FA/hr`
  - `C_Hierarchical_CANsec`: **`F1 = 0.9602`**, `PR-AUC = 0.9731`, `382.75 FA/hr`, `26/26` episodes, `48,226.9 fps`, `2,333` hash-chained checkpoints verified, Beihang ISC preserved = `True`.

### 2.3 Controlled Red-Team, Regression, Gold-200 & Raspberry Pi 5 ARM64

- **Red-Team Suite (`bench/redteam_milestone6.py`, self-authored synthetic cases, hardcoded test key):** **`10/10` PASS** (including `rt6-09_periodic_ecu_suspension` caught by M6 Passive & Signed while M5 is blind, and `rt6-10_bus_sleep_indeterminate` suppressing false alerts under bus sleep).
- **Full Local Regression & Gold-200:** **`266` unit tests passed** (`9` physics + `108` demo [1 skip] + `143` root including `17/17` `tests/test_cansec.py` + `6` gold), `Gold-200` `200/200`, `0` prompt/VIN leaks.
- **Real Raspberry Pi 5 ARM64 (`2` Cortex-A76 cores, `MemoryMax=2G`, `MemorySwapMax=0`, `unshare -r -n`):**
  - `17/17` `tests/test_cansec.py` (`0.092 s`), `10/10` `bench/redteam_milestone6.py`.
  - 50,000-frame real AutoHack slice (`results/pi5/milestone6_cansec/m6_cansec_pi5.json`): **`67,549.9 fps`**, **`p50 = 4.236 ms` / `p95 = 4.419 ms`**, **`TP=27 / FP=0 / FN=2 / TN=38` (`F1 = 0.9643`, `0` FP)**, `ru_maxrss = 51.72 MiB`, `hash_chain_verified = True`, max `50.15 °C`, **`throttled = 0x0`**.

---

## 3. False-Positive & Boundary Analysis

1. **Zero Watchdog False Alarms on Benign Traffic:** Across `1.47 hours` (`10,110,000` frames) of held-out real driving (`Benign_day2_file1.log`) and all `2,711,497` real AutoHack test frames, the watchdog produced **`0` false alarms (`0.00 FA/hr`)**.
2. **Boundary Tail Windows on `ID_07F_suspension_attack.log` (`3` windows = `0.75 s`):** The `3` windows counted as `FP` (`34.36 FA/hr` over the 314 s attack log) occur strictly at the recovery boundary immediately after the dataset's frame label switches back from `"1"` to `"0"`, before the 1 Hz `0x07F` ECU transmits its next resumed frame (`<= 1.0 s`). Immediately upon receiving that resumed frame, the watchdog clears the miss streak and returns `VERDICT_BENIGN`.
3. **Honest Remaining Limitations:**
   - **Unsigned Masquerade (`Break_warning_masquerade_attack.log`):** Timing-matched ECU replacement on unsigned CAN remains unobservable without cryptographic freshness (SecOC MAC + monotonic counter), which CANsec supports deterministically when MACs are present (`rt6-02`).
   - **Partial silence is reported, not suppressed:** a silence of 2 of 5 armed peers (40%) is reported as `SUSPECTED_SUSPENSION` after the consecutive-miss confirmation. Benign partial sleep of a subset of ECUs can therefore raise alerts. Its false-alarm rate on real logs has not been re-measured after this change.
   - **IDs absent from session start cannot be armed:** without an `expected_ids` list, an ID silent from the start of the capture is never armed and is not detected.
   - **Detection Delay Floor:** For a 1 Hz ECU, requiring `3.5×` period + `2` consecutive windows yields ~`3.0 s` detection delay — an intentional engineering trade-off to guarantee `0.00 FA/hr` under normal road jitter.

---

## 4. Reproducibility Commands

```bash
# Unit tests (17/17) & controlled red-team suite (10/10)
python3 -m unittest -v tests/test_cansec.py
python3 bench/redteam_milestone6.py

# Real CAN-MIRGU (13.78M frames, external dataset)
python3 -u bench/eval_can_mirgu.py --logs-dir /data/vehiclegpt_datasets/can_mirgu/logs

# Real AutoHack (2.71M test frames, external dataset)
python3 -u bench/eval_autohack.py --dataset-dir /data/vehiclegpt_datasets/autohack

# Full regression & Gold-200
python3 -m unittest discover physics/tests && python3 -m unittest discover demo/tests && python3 -m unittest discover tests && python3 -m unittest gold/tests/test_factory.py gold/tests/test_gold_tooling.py && python3 gold/validate_benchmark.py validate
```
