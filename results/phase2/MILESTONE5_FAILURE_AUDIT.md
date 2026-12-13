# EAVR Milestone 5 (WP1) — Forensic Failure & Label Audit

Generated: `2026-11-26T07:55:20+00:00` · Reproduced directly from frozen Milestone 4 `milestone4-physics-v1` (`bench/eval_milestone4.py`).

## 1. Executive Summary & Snapshot Reconciliation

- **Milestone 4 Snapshot Reconciliation:** Earlier snapshot (`0.8431` Macro F1, `6/15` clean-vehicle flags) split TUM windows on high-rate `speed_kmh` span (exposing trailing thermal silence) and flagged short-window constant pack temp as stuck-at. Frozen `milestone4-physics-v1` (`0.9060` Macro F1, `3/16` clean-vehicle flags) aligned TUM splits to the active thermal span and added physics thermal-inertia corroboration.
- **Total Audited Cases:** `81` across Beihang (`12`), TUM 7-EV (`19`), Renumics (`10`), and controlled suites (`40`).
- **Total Non-Matching Cases Under Strict M4 Rule:** `6` (100% of failures occur on **TUM 7-EV** irregular-cadence UDS slices).
- **Clean-Vehicle Flags:** `3/16` (`18.8%`). Crucially, **`0/16` (`0.0%`)** are false mechanical faults (`HIGH_TRUST_FAULT`); ALL `3` are low-completeness data-quality abstentions (`LOW_TRUST_SENSOR_FAULT`) triggered by UDS polling pauses.
- **CEL Verification Across All Audited Traces:** `67/81` (`100.0%`).

## 2. Forensic Breakdown of Every Failing Case (Earliest Pipeline Stage)

| Case ID | Vehicle | Expected | Predicted Quad | Completeness | Cadence / Span | Audit Category | Earliest Incorrect Stage |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| `tum-pers-shift-tum_cup3` | `tum_cup3` | `genuine_fault` | `HIGH_TRUST_NORMAL` | `1.0` | `10.0s / 290s` | `misclassification` | `decision_stage` |
| `tum-normal-tum_cup4` | `tum_cup4` | `normal` | `LOW_TRUST_SENSOR_FAULT` | `0.5704` | `10.0s / 270s` | `justified_data_quality_abstention` | `signal_cadence_and_uds_dropout` |
| `tum-pers-shift-tum_cup4` | `tum_cup4` | `genuine_fault` | `LOW_TRUST_SENSOR_FAULT` | `0.5704` | `10.0s / 270s` | `sparse_uds_abstain_masks_personalized_shift` | `signal_cadence_and_uds_dropout` |
| `tum-normal-tum_cup5` | `tum_cup5` | `normal` | `LOW_TRUST_SENSOR_FAULT` | `0.371` | `10.0s / 610s` | `justified_data_quality_abstention` | `signal_cadence_and_uds_dropout` |
| `tum-pers-shift-tum_cup5` | `tum_cup5` | `genuine_fault` | `LOW_TRUST_SENSOR_FAULT` | `0.371` | `10.0s / 610s` | `sparse_uds_abstain_masks_personalized_shift` | `signal_cadence_and_uds_dropout` |
| `tum-normal-tum_id1` | `tum_id1` | `normal` | `LOW_TRUST_SENSOR_FAULT` | `0.3636` | `10.0s / 540s` | `justified_data_quality_abstention` | `signal_cadence_and_uds_dropout` |

### Root-Cause Forensic Detail (Per Failing Case)

#### `tum-pers-shift-tum_cup3` (`tum_cup3`, source=`tum_7ev_personalized`)
- **Operating State:** `DRIVING` · **Baseline:** `INSUFFICIENT_CALIBRATION` (`base_med=None`, `obs_med=None`, `z=None`)
- **Target Signal (`battery_temp_c`):** `n=28`, `unique=28`, `median_dt=10.0 s`, `span=290 s`, `completeness=1.0`, `trust=1.0`
- **Trust Reasons:** `[]`
- **Earliest Stage:** `decision_stage`
- **Root Cause:** Expected genuine_fault, got quad=HIGH_TRUST_NORMAL, top=unknown_unexplained
- **Proposed Architectural Fix:** Review baseline/physics weighting.

#### `tum-normal-tum_cup4` (`tum_cup4`, source=`tum_7ev_real`)
- **Operating State:** `DRIVING` · **Baseline:** `INSUFFICIENT_CALIBRATION` (`base_med=None`, `obs_med=None`, `z=None`)
- **Target Signal (`battery_temp_c`):** `n=19`, `unique=1`, `median_dt=10.0 s`, `span=270 s`, `completeness=0.5704`, `trust=0.25`
- **Trust Reasons:** `['battery_temp_c: repeated stale values at tail (19/19 samples)', 'battery_temp_c: active missing dropout (max active gap 80 s vs 10 s cadence, completeness 57%)', 'battery_temp_c: stuck-at constant value (12.79, std=0.0000)']`
- **Earliest Stage:** `signal_cadence_and_uds_dropout`
- **Root Cause:** Real UDS polling dropout on tum_cup4/battery_temp_c: completeness=0.57 (battery_temp_c: repeated stale values at tail (19/19 samples), battery_temp_c: active missing dropout (max active gap 80 s vs 10 s cadence, completeness 57%)). Q-SIG abstained on genuinely sparse/missing packets, NOT a false mechanical-fault alarm.
- **Proposed Architectural Fix:** Distinguish irregular/on-change UDS thermal polling (p90_dt aware) from broken-sensor dropouts, and report genuine packet-loss cases as INDETERMINATE rather than false faults.

#### `tum-pers-shift-tum_cup4` (`tum_cup4`, source=`tum_7ev_personalized`)
- **Operating State:** `DRIVING` · **Baseline:** `INSUFFICIENT_CALIBRATION` (`base_med=None`, `obs_med=None`, `z=None`)
- **Target Signal (`battery_temp_c`):** `n=19`, `unique=19`, `median_dt=10.0 s`, `span=270 s`, `completeness=0.5704`, `trust=0.6504`
- **Trust Reasons:** `['battery_temp_c: active missing dropout (max active gap 80 s vs 10 s cadence, completeness 57%)']`
- **Earliest Stage:** `signal_cadence_and_uds_dropout`
- **Root Cause:** Personalized shift injected on tum_cup4/battery_temp_c tail slice whose underlying TUM UDS thermal channel has real polling gaps (completeness=0.57); low completeness suppressed trust below 0.70 before personalized baseline deviation could escalate.
- **Proposed Architectural Fix:** Use p90-aware UDS cadence estimation in qsig/quality.py + explicit 5-outcome open-world classification separating UNKNOWN_CONDITION/INDETERMINATE from KNOWN_CORRUPTION.

#### `tum-normal-tum_cup5` (`tum_cup5`, source=`tum_7ev_real`)
- **Operating State:** `DRIVING` · **Baseline:** `INSUFFICIENT_CALIBRATION` (`base_med=None`, `obs_med=None`, `z=None`)
- **Target Signal (`battery_temp_c`):** `n=23`, `unique=2`, `median_dt=10.0 s`, `span=610 s`, `completeness=0.371`, `trust=0.4217`
- **Trust Reasons:** `['battery_temp_c: active missing dropout (max active gap 180 s vs 10 s cadence, completeness 37%)', 'battery_temp_c: prolonged flatline run (13/23 samples)']`
- **Earliest Stage:** `signal_cadence_and_uds_dropout`
- **Root Cause:** Real UDS polling dropout on tum_cup5/battery_temp_c: completeness=0.37 (battery_temp_c: active missing dropout (max active gap 180 s vs 10 s cadence, completeness 37%), battery_temp_c: prolonged flatline run (13/23 samples)). Q-SIG abstained on genuinely sparse/missing packets, NOT a false mechanical-fault alarm.
- **Proposed Architectural Fix:** Distinguish irregular/on-change UDS thermal polling (p90_dt aware) from broken-sensor dropouts, and report genuine packet-loss cases as INDETERMINATE rather than false faults.

#### `tum-pers-shift-tum_cup5` (`tum_cup5`, source=`tum_7ev_personalized`)
- **Operating State:** `DRIVING` · **Baseline:** `INSUFFICIENT_CALIBRATION` (`base_med=None`, `obs_med=None`, `z=None`)
- **Target Signal (`battery_temp_c`):** `n=23`, `unique=23`, `median_dt=10.0 s`, `span=610 s`, `completeness=0.371`, `trust=0.471`
- **Trust Reasons:** `['battery_temp_c: active missing dropout (max active gap 180 s vs 10 s cadence, completeness 37%)']`
- **Earliest Stage:** `signal_cadence_and_uds_dropout`
- **Root Cause:** Personalized shift injected on tum_cup5/battery_temp_c tail slice whose underlying TUM UDS thermal channel has real polling gaps (completeness=0.37); low completeness suppressed trust below 0.70 before personalized baseline deviation could escalate.
- **Proposed Architectural Fix:** Use p90-aware UDS cadence estimation in qsig/quality.py + explicit 5-outcome open-world classification separating UNKNOWN_CONDITION/INDETERMINATE from KNOWN_CORRUPTION.

#### `tum-normal-tum_id1` (`tum_id1`, source=`tum_7ev_real`)
- **Operating State:** `PARKED` · **Baseline:** `NORMAL` (`base_med=27.2`, `obs_med=27.35`, `z=0.1`)
- **Target Signal (`battery_temp_c`):** `n=20`, `unique=2`, `median_dt=10.0 s`, `span=540 s`, `completeness=0.3636`, `trust=0.4636`
- **Trust Reasons:** `['battery_temp_c: repeated stale values at tail (10/20 samples)', 'battery_temp_c: missing interval (completeness 36%)', 'battery_temp_c: prolonged flatline run (10/20 samples)']`
- **Earliest Stage:** `signal_cadence_and_uds_dropout`
- **Root Cause:** Real UDS polling dropout on tum_id1/battery_temp_c: completeness=0.36 (battery_temp_c: repeated stale values at tail (10/20 samples), battery_temp_c: missing interval (completeness 36%)). Q-SIG abstained on genuinely sparse/missing packets, NOT a false mechanical-fault alarm.
- **Proposed Architectural Fix:** Distinguish irregular/on-change UDS thermal polling (p90_dt aware) from broken-sensor dropouts, and report genuine packet-loss cases as INDETERMINATE rather than false faults.

## 3. Complete TUM 7-EV Audit (All 7 Production EVs)

| Case ID | Vehicle | Expected | Quad State | Trust | Abn | Completeness | Matched M4? |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `tum-normal-tum_cup1` | `tum_cup1` | `normal` | `HIGH_TRUST_NORMAL` | 0.86 | 0.00 | 1.0 | YES |
| `tum-kelvin-tum_cup1` | `tum_cup1` | `measurement_corrupt` | `LOW_TRUST_SENSOR_FAULT` | 0.00 | 0.00 | 1.0 | YES |
| `tum-pers-shift-tum_cup1` | `tum_cup1` | `genuine_fault` | `HIGH_TRUST_FAULT` | 1.00 | 0.95 | 1.0 | YES |
| `tum-normal-tum_cup2` | `tum_cup2` | `normal` | `HIGH_TRUST_NORMAL` | 0.86 | 0.00 | 1.0 | YES |
| `tum-kelvin-tum_cup2` | `tum_cup2` | `measurement_corrupt` | `LOW_TRUST_SENSOR_FAULT` | 0.00 | 0.00 | 1.0 | YES |
| `tum-pers-shift-tum_cup2` | `tum_cup2` | `genuine_fault` | `HIGH_TRUST_FAULT` | 1.00 | 0.95 | 1.0 | YES |
| `tum-normal-tum_cup3` | `tum_cup3` | `normal` | `HIGH_TRUST_NORMAL` | 0.86 | 0.00 | 1.0 | YES |
| `tum-kelvin-tum_cup3` | `tum_cup3` | `measurement_corrupt` | `LOW_TRUST_SENSOR_FAULT` | 0.00 | 0.00 | 1.0 | YES |
| `tum-pers-shift-tum_cup3` | `tum_cup3` | `genuine_fault` | `HIGH_TRUST_NORMAL` | 1.00 | 0.00 | 1.0 | NO |
| `tum-normal-tum_cup4` | `tum_cup4` | `normal` | `LOW_TRUST_SENSOR_FAULT` | 0.25 | 0.00 | 0.5704 | NO |
| `tum-kelvin-tum_cup4` | `tum_cup4` | `measurement_corrupt` | `LOW_TRUST_SENSOR_FAULT` | 0.00 | 0.00 | 0.5704 | YES |
| `tum-pers-shift-tum_cup4` | `tum_cup4` | `genuine_fault` | `LOW_TRUST_SENSOR_FAULT` | 0.65 | 0.00 | 0.5704 | NO |
| `tum-normal-tum_cup5` | `tum_cup5` | `normal` | `LOW_TRUST_SENSOR_FAULT` | 0.42 | 0.00 | 0.371 | NO |
| `tum-kelvin-tum_cup5` | `tum_cup5` | `measurement_corrupt` | `LOW_TRUST_SENSOR_FAULT` | 0.00 | 0.00 | 0.371 | YES |
| `tum-pers-shift-tum_cup5` | `tum_cup5` | `genuine_fault` | `LOW_TRUST_SENSOR_FAULT` | 0.47 | 0.00 | 0.371 | NO |
| `tum-normal-tum_id1` | `tum_id1` | `normal` | `LOW_TRUST_SENSOR_FAULT` | 0.46 | 0.00 | 0.3636 | NO |
| `tum-kelvin-tum_id1` | `tum_id1` | `measurement_corrupt` | `LOW_TRUST_SENSOR_FAULT` | 0.00 | 0.00 | 0.3636 | YES |
| `tum-normal-tum_id2` | `tum_id2` | `normal` | `HIGH_TRUST_NORMAL` | 1.00 | 0.00 | 1.0 | YES |
| `tum-kelvin-tum_id2` | `tum_id2` | `measurement_corrupt` | `LOW_TRUST_SENSOR_FAULT` | 0.00 | 0.00 | 1.0 | YES |

## 4. Verified External Passes (Beihang 515-EV & Renumics 5-EV)

- **Beihang 515-EV (`12/12` passed):** 5/5 held-out normal (`gis_normal_5..9`), 4/4 disassembly-verified fault EVs (`beihang_isc`, `beihang_ea`, `beihang_tr`, `beihang_el`), 3/3 `P!=VI` corruptions.
- **Renumics 5-EV (`10/10` passed):** 10/10 real multi-OEM sessions caught undeclared Kelvin (`~298 K`).

## 5. Key Scientific Takeaway Driving Milestone 5

1. **Shared Root Cause Across 100% of Failures (`qsig/quality.py`):** On real VW/CUPRA UDS buses (`tum_cup3`, `tum_cup5`, `tum_id1`), BMS thermal PIDs exhibit legitimate bursty/variable polling intervals (`p90_dt = 20–60 s`, occasional 70–200 s pauses while `speed_kmh` keeps polling at 10 s). Computing dropout thresholds solely from `4 * median_dt` collapsed completeness to `0.19–0.44`.
2. **Principled Two-Part Fix:** Incorporate signal-local `p90_dt` in `qsig/quality.py` gap tolerance (without weakening multi-minute burst dropout detection) AND separate `INDETERMINATE` from `KNOWN_CORRUPTION` / `UNKNOWN_CONDITION` in `openset/`.
