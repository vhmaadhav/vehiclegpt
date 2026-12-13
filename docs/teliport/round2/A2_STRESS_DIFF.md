# A2 stress diffs: classification of the 13 exact-value changes

Scope: `bench/eval_stress.py` scores a row correct only when status, family, args and the full
`envelope.value` equal the gold in `data/stress_100.jsonl`. Gold was built from the old code. The
gold file was not regenerated. Old values come from that gold; new values are the current code
run with the same args on the same store (seed 42).

Classes:
- (a) old gold was wrong: it encoded the range fallback or the fleet-wide fit that the A2 defects remove.
- (b) format or rounding only: the value is equivalent.
- (c) real regression: none found.

| Row | Signal / window | Old gold | New output | Class | Reason |
|---|---|---|---|---|---|
| 049 | range_km, 10-08 to 10-11 (window 10-08 to 10-15) | trip_count_total 84; unexplained 2.5; hvac -15.5 km | trip_count_total 24; unexplained 3.1; hvac -16.0 km | (a) | Old fit used every trip in the store (fleet-wide, defect 2). New fit uses the trips in the two periods. Coefficients change with it. |
| 051 | range_km, 10-01 to 10-14 | unexplained -1.7 | unexplained -1.6 | (b) | Residual now comes from the rounded terms. Factor values unchanged. |
| 052 | energy_kwh_100km, 10-01 to 10-14 | cold_deg -30.2 km (range units); unexplained -1.7; counterfactuals in km | cold_deg +2.3 kWh/100 km; unexplained 0.0; no counterfactuals | (a) | Old gold explained an energy question with range attribution (the defect 1 fallback). New output is in energy units. |
| 053 | range_km, 10-01 to 10-14 | unexplained -1.7 | unexplained -1.6 | (b) | Same as 051. |
| 054 | range_km, 10-05 to 10-25 | trip_count_total 84; cold_deg -31.1 km; hvac -29.6 km | trip_count_total 63; cold_deg -32.3 km; hvac -29.0 km | (a) | Fleet-wide fit replaced by a fit on the period trips. Unexplained is unchanged at -2.4. |
| 055 | range_km, 10-01 to 10-21 | unexplained -15.7; drift_days 10.0 km | identical values | (b) | Only added period evidence keys and factor keys (`delta`, `delta_energy`). |
| 056 | energy_kwh_100km, 10-01 to 10-21 | drift_days -10.0 km; soc_shift -2.5 km; unexplained -15.7 | drift_days +0.5 kWh/100 km; no soc term; unexplained 0.0 | (a) | Old gold was range attribution for an energy question. New output is in energy units. |
| 062 to 066 | list_anomalies, several windows | items with `detector_kind`, metric, times | same items plus `category` | (b) | Category label and two new keys (`anomaly_events`, `drift_trends`). Items match when `category` is dropped. Count is anomaly events only. |
| 098 | list_anomalies, 10-01 to 10-02 | items: none | items: none, plus two new empty keys | (b) | Added keys only. |

Summary (corrected by the independent check below; the first count was wrong): 4 rows (a), 9 rows (b), 0 rows (c). Status, family and args are identical on all 100 rows.
The answerable score stays 77/80 and refusals stay 20/20.

Watch item (not a regression): the refit on period trips uses about 24 trips for 049, with six
coefficients. The fit statistic R² is then high by construction. The attribution is still correct for
the periods it describes.


## Independent verification (2026-11-27)

Scripts: `bench/stress_verify/truth.py` (ground truth from the raw samples; imports nothing from demo/ or
the analytics module), `bench/stress_verify/product_dump.py` (what the product answers),
`bench/stress_verify/compare.py` (old gold and new output against the truth). Outputs:
`truth.json`, `product.json`, `verdicts.json`.

Method. Samples (1 minute for EV-diag and synthetic, 1 Hz CSV for Mach-E) are split into trips at gaps
over 300 s. Trip means, speed std and SoC come from the samples. Ambient temperature and HVAC power are
not in the samples; they are read from the trips table as recorded (limit). The period split follows the
rule in `decompose_range_change`: a window of 4 or more days splits at the middle day. The fit is OLS on
the trips in the two periods only, with the model `energy ~ 1 + cold_deg + hvac_kw + speed_excess +
speed_std_kmh + drift_days` (drift from day 10 when cold and HVAC are present, else day 7). Factors are
the coefficient times the covariate change, scaled to km of range for range targets. Unexplained is the
total minus the factor sum.

Result per row (verified value = raw recomputation; "old" = gold in `data/stress_100.jsonl`; "new" =
product output):

| Row | Verified value | Old gold | Old wrong? | New output | New right? |
|---|---|---|---|---|---|
| 049 | 24 trips (12/12); range -30.35 km; hvac -16.0, cold -6.1, drift -3.5, soc -4.4 km; unexplained 3.16 (3.1 on the rounded terms) | 84 trips; hvac -15.5; unexplained 2.5 (fleet-wide fit) | yes | 24 trips; hvac -16.0; unexplained 3.1 | yes |
| 051 | 84 trips (42/42); range -112.95 km; cold -30.2, hvac -29.9, soc -30.2; unexplained -1.66 (-1.6 on rounded terms) | unexplained -1.7 | no (display rounding) | unexplained -1.6 | yes (display rounding) |
| 052 | energy +6.25 kWh/100 km; cold +2.3, hvac +2.3, speed +0.7, std +0.2, drift +0.8; unexplained 0.00 | range units (cold -30.2 km), unexplained -1.7 | yes (energy question answered in range) | energy units, unexplained 0.0 | yes |
| 053 | same as 051 | same as 051 | no | same as 051 | yes |
| 054 | 63 trips (30/33); range -114.22 km; cold -32.3, hvac -29.0, soc -31.1; unexplained -2.50 (-2.4 rounded) | 84 trips; cold -31.1 | yes | 63 trips; cold -32.3 | yes |
| 055 | 52 trips (25/27); range -26.52 km; drift -10.0, soc -2.5, speed +1.6; unexplained -15.70 | unexplained -15.7 | no | unexplained -15.7 | yes |
| 056 | energy +0.38 kWh/100 km; drift +0.46, speed -0.07; unexplained 0.00 | range units (drift -10.0 km) | yes | energy units, drift +0.5 | yes |
| 062 | 3 hysteresis, 1 CUSUM (10-11 to 10-28) | same | no | same | yes |
| 063 | 2 hysteresis (10-14, 10-23), 1 CUSUM (window 10-10 to 10-28) | same | no | same | yes |
| 064 | as 062 | same | no | same | yes |
| 065 | synthetic: 3 hysteresis (10-05, 10-13, 10-19), 1 CUSUM (10-10 to 10-21) | same | no | same | yes |
| 066 | as 062 | same | no | same | yes |
| 098 | Mach-E 10-01 to 10-02: no items (both sources cover 61 s; partial) | same | no | same | yes |

Totals: the old gold was wrong on 4 rows (049, 052, 054, 056). The new output was wrong on 0 rows. No fix
was needed, so no test was added for this item.

Two differences are below the displayed precision and are not regressions:
- The CUSUM peak on the EV-diag energy drift (rows 062-064, 066) is 181.5 in both gold and new output.
  The raw recomputation gives 181.66 and the trips-table recomputation gives 181.46, which is exactly
  what the product stores. The difference is 0.2 sigma from the 3 dp rounding of stored trip means. Start,
  end and detection times match exactly.
- Coefficients from the product match the trips-table refit to 4 dp. The raw-sample refit differs by at
  most 2.4e-4 (intercept). Both are inside the rounding of the stored trip means.

Cross-check: the product output equals the trips-table recomputation on all 13 rows, with zero differences.
