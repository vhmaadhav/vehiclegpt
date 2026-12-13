# Scenario oracle check (replay store)

Existing demo analytics (`demo/tools.py`) run on each scenario replayed through the protocol adapters at maximum rate (`ingest/replay.py`), then reduced to the demo-store tables (`scenarios/replay_store.py`). Oracles come from the engine's internal state (`scenarios/oracles/*.json`). Tolerances are fixed in `scenarios/oracle_check.py`.

## Summary per scenario

| Scenario | PASS | FAIL | NOT COVERED |
|---|---:|---:|---:|
| range_drop_2wk | 11 | 0 | 0 |
| efficiency_drop | 3 | 0 | 0 |
| adas_disengagements_yesterday | 2 | 0 | 0 |
| battery_overheat | 6 | 0 | 0 |
| city_vs_highway | 4 | 0 | 0 |
| dtc_storm_someip_outage | 6 | 0 | 0 |
| eight_weeks | 3 | 0 | 0 |

## Checks

| Scenario | Check | Tool | Expected (oracle) | Observed | Rule | Result | Note |
|---|---|---|---|---|---|---|---|
| range_drop_2wk | total range drop (km) | explain_change | 153.208 | 153.0 | within 2 % | PASS |  |
| range_drop_2wk | largest factor | explain_change | speed_profile | speed_profile | same component as the generator's largest change | PASS |  |
| range_drop_2wk | HVAC share of change (%) | explain_change | 22.9 | 22.9 | within 10 points | PASS | same component definition as the generator's accounting (oracle energy_decomposition) |
| range_drop_2wk | cold-battery share of change (%) | explain_change | 19.9 | 19.9 | within 10 points | PASS | same component definition as the generator's accounting (oracle energy_decomposition) |
| range_drop_2wk | speed-profile (motion) share of change (%) | explain_change | 101.0 | 101.2 | within 10 points | PASS | same component definition as the generator's accounting (oracle energy_decomposition) |
| range_drop_2wk | acceleration share of change (%) | explain_change | -30.3 | -30.1 | within 10 points | PASS | same component definition as the generator's accounting (oracle energy_decomposition) |
| range_drop_2wk | auxiliary share of change (%) | explain_change | -13.5 | -13.4 | within 10 points | PASS | same component definition as the generator's accounting (oracle energy_decomposition) |
| range_drop_2wk | energy closure: unexplained share of measured change (%) | explain_change | 0.0 | -0.4 | at most 5 % | PASS | modelled components against SOC-measured energy, both weeks |
| range_drop_2wk | spurious factor: SoC difference in the cause set | explain_change | False | False | not a cause | PASS | SoC is a consequence of consumption (no charge within the week) |
| range_drop_2wk | week-1 mean range (km) | signal_daily_mean | 336.311 | 337.3 | within 5 % | PASS |  |
| range_drop_2wk | week-2 mean range (km) | signal_daily_mean | 183.103 | 182.5 | within 5 % | PASS |  |
| efficiency_drop | day of largest range drop | largest_daily_drop(range_km) | 2026-10-07 | 2026-10-07 | exact date | PASS | the range drop is the efficiency drop on the same day (see oracle) |
| efficiency_drop | size of largest range drop (km) | largest_daily_drop(range_km) | 74.994 | 74.74 | within 5 % | PASS |  |
| efficiency_drop | day of largest efficiency drop, on energy (kWh/100 km) | largest_daily_drop(energy_kwh_100km, direction=rise) | 2026-10-07 | 2026-10-07 | exact date | PASS | energy is worse when higher: direction rise; the day reached is reported |
| adas_disengagements_yesterday | disengagements yesterday (count) | find_events | 4 | 4 | exact | PASS |  |
| adas_disengagements_yesterday | disengagement times (minute) | find_events | ["2026-10-03 10:20", "2026-10-03 10:33", "2026-10-03 10:41", "2026-10-03 15:25"] | ["2026-10-03 10:20", "2026-10-03 10:33", "2026-10-03 10:41", "2026-10-03 15:25"] | exact to the minute | PASS | the tool does not return reasons; reasons are checked from the oracle only |
| battery_overheat | overheat warning time (minute) | pre_event_replay | 2026-10-01 15:36 | 2026-10-01 15:36 | exact to the minute | PASS |  |
| battery_overheat | pre-event window frames at 1 Hz | pre_event_replay | 181 | 181 | exact | PASS |  |
| battery_overheat | pack temperature at warning (C) | pre_event_replay | 55.0 | 55.2 | peak at or above 55, within 0.5 C | PASS |  |
| battery_overheat | temperature anomaly start (minute, vs 52 C DTC) | list_anomalies | 2026-10-01 15:32 | 2026-10-01 15:32 | within 1 minute | PASS |  |
| battery_overheat | coolant pump service down before the warning | pre_event_replay (chain) | 2026-10-01 15:08 | 2026-10-01 15:08 | exact to the minute | PASS | SOME/IP StopOffer of BatteryManagement, from the service records in the chain |
| battery_overheat | BMS DTC P0A80 set | list_dtcs | 2026-10-01 15:32 | 2026-10-01 15:32 | exact to the minute | PASS |  |
| city_vs_highway | city kWh/100 km | compare_modes | 18.314 | 19.09 | within 5 % | PASS | tool averages per-minute values; oracle is distance-weighted |
| city_vs_highway | highway kWh/100 km | compare_modes | 23.897 | 23.99 | within 5 % | PASS | tool averages per-minute values; oracle is distance-weighted |
| city_vs_highway | city-like trips (count) | trip_summary | 20 | 20 | exact | PASS |  |
| city_vs_highway | highway-like trips (count) | trip_summary | 20 | 20 | exact | PASS |  |
| dtc_storm_someip_outage | U-code DTCs set | list_dtcs | ["U0073", "U0100", "U0121", "U0140", "U0155", "U0415"] | ["U0073", "U0100", "U0121", "U0140", "U0155", "U0415"] | same set of codes | PASS |  |
| dtc_storm_someip_outage | active DTCs at end | list_dtcs | ["U0073", "U0100", "U0121", "U0140", "U0155", "U0415"] | ["U0073", "U0100", "U0121", "U0140", "U0155", "U0415"] | same set of codes | PASS |  |
| dtc_storm_someip_outage | QNX slog2 error burst (lines) | system_log_errors | 37 | 37 | exact | PASS |  |
| dtc_storm_someip_outage | SOME/IP ChassisControl down (start) | service_availability | 2026-10-01 09:20 | 2026-10-01 09:20 | exact to the minute | PASS |  |
| dtc_storm_someip_outage | SOME/IP BatteryManagement down (start) | service_availability | 2026-10-01 09:25 | 2026-10-01 09:25 | exact to the minute | PASS |  |
| dtc_storm_someip_outage | SOME/IP BatteryManagement outage end | service_availability | 2026-10-01 09:40 | 2026-10-01 09:40 | exact to the minute | PASS |  |
| eight_weeks | trips over 56 days | trip_summary | 168 | 168 | exact | PASS |  |
| eight_weeks | highway-like trips | trip_summary | 28 | 28 | exact | PASS | one highway run per day in days 14-41 (28 trips) |
| eight_weeks | days with data in the store | signal_daily_mean | 56 | 56 | exact | PASS |  |
