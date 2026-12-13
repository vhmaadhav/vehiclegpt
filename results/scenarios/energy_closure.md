# Energy closure audit, range_drop_2wk

Truth: the generator's per-second battery power split, integrated per week (scenarios/engine.py `_drive_breakdown`, truth only). Tool: the physics energy model on the stored physics signals (demo/analytics.py `energy_components_for_period`). kWh per week; gap = tool - truth.

| component | week | generator truth kWh | tool (direct store) kWh | tool (replay store) kWh | gap direct | gap % |
|---|---|---:|---:|---:|---:|---:|
| motion | week1 | 25.845 | 25.428 | 25.427 | -0.418 | -1.62 |
| inertia | week1 | 21.808 | 22.087 | 22.070 | +0.279 | +1.28 |
| cold_battery | week1 | 0.000 | 0.000 | 0.000 | +0.000 | +0.00 |
| auxiliary | week1 | 8.750 | 8.733 | 8.733 | -0.017 | -0.19 |
| hvac | week1 | 7.304 | 7.287 | 7.287 | -0.017 | -0.23 |
| **total modelled** | week1 | 63.707 | 63.535 | 63.518 | -0.172 | -0.27 |
| **measured energy** | week1 | 63.707 (generator battery energy) | 63.684 (SOC drop) | 63.675 | -0.023 | -0.04 |
| distance km | week1 | 339.7 | 338.9 | 339.2 | -0.8 | -0.22 |
| motion | week2 | 130.578 | 129.776 | 129.775 | -0.802 | -0.61 |
| inertia | week2 | 23.891 | 24.563 | 24.558 | +0.672 | +2.81 |
| cold_battery | week2 | 14.856 | 14.879 | 14.878 | +0.022 | +0.15 |
| auxiliary | week2 | 8.610 | 8.593 | 8.593 | -0.017 | -0.19 |
| hvac | week2 | 32.673 | 32.604 | 32.604 | -0.069 | -0.21 |
| **total modelled** | week2 | 210.608 | 210.415 | 210.409 | -0.193 | -0.09 |
| **measured energy** | week2 | 210.608 (generator battery energy) | 210.429 (SOC drop) | 210.412 | -0.179 | -0.09 |
| distance km | week2 | 724.7 | 722.9 | 723.0 | -1.8 | -0.25 |

## Closure (modelled / measured), tool

- week1: 99.77 % (direct), 99.75 % (replay)
- week2: 99.99 % (direct), 100.00 % (replay)

## Before (earlier per-minute method, one snapshot per minute from the samples table)

| week | measured kWh (sum of per-minute consumption x speed) | truth kWh | gap % | km (per-minute) | truth km |
|---|---:|---:|---:|---:|---:|
| week1 | 60.868 | 63.707 | -4.46 | 317.2 | 339.7 |
| week2 | 212.345 | 210.608 | +0.82 | 720.6 | 724.7 |

Previous minute-based component estimates for acceleration were 10.55 kWh (week 1) and 12.33 kWh (week 2) against truth 21.81 and 23.89: a snapshot per minute cannot see accelerations inside a minute, and the cold-battery term (14.86 kWh in week 2) was missing. Both are fixed by using the emitted acceleration (5 s) and pack temperature.

## Cause check: same store built from a noise-free timeline

| week | measured vs truth % | closure % | motion gap % | inertia gap % | auxiliary gap % | HVAC gap % |
|---|---:|---:|---:|---:|---:|---:|
| week1 | +0.001 | 99.38 | -0.25 | -1.36 | -0.19 | -0.19 |
| week2 | +0.000 | 99.84 | -0.36 | +0.94 | -0.19 | -0.19 |

Reading: sensor noise moves the measured energy by 0.00 to 0.1 %; the residual component gaps (0.2 to 1.4 %) persist without noise, so they come from the sampling grid (speed and acceleration every 5 s, HVAC, SOC and pack temperature every 10 s, zero-order hold between samples, and the last sample of each trip) and not from the physics terms, which are all present in the tool model.
