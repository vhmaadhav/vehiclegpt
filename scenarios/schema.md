# Scenario timeline schema (neutral JSONL)

Every scenario is written as a timeline of JSON Lines, one record per line, sorted by `ts`:

```
{"ts": <float epoch seconds>, "protocol": "canfd|uds|someip|vhal|qnx|adas|camera|can", "payload": {...}}
```

- `ts` is seconds since the Unix epoch, rounded to milliseconds. The clock is UTC. Day 0 is
  2026-10-01 00:00:00Z (`1790812800`). Records are never out of order (`ts` is non-decreasing).
- `protocol` names the bus or service the record would arrive on. The adapter for that protocol turns
  the payload into its own wire format. The engine does not emit wire frames.
- `payload` is one of the shapes below. Keys are fixed; extra keys are not used.

## Payload shapes

### Signal (protocol `canfd` or `vhal`)
```
{"vss": "Vehicle.Powertrain.TractionBattery.StateOfCharge.Current", "value": 71.2, "unit": "%"}
```
`value` is a number, rounded to 3 decimals. `unit` is one of the units in the table below.

| Key | `vss` path | unit | protocol | rate |
|---|---|---|---|---|
| speed | `Vehicle.Speed` | km/h | canfd | `canfd_period_s` while driving |
| acceleration | `Vehicle.Acceleration.Longitudinal` | m/s^2 | canfd | as above |
| steering | `Vehicle.Chassis.SteeringWheel.Angle` | deg | canfd | as above |
| throttle | `Vehicle.Driver.AcceleratorPedalPosition` | % | canfd | as above |
| brake | `Vehicle.Demo.Brake.PedalPosition` | % | canfd | as above |
| state of charge | `Vehicle.Powertrain.TractionBattery.StateOfCharge.Current` | % | vhal | `vhal_period_s` while driving, `parked_period_s` parked |
| pack temperature | `Vehicle.Powertrain.TractionBattery.Temperature` | °C | vhal | as above |
| range | `Vehicle.Powertrain.Range` | km | vhal | as above |
| energy | `Vehicle.Demo.Energy.ConsumptionPer100km` | kWh/100 km | vhal | as above |
| ambient | `Vehicle.Exterior.AirTemperature` | °C | vhal | as above |
| cabin HVAC power | `Vehicle.Demo.Hvac.Power` | W | vhal | as above (0 while parked) |
| front-left tyre pressure | `Vehicle.Chassis.Axle.Row1.Wheel.Left.Tire.Pressure` | kPa | vhal | as above |

Paths that also exist in the repository catalogue (`demo/catalogue.py`) reuse the same path. The rest
are project-local `Vehicle.Demo.*` names, or standard VSS paths that were not checked against the VSS
release in use. Treat them as the scenario's names; the adapter maps them.

Driving cadence: `canfd_period_s` (sub-second values when below 1, for example `0.5` gives two
samples per second) and `vhal_period_s` (integer seconds). Parked cadence: `parked_period_s`. Each
scenario sets these in `emit:` in its YAML. Values are noisy sensor readings (see Noise); the ground
truth is never noisy.

### Event (protocols `vhal`, `adas`, `camera`, `qnx`)
```
{"event": "<TYPE>", ...fields}
```
| Event | protocol | fields |
|---|---|---|
| `ADAS_DISENGAGE` | adas | `feature` (LKA, ACC or NOA), `reason` (`driver_override`, `sensor_blocked`, `lane_lines_lost`), `speed_kmh` |
| `SENSOR_BLOCKED` | adas | `sensor` (for example `front_radar`); follows an `ADAS_DISENGAGE` with that reason |
| `lane_lines_lost` | camera | `camera` (for example `front_wide`), `confidence` (0..1); follows a `lane_lines_lost` disengagement |
| `BATTERY_OVERHEAT_WARN` | vhal | `battery_temp_c` (at the moment of the warning, 55 °C or above) |
| `CHARGE_COMPLETE` | vhal | `soc_pct` (the overnight charge target, instantaneous at 00:00 UTC) |
| `TRIP_START` | vhal | `trip_id`, `class` (`city`, `highway` or `mixed`, from the scenario template) |
| `TRIP_END` | vhal | `trip_id` |
| `slog2_error` | qnx | `level` (`ERROR`), `source` (`ipc`), `seq` (1-based index within the burst; records 50 ms apart) |

`TRIP_START` and `TRIP_END` are scenario markers. A replay may use them to label trips; the trip
class is the template's label (for example a pure-urban template is `city`), not a re-classification
from speed.

### DTC (protocol `uds`)
```
{"dtc": "P0A80",
 "status": {"testFailed": true, "confirmedDTC": true, "pendingDTC": false},
 "freeze_frame": {"speed_kmh": 3.6, "battery_temp_c": 16.19, "soc_pct": 87.95, "ambient_c": 10.5}}
```
A DTC is emitted once, at the moment it is set. Codes used: `P0A80` (BMS, pack over-temperature, set
at 52 °C held for 30 s), `C0750` (illustrative tyre-pressure-low code; set below 2.0 bar), and U-codes
for lost communication (`U0100`, `U0121`, `U0140`, `U0155`, `U0073`, `U0415`). The DTC codes are
the scenario's choice and are not checked against an OEM catalogue. `freeze_frame` values are the
engine's values at the moment of the DTC, with sensor noise.

### SOME/IP availability (protocol `someip`)
```
{"service": "BatteryManagement", "state": "down", "cause": "StopOffer"}
{"service": "BatteryManagement", "state": "up"}
```
`state` is `up` or `down`. `cause` is present on `down` records (`StopOffer` is the only cause used).
Services used: `BatteryManagement` (the coolant-pump service: when it is down, the pump is off) and
`ChassisControl`.

### Camera and ADAS detail
`lane_lines_lost` (camera) and `ADAS_DISENGAGE` (adas) share the same timestamp (to within 0.2 s).

### Adapter field coverage (ingest replay)

`scenarios/to_ingest.py` carries every key above to an adapter field; a converted run reports
zero unmapped keys. Where the schema's protocol column differs from the wire, the converter's
docstring gives the reason: state of charge and pack temperature share one BMS_Status frame;
energy consumption and HVAC power share a BMS_Energy frame; acceleration, steering and the two
pedals share a VCU_Dynamics frame (ingest/dbc/bms_fd.dbc). Range, ambient and tyre pressure are
VHAL properties (ingest/vhal.py gives each ID and its confidence). The three scenario markers
(TRIP_START, TRIP_END, BATTERY_OVERHEAT_WARN, CHARGE_COMPLETE) travel as project-local VHAL
vendor properties, because VHAL has no event type for them. ChassisControl is SOME/IP service
0x4020 (a project-local assignment). Freeze frames carry speed and ambient as well as temperature
and state of charge.

## Noise and truth

The emitted values are noisy: Gaussian per sample, with standard deviations speed 0.2 km/h, SoC
0.03 %, pack temperature 0.15 °C, range 0.4 km, energy 0.2 kWh/100 km, ambient 0.2 °C, HVAC 20 W,
tyre pressure 2 kPa. The ground truth in `scenarios/out/<name>.truth.json` and in the oracles is
noise-free and comes from the engine's internal state.

## Scenario files

- `scenarios/yaml/<name>.yaml`: the scenario (seed, days, emit cadence, trip templates, daily phases,
  faults). Read by `scenarios/engine.py`.
- `scenarios/out/<name>.jsonl`: the timeline (generated; not committed).
- `scenarios/out/<name>.truth.json`: the noise-free ground truth from the engine (generated).
- `scenarios/oracles/<name>.json`: the ground-truth answers for the case-study questions, derived from the
  truth by `scenarios/make_oracles.py`.
- `scenarios/out/store_<name>.sqlite`: the timeline loaded into the demo-store schema by
  `scenarios/load_direct.py` (generated).

Scenarios: `range_drop_2wk`, `efficiency_drop`, `adas_disengagements_yesterday`, `battery_overheat`,
`city_vs_highway`, `dtc_storm_someip_outage`, `eight_weeks`.

Timeline start: 2026-10-01 00:00:00Z. The overnight charge at 00:00 UTC resets state of charge to the
scenario's `charge_to_pct` (default 90 %). This is instantaneous; there are no charging sessions.

## Engine YAML keys

```yaml
name: <string>           # scenario name, also the file name
seed: <int>              # every random draw is seeded from this (per day, per trip, per noise stream)
days: <int>              # scenario length in days from 2026-10-01
vehicle: {...}           # optional overrides of VEHICLE_DEFAULTS in engine.py
emit: {canfd_period_s, vhal_period_s, parked_period_s}
templates: {name: {start: "HH:MM", segments: [{profile: urban|highway|climb, minutes, cruise_kmh, grade_pct}]}}
phases: [{days: [lo, hi], ambient_c: [lo, hi], hvac_kw: [lo, hi], headwind_ms: [lo, hi], trips: [template, ...]}]
faults: [{type: tyre_leak|coolant_pump_outage|coolant_pump_restore|someip_stopoffer|comms_loss|adas_disengage, day, time, ...}]
```

Phases must cover every day exactly once. A range is sampled uniformly per day; a single number is used
as is.

## Ingest replay format

`scenarios/to_ingest.py` converts a neutral timeline into the adapter format of
`vsl-wt-ingest/ingest/replay.py` (`{"ts": seconds from start, "protocol": "can_fd|uds|someip|vhal|qnx|adas|camera", "payload": {...}}`).
The neutral file stays the source of truth. The converter's docstring lists every mapping and
approximation, and its report lists every neutral key that has no adapter field. Those keys are
kept only in `load_direct` and the neutral timeline.
