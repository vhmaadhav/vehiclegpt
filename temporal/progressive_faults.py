"""Deterministic controlled progressive fault trajectories (WP4).

Generates 5 fault scenario families x 6 variants (clean, mild, moderate, severe,
sensor_corruption, missing_data) derived from real/healthy baseline telemetry:
  1. gradual_sensor_drift
  2. sudden_step_change
  3. intermittent_fault
  4. progressive_cell_imbalance
  5. thermal_degradation

All trajectories carry explicit `origin="deterministic_injection"` metadata so they
are NEVER confused with naturally observed mechanical faults.

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SCENARIO_FAMILIES = (
    "gradual_sensor_drift",
    "sudden_step_change",
    "intermittent_fault",
    "progressive_cell_imbalance",
    "thermal_degradation",
)

VARIANTS = ("clean", "mild", "moderate", "severe", "sensor_corruption", "missing_data")


@dataclass(frozen=True)
class ProgressiveTrajectory:
    trajectory_id: str
    scenario: str
    variant: str
    origin: str  # always "deterministic_injection" or "clean_baseline"
    target_signal: str
    expected_outcome: str          # NORMAL | FAULT_OR_DRIFT | SENSOR_CORRUPTION | INDETERMINATE
    fault_onset_idx: int | None
    fault_onset_ts: int | None
    series: dict[str, list[tuple[int, float]]]


def _healthy_base(n_steps: int = 40, dt_s: int = 30, t0: int = 1_769_000_000) -> dict[str, list[tuple[int, float]]]:
    ts = [t0 + i * dt_s for i in range(n_steps)]
    return {
        "speed_kmh": [(t, round(58.0 + (i % 5) * 2.5, 2)) for i, t in enumerate(ts)],
        "soc_pct": [(t, round(80.0 - i * 0.16, 3)) for i, t in enumerate(ts)],
        "battery_temp_c": [(t, round(26.0 + (i % 3) * 0.3, 2)) for i, t in enumerate(ts)],
        "pack_current_a": [(t, round(28.0 + (i % 3) * 1.5, 2)) for i, t in enumerate(ts)],
        "pack_voltage_v": [(t, round(388.0 - i * 0.08, 2)) for i, t in enumerate(ts)],
        "ambient_temp_c": [(t, round(20.0 + (i % 2) * 0.2, 2)) for i, t in enumerate(ts)],
        "compressor_power_w": [(t, round(650.0 + (i % 3) * 25.0, 1)) for i, t in enumerate(ts)],
        "cell_voltage_spread_mv": [(t, round(16.0 + (i % 3) * 2.0, 1)) for i, t in enumerate(ts)],
    }


def generate_progressive_suite(n_steps: int = 40, dt_s: int = 30, onset_idx: int = 12) -> list[ProgressiveTrajectory]:
    """Generate 30 deterministic progressive trajectories (5 scenarios x 6 variants)."""
    suite: list[ProgressiveTrajectory] = []
    severity_slopes = {"mild": 0.45, "moderate": 0.85, "severe": 1.35}
    severity_steps = {"mild": 10.0, "moderate": 18.0, "severe": 28.0}

    for scen in SCENARIO_FAMILIES:
        for var in VARIANTS:
            ser = _healthy_base(n_steps=n_steps, dt_s=dt_s)
            ts = [t for t, _ in ser["battery_temp_c"]]
            onset_ts = ts[onset_idx]
            target = "cell_voltage_spread_mv" if scen == "progressive_cell_imbalance" else "battery_temp_c"

            if var == "clean":
                suite.append(ProgressiveTrajectory(
                    trajectory_id=f"{scen}__clean", scenario=scen, variant=var,
                    origin="clean_baseline", target_signal=target, expected_outcome="NORMAL",
                    fault_onset_idx=None, fault_onset_ts=None, series=ser,
                ))
                continue

            if var == "sensor_corruption":
                # Explicit unit corruption (Kelvin) starting at onset
                ser["battery_temp_c"] = [
                    (t, round(v + 273.15, 2) if i >= onset_idx else v)
                    for i, (t, v) in enumerate(ser["battery_temp_c"])
                ]
                suite.append(ProgressiveTrajectory(
                    trajectory_id=f"{scen}__{var}", scenario=scen, variant=var,
                    origin="deterministic_injection", target_signal="battery_temp_c",
                    expected_outcome="SENSOR_CORRUPTION", fault_onset_idx=onset_idx, fault_onset_ts=onset_ts, series=ser,
                ))
                continue

            if var == "missing_data":
                # Drop >75% of target samples after onset while peers continue logging
                ser[target] = [
                    pt for i, pt in enumerate(ser[target]) if (i < onset_idx or i % 5 == 0)
                ]
                suite.append(ProgressiveTrajectory(
                    trajectory_id=f"{scen}__{var}", scenario=scen, variant=var,
                    origin="deterministic_injection", target_signal=target,
                    expected_outcome="INDETERMINATE", fault_onset_idx=onset_idx, fault_onset_ts=onset_ts, series=ser,
                ))
                continue

            # Deterministic fault variants: mild | moderate | severe
            slope = severity_slopes[var]
            step_v = severity_steps[var]
            if scen == "gradual_sensor_drift":
                ser["battery_temp_c"] = [
                    (t, round(v + (i - onset_idx + 1) * slope, 2) if i >= onset_idx else v)
                    for i, (t, v) in enumerate(ser["battery_temp_c"])
                ]
                # Uncorroborated sensor-only drift (current/compressor unchanged)
                exp_out = "FAULT_OR_DRIFT"
            elif scen == "sudden_step_change":
                ser["battery_temp_c"] = [
                    (t, round(v + step_v, 2) if i >= onset_idx else v)
                    for i, (t, v) in enumerate(ser["battery_temp_c"])
                ]
                ser["compressor_power_w"] = [
                    (t, 1800.0 if i >= onset_idx else v)
                    for i, (t, v) in enumerate(ser["compressor_power_w"])
                ]
                exp_out = "FAULT_OR_DRIFT"
            elif scen == "intermittent_fault":
                # Appears on burst intervals after onset
                burst = {0, 1, 2, 5, 6, 7, 10, 11, 12, 16, 17, 18, 22, 23, 24}
                ser["battery_temp_c"] = [
                    (t, round(v + step_v * 0.9, 2) if (i >= onset_idx and (i - onset_idx) in burst) else v)
                    for i, (t, v) in enumerate(ser["battery_temp_c"])
                ]
                exp_out = "FAULT_OR_DRIFT"
            elif scen == "progressive_cell_imbalance":
                mv_slope = {"mild": 5.5, "moderate": 10.0, "severe": 18.0}[var]
                ser["cell_voltage_spread_mv"] = [
                    (t, round(v + (i - onset_idx + 1) * mv_slope, 1) if i >= onset_idx else v)
                    for i, (t, v) in enumerate(ser["cell_voltage_spread_mv"])
                ]
                exp_out = "FAULT_OR_DRIFT"
            elif scen == "thermal_degradation":
                # Weak compressor + rising pack temp under normal electrical load
                ser["compressor_power_w"] = [(t, 180.0) for t, _ in ser["compressor_power_w"]]
                ser["battery_temp_c"] = [
                    (t, round(v + (i - onset_idx + 1) * (slope * 1.15), 2) if i >= onset_idx else v)
                    for i, (t, v) in enumerate(ser["battery_temp_c"])
                ]
                exp_out = "FAULT_OR_DRIFT"
            else:
                exp_out = "FAULT_OR_DRIFT"

            suite.append(ProgressiveTrajectory(
                trajectory_id=f"{scen}__{var}", scenario=scen, variant=var,
                origin="deterministic_injection", target_signal=target, expected_outcome=exp_out,
                fault_onset_idx=onset_idx, fault_onset_ts=onset_ts, series=ser,
            ))

    return suite
