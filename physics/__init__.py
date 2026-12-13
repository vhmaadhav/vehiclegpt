"""VehicleGPT EAVR Physics Consistency Engine & Vehicle-Specific Healthy Baselines."""
from __future__ import annotations

from .applicability import (
    STATUS_ABNORMAL_VEHICLE_STATE,
    STATUS_CONSISTENT,
    STATUS_INCONSISTENT_MEASUREMENT,
    STATUS_INDETERMINATE,
    AlignedWindow,
    UnitCheckResult,
    align_signals,
    estimate_signal_cadence_s,
    validate_signal_units,
)
from .invariants import (
    PHYSICS_VERSION,
    PhysicsResidual,
    check_cell_temperature_spread,
    check_cell_voltage_imbalance,
    check_electrical_power_consistency,
    check_pack_cell_voltage_consistency,
    check_soc_current_consistency,
    check_speed_distance_consistency,
    check_thermal_load_consistency,
)
from .baselines import (
    BASELINE_SCHEMA_VERSION,
    BaselineAssessment,
    BaselineUpdateResult,
    OperatingEnvelope,
    VehicleBaselineStore,
)
from .residuals import PhysicsConsistencyReport, evaluate_physics_consistency

__all__ = [
    "PHYSICS_VERSION",
    "BASELINE_SCHEMA_VERSION",
    "STATUS_CONSISTENT",
    "STATUS_INCONSISTENT_MEASUREMENT",
    "STATUS_ABNORMAL_VEHICLE_STATE",
    "STATUS_INDETERMINATE",
    "AlignedWindow",
    "UnitCheckResult",
    "PhysicsResidual",
    "PhysicsConsistencyReport",
    "OperatingEnvelope",
    "BaselineUpdateResult",
    "BaselineAssessment",
    "VehicleBaselineStore",
    "align_signals",
    "estimate_signal_cadence_s",
    "validate_signal_units",
    "check_electrical_power_consistency",
    "check_soc_current_consistency",
    "check_pack_cell_voltage_consistency",
    "check_cell_voltage_imbalance",
    "check_cell_temperature_spread",
    "check_thermal_load_consistency",
    "check_speed_distance_consistency",
    "evaluate_physics_consistency",
]
