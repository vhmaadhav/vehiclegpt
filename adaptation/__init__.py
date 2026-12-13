"""VehicleGPT EAVR-Adapt Cross-Vehicle Generalisation & Persistent Adaptive Baselines."""
from __future__ import annotations

from .hierarchical import (
    ACTION_FREEZE,
    ACTION_QUARANTINE,
    ACTION_UPDATE,
    CALIBRATION_CALIBRATED,
    CALIBRATION_COLD_START,
    CALIBRATION_PROVISIONAL,
    CALIBRATION_SUSPENDED,
    STRATEGIES,
    AdaptiveUpdateDecision,
    ConformalCalibrationResult,
    ConformalCalibrator,
    GlobalFleetPrior,
    HierarchicalBaselineEstimate,
    HierarchicalBaselineManager,
    RobustEnvelopeStats,
    compute_robust_envelope,
)
from .persistence import BaselinePersistenceError, PersistentBaselineStore

__all__ = [
    "ACTION_UPDATE",
    "ACTION_FREEZE",
    "ACTION_QUARANTINE",
    "CALIBRATION_COLD_START",
    "CALIBRATION_PROVISIONAL",
    "CALIBRATION_CALIBRATED",
    "CALIBRATION_SUSPENDED",
    "STRATEGIES",
    "RobustEnvelopeStats",
    "GlobalFleetPrior",
    "ConformalCalibrationResult",
    "ConformalCalibrator",
    "AdaptiveUpdateDecision",
    "HierarchicalBaselineEstimate",
    "HierarchicalBaselineManager",
    "BaselinePersistenceError",
    "PersistentBaselineStore",
    "compute_robust_envelope",
]
