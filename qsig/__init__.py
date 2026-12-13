"""Q-SIG: Query-Conditioned Signal Integrity Graph (pure Python stdlib)."""
from .graph import (
    QuerySubgraph,
    RelationType,
    SignalEdge,
    SignalGraph,
    SignalNode,
    build_default_graph,
    extract_query_subgraph,
)
from .quality import (
    QueryIntegrityReport,
    SignalQuality,
    assess_query_integrity,
    compute_signal_quality,
    load_window_series,
)
from .faults import (
    FAULT_GEN_VERSION,
    FAULT_TYPES,
    FaultSpec,
    inject_fault,
)
from .baselines import (
    BASELINE_METHODS,
    BaselineDecision,
    evaluate_method,
)
from .dual_axis import (
    DUAL_AXIS_VERSION,
    HIGH_TRUST_FAULT,
    HIGH_TRUST_NORMAL,
    LOW_TRUST_INVESTIGATE,
    LOW_TRUST_SENSOR_FAULT,
    DualAxisReport,
    DualAxisSignalAssessment,
    OperatingStateEstimate,
    assess_dual_axis,
    compute_vehicle_abnormality,
    infer_operating_state,
)

__all__ = [
    "RelationType",
    "SignalNode",
    "SignalEdge",
    "SignalGraph",
    "QuerySubgraph",
    "build_default_graph",
    "extract_query_subgraph",
    "SignalQuality",
    "QueryIntegrityReport",
    "compute_signal_quality",
    "assess_query_integrity",
    "load_window_series",
    "FAULT_GEN_VERSION",
    "FAULT_TYPES",
    "FaultSpec",
    "inject_fault",
    "BASELINE_METHODS",
    "BaselineDecision",
    "evaluate_method",
    "DUAL_AXIS_VERSION",
    "HIGH_TRUST_NORMAL",
    "HIGH_TRUST_FAULT",
    "LOW_TRUST_SENSOR_FAULT",
    "LOW_TRUST_INVESTIGATE",
    "OperatingStateEstimate",
    "DualAxisSignalAssessment",
    "DualAxisReport",
    "infer_operating_state",
    "compute_vehicle_abnormality",
    "assess_dual_axis",
]
