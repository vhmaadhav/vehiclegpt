"""Typed 5-relation Signal Integrity Graph schema and query-conditioned subgraph extraction."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class RelationType(str, Enum):
    SEMANTIC = "semantic"
    PHYSICAL = "physical"
    TEMPORAL = "temporal"
    OPERATING_STATE = "operating_state"
    RELIABILITY = "reliability"


@dataclass(frozen=True)
class SignalNode:
    signal_id: str
    vss_path: str
    unit: str
    min_val: float
    max_val: float
    max_slew_per_min: float
    expected_cadence_s: int = 60
    allow_negative: bool = False
    min_active_std: float = 0.05
    operating_states: tuple[str, ...] = ("driving", "parked", "charging")


@dataclass(frozen=True)
class SignalEdge:
    src: str
    dst: str
    relation: RelationType
    invariant: str
    description: str
    weight: float = 1.0


@dataclass(frozen=True)
class QuerySubgraph:
    query_tool: str
    target_signals: tuple[str, ...]
    corroborator_signals: tuple[str, ...]
    nodes: dict[str, SignalNode]
    edges: tuple[SignalEdge, ...]

    @property
    def all_signals(self) -> tuple[str, ...]:
        seen: list[str] = []
        for s in self.target_signals + self.corroborator_signals:
            if s not in seen:
                seen.append(s)
        return tuple(seen)


class SignalGraph:
    """Typed graph of vehicle telemetry signals and their five integrity relationship families."""

    def __init__(self, nodes: list[SignalNode], edges: list[SignalEdge]):
        self.nodes: dict[str, SignalNode] = {n.signal_id: n for n in nodes}
        self.edges: tuple[SignalEdge, ...] = tuple(edges)

    def neighbors(self, signal_id: str, relations: set[RelationType] | None = None) -> list[SignalEdge]:
        out = []
        for e in self.edges:
            if e.src == signal_id or e.dst == signal_id:
                if relations is None or e.relation in relations:
                    out.append(e)
        return out

    def extract_query_subgraph(
        self,
        query_tool: str,
        target_signals: list[str] | tuple[str, ...],
        available_signals: set[str] | tuple[str, ...] | list[str] | None = None,
    ) -> QuerySubgraph:
        avail = set(available_signals) if available_signals is not None else set(self.nodes)
        targets = tuple(s for s in target_signals if s in self.nodes)

        # Causal attribution touches range + energy + driving covariates
        expanded_targets = list(targets)
        if query_tool == "explain_change":
            for cov in ("range_km", "energy_kwh_100km", "soc_pct", "speed_kmh", "battery_temp_c"):
                if cov in avail and cov not in expanded_targets:
                    expanded_targets.append(cov)
        targets = tuple(expanded_targets)

        corrob: list[str] = []
        sub_edges: list[SignalEdge] = []
        target_set = set(targets)
        for e in self.edges:
            if e.src in target_set or e.dst in target_set:
                other = e.dst if e.src in target_set else e.src
                if other in avail:
                    sub_edges.append(e)
                    if other not in target_set and other not in corrob:
                        corrob.append(other)

        sub_nodes = {
            sid: self.nodes[sid]
            for sid in (list(targets) + corrob)
            if sid in self.nodes
        }
        return QuerySubgraph(
            query_tool=query_tool,
            target_signals=targets,
            corroborator_signals=tuple(corrob),
            nodes=sub_nodes,
            edges=tuple(sub_edges),
        )


def build_default_graph() -> SignalGraph:
    """Default EV telemetry integrity graph grounded in COVESA VSS and physical invariants."""
    nodes = [
        SignalNode(
            "speed_kmh", "Vehicle.Speed", "km/h",
            min_val=0.0, max_val=260.0, max_slew_per_min=110.0,
            expected_cadence_s=60, allow_negative=False, min_active_std=0.5,
            operating_states=("driving",),
        ),
        SignalNode(
            "soc_pct", "Vehicle.Powertrain.TractionBattery.StateOfCharge.Current", "%",
            min_val=0.0, max_val=100.0, max_slew_per_min=12.0,
            expected_cadence_s=60, allow_negative=False, min_active_std=0.05,
        ),
        SignalNode(
            "battery_temp_c", "Vehicle.Powertrain.TractionBattery.Temperature", "°C",
            min_val=-30.0, max_val=85.0, max_slew_per_min=35.0,
            expected_cadence_s=60, allow_negative=True, min_active_std=0.02,
        ),
        SignalNode(
            "energy_kwh_100km", "Vehicle.Demo.Energy.ConsumptionPer100km", "kWh/100 km",
            min_val=1.0, max_val=80.0, max_slew_per_min=25.0,
            expected_cadence_s=60, allow_negative=False, min_active_std=0.05,
            operating_states=("driving",),
        ),
        SignalNode(
            "range_km", "Vehicle.Powertrain.Range", "km",
            min_val=0.0, max_val=900.0, max_slew_per_min=90.0,
            expected_cadence_s=60, allow_negative=False, min_active_std=0.2,
        ),
        SignalNode(
            "compressor_power_w", "Vehicle.Demo.Compressor.Power", "W",
            min_val=0.0, max_val=10000.0, max_slew_per_min=5000.0,
            expected_cadence_s=60, allow_negative=False, min_active_std=0.5,
        ),
        # Optional extended telemetry sensors (e.g., Renumics / KU Leuven / dual-sensor EVs)
        SignalNode(
            "gps_speed_kmh", "Vehicle.CurrentLocation.Speed", "km/h",
            min_val=0.0, max_val=260.0, max_slew_per_min=110.0,
            expected_cadence_s=60, allow_negative=False, min_active_std=0.5,
            operating_states=("driving",),
        ),
        SignalNode(
            "pack_voltage_v", "Vehicle.Powertrain.TractionBattery.CurrentVoltage", "V",
            min_val=150.0, max_val=1000.0, max_slew_per_min=120.0,
            expected_cadence_s=60, allow_negative=False, min_active_std=0.1,
        ),
        SignalNode(
            "pack_current_a", "Vehicle.Powertrain.TractionBattery.CurrentCurrent", "A",
            min_val=-700.0, max_val=1000.0, max_slew_per_min=500.0,
            expected_cadence_s=60, allow_negative=True, min_active_std=0.5,
        ),
        SignalNode(
            "pack_power_kw", "Vehicle.Powertrain.TractionBattery.CurrentPower", "kW",
            min_val=-350.0, max_val=500.0, max_slew_per_min=250.0,
            expected_cadence_s=60, allow_negative=True, min_active_std=0.1,
        ),
        SignalNode(
            "cell_voltage_spread_mv", "Vehicle.Powertrain.TractionBattery.CellVoltage.Spread", "mV",
            min_val=0.0, max_val=2500.0, max_slew_per_min=1500.0,
            expected_cadence_s=30, allow_negative=False, min_active_std=0.0,
        ),
        SignalNode(
            "ambient_temp_c", "Vehicle.Exterior.AirTemperature", "°C",
            min_val=-50.0, max_val=70.0, max_slew_per_min=10.0,
            expected_cadence_s=60, allow_negative=True, min_active_std=0.0,
        ),
    ]

    edges = [
        # 1. Semantic relationships (VSS concept pairs)
        SignalEdge("soc_pct", "range_km", RelationType.SEMANTIC, "energy_reserve_pair",
                   "State of charge and estimated remaining driving range represent stored energy reserve."),
        SignalEdge("battery_temp_c", "compressor_power_w", RelationType.SEMANTIC, "thermal_subsystem",
                   "Battery pack temperature and thermal/AC compressor belong to the thermal management loop."),
        # 2. Physical relationships (deterministic invariants)
        SignalEdge("range_km", "soc_pct", RelationType.PHYSICAL, "range_soc_proportional",
                   "Estimated range scales monotonically with battery state of charge."),
        SignalEdge("range_km", "energy_kwh_100km", RelationType.PHYSICAL, "range_energy_inverse",
                   "Usable capacity proxy (range_km * energy_kwh_100km / soc_pct) stays near pack capacity."),
        SignalEdge("speed_kmh", "energy_kwh_100km", RelationType.PHYSICAL, "aero_drag_coupling",
                   "Vehicle speed and propulsion energy consumption share synchronous trip cadence and drag coupling."),
        SignalEdge("pack_voltage_v", "pack_current_a", RelationType.PHYSICAL, "power_vi_product",
                   "Pack electrical power equals pack voltage times pack current (P = V * I / 1000)."),
        SignalEdge("pack_power_kw", "pack_voltage_v", RelationType.PHYSICAL, "power_vi_product",
                   "Pack power must match V * I within sensor tolerance."),
        # 3. Temporal relationships (cadence & alignment)
        SignalEdge("speed_kmh", "soc_pct", RelationType.TEMPORAL, "sync_trip_clock",
                   "Speed and SoC are logged on the same trip clock."),
        SignalEdge("soc_pct", "range_km", RelationType.TEMPORAL, "sync_bms_clock",
                   "BMS SoC and estimated range timestamps must remain aligned."),
        SignalEdge("speed_kmh", "battery_temp_c", RelationType.TEMPORAL, "sync_trip_clock",
                   "Speed and battery temperature share the trip logging timeline."),
        # 4. Operating-state relationships
        SignalEdge("speed_kmh", "energy_kwh_100km", RelationType.OPERATING_STATE, "driving_energy_positive",
                   "During active driving (speed > 5 km/h), energy consumption must be positive and non-frozen."),
        SignalEdge("speed_kmh", "soc_pct", RelationType.OPERATING_STATE, "driving_soc_active",
                   "Active driving over sustained intervals cannot have a frozen zero-variance SoC sensor."),
        # 5. Reliability / cross-sensor corroboration
        SignalEdge("speed_kmh", "gps_speed_kmh", RelationType.RELIABILITY, "dual_velocity_agreement",
                   "Wheel speed and GPS velocity must agree within 15% during motion."),
        SignalEdge("soc_pct", "energy_kwh_100km", RelationType.RELIABILITY, "energy_soc_consistency",
                   "SoC and energy consumption corroborate range calculations."),
    ]
    return SignalGraph(nodes, edges)


_DEFAULT_GRAPH: SignalGraph | None = None


def extract_query_subgraph(
    query_tool: str,
    target_signals: list[str] | tuple[str, ...],
    available_signals: set[str] | tuple[str, ...] | list[str] | None = None,
) -> QuerySubgraph:
    global _DEFAULT_GRAPH
    if _DEFAULT_GRAPH is None:
        _DEFAULT_GRAPH = build_default_graph()
    return _DEFAULT_GRAPH.extract_query_subgraph(query_tool, target_signals, available_signals)
