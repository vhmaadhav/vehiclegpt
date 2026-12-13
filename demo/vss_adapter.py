"""COVESA VSS 6.1 + QUDT Signal Compatibility Adapter (Phase 2 WP1).

Design rules:
  1. Pins COVESA Vehicle Signal Specification (VSS) 6.1 canonical paths with
     QUDT unit URIs and physical measurement bounds.
  2. Preserves original source signal names, declared units, and raw values on
     every adapted observation — NEVER silently normalizes an invalid unit
     declaration (e.g., Kelvin 298.15 K stored in a degC-labeled column is
     preserved verbatim and flagged as `unit_declaration_mismatch`).
  3. Every dataset mapping table is explicitly versioned.

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

from dataclasses import dataclass

VSS_SCHEMA_VERSION = "6.1.0-qudt-v1"


@dataclass(frozen=True)
class UnitSpec:
    symbol: str
    qudt_uri: str
    qudt_label: str


@dataclass(frozen=True)
class VSSSignalSpec:
    canonical_id: str
    vss_path: str
    vss_version: str
    unit: UnitSpec
    sensor_min: float
    sensor_max: float
    normal_op_min: float
    normal_op_max: float
    description: str


@dataclass(frozen=True)
class SourceMapping:
    dataset: str
    mapping_version: str
    source_name: str
    canonical_id: str
    declared_source_unit: str
    expected_scale_to_canonical: float = 1.0
    expected_offset_to_canonical: float = 0.0
    notes: str = ""


@dataclass(frozen=True)
class AdaptedSeries:
    canonical_id: str
    vss_path: str
    vss_version: str
    mapping_version: str
    source_dataset: str
    source_signal: str
    declared_source_unit: str
    canonical_unit: str
    qudt_uri: str
    raw_points: tuple[tuple[int, float], ...]
    adapted_points: tuple[tuple[int, float], ...]
    unit_declaration_mismatch: bool
    unit_diagnostic: str | None


QUDT_UNITS: dict[str, UnitSpec] = {
    "degC": UnitSpec("degC", "http://qudt.org/vocab/unit/DEG_C", "Degree Celsius"),
    "K": UnitSpec("K", "http://qudt.org/vocab/unit/K", "Kelvin"),
    "%": UnitSpec("%", "http://qudt.org/vocab/unit/PERCENT", "Percent"),
    "km/h": UnitSpec("km/h", "http://qudt.org/vocab/unit/KiloM-PER-HR", "Kilometer per Hour"),
    "m/s": UnitSpec("m/s", "http://qudt.org/vocab/unit/M-PER-SEC", "Meter per Second"),
    "km": UnitSpec("km", "http://qudt.org/vocab/unit/KiloM", "Kilometer"),
    "kWh/100km": UnitSpec("kWh/100km", "http://qudt.org/vocab/unit/KiloW-HR-PER-100KiloM", "Kilowatt Hour per 100 Kilometers"),
    "W": UnitSpec("W", "http://qudt.org/vocab/unit/W", "Watt"),
    "kW": UnitSpec("kW", "http://qudt.org/vocab/unit/KiloW", "Kilowatt"),
    "V": UnitSpec("V", "http://qudt.org/vocab/unit/V", "Volt"),
    "A": UnitSpec("A", "http://qudt.org/vocab/unit/A", "Ampere"),
    "mV": UnitSpec("mV", "http://qudt.org/vocab/unit/MilliV", "Millivolt"),
}


VSS_6_1_CATALOGUE: dict[str, VSSSignalSpec] = {
    "soc_pct": VSSSignalSpec(
        canonical_id="soc_pct",
        vss_path="Vehicle.Powertrain.TractionBattery.StateOfCharge.Displayed",
        vss_version=VSS_SCHEMA_VERSION,
        unit=QUDT_UNITS["%"],
        sensor_min=0.0,
        sensor_max=100.0,
        normal_op_min=5.0,
        normal_op_max=100.0,
        description="Traction battery state of charge displayed to driver.",
    ),
    "battery_temp_c": VSSSignalSpec(
        canonical_id="battery_temp_c",
        vss_path="Vehicle.Powertrain.TractionBattery.Temperature",
        vss_version=VSS_SCHEMA_VERSION,
        unit=QUDT_UNITS["degC"],
        sensor_min=-40.0,
        sensor_max=120.0,
        normal_op_min=-15.0,
        normal_op_max=55.0,
        description="Traction battery pack temperature.",
    ),
    "speed_kmh": VSSSignalSpec(
        canonical_id="speed_kmh",
        vss_path="Vehicle.Speed",
        vss_version=VSS_SCHEMA_VERSION,
        unit=QUDT_UNITS["km/h"],
        sensor_min=0.0,
        sensor_max=260.0,
        normal_op_min=0.0,
        normal_op_max=180.0,
        description="Vehicle longitudinal speed.",
    ),
    "range_km": VSSSignalSpec(
        canonical_id="range_km",
        vss_path="Vehicle.Powertrain.Range",
        vss_version=VSS_SCHEMA_VERSION,
        unit=QUDT_UNITS["km"],
        sensor_min=0.0,
        sensor_max=1000.0,
        normal_op_min=10.0,
        normal_op_max=700.0,
        description="Remaining estimated driving range.",
    ),
    "energy_kwh_100km": VSSSignalSpec(
        canonical_id="energy_kwh_100km",
        vss_path="Vehicle.Powertrain.TractionBattery.Charging.AveragePower",
        vss_version=VSS_SCHEMA_VERSION,
        unit=QUDT_UNITS["kWh/100km"],
        sensor_min=0.0,
        sensor_max=80.0,
        normal_op_min=8.0,
        normal_op_max=35.0,
        description="Rolling electric energy consumption per 100 km.",
    ),
    "compressor_power_w": VSSSignalSpec(
        canonical_id="compressor_power_w",
        vss_path="Vehicle.Cabin.HVAC.Station.Row1.Driver.FanSpeed",
        vss_version=VSS_SCHEMA_VERSION,
        unit=QUDT_UNITS["W"],
        sensor_min=0.0,
        sensor_max=10000.0,
        normal_op_min=0.0,
        normal_op_max=5000.0,
        description="Electric HVAC compressor power draw.",
    ),
    "pack_voltage_v": VSSSignalSpec(
        canonical_id="pack_voltage_v",
        vss_path="Vehicle.Powertrain.TractionBattery.CurrentVoltage",
        vss_version=VSS_SCHEMA_VERSION,
        unit=QUDT_UNITS["V"],
        sensor_min=150.0,
        sensor_max=950.0,
        normal_op_min=250.0,
        normal_op_max=850.0,
        description="Traction battery pack terminal voltage.",
    ),
    "pack_current_a": VSSSignalSpec(
        canonical_id="pack_current_a",
        vss_path="Vehicle.Powertrain.TractionBattery.CurrentCurrent",
        vss_version=VSS_SCHEMA_VERSION,
        unit=QUDT_UNITS["A"],
        sensor_min=-800.0,
        sensor_max=800.0,
        normal_op_min=-400.0,
        normal_op_max=500.0,
        description="Traction battery pack current (+ discharge / - charge).",
    ),
    "pack_power_kw": VSSSignalSpec(
        canonical_id="pack_power_kw",
        vss_path="Vehicle.Powertrain.TractionBattery.CurrentPower",
        vss_version=VSS_SCHEMA_VERSION,
        unit=QUDT_UNITS["kW"],
        sensor_min=-400.0,
        sensor_max=500.0,
        normal_op_min=-250.0,
        normal_op_max=350.0,
        description="Traction battery pack instantaneous electrical power.",
    ),
    "cell_voltage_spread_mv": VSSSignalSpec(
        canonical_id="cell_voltage_spread_mv",
        vss_path="Vehicle.Powertrain.TractionBattery.CellVoltage.Spread",
        vss_version=VSS_SCHEMA_VERSION,
        unit=QUDT_UNITS["mV"],
        sensor_min=0.0,
        sensor_max=2000.0,
        normal_op_min=0.0,
        normal_op_max=80.0,
        description="Max-minus-min traction battery cell voltage spread.",
    ),
}


DATASET_MAPPINGS: dict[tuple[str, str], SourceMapping] = {
    # Native VehicleGPT store (synthetic / ev_diag / mach_e)
    ("vehiclegpt", "soc_pct"): SourceMapping("vehiclegpt", "vg-v1", "soc_pct", "soc_pct", "%"),
    ("vehiclegpt", "battery_temp_c"): SourceMapping("vehiclegpt", "vg-v1", "battery_temp_c", "battery_temp_c", "degC"),
    ("vehiclegpt", "speed_kmh"): SourceMapping("vehiclegpt", "vg-v1", "speed_kmh", "speed_kmh", "km/h"),
    ("vehiclegpt", "range_km"): SourceMapping("vehiclegpt", "vg-v1", "range_km", "range_km", "km"),
    ("vehiclegpt", "energy_kwh_100km"): SourceMapping("vehiclegpt", "vg-v1", "energy_kwh_100km", "energy_kwh_100km", "kWh/100km"),
    ("vehiclegpt", "compressor_power_w"): SourceMapping("vehiclegpt", "vg-v1", "compressor_power_w", "compressor_power_w", "W"),
    # Renumics Fleet Telemetry (CC-BY-SA-4.0)
    ("renumics", "Vhcl.v"): SourceMapping("renumics", "renumics-v1", "Vhcl.v", "speed_kmh", "m/s", expected_scale_to_canonical=3.6),
    ("renumics", "PT.BCU.BattHV.SOC"): SourceMapping("renumics", "renumics-v1", "PT.BCU.BattHV.SOC", "soc_pct", "%"),
    ("renumics", "PT.BattHV.Temp"): SourceMapping("renumics", "renumics-v1", "PT.BattHV.Temp", "battery_temp_c", "degC", notes="Declared degC in dim_signal_info; empirically observed at ~298.15 K."),
    ("renumics", "PT.BattHV.Volt_oc"): SourceMapping("renumics", "renumics-v1", "PT.BattHV.Volt_oc", "pack_voltage_v", "V"),
    ("renumics", "PT.BattHV.Current"): SourceMapping("renumics", "renumics-v1", "PT.BattHV.Current", "pack_current_a", "A"),
    # KU Leuven BEV Energy Dynamics (CC BY 4.0)
    ("kuleuven", "DI_uiSpeed"): SourceMapping("kuleuven", "kuleuven-v1", "DI_uiSpeed", "speed_kmh", "km/h"),
    ("kuleuven", "SOCave292"): SourceMapping("kuleuven", "kuleuven-v1", "SOCave292", "soc_pct", "%"),
    ("kuleuven", "BMSmaxPackTemperature"): SourceMapping("kuleuven", "kuleuven-v1", "BMSmaxPackTemperature", "battery_temp_c", "degC"),
    ("kuleuven", "UI_Range"): SourceMapping("kuleuven", "kuleuven-v1", "UI_Range", "range_km", "km"),
    ("kuleuven", "BattVoltage132"): SourceMapping("kuleuven", "kuleuven-v1", "BattVoltage132", "pack_voltage_v", "V"),
    ("kuleuven", "RawBattCurrent132"): SourceMapping("kuleuven", "kuleuven-v1", "RawBattCurrent132", "pack_current_a", "A"),
    # TUM Electric Vehicle UDS Dataset (CC BY 4.0)
    ("tum_uds", "speed"): SourceMapping("tum_uds", "tum-uds-v1", "speed", "speed_kmh", "km/h"),
    ("tum_uds", "soc"): SourceMapping("tum_uds", "tum-uds-v1", "soc", "soc_pct", "%"),
    ("tum_uds", "battery_temperature"): SourceMapping("tum_uds", "tum-uds-v1", "battery_temperature", "battery_temp_c", "degC"),
    ("tum_uds", "voltage"): SourceMapping("tum_uds", "tum-uds-v1", "voltage", "pack_voltage_v", "V"),
    ("tum_uds", "current"): SourceMapping("tum_uds", "tum-uds-v1", "current", "pack_current_a", "A"),
    # Beihang 515-EV Battery Fault Dataset (CC BY 4.0)
    ("beihang", "soc"): SourceMapping("beihang", "beihang-v1", "soc", "soc_pct", "%"),
    ("beihang", "max_temp"): SourceMapping("beihang", "beihang-v1", "max_temp", "battery_temp_c", "degC"),
    ("beihang", "total_voltage"): SourceMapping("beihang", "beihang-v1", "total_voltage", "pack_voltage_v", "V"),
    ("beihang", "total_current"): SourceMapping("beihang", "beihang-v1", "total_current", "pack_current_a", "A"),
    ("beihang", "cell_voltage_spread_mv"): SourceMapping("beihang", "beihang-v1", "cell_voltage_spread_mv", "cell_voltage_spread_mv", "mV"),
}


def adapt_series(
    dataset: str,
    source_signal: str,
    raw_points: list[tuple[int, float]],
    *,
    declared_unit_override: str | None = None,
) -> AdaptedSeries:
    """Adapt a raw dataset series to COVESA VSS 6.1 + QUDT without hiding invalid unit declarations.

    If declared source unit matches a legitimate deterministic conversion (e.g. m/s -> km/h),
    applies the documented scale/offset. If the resulting values violate the canonical unit's
    physical sensor bounds in a way indicative of an undeclared unit error (e.g., ~298.15 K
    declared as degC), NEVER silently subtracts 273.15 — preserves the raw values and sets
    `unit_declaration_mismatch=True`.
    """
    key = (dataset, source_signal)
    if key not in DATASET_MAPPINGS:
        raise KeyError(f"No versioned VSS 6.1 mapping for dataset={dataset!r}, signal={source_signal!r}")
    mapping = DATASET_MAPPINGS[key]
    spec = VSS_6_1_CATALOGUE[mapping.canonical_id]
    decl_unit = declared_unit_override or mapping.declared_source_unit

    raw_tuple = tuple((int(t), float(v)) for t, v in raw_points)
    # Only apply declared unit conversion when declared unit matches the mapping's expected source unit
    if decl_unit == mapping.declared_source_unit:
        adapted = tuple(
            (t, round(v * mapping.expected_scale_to_canonical + mapping.expected_offset_to_canonical, 6))
            for t, v in raw_tuple
        )
    else:
        # Unknown/unexpected unit override: never silently guess a conversion
        adapted = raw_tuple

    mismatch = False
    diag: str | None = None
    vals = [v for _, v in adapted]
    if vals:
        if decl_unit != mapping.declared_source_unit and decl_unit != spec.unit.symbol:
            mismatch = True
            diag = (
                f"declared unit {decl_unit!r} does not match expected {mapping.declared_source_unit!r} "
                f"or canonical {spec.unit.symbol!r}; raw values preserved verbatim"
            )
        elif spec.canonical_id == "battery_temp_c" and decl_unit == "degC":
            # Detect Kelvin values falsely declared as degC (220..380 K)
            kelvin_like = sum(1 for v in vals if 220.0 <= v <= 380.0)
            if kelvin_like / len(vals) >= 0.5:
                mismatch = True
                diag = (
                    f"{kelvin_like}/{len(vals)} samples sit in [220, 380] while declared as 'degC' "
                    f"(likely undeclared Kelvin); raw values preserved without silent conversion"
                )
        elif spec.canonical_id == "soc_pct" and decl_unit == "%":
            # Detect 0..1 fractional SOC falsely declared as 0..100 %
            if max(vals) <= 1.0 and max(vals) > 0.0 and len(vals) >= 5:
                mismatch = True
                diag = (
                    "values lie strictly in (0, 1] while declared as '%' "
                    "(likely undeclared fraction); raw values preserved without silent conversion"
                )

    return AdaptedSeries(
        canonical_id=spec.canonical_id,
        vss_path=spec.vss_path,
        vss_version=spec.vss_version,
        mapping_version=mapping.mapping_version,
        source_dataset=dataset,
        source_signal=source_signal,
        declared_source_unit=decl_unit,
        canonical_unit=spec.unit.symbol,
        qudt_uri=spec.unit.qudt_uri,
        raw_points=raw_tuple,
        adapted_points=adapted,
        unit_declaration_mismatch=mismatch,
        unit_diagnostic=diag,
    )
