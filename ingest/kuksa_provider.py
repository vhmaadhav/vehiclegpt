"""Strictly receive-only COVESA VSS v6.1 subscription provider for VehicleGPT.

Supports:
  1. Canonical COVESA VSS v6.1 signal mapping aligned with `demo/catalogue.py`,
     resolving the VSS 6.0 `Vehicle.Powertrain.TractionBattery.Temperature` branch
     to its concrete VSS v6.1 sensor leaf `Vehicle.Powertrain.TractionBattery.Temperature.Average`
     while preserving explicit `Vehicle.Demo.*` overlay extensions and deterministic
     SI-to-VehicleGPT metric scaling (e.g., `Vehicle.Powertrain.Range` meters -> km).
  2. Offline deterministic replay of `kuksa.val.v1` JSON-line subscription frames
     (both `EntryUpdate`/`SubscribeResponse` nested protobuf-JSON shape and compact
     flat `{path, value, ts, unit}` frames) into VehicleGPT canonical samples,
     `ingest.base.Normalised` records, and `ingest.quality_flags.QualityFlag` checks.
  3. Privacy & safety hygiene at the ingest boundary:
       - Strips VIN, GPS/location, and navigation paths/metadata (`privacy_stripped`).
       - Scrubs ISO 3779 17-char VIN tokens in string metadata via `privacy.pseudonym`.
       - Rejects NaN, Inf, booleans, undeclared Kelvin-in-Celsius streams, and
         physically out-of-range values before storage.
  4. Optional live `kuksa_client.grpc` subscriber guarded cleanly behind lazy import
     so zero extra runtime dependency is forced and no live databroker daemon is
     required at runtime.

Security boundary (strictly receive-only):
  - This module contains ZERO write, actuation, setter, or transmit symbols or RPCs
    (verified by AST tests in `tests/test_kuksa_provider.py` and `scripts/verify_gsn_evidence.py`).
  - Excluding all write RPCs avoids unauthenticated write/actuation exposure when
    interfacing with external vehicle data brokers.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from demo import catalogue as cat
from demo import store as store_mod
from ingest import quality_flags as qf
from ingest import router
from ingest.base import Normalised
from privacy import pseudonym as priv_pseudo

VSS_6_1_VERSION = "6.1"
PROTOCOL_NAME = "kuksa_vss_6_1"

PRIVACY_BLOCKED_PREFIXES: tuple[str, ...] = (
    "Vehicle.VehicleIdentification",
    "Vehicle.CurrentLocation",
    "Vehicle.Cabin.Infotainment.Navigation",
)

PRIVACY_BLOCKED_META_KEYS: frozenset[str] = frozenset({
    "latitude",
    "longitude",
    "lat",
    "lon",
    "gps",
    "location",
    "altitude",
    "route",
    "heading",
    "vin",
    "vehicle_identification_number",
})

# Protobuf-JSON typed value keys emitted by kuksa.val.v1 Datapoint messages.
_DATAPOINT_NUMERIC_KEYS: tuple[str, ...] = (
    "float",
    "double",
    "int32",
    "int64",
    "uint32",
    "uint64",
)


@dataclass(frozen=True)
class VSS61SignalSpec:
    """Canonical COVESA VSS v6.1 signal definition with QUDT URI and bounds."""

    signal_id: str
    catalogue_vss_path: str
    vss_6_1_leaf_path: str
    aliases: tuple[str, ...]
    vss_type: str | None          # "sensor" | None (for project_local_extension)
    vss_datatype: str | None      # "float" | "uint32" | None
    vss_unit: str | None          # canonical VSS 6.1 unit ("km/h", "percent", "celsius", "m", ...)
    local_unit: str               # VehicleGPT display/store unit ("km/h", "%", "°C", "km", ...)
    qudt_uri: str
    scale_vss_to_local: float
    sensor_min: float             # physical lower bound in local_unit
    sensor_max: float             # physical upper bound in local_unit
    classification: str           # "canonical_vss_6_1" | "project_local_extension"
    in_demo_catalogue: bool
    vss_6_0_to_6_1_delta: str
    description: str


CATALOGUE_VSS_6_1_SPECS: tuple[VSS61SignalSpec, ...] = (
    VSS61SignalSpec(
        signal_id="speed_kmh",
        catalogue_vss_path="Vehicle.Speed",
        vss_6_1_leaf_path="Vehicle.Speed",
        aliases=("Vehicle.Speed",),
        vss_type="sensor",
        vss_datatype="float",
        vss_unit="km/h",
        local_unit="km/h",
        qudt_uri="http://qudt.org/vocab/unit/KiloM-PER-HR",
        scale_vss_to_local=1.0,
        sensor_min=0.0,
        sensor_max=320.0,
        classification="canonical_vss_6_1",
        in_demo_catalogue=True,
        vss_6_0_to_6_1_delta="unchanged_leaf_sensor",
        description="Vehicle longitudinal speed in km/h.",
    ),
    VSS61SignalSpec(
        signal_id="soc_pct",
        catalogue_vss_path="Vehicle.Powertrain.TractionBattery.StateOfCharge.Current",
        vss_6_1_leaf_path="Vehicle.Powertrain.TractionBattery.StateOfCharge.Current",
        aliases=(
            "Vehicle.Powertrain.TractionBattery.StateOfCharge.Current",
            "Vehicle.Powertrain.TractionBattery.StateOfCharge.Displayed",
        ),
        vss_type="sensor",
        vss_datatype="float",
        vss_unit="percent",
        local_unit="%",
        qudt_uri="http://qudt.org/vocab/unit/PERCENT",
        scale_vss_to_local=1.0,
        sensor_min=0.0,
        sensor_max=100.0,
        classification="canonical_vss_6_1",
        in_demo_catalogue=True,
        vss_6_0_to_6_1_delta="unchanged_leaf_sensor_with_displayed_alias",
        description="Traction battery state of charge in percent.",
    ),
    VSS61SignalSpec(
        signal_id="battery_temp_c",
        catalogue_vss_path="Vehicle.Powertrain.TractionBattery.Temperature",
        vss_6_1_leaf_path="Vehicle.Powertrain.TractionBattery.Temperature.Average",
        aliases=(
            "Vehicle.Powertrain.TractionBattery.Temperature.Average",
            "Vehicle.Powertrain.TractionBattery.Temperature",
        ),
        vss_type="sensor",
        vss_datatype="float",
        vss_unit="celsius",
        local_unit="°C",
        qudt_uri="http://qudt.org/vocab/unit/DEG_C",
        scale_vss_to_local=1.0,
        sensor_min=-40.0,
        sensor_max=120.0,
        classification="canonical_vss_6_1",
        in_demo_catalogue=True,
        vss_6_0_to_6_1_delta="upgraded_branch_to_concrete_leaf_Temperature.Average",
        description="Current average temperature of traction battery cells in degrees Celsius.",
    ),
    VSS61SignalSpec(
        signal_id="energy_kwh_100km",
        catalogue_vss_path="Vehicle.Demo.Energy.ConsumptionPer100km",
        vss_6_1_leaf_path="Vehicle.Demo.Energy.ConsumptionPer100km",
        aliases=("Vehicle.Demo.Energy.ConsumptionPer100km",),
        vss_type=None,
        vss_datatype=None,
        vss_unit=None,
        local_unit="kWh/100 km",
        qudt_uri="http://qudt.org/vocab/unit/KiloW-HR-PER-100KiloM",
        scale_vss_to_local=1.0,
        sensor_min=-50.0,
        sensor_max=150.0,
        classification="project_local_extension",
        in_demo_catalogue=True,
        vss_6_0_to_6_1_delta="retained_documented_vspec_overlay_extension",
        description="Rolling electric energy consumption per 100 km (Vehicle.Demo.* VSS overlay).",
    ),
    VSS61SignalSpec(
        signal_id="range_km",
        catalogue_vss_path="Vehicle.Powertrain.Range",
        vss_6_1_leaf_path="Vehicle.Powertrain.Range",
        aliases=("Vehicle.Powertrain.Range",),
        vss_type="sensor",
        vss_datatype="uint32",
        vss_unit="m",
        local_unit="km",
        qudt_uri="http://qudt.org/vocab/unit/KiloM",
        scale_vss_to_local=0.001,
        sensor_min=0.0,
        sensor_max=1500.0,
        classification="canonical_vss_6_1",
        in_demo_catalogue=True,
        vss_6_0_to_6_1_delta="unchanged_scaled_metric_m_to_km",
        description="Remaining estimated driving range (VSS canonical meters scaled 0.001x to km).",
    ),
    VSS61SignalSpec(
        signal_id="compressor_power_w",
        catalogue_vss_path="Vehicle.Demo.Compressor.Power",
        vss_6_1_leaf_path="Vehicle.Demo.Compressor.Power",
        aliases=("Vehicle.Demo.Compressor.Power",),
        vss_type=None,
        vss_datatype=None,
        vss_unit=None,
        local_unit="W",
        qudt_uri="http://qudt.org/vocab/unit/W",
        scale_vss_to_local=1.0,
        sensor_min=0.0,
        sensor_max=15000.0,
        classification="project_local_extension",
        in_demo_catalogue=True,
        vss_6_0_to_6_1_delta="retained_documented_vspec_overlay_extension",
        description="Electric compressor power in watts (Vehicle.Demo.* VSS overlay; not cabin HVAC).",
    ),
)

EXTENDED_VSS_6_1_SPECS: tuple[VSS61SignalSpec, ...] = (
    VSS61SignalSpec(
        signal_id="pack_voltage_v",
        catalogue_vss_path="Vehicle.Powertrain.TractionBattery.CurrentVoltage",
        vss_6_1_leaf_path="Vehicle.Powertrain.TractionBattery.CurrentVoltage",
        aliases=("Vehicle.Powertrain.TractionBattery.CurrentVoltage",),
        vss_type="sensor",
        vss_datatype="float",
        vss_unit="V",
        local_unit="V",
        qudt_uri="http://qudt.org/vocab/unit/V",
        scale_vss_to_local=1.0,
        sensor_min=150.0,
        sensor_max=950.0,
        classification="canonical_vss_6_1",
        in_demo_catalogue=False,
        vss_6_0_to_6_1_delta="extended_ev_powertrain_leaf",
        description="Traction battery pack terminal voltage in volts.",
    ),
    VSS61SignalSpec(
        signal_id="pack_current_a",
        catalogue_vss_path="Vehicle.Powertrain.TractionBattery.CurrentCurrent",
        vss_6_1_leaf_path="Vehicle.Powertrain.TractionBattery.CurrentCurrent",
        aliases=("Vehicle.Powertrain.TractionBattery.CurrentCurrent",),
        vss_type="sensor",
        vss_datatype="float",
        vss_unit="A",
        local_unit="A",
        qudt_uri="http://qudt.org/vocab/unit/A",
        scale_vss_to_local=1.0,
        sensor_min=-800.0,
        sensor_max=800.0,
        classification="canonical_vss_6_1",
        in_demo_catalogue=False,
        vss_6_0_to_6_1_delta="extended_ev_powertrain_leaf",
        description="Traction battery pack instantaneous current in amperes.",
    ),
    VSS61SignalSpec(
        signal_id="pack_power_w",
        catalogue_vss_path="Vehicle.Powertrain.TractionBattery.CurrentPower",
        vss_6_1_leaf_path="Vehicle.Powertrain.TractionBattery.CurrentPower",
        aliases=("Vehicle.Powertrain.TractionBattery.CurrentPower",),
        vss_type="sensor",
        vss_datatype="float",
        vss_unit="W",
        local_unit="W",
        qudt_uri="http://qudt.org/vocab/unit/W",
        scale_vss_to_local=1.0,
        sensor_min=-400000.0,
        sensor_max=500000.0,
        classification="canonical_vss_6_1",
        in_demo_catalogue=False,
        vss_6_0_to_6_1_delta="extended_ev_powertrain_leaf",
        description="Traction battery pack instantaneous electrical power in watts.",
    ),
    VSS61SignalSpec(
        signal_id="ambient_temp_c",
        catalogue_vss_path="Vehicle.Exterior.AirTemperature",
        vss_6_1_leaf_path="Vehicle.Exterior.AirTemperature",
        aliases=("Vehicle.Exterior.AirTemperature",),
        vss_type="sensor",
        vss_datatype="float",
        vss_unit="celsius",
        local_unit="°C",
        qudt_uri="http://qudt.org/vocab/unit/DEG_C",
        scale_vss_to_local=1.0,
        sensor_min=-50.0,
        sensor_max=75.0,
        classification="canonical_vss_6_1",
        in_demo_catalogue=False,
        vss_6_0_to_6_1_delta="extended_exterior_leaf",
        description="Exterior ambient air temperature in degrees Celsius.",
    ),
    VSS61SignalSpec(
        signal_id="tire_pressure_fl_kpa",
        catalogue_vss_path="Vehicle.Chassis.Axle.Row1.Wheel.Left.Tire.Pressure",
        vss_6_1_leaf_path="Vehicle.Chassis.Axle.Row1.Wheel.Left.Tire.Pressure",
        aliases=("Vehicle.Chassis.Axle.Row1.Wheel.Left.Tire.Pressure",),
        vss_type="sensor",
        vss_datatype="float",
        vss_unit="kPa",
        local_unit="kPa",
        qudt_uri="http://qudt.org/vocab/unit/KiloPA",
        scale_vss_to_local=1.0,
        sensor_min=0.0,
        sensor_max=600.0,
        classification="canonical_vss_6_1",
        in_demo_catalogue=False,
        vss_6_0_to_6_1_delta="extended_chassis_leaf",
        description="Front-left tire pressure in kilopascals.",
    ),
)

ALL_VSS_6_1_SPECS: tuple[VSS61SignalSpec, ...] = CATALOGUE_VSS_6_1_SPECS + EXTENDED_VSS_6_1_SPECS
SPEC_BY_SIGNAL_ID: dict[str, VSS61SignalSpec] = {s.signal_id: s for s in ALL_VSS_6_1_SPECS}
SPEC_BY_VSS_PATH: dict[str, VSS61SignalSpec] = {}
for _spec in ALL_VSS_6_1_SPECS:
    SPEC_BY_VSS_PATH[_spec.vss_6_1_leaf_path] = _spec
    for _alias in _spec.aliases:
        SPEC_BY_VSS_PATH[_alias] = _spec


@dataclass(frozen=True)
class KuksaSample:
    """Canonical received telemetry sample decoded from a VSS v6.1 frame."""

    ts: float
    signal_id: str
    vss_path: str
    value: float
    unit: str
    qudt_uri: str
    source_protocol: str
    raw_path: str
    raw_unit: str
    raw_ref: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_normalised(self) -> Normalised:
        return Normalised(
            ts=self.ts,
            source_protocol=self.source_protocol,
            name=self.vss_path,
            value=self.value,
            unit=self.unit,
            raw_ref=self.raw_ref,
        )


@dataclass
class ProviderStats:
    """Counters for receive-only frame ingestion, privacy stripping, and rejections."""

    frames_seen: int = 0
    updates_seen: int = 0
    samples_accepted: int = 0
    privacy_stripped: int = 0
    unmapped_paths: int = 0
    rejected_non_finite: int = 0
    rejected_out_of_range: int = 0
    rejected_unit_mismatch: int = 0
    rejected_malformed: int = 0
    quality_flags_raised: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def _is_privacy_blocked_path(vss_path: str) -> bool:
    for prefix in PRIVACY_BLOCKED_PREFIXES:
        if vss_path == prefix or vss_path.startswith(prefix + "."):
            return True
    return False


def _parse_timestamp(raw_ts: Any, fallback: float | None = None) -> float | None:
    if raw_ts is None:
        return fallback
    if isinstance(raw_ts, bool):
        return None
    if isinstance(raw_ts, (int, float)):
        val = float(raw_ts)
        return val if math.isfinite(val) else None
    if isinstance(raw_ts, str):
        s = raw_ts.strip()
        if not s:
            return fallback
        try:
            fval = float(s)
            return fval if math.isfinite(fval) else None
        except ValueError:
            pass
        try:
            iso = s[:-1] + "+00:00" if s.endswith("Z") else s
            parsed = dt.datetime.fromisoformat(iso)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=dt.timezone.utc)
            return parsed.timestamp()
        except ValueError:
            return None
    if isinstance(raw_ts, dict) and "seconds" in raw_ts:
        try:
            sec = float(raw_ts["seconds"])
            nanos = float(raw_ts.get("nanos", 0))
            val = sec + nanos * 1e-9
            return val if math.isfinite(val) else None
        except (TypeError, ValueError):
            return None
    return None


def _extract_numeric_value(raw_val: Any) -> tuple[bool, float | None]:
    """Extract a finite float from a flat value or kuksa.val.v1 Datapoint dict."""
    if isinstance(raw_val, dict):
        for key in _DATAPOINT_NUMERIC_KEYS:
            if key in raw_val:
                raw_val = raw_val[key]
                break
        else:
            if "value" in raw_val:
                raw_val = raw_val["value"]
            else:
                return False, None
    if isinstance(raw_val, bool):
        return False, None
    if isinstance(raw_val, (int, float)):
        fval = float(raw_val)
        return (math.isfinite(fval), fval if math.isfinite(fval) else None)
    return False, None


def _scale_for_unit(spec: VSS61SignalSpec, raw_unit: str | None) -> tuple[bool, float, str]:
    """Return `(ok, scale, note)` for converting a received unit to `spec.local_unit`."""
    if not raw_unit:
        return True, spec.scale_vss_to_local, "default_vss_6_1_scale"
    u = raw_unit.strip()
    u_low = u.lower()
    local_low = spec.local_unit.lower()
    vss_low = (spec.vss_unit or "").lower()

    if u_low == local_low:
        return True, 1.0, "local_unit_exact"
    if vss_low and u_low == vss_low:
        return True, spec.scale_vss_to_local, "vss_canonical_unit"
    if spec.local_unit == "°C" and u_low in ("celsius", "degc", "c", "°c"):
        return True, 1.0, "celsius_alias"
    if spec.local_unit == "%" and u_low in ("percent", "pct", "%"):
        return True, 1.0, "percent_alias"
    if spec.signal_id == "speed_kmh" and u_low in ("m/s", "mps"):
        return True, 3.6, "ms_to_kmh"
    if spec.signal_id == "range_km" and u_low in ("m", "meter", "meters", "metre", "metres"):
        return True, 0.001, "m_to_km"
    if spec.signal_id == "pack_power_w" and u_low == "kw":
        return True, 1000.0, "kw_to_w"
    if spec.signal_id == "compressor_power_w" and u_low == "kw":
        return True, 1000.0, "kw_to_w"
    return False, 1.0, f"incompatible_unit:{raw_unit}"


def _scrub_vin_text(text: str, device_key: bytes | None) -> str:
    if not text:
        return ""
    if device_key is not None:
        return priv_pseudo.scrub_text(text, device_key)
    return priv_pseudo.VIN_RE.sub("[VIN_REDACTED]", text)


def _extract_update_items(frame: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalise nested `kuksa.val.v1` SubscribeResponse or flat dict into entry dicts."""
    if isinstance(frame.get("updates"), list):
        items: list[dict[str, Any]] = []
        for upd in frame["updates"]:
            if not isinstance(upd, dict):
                continue
            entry = upd.get("entry") if isinstance(upd.get("entry"), dict) else upd
            if isinstance(entry, dict):
                merged = dict(entry)
                if "metadata" not in merged and isinstance(upd.get("metadata"), dict):
                    merged["metadata"] = upd["metadata"]
                items.append(merged)
        return items
    if isinstance(frame.get("entry"), dict):
        return [frame["entry"]]
    return [frame]


class KuksaVss61Provider:
    """Strictly receive-only COVESA VSS v6.1 subscription & replay provider."""

    protocol = PROTOCOL_NAME

    def __init__(
        self,
        *,
        device_key: bytes | None = None,
        max_gap_s: float = 5.0,
        stale_run_n: int = 8,
        max_clock_residual_s: float = 0.25,
    ) -> None:
        self.device_key = device_key
        self.max_gap_s = max_gap_s
        self.stale_run_n = stale_run_n
        self.max_clock_residual_s = max_clock_residual_s
        self.stats = ProviderStats()

    def reset_stats(self) -> None:
        self.stats = ProviderStats()

    def decode_frame(
        self,
        raw: bytes | str | dict[str, Any],
        *,
        rx_ts: float | None = None,
    ) -> list[KuksaSample]:
        """Decode one JSON line or dict frame into validated `KuksaSample` items."""
        self.stats.frames_seen += 1
        if isinstance(raw, bytes):
            try:
                frame = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                self.stats.rejected_malformed += 1
                return []
        elif isinstance(raw, str):
            s = raw.strip()
            if not s:
                return []
            try:
                frame = json.loads(s)
            except ValueError:
                self.stats.rejected_malformed += 1
                return []
        elif isinstance(raw, dict):
            frame = raw
        else:
            self.stats.rejected_malformed += 1
            return []

        if not isinstance(frame, dict):
            self.stats.rejected_malformed += 1
            return []

        out: list[KuksaSample] = []
        for item in _extract_update_items(frame):
            self.stats.updates_seen += 1
            sample = self._decode_entry(item, rx_ts=rx_ts)
            if sample is not None:
                out.append(sample)
        return out

    def _decode_entry(self, entry: dict[str, Any], *, rx_ts: float | None) -> KuksaSample | None:
        # Strip privacy-sensitive metadata keys anywhere on the entry or nested metadata dict.
        meta = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
        for container in (entry, meta):
            for key in container:
                if str(key).lower() in PRIVACY_BLOCKED_META_KEYS:
                    self.stats.privacy_stripped += 1

        raw_path = entry.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            self.stats.rejected_malformed += 1
            return None
        raw_path = raw_path.strip()

        # Block VIN, GPS, and Navigation VSS branches outright.
        if _is_privacy_blocked_path(raw_path):
            self.stats.privacy_stripped += 1
            return None

        spec = SPEC_BY_VSS_PATH.get(raw_path)
        if spec is None:
            self.stats.unmapped_paths += 1
            return None

        raw_val_obj = entry.get("value")
        ok_num, numeric_val = _extract_numeric_value(raw_val_obj)
        if not ok_num or numeric_val is None:
            self.stats.rejected_non_finite += 1
            return None

        # Timestamp resolution: Datapoint.timestamp -> entry.timestamp -> entry.ts -> rx_ts
        raw_ts = None
        if isinstance(raw_val_obj, dict) and "timestamp" in raw_val_obj:
            raw_ts = raw_val_obj.get("timestamp")
        elif "timestamp" in entry:
            raw_ts = entry.get("timestamp")
        elif "ts" in entry:
            raw_ts = entry.get("ts")
        stamp = _parse_timestamp(raw_ts, fallback=rx_ts)
        if stamp is None:
            self.stats.rejected_malformed += 1
            return None

        raw_unit = entry.get("unit") or meta.get("unit") or spec.vss_unit or spec.local_unit
        if not isinstance(raw_unit, str):
            self.stats.rejected_unit_mismatch += 1
            return None

        unit_ok, scale, scale_note = _scale_for_unit(spec, raw_unit)
        if not unit_ok:
            self.stats.rejected_unit_mismatch += 1
            return None

        scaled_val = round(numeric_val * scale, 6)
        if not math.isfinite(scaled_val):
            self.stats.rejected_non_finite += 1
            return None

        # Guard against undeclared Kelvin values masquerading as Celsius (220..380 K).
        if spec.local_unit == "°C" and 220.0 <= scaled_val <= 380.0:
            self.stats.rejected_unit_mismatch += 1
            return None

        if scaled_val < spec.sensor_min or scaled_val > spec.sensor_max:
            self.stats.rejected_out_of_range += 1
            return None

        ref_raw = f"vss6.1:{raw_path} raw={numeric_val} unit={raw_unit} ({scale_note})"
        if isinstance(meta.get("source"), str):
            ref_raw += f" src={meta['source']}"
        safe_ref = _scrub_vin_text(ref_raw, self.device_key)

        self.stats.samples_accepted += 1
        return KuksaSample(
            ts=stamp,
            signal_id=spec.signal_id,
            vss_path=spec.vss_6_1_leaf_path,
            value=scaled_val,
            unit=spec.local_unit,
            qudt_uri=spec.qudt_uri,
            source_protocol=self.protocol,
            raw_path=raw_path,
            raw_unit=raw_unit,
            raw_ref=safe_ref,
        )

    def evaluate_quality(self, samples: Sequence[KuksaSample]) -> list[qf.QualityFlag]:
        """Run deterministic per-signal quality checks across replayed samples."""
        by_sig: dict[str, list[dict[str, Any]]] = {}
        for s in samples:
            by_sig.setdefault(s.signal_id, []).append({"ts": s.ts, "value": s.value})
        all_flags: list[qf.QualityFlag] = []
        for sig_id, rows in by_sig.items():
            spec = SPEC_BY_SIGNAL_ID.get(sig_id)
            bounds = (spec.sensor_min, spec.sensor_max) if spec else None
            flags = qf.check_signal_quality(
                sig_id,
                rows,
                max_gap_s=self.max_gap_s,
                stale_run_n=self.stale_run_n,
                max_clock_residual_s=self.max_clock_residual_s,
                bounds=bounds,
            )
            all_flags.extend(flags)
        self.stats.quality_flags_raised += len(all_flags)
        return all_flags

    def replay_jsonl(
        self,
        lines: Iterable[str | bytes],
    ) -> tuple[list[KuksaSample], list[qf.QualityFlag], ProviderStats]:
        """Offline replay of JSON-line subscription frames (zero network, zero TX)."""
        samples: list[KuksaSample] = []
        for line in lines:
            samples.extend(self.decode_frame(line))
        flags = self.evaluate_quality(samples)
        return samples, flags, self.stats

    def replay_file(
        self,
        path: str | Path,
    ) -> tuple[list[KuksaSample], list[qf.QualityFlag], ProviderStats]:
        """Offline replay from a JSONL file on disk."""
        with Path(path).open("r", encoding="utf-8") as fh:
            return self.replay_jsonl(fh)

    def to_normalised(self, samples: Iterable[KuksaSample]) -> list[Normalised]:
        """Convert validated `KuksaSample` items into `ingest.base.Normalised` records."""
        return [s.to_normalised() for s in samples]

    def subscribe_live(
        self,
        host: str = "127.0.0.1",
        port: int = 55555,
        paths: Sequence[str] | None = None,
        *,
        max_updates: int | None = None,
    ) -> Iterator[KuksaSample]:
        """Optional guarded live read-only subscription via `kuksa_client.grpc`.

        Never forces `kuksa_client` as a runtime dependency and calls ONLY
        `subscribe_current_values` (zero write/actuation RPCs).
        """
        try:
            from kuksa_client.grpc import VSSClient  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Optional live client `kuksa_client` is not installed; "
                "use offline replay (`replay_jsonl` / `replay_file`) or install `kuksa-client`."
            ) from exc

        sub_paths = list(paths) if paths is not None else [s.vss_6_1_leaf_path for s in CATALOGUE_VSS_6_1_SPECS]
        # Filter out any privacy-blocked paths before subscribing.
        allowed_paths = [p for p in sub_paths if not _is_privacy_blocked_path(p)]
        emitted = 0
        with VSSClient(host, int(port)) as client:
            for update_map in client.subscribe_current_values(allowed_paths):
                for vss_path, datapoint in update_map.items():
                    if datapoint is None:
                        continue
                    entry = {
                        "path": vss_path,
                        "value": getattr(datapoint, "value", None),
                        "timestamp": getattr(datapoint, "timestamp", None),
                    }
                    for sample in self.decode_frame(entry):
                        yield sample
                        emitted += 1
                        if max_updates is not None and emitted >= max_updates:
                            return


def ingest_kuksa_jsonl_to_store(
    lines: Iterable[str | bytes],
    conn: sqlite3.Connection,
    provider: KuksaVss61Provider | None = None,
) -> dict[str, Any]:
    """Replay VSS v6.1 JSONL subscription frames into the local VehicleGPT SQLite store."""
    prov = provider or KuksaVss61Provider()
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='sources'").fetchone() is None:
        conn.executescript(store_mod.SCHEMA)
    router.ensure_schema(conn)
    router.register_sources(conn, [prov.protocol])

    samples, flags, stats = prov.replay_jsonl(lines)
    records = prov.to_normalised(samples)
    wstats = router.write(conn, records) if records else router.WriteStats()
    return {
        "protocol": prov.protocol,
        "signals_written": wstats.signals,
        "events_written": wstats.events,
        "quality_flags": len(flags),
        "stats": stats.to_dict(),
    }


def _unit_conformance_tag(spec: VSS61SignalSpec) -> tuple[str, str]:
    if spec.classification == "project_local_extension":
        return (
            "extension",
            "Documented Vehicle.Demo.* VSS overlay extension (outside upstream COVESA VSS 6.1 core).",
        )
    if spec.scale_vss_to_local == 1.0:
        if spec.local_unit == spec.vss_unit:
            return ("exact", "canonical unit match")
        return ("exact", f"canonical unit match ({spec.local_unit} <-> {spec.vss_unit})")
    return (
        "scaled_metric",
        f"VehicleGPT stores {spec.local_unit} ({spec.scale_vss_to_local}x VSS 6.1 canonical {spec.vss_unit})",
    )


def _run_provider_self_test() -> dict[str, Any]:
    """Deterministic offline replay verification exercising scaling, bounds, and privacy."""
    fixture_lines = [
        json.dumps({
            "updates": [
                {
                    "entry": {
                        "path": "Vehicle.Speed",
                        "value": {"float": 72.5, "timestamp": "2026-10-05T10:00:00Z"},
                        "metadata": {"unit": "km/h", "source": "VIN 1HGCM82633A004352"},
                    }
                },
                {
                    "entry": {
                        "path": "Vehicle.Powertrain.TractionBattery.StateOfCharge.Current",
                        "value": {"float": 81.4, "timestamp": "2026-10-05T10:00:00Z"},
                        "metadata": {"unit": "percent"},
                    }
                },
                {
                    "entry": {
                        "path": "Vehicle.Powertrain.TractionBattery.Temperature.Average",
                        "value": {"float": 32.8, "timestamp": "2026-10-05T10:00:00Z"},
                        "metadata": {"unit": "celsius"},
                    }
                },
                {
                    "entry": {
                        "path": "Vehicle.Powertrain.Range",
                        "value": {"uint32": 342500, "timestamp": "2026-10-05T10:00:00Z"},
                        "metadata": {"unit": "m"},
                    }
                },
            ]
        }),
        # Legacy VSS 6.0 branch alias accepted for backward compatibility:
        json.dumps({
            "path": "Vehicle.Powertrain.TractionBattery.Temperature",
            "value": 33.1,
            "ts": 1791194401.0,
            "unit": "celsius",
        }),
        # Privacy-blocked paths (VIN and GPS) MUST be stripped:
        json.dumps({
            "path": "Vehicle.VehicleIdentification.VIN",
            "value": "1HGCM82633A004352",
            "ts": 1791194401.0,
        }),
        json.dumps({
            "path": "Vehicle.CurrentLocation.Latitude",
            "value": 11.0168,
            "ts": 1791194401.0,
        }),
        # Undeclared Kelvin masquerading as Celsius MUST be rejected:
        json.dumps({
            "path": "Vehicle.Powertrain.TractionBattery.Temperature.Average",
            "value": 305.15,
            "ts": 1791194402.0,
            "unit": "celsius",
        }),
        # Non-finite (NaN) and out-of-range values MUST be rejected:
        json.dumps({
            "path": "Vehicle.Speed",
            "value": float("nan"),
            "ts": 1791194402.0,
            "unit": "km/h",
        }),
        json.dumps({
            "path": "Vehicle.Powertrain.TractionBattery.StateOfCharge.Current",
            "value": 145.0,
            "ts": 1791194402.0,
            "unit": "percent",
        }),
    ]
    prov = KuksaVss61Provider()
    samples, flags, stats = prov.replay_jsonl(fixture_lines)
    by_sig = {s.signal_id: s for s in samples}
    range_ok = abs(by_sig["range_km"].value - 342.5) < 1e-6
    vin_scrubbed = all("1HGCM82633A004352" not in s.raw_ref for s in samples)
    all_pass = (
        stats.samples_accepted == 5
        and stats.privacy_stripped == 2
        and stats.rejected_unit_mismatch == 1
        and stats.rejected_non_finite == 1
        and stats.rejected_out_of_range == 1
        and range_ok
        and vin_scrubbed
    )
    return {
        "all_pass": all_pass,
        "range_m_to_km_verified": range_ok,
        "vin_metadata_scrubbed": vin_scrubbed,
        "quality_flags_count": len(flags),
        "stats": stats.to_dict(),
    }


def generate_vss_6_1_conformance_report() -> dict[str, Any]:
    """Build deterministic COVESA VSS v6.1 conformance report from verified specs."""
    cat_ids = [s.signal_id for s in cat.SIGNALS]
    spec_ids = [s.signal_id for s in CATALOGUE_VSS_6_1_SPECS]
    catalogue_aligned = cat_ids == spec_ids

    cat_rows: list[dict[str, Any]] = []
    canonical_cat_n = 0
    canonical_cat_leaves = 0
    extension_n = 0
    for spec in CATALOGUE_VSS_6_1_SPECS:
        u_status, u_note = _unit_conformance_tag(spec)
        if spec.classification == "canonical_vss_6_1":
            canonical_cat_n += 1
            if spec.vss_type == "sensor":
                canonical_cat_leaves += 1
        else:
            extension_n += 1
        cat_rows.append({
            "signal_id": spec.signal_id,
            "catalogue_vss_path": spec.catalogue_vss_path,
            "vss_6_1_leaf_path": spec.vss_6_1_leaf_path,
            "accepted_aliases": list(spec.aliases),
            "classification": spec.classification,
            "vss_found": spec.classification == "canonical_vss_6_1",
            "vss_type": spec.vss_type,
            "vss_datatype": spec.vss_datatype,
            "vss_unit": spec.vss_unit,
            "local_unit": spec.local_unit,
            "qudt_uri": spec.qudt_uri,
            "scale_vss_to_local": spec.scale_vss_to_local,
            "sensor_bounds_local": [spec.sensor_min, spec.sensor_max],
            "unit_conformance": u_status,
            "vss_6_0_to_6_1_delta": spec.vss_6_0_to_6_1_delta,
            "note": u_note,
        })

    ext_rows: list[dict[str, Any]] = []
    ext_leaves = 0
    for spec in EXTENDED_VSS_6_1_SPECS:
        u_status, u_note = _unit_conformance_tag(spec)
        if spec.vss_type == "sensor":
            ext_leaves += 1
        ext_rows.append({
            "signal_id": spec.signal_id,
            "vss_6_1_leaf_path": spec.vss_6_1_leaf_path,
            "classification": spec.classification,
            "vss_found": True,
            "vss_type": spec.vss_type,
            "vss_datatype": spec.vss_datatype,
            "vss_unit": spec.vss_unit,
            "local_unit": spec.local_unit,
            "qudt_uri": spec.qudt_uri,
            "scale_vss_to_local": spec.scale_vss_to_local,
            "sensor_bounds_local": [spec.sensor_min, spec.sensor_max],
            "unit_conformance": u_status,
            "note": u_note,
        })

    self_test = _run_provider_self_test()
    all_resolved = catalogue_aligned and (canonical_cat_leaves == canonical_cat_n) and self_test["all_pass"]

    return {
        "schema": "vehiclegpt.vss_6_1_conformance.v1",
        "vss_version": VSS_6_1_VERSION,
        "previous_baseline": "results/v4_prod/vss_conformance_report.json",
        "provider_module": "ingest/kuksa_provider.py",
        "transport_posture": "strictly_receive_only_offline_replay_and_guarded_subscribe",
        "security_posture": (
            "Strictly receive-only provider (zero write/actuation RPCs, AST-verified). "
            "No live databroker daemon is used at runtime, avoiding external write-path CVE exposure."
        ),
        "licences": {
            "vss_core": "MPL-2.0",
            "qudt_units": "CC-BY-4.0",
        },
        "catalogue_aligned_with_demo_catalogue": catalogue_aligned,
        "total_catalogue_signals": len(CATALOGUE_VSS_6_1_SPECS),
        "canonical_vss_signals": canonical_cat_n,
        "canonical_leaf_sensors": canonical_cat_leaves,
        "project_local_extensions": extension_n,
        "extended_vss_6_1_leaf_sensors": ext_leaves,
        "total_provider_signals": len(ALL_VSS_6_1_SPECS),
        "total_canonical_leaf_sensors": canonical_cat_leaves + ext_leaves,
        "all_canonical_paths_resolved": all_resolved,
        "privacy_blocked_prefixes": list(PRIVACY_BLOCKED_PREFIXES),
        "catalogue_signals": cat_rows,
        "extended_signals": ext_rows,
        "replay_self_test": self_test,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Receive-only COVESA VSS v6.1 subscription provider CLI")
    ap.add_argument("--generate-report", type=Path, help="Write VSS v6.1 conformance report JSON to path")
    ap.add_argument("--replay", type=Path, help="Replay a kuksa.val.v1 JSONL file and print stats JSON")
    args = ap.parse_args(argv)

    if args.generate_report:
        rep = generate_vss_6_1_conformance_report()
        args.generate_report.parent.mkdir(parents=True, exist_ok=True)
        args.generate_report.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({
            "schema": rep["schema"],
            "vss_version": rep["vss_version"],
            "canonical_leaf_sensors": rep["canonical_leaf_sensors"],
            "total_provider_signals": rep["total_provider_signals"],
            "all_canonical_paths_resolved": rep["all_canonical_paths_resolved"],
            "replay_self_test_pass": rep["replay_self_test"]["all_pass"],
        }, indent=2))
        return 0 if rep["all_canonical_paths_resolved"] else 1

    if args.replay:
        prov = KuksaVss61Provider()
        samples, flags, stats = prov.replay_file(args.replay)
        print(json.dumps({
            "samples": len(samples),
            "quality_flags": len(flags),
            "stats": stats.to_dict(),
        }, indent=2))
        return 0

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
