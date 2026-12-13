#!/usr/bin/env python3
"""Official COVESA VSS 6.0 Conformance Validator for `demo.catalogue.SIGNALS`.

Validates VehicleGPT's canonical VSS paths against Eclipse Kuksa Databroker's
official `vss_release_6.0.json` tree (commit 4394018f018fe7d8ac7569d1a91596f1579501ec;
VSS spec MPL-2.0, Kuksa repo Apache-2.0) and records exact ontology conformance,
unit scaling notes, and `Vehicle.Demo.*` project-local extensions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo import catalogue as cat  # noqa: E402

KUKSA_COMMIT = "4394018f018fe7d8ac7569d1a91596f1579501ec"
DEFAULT_VSS_JSON = Path("/tmp/vss_upstream/data/vss-core/vss_release_6.0.json")

# Pinned VSS 6.0 snapshot (extracted directly from Eclipse Kuksa `vss_release_6.0.json`)
# so deterministic offline unit tests work even when `/tmp/vss_upstream` is absent.
PINNED_VSS_6_0: dict[str, dict[str, Any]] = {
    "Vehicle.Speed": {
        "type": "sensor",
        "datatype": "float",
        "unit": "km/h",
        "description": "Vehicle speed.",
    },
    "Vehicle.Powertrain.TractionBattery.StateOfCharge.Current": {
        "type": "sensor",
        "datatype": "float",
        "unit": "percent",
        "description": (
            "Physical state of charge of the high voltage battery, relative to net capacity. "
            "This is not necessarily the state of charge being displayed to the customer."
        ),
    },
    "Vehicle.Powertrain.TractionBattery.Temperature": {
        "type": "branch",
        "description": "Temperature Information for the battery pack.",
    },
    "Vehicle.Powertrain.TractionBattery.Temperature.Average": {
        "type": "sensor",
        "datatype": "float",
        "unit": "celsius",
        "description": "Current average temperature of the battery cells.",
    },
    "Vehicle.Powertrain.Range": {
        "type": "sensor",
        "datatype": "uint32",
        "unit": "m",
        "description": "Remaining range in meters using all energy sources available in the vehicle.",
    },
}


def lookup_vss_tree(tree: dict[str, Any], dotted_path: str) -> dict[str, Any] | None:
    cur: dict[str, Any] = tree
    for part in dotted_path.split("."):
        if part == "Vehicle" and "Vehicle" in cur:
            cur = cur["Vehicle"]
        elif "children" in cur and part in cur["children"]:
            cur = cur["children"][part]
        else:
            return None
    return {k: cur.get(k) for k in ("type", "datatype", "unit", "description") if k in cur}


def _unit_status(local_unit: str, vss_unit: str | None) -> tuple[str, str]:
    if vss_unit is None:
        return ("branch_no_unit", "VSS node is a branch; leaf child carries the canonical unit")
    norm = {(local_unit, vss_unit)}
    if (local_unit == "km/h" and vss_unit == "km/h") or (local_unit == "%" and vss_unit == "percent"):
        return ("exact", "canonical unit match")
    if local_unit == "°C" and vss_unit == "celsius":
        return ("exact", "canonical unit match (°C <-> celsius)")
    if local_unit == "km" and vss_unit == "m":
        return ("scaled_metric", "VehicleGPT stores km (0.001x VSS canonical meters)")
    return ("mismatch", f"local unit {local_unit!r} != VSS {vss_unit!r}")


def validate_catalogue(vss_json_path: Path | None = None) -> dict[str, Any]:
    tree: dict[str, Any] | None = None
    source_mode = "pinned_snapshot"
    if vss_json_path and vss_json_path.exists():
        tree = json.loads(vss_json_path.read_text(encoding="utf-8"))
        source_mode = str(vss_json_path)

    rows: list[dict[str, Any]] = []
    canonical_n = 0
    canonical_found = 0
    exact_leaf_n = 0
    extension_n = 0

    for sig in cat.SIGNALS:
        is_ext = sig.vss_path.startswith("Vehicle.Demo.")
        if is_ext:
            extension_n += 1
            rows.append({
                "signal_id": sig.signal_id,
                "vss_path": sig.vss_path,
                "local_unit": sig.unit,
                "classification": "project_local_extension",
                "vss_found": False,
                "vss_type": None,
                "vss_unit": None,
                "unit_conformance": "extension",
                "note": "Documented Vehicle.Demo.* extension (outside upstream COVESA VSS 6.0 core).",
            })
            continue

        canonical_n += 1
        node = lookup_vss_tree(tree, sig.vss_path) if tree is not None else PINNED_VSS_6_0.get(sig.vss_path)
        found = node is not None
        if found:
            canonical_found += 1
        vtype = node.get("type") if node else None
        vunit = node.get("unit") if node else None
        u_status, u_note = _unit_status(sig.unit, vunit)

        recommendation = None
        if found and vtype == "branch":
            leaf_path = f"{sig.vss_path}.Average"
            leaf_node = lookup_vss_tree(tree, leaf_path) if tree is not None else PINNED_VSS_6_0.get(leaf_path)
            if leaf_node is not None:
                recommendation = (
                    f"Path {sig.vss_path} is a VSS 6.0 branch; leaf {leaf_path} "
                    f"(unit={leaf_node.get('unit')}) is the concrete sensor node."
                )
        elif found and vtype == "sensor":
            exact_leaf_n += 1

        rows.append({
            "signal_id": sig.signal_id,
            "vss_path": sig.vss_path,
            "local_unit": sig.unit,
            "classification": "canonical_vss_6_0",
            "vss_found": found,
            "vss_type": vtype,
            "vss_datatype": node.get("datatype") if node else None,
            "vss_unit": vunit,
            "unit_conformance": u_status,
            "note": u_note,
            "recommendation": recommendation,
        })

    return {
        "schema": "vehiclegpt.vss_conformance.v1",
        "vss_version": "6.0",
        "upstream_repo": "https://github.com/eclipse-kuksa/kuksa-databroker",
        "upstream_commit": KUKSA_COMMIT,
        "licences": {"vss_core": "MPL-2.0", "kuksa_databroker": "Apache-2.0"},
        "source_mode": source_mode,
        "total_signals": len(cat.SIGNALS),
        "canonical_vss_signals": canonical_n,
        "canonical_paths_resolved": canonical_found,
        "canonical_leaf_sensors": exact_leaf_n,
        "project_local_extensions": extension_n,
        "all_canonical_paths_resolved": (canonical_found == canonical_n),
        "signals": rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--vss-json", type=Path, default=DEFAULT_VSS_JSON)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    rep = validate_catalogue(args.vss_json if args.vss_json.exists() else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "signals"}, indent=2))
    return 0 if rep["all_canonical_paths_resolved"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
