#!/usr/bin/env python3
"""Phase C4 (Security #11): Generate a reproducible CycloneDX-style SBOM JSON for VehicleGPT."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def generate_sbom(out_path: str | Path) -> dict:
    components = []
    for dist in sorted(importlib.metadata.distributions(), key=lambda d: (d.metadata.get("Name") or "").lower()):
        name = dist.metadata.get("Name")
        if not name:
            continue
        components.append({
            "type": "library",
            "name": name,
            "version": dist.version,
            "license": dist.metadata.get("License") or "see-package-metadata",
        })
    sbom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
            "component": {"type": "application", "name": "VehicleGPT", "version": "r2-edge"},
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "components": components,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(sbom, indent=2, sort_keys=True) + "\n"
    p.write_text(raw, encoding="utf-8")
    print(f"SBOM wrote {len(components)} components to {p} (sha256={hashlib.sha256(raw.encode()).hexdigest()[:12]})")
    return sbom


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate VehicleGPT CycloneDX SBOM JSON.")
    ap.add_argument("--out", default="docs/r2/sbom.json")
    args = ap.parse_args(argv)
    generate_sbom(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
