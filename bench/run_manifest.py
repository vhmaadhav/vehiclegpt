#!/usr/bin/env python3
"""Write a standardized `run-manifest.json` for every VehicleGPT benchmark run (Stage 1c).

Captures git sha, llama-server binary build, SHA-256 hashes of GGUF / adapter / grammar /
dataset / harness, kernel, Pi firmware (`vcgencmd version`), cgroup memory & swap caps,
CPU affinity mask, host swap status, ambient temperature, and cooling configuration.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from safety.pi5_coresidency_proof import _read_cgroup_memory  # noqa: E402


def sha256_file(path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str | None) -> str | None:
    if text is None:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cmd_out(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=timeout).strip()
    except Exception:  # noqa: BLE001
        return None


def _git_sha(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit.strip()
    sha = _cmd_out(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    if sha:
        return sha
    stamp = ROOT / ".git_sha"
    if stamp.is_file():
        return stamp.read_text(encoding="utf-8").strip() or None
    return None


def _swap_info() -> dict[str, Any]:
    out: dict[str, Any] = {"proc_swaps_lines": []}
    p = Path("/proc/swaps")
    if p.is_file():
        try:
            lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            out["proc_swaps_lines"] = lines[1:]  # skip header
            out["host_swap_devices"] = len(lines) - 1 if len(lines) > 1 else 0
        except OSError:
            pass
    return out


def _read_cpu_governor() -> str | None:
    p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if p.is_file():
        try:
            return p.read_text(encoding="utf-8").strip() or None
        except OSError:
            return None
    return None


def _read_arm_clock_mhz() -> float | None:
    out = _cmd_out(["vcgencmd", "measure_clock", "arm"], timeout=2.0)
    if out:
        m = re.search(r"=(\d+)", out)
        if m:
            return round(int(m.group(1)) / 1e6, 1)
    p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    if p.is_file():
        try:
            return round(int(p.read_text(encoding="utf-8").strip()) / 1000.0, 1)
        except (OSError, ValueError):
            return None
    return None


def _read_throttled() -> str | None:
    out = _cmd_out(["vcgencmd", "get_throttled"], timeout=2.0)
    if out:
        m = re.search(r"(0x[0-9a-fA-F]+)", out)
        if m:
            return m.group(1)
    return None


def _read_soc_temp_c() -> float | None:
    out = _cmd_out(["vcgencmd", "measure_temp"], timeout=2.0)
    if out:
        m = re.search(r"temp=([\d.]+)", out)
        if m:
            return float(m.group(1))
    p = Path("/sys/class/thermal/thermal_zone0/temp")
    if p.is_file():
        try:
            return round(int(p.read_text(encoding="utf-8").strip()) / 1000.0, 1)
        except (OSError, ValueError):
            return None
    return None


class SystemTelemetrySampler:
    """Background sampler recording cgroup memory.peak/current, governor, clock min/max, throttle, repack, threads."""

    def __init__(self, *, repack: bool | None = None, threads: int | None = None, interval_s: float = 1.0):
        self.repack = repack
        self.threads = threads
        self.interval_s = max(0.05, float(interval_s))
        self._stop = threading.Event()
        self._thr: threading.Thread | None = None
        self.clocks_mhz: list[float] = []
        self.temps_c: list[float] = []
        self.throttled_flags: list[str] = []
        self.governor: str | None = None
        self.cgroup_start: dict[str, Any] = {}
        self.cgroup_end: dict[str, Any] = {}

    def _sample(self) -> None:
        clk = _read_arm_clock_mhz()
        if clk is not None:
            self.clocks_mhz.append(clk)
        tmp = _read_soc_temp_c()
        if tmp is not None:
            self.temps_c.append(tmp)
        th = _read_throttled()
        if th is not None and (not self.throttled_flags or self.throttled_flags[-1] != th):
            self.throttled_flags.append(th)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample()

    def __enter__(self) -> "SystemTelemetrySampler":
        self.governor = _read_cpu_governor()
        self.cgroup_start = _read_cgroup_memory()
        self._sample()
        self._thr = threading.Thread(target=self._loop, daemon=True)
        self._thr.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thr is not None:
            self._thr.join(timeout=2.0)
        self._sample()
        self.cgroup_end = _read_cgroup_memory()

    def summary(self) -> dict[str, Any]:
        clks = sorted(self.clocks_mhz)
        med_clk = round(clks[len(clks) // 2], 1) if clks else None
        mem_max = self.cgroup_end.get("memory_max_bytes")
        swap_max = self.cgroup_end.get("memory_swap_max_bytes")
        cap_ok = (mem_max == 2147483648) and (swap_max == 0)
        return {
            "governor": self.governor,
            "clock_mhz_start": self.clocks_mhz[0] if self.clocks_mhz else None,
            "clock_mhz_min": clks[0] if clks else None,
            "clock_mhz_median": med_clk,
            "clock_mhz_max": clks[-1] if clks else None,
            "clock_mhz_end": self.clocks_mhz[-1] if self.clocks_mhz else None,
            "temp_c_start": self.temps_c[0] if self.temps_c else None,
            "temp_c_max": max(self.temps_c) if self.temps_c else None,
            "temp_c_end": self.temps_c[-1] if self.temps_c else None,
            "throttled_flags": self.throttled_flags,
            "repack": self.repack,
            "threads": self.threads,
            "cgroup_path": self.cgroup_end.get("cgroup_dir"),
            "memory_current_mib": self.cgroup_end.get("current_mib"),
            "memory_peak_mib": self.cgroup_end.get("peak_mib"),
            "memory_max_bytes": mem_max,
            "memory_swap_max_bytes": swap_max,
            "canonical_cap_verified": cap_ok,
            "run_tier": "canonical_capped_2g_swap0" if cap_ok else "exploratory_uncapped",
        }


def build_manifest(
    *,
    harness_path: str | Path,
    binary_path: str | Path | None = None,
    model_path: str | Path | None = None,
    adapter_path: str | Path | None = None,
    grammar_text: str | None = None,
    grammar_path: str | Path | None = None,
    dataset_path: str | Path | None = None,
    git_sha: str | None = None,
    ambient_c: float | None = None,
    cooler: str = "none",
    repack: bool | None = None,
    threads: int | None = None,
    telemetry: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    bin_ver = _cmd_out([str(binary_path), "--version"], timeout=5.0) if binary_path else None
    bin_help = _cmd_out([str(binary_path), "--help"], timeout=5.0) if binary_path else None
    cg = _read_cgroup_memory()
    model_p = Path(model_path) if model_path else None

    manifest: dict[str, Any] = {
        "schema": "vehiclegpt.run_manifest.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_sha": _git_sha(git_sha),
        "binary": {
            "path": str(binary_path) if binary_path else None,
            "build": bin_ver,
            "sha256": sha256_file(binary_path),
            "help_sha256": sha256_text(bin_help)[:16] if bin_help else None,
        },
        "gguf": {
            "name": model_p.name if model_p else None,
            "bytes": model_p.stat().st_size if (model_p and model_p.is_file()) else None,
            "sha256": sha256_file(model_p),
        },
        "adapter_sha256": sha256_file(adapter_path),
        "grammar_sha256": sha256_text(grammar_text) if grammar_text is not None else sha256_file(grammar_path),
        "dataset": {
            "path": str(dataset_path) if dataset_path else None,
            "sha256": sha256_file(dataset_path),
        },
        "harness": {
            "path": str(harness_path),
            "sha256": sha256_file(harness_path),
        },
        "host": {
            "kernel": platform.platform(),
            "machine": platform.machine(),
            "firmware": _cmd_out(["vcgencmd", "version"], timeout=3.0),
            "cpu_mask": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "cgroup_cap": {
                "cgroup_path": (telemetry or {}).get("cgroup_path") or cg.get("cgroup_dir"),
                "memory_max_bytes": (telemetry or {}).get("memory_max_bytes") if telemetry else cg.get("memory_max_bytes"),
                "memory_swap_max_bytes": (telemetry or {}).get("memory_swap_max_bytes") if telemetry else cg.get("memory_swap_max_bytes"),
                "current_mib": (telemetry or {}).get("memory_current_mib") if telemetry else cg.get("current_mib"),
                "peak_mib": (telemetry or {}).get("memory_peak_mib") if telemetry else cg.get("peak_mib"),
                "canonical_cap_verified": (
                    ((telemetry or {}).get("memory_max_bytes") if telemetry else cg.get("memory_max_bytes")) == 2147483648
                    and ((telemetry or {}).get("memory_swap_max_bytes") if telemetry else cg.get("memory_swap_max_bytes")) == 0
                ),
            },
            "swap": _swap_info(),
            "governor": (telemetry or {}).get("governor") or _read_cpu_governor(),
            "clock_mhz": {
                "start": (telemetry or {}).get("clock_mhz_start") or _read_arm_clock_mhz(),
                "min": (telemetry or {}).get("clock_mhz_min"),
                "median": (telemetry or {}).get("clock_mhz_median"),
                "max": (telemetry or {}).get("clock_mhz_max"),
                "end": (telemetry or {}).get("clock_mhz_end") or _read_arm_clock_mhz(),
            },
            "throttled_flags": (telemetry or {}).get("throttled_flags") or ([_read_throttled()] if _read_throttled() else []),
            "repack": repack if repack is not None else (telemetry or {}).get("repack"),
            "threads": threads if threads is not None else (telemetry or {}).get("threads"),
            "ambient_c": ambient_c,
            "cooler": cooler,
        },
    }
    if extra:
        manifest["extra"] = extra
    return manifest


def write_manifest(out_path: str | Path, **kwargs) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    m = build_manifest(**kwargs)
    p.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="Output run-manifest.json path")
    ap.add_argument("--harness", required=True)
    ap.add_argument("--binary", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--grammar", default=None)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--git-sha", default=None)
    ap.add_argument("--ambient-c", type=float, default=None)
    ap.add_argument("--cooler", default="none")
    args = ap.parse_args(argv)
    p = write_manifest(
        args.out,
        harness_path=args.harness,
        binary_path=args.binary,
        model_path=args.model,
        adapter_path=args.adapter,
        grammar_path=args.grammar,
        dataset_path=args.dataset,
        git_sha=args.git_sha,
        ambient_c=args.ambient_c,
        cooler=args.cooler,
    )
    print(f"Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
