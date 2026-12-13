#!/usr/bin/env python3
"""Summarize one canonical Pi 5 run (8 Dec protocol) into canonical_summary.json and .md.

Reads ONLY the raw outputs produced by bench/pi5_canonical_run.py:
  - provenance.json
  - canonical_requests.csv
  - canonical_telemetry.csv

Every latency, memory, thermal, and <2 s Wilson CI number in the deck must come from this script.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def _quantile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    pos = max(0.0, min(1.0, q)) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return round(s[lo] + (pos - lo) * (s[hi] - s[lo]), 1)


def _wilson95(k: int, n: int) -> tuple[float, float] | None:
    if n <= 0:
        return None
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _f(val: str) -> float | None:
    try:
        return float(val) if val not in ("", "None", "null") else None
    except ValueError:
        return None


def _i(val: str) -> int:
    try:
        return int(float(val)) if val not in ("", "None", "null") else 0
    except ValueError:
        return 0


def _summarize_group(rows: list[dict[str, str]]) -> dict[str, Any]:
    n = len(rows)
    totals = [v for r in rows if (v := _f(r.get("total_ms", ""))) is not None]
    ttfts = [v for r in rows if (v := _f(r.get("ttft_ms", ""))) is not None]
    calls = [v for r in rows if (v := _f(r.get("call_ms", ""))) is not None]
    tools = [v for r in rows if (v := _f(r.get("tool_ms", ""))) is not None]
    prefills = [v for r in rows if (v := _f(r.get("prefill_tps", ""))) is not None and v > 0]
    decodes = [v for r in rows if (v := _f(r.get("decode_tps", ""))) is not None and v > 0]
    under2 = sum(1 for v in totals if v < 2000.0)
    prompt_sum = sum(_i(r.get("prompt_tokens", "0")) for r in rows)
    cached_sum = sum(_i(r.get("cached_tokens", "0")) for r in rows)
    out_sum = sum(_i(r.get("output_tokens", "0")) for r in rows)
    mc_rows = [r for r in rows if r.get("model_chosen", "") != ""]
    ga_rows = [r for r in rows if r.get("guard_applied", "") != ""]
    mc_cnt = sum(_i(r.get("model_chosen", "0")) for r in mc_rows)
    ga_cnt = sum(_i(r.get("guard_applied", "0")) for r in ga_rows)
    w95 = _wilson95(under2, len(totals))
    return {
        "n": n,
        "total_p50_ms": _quantile(totals, 0.50),
        "total_p95_ms": _quantile(totals, 0.95),
        "total_p99_ms": _quantile(totals, 0.99) if len(totals) >= 100 else None,
        "ttft_p50_ms": _quantile(ttfts, 0.50),
        "ttft_p95_ms": _quantile(ttfts, 0.95),
        "call_p50_ms": _quantile(calls, 0.50),
        "tool_p50_ms": _quantile(tools, 0.50),
        "under_2s_count": under2,
        "under_2s_rate": round(under2 / len(totals), 4) if totals else None,
        "under_2s_wilson95": list(w95) if w95 else None,
        "passes_2s_p95": (bool(_quantile(totals, 0.95) < 2000.0) if totals else None),
        "model_chosen_rate": round(mc_cnt / len(mc_rows), 4) if mc_rows else None,
        "guard_override_rate": round(ga_cnt / len(ga_rows), 4) if ga_rows else None,
        "prefill_tps_p50": _quantile(prefills, 0.50),
        "decode_tps_p50": _quantile(decodes, 0.50),
        "mean_prompt_tokens": round(prompt_sum / n, 1) if n else 0.0,
        "mean_cached_tokens": round(cached_sum / n, 1) if n else 0.0,
        "mean_output_tokens": round(out_sum / n, 1) if n else 0.0,
    }


def summarize(run_dir: Path) -> dict[str, Any]:
    prov_path = run_dir / "provenance.json"
    req_path = run_dir / "canonical_requests.csv"
    tel_path = run_dir / "canonical_telemetry.csv"

    provenance = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else {}
    by_route: dict[str, list[dict[str, str]]] = defaultdict(list)
    sustained_by_route: dict[str, list[dict[str, str]]] = defaultdict(list)
    if req_path.exists():
        with req_path.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                ph = row.get("phase", "")
                if ph == "warmup":
                    continue
                if ph == "sustained":
                    sustained_by_route[row["route"]].append(row)
                else:
                    by_route[row["route"]].append(row)

    routes_out: dict[str, Any] = {
        route: _summarize_group(rows) for route, rows in sorted(by_route.items())
    }
    sustained_out: dict[str, Any] = {
        route: _summarize_group(rows) for route, rows in sorted(sustained_by_route.items())
    }

    tel_rows = []
    if tel_path.exists():
        with tel_path.open(encoding="utf-8", newline="") as fh:
            tel_rows = list(csv.DictReader(fh))
    temps = [v for r in tel_rows if (v := _f(r.get("temp_c", ""))) is not None]
    cg_peaks = [v for r in tel_rows if (v := _f(r.get("cgroup_peak_mib", ""))) is not None]
    cg_curs = [v for r in tel_rows if (v := _f(r.get("cgroup_cur_mib", ""))) is not None]
    pss_vals = [v for r in tel_rows if (v := _f(r.get("llama_pss_mib", ""))) is not None]
    clocks = [v for r in tel_rows if (v := _f(r.get("clock_mhz", ""))) is not None]
    throttled_flags = [r.get("throttled", "") for r in tel_rows if r.get("throttled")]
    throttled_n = sum(1 for f in throttled_flags if f not in ("0x0", "0x00000"))

    sustained_rows = [r for r in tel_rows if r.get("phase") == "sustained"]
    sust_clocks = [v for r in sustained_rows if (v := _f(r.get("clock_mhz", ""))) is not None]

    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    return {
        "summary_script_sha256": script_sha,
        "provenance": provenance,
        "routes": routes_out,
        "sustained": sustained_out,
        "memory_and_thermal": {
            "telemetry_samples": len(tel_rows),
            "cgroup_peak_mib_max": max(cg_peaks) if cg_peaks else None,
            "cgroup_cur_mib_max": max(cg_curs) if cg_curs else None,
            "llama_pss_mib_max": max(pss_vals) if pss_vals else None,
            "temp_c_peak": max(temps) if temps else None,
            "throttled_samples": throttled_n,
            "throttled_fraction": round(throttled_n / len(throttled_flags), 4) if throttled_flags else None,
            "clock_mhz_start": clocks[0] if clocks else None,
            "clock_mhz_min": min(clocks) if clocks else None,
            "clock_mhz_end": clocks[-1] if clocks else None,
            "sustained_clock_mhz_start": sust_clocks[0] if sust_clocks else None,
            "sustained_clock_mhz_min": min(sust_clocks) if sust_clocks else None,
            "sustained_clock_mhz_end": sust_clocks[-1] if sust_clocks else None,
        },
    }


def render_markdown(rep: dict[str, Any]) -> str:
    lines = [
        "# Canonical Pi 5 Benchmark Summary (8 Dec Protocol)",
        "",
        f"- Summary script SHA-256: `{rep['summary_script_sha256']}`",
        f"- Model: `{rep['provenance'].get('model_name', 'unknown')}` (`sha256={str(rep['provenance'].get('model_sha256', ''))[:16]}`)",
        f"- App commit: `{rep['provenance'].get('app_git_sha', 'unknown')}` · Load mode: `{rep['provenance'].get('load_mode', 'unknown')}`",
        f"- Hardware note: Pi 5 Cortex-A76 (2 pinned cores, 2 GiB zero-swap cgroup) — optimistic bound vs brief's Cortex-A5x class.",
        "",
        "## Per-Route Latency & Share Under 2 s",
        "",
        "| Route | n | p50 (ms) | p95 (ms) | p99 (ms) | TTFT p50 (ms) | Model Chosen | Guard Override | < 2 s (Wilson 95% CI) | p95 < 2 s? |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|:---:|",
    ]
    for route, s in rep["routes"].items():
        p99 = f"{s['total_p99_ms']}" if s["total_p99_ms"] is not None else "n<100"
        ci = s["under_2s_wilson95"]
        u2 = f"{s['under_2s_rate']*100:.1f}% [{ci[0]*100:.1f}, {ci[1]*100:.1f}]" if ci else "n/a"
        ok = "PASS" if s["passes_2s_p95"] else ("FAIL" if s["passes_2s_p95"] is False else "n/a")
        mc = f"{s['model_chosen_rate']*100:.0f}%" if s.get("model_chosen_rate") is not None else "n/a"
        ga = f"{s['guard_override_rate']*100:.0f}%" if s.get("guard_override_rate") is not None else "n/a"
        lines.append(
            f"| {route} | {s['n']} | {s['total_p50_ms']} | {s['total_p95_ms']} | {p99} | "
            f"{s['ttft_p50_ms']} | {mc} | {ga} | {u2} | {ok} |"
        )
    mt = rep["memory_and_thermal"]
    if rep.get("sustained"):
        lines.extend([
            "",
            "## Sustained Mixed Traffic Phase",
            "",
            "| Route | n | p50 (ms) | p95 (ms) | < 2 s (Wilson 95% CI) |",
            "|---|---:|---:|---:|---:|",
        ])
        for route, s in rep["sustained"].items():
            ci = s["under_2s_wilson95"]
            u2 = f"{s['under_2s_rate']*100:.1f}% [{ci[0]*100:.1f}, {ci[1]*100:.1f}]" if ci else "n/a"
            lines.append(f"| {route} | {s['n']} | {s['total_p50_ms']} | {s['total_p95_ms']} | {u2} |")
    lines.extend([
        "",
        "## Memory & Thermal",
        "",
        f"- Cgroup steady-state max (`memory.current`): **{mt['cgroup_cur_mib_max']} MiB** · Transient load peak (`memory.peak`): **{mt['cgroup_peak_mib_max']} MiB** · llama PSS max: **{mt['llama_pss_mib_max']} MiB**",
        f"- Peak temperature: **{mt['temp_c_peak']} °C** · Throttled samples: **{mt['throttled_samples']}** (fraction `{mt['throttled_fraction']}`)",
        f"- Sustained ARM clock start → end: `{mt['sustained_clock_mhz_start']} → {mt['sustained_clock_mhz_end']} MHz`",
        "",
    ])
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", help="Directory containing provenance.json and canonical_*.csv")
    args = ap.parse_args(argv)
    d = Path(args.run_dir)
    rep = summarize(d)
    (d / "canonical_summary.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(rep)
    (d / "canonical_summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
