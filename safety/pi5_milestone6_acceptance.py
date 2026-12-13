#!/usr/bin/env python3
"""WP9 Raspberry Pi 5 Acceptance Test: Offline CANsec Multi-Bus Monitor & EAVR Showcase.

Proves on real ARM64 Raspberry Pi 5 hardware (2 Cortex-A76 cores, 2 GiB zero-swap cgroup,
offline unshare -r -n):
  1. Benign profile calibration (`fit_bus_profile`) + JSON serialization & SHA-256 verification
     reloaded in a separate child Python subprocess.
  2. Streaming throughput benchmark across 50,000 synthetic multi-bus CAN frames
     (explicitly labeled SYNTHETIC_THROUGHPUT_ONLY — NOT AutoHack accuracy).
  3. End-to-end cyber-physical showcase (`run_cyber_physical_replay_showcase`) verifying
     unsigned statistical replay abstention + signed SecOC failure with passing CEL.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cansec import (  # noqa: E402
    BUS_B_CAN,
    BUS_C_CAN,
    BUS_P_CAN,
    BusProfile,
    CANFrame,
    MultiBusCANMonitor,
    fit_bus_profile,
)
from demo.eavr_engine import run_cyber_physical_replay_showcase  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--autohack-slice", type=Path, default=None)
    ap.add_argument("--profiles-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    tracemalloc.start()

    # 1. Calibrate & verify BusProfile persistence in child Python subprocess
    c_cal = [
        CANFrame(i * 0.010, BUS_C_CAN, 0x220, 8, bytes([i & 0x0F, 0x35 + (i % 6), 0x10, 0x20, 0x30, 0x40, 0x50, 0x60]))
        for i in range(120)
    ]
    p_cal = [
        CANFrame(i * 0.020, BUS_P_CAN, 0x310, 8, bytes([(i * 2) & 0xFF, 0x50 + (i % 4), 0, 17, 34, 51, 68, 85]))
        for i in range(90)
    ]
    b_cal = [
        CANFrame(i * 0.45, BUS_B_CAN, 0x410, 8, bytes([1, i & 0xFF, 0, 0, 0, 0, 0, 0]))
        for i in range(40)
    ]
    profiles = {
        BUS_C_CAN: fit_bus_profile(BUS_C_CAN, c_cal),
        BUS_P_CAN: fit_bus_profile(BUS_P_CAN, p_cal),
        BUS_B_CAN: fit_bus_profile(BUS_B_CAN, b_cal),
    }

    with tempfile.TemporaryDirectory() as tmp:
        prof_path = Path(tmp) / "c_can_profile.json"
        prof_path.write_text(json.dumps(profiles[BUS_C_CAN].to_dict()), encoding="utf-8")
        sub_code = (
            f"import json, sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
            f"from cansec import BusProfile; "
            f"p = BusProfile.from_dict(json.loads(open({str(prof_path)!r}).read())); "
            f"print(p.checksum_sha256)"
        )
        proc = subprocess.run([sys.executable, "-c", sub_code], capture_output=True, text=True, check=True)
        assert profiles[BUS_C_CAN].checksum_sha256 in proc.stdout

    # 2. Streaming throughput across 50,000 synthetic multi-bus frames (500 x 100-frame windows)
    mon = MultiBusCANMonitor(profiles)
    n_frames = 50_000
    win_size = 100
    n_windows = n_frames // win_size
    stream_frames = [
        CANFrame(
            timestamp=100.0 + i * 0.005,
            bus=BUS_C_CAN if (i % 2 == 0) else BUS_P_CAN,
            can_id=0x220 if (i % 2 == 0) else 0x310,
            dlc=8,
            data=(
                bytes([((i // 2) & 0x0F), 0x35 + ((i // 2) % 6), 0x10, 0x20, 0x30, 0x40, 0x50, 0x60])
                if (i % 2 == 0)
                else bytes([((i) & 0xFF), 0x50 + (i % 4), 0, 17, 34, 51, 68, 85])
            ),
        )
        for i in range(n_frames)
    ]

    win_lats_ms: list[float] = []
    t_stream0 = time.perf_counter()
    for w in range(n_windows):
        chunk = stream_frames[w * win_size : (w + 1) * win_size]
        tw0 = time.perf_counter()
        mon.evaluate_window(chunk)
        win_lats_ms.append((time.perf_counter() - tw0) * 1000.0)
    stream_s = time.perf_counter() - t_stream0
    fps = n_frames / max(stream_s, 1e-6)

    s_lat = sorted(win_lats_ms)
    p50_ms = s_lat[int(0.50 * (len(s_lat) - 1))]
    p95_ms = s_lat[int(0.95 * (len(s_lat) - 1))]

    # 3. End-to-end cyber-physical replay showcase (unsigned + signed)
    sc_unsigned = run_cyber_physical_replay_showcase(signed_crypto=False)
    sc_signed = run_cyber_physical_replay_showcase(signed_crypto=True)
    assert sc_unsigned["without_cansec"]["dual_axis"]["quad_state"] == "HIGH_TRUST_NORMAL"
    assert sc_unsigned["with_cansec"]["dual_axis"]["should_abstain"] is True
    assert sc_unsigned["with_cansec"]["cel_verification"]["passed"] is True
    assert sc_signed["with_cansec"]["dual_axis"]["should_abstain"] is True
    assert sc_signed["with_cansec"]["cel_verification"]["passed"] is True

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    report = {
        "benchmark_scope": "SYNTHETIC_THROUGHPUT_AND_EDGE_LIFECYCLE_ONLY",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "subprocess_profile_reload_sha256_verified": True,
        "streaming_frames": n_frames,
        "window_size": win_size,
        "streaming_elapsed_s": round(stream_s, 4),
        "throughput_fps": round(fps, 1),
        "window_latency_p50_ms": round(p50_ms, 3),
        "window_latency_p95_ms": round(p95_ms, 3),
        "tracemalloc_peak_mib": round(peak_bytes / (1024.0 * 1024.0), 3),
        "ru_maxrss_mib": round(rss_mib, 2),
        "showcase_unsigned": {
            "without_cansec_quad": sc_unsigned["without_cansec"]["dual_axis"]["quad_state"],
            "with_cansec_quad": sc_unsigned["with_cansec"]["dual_axis"]["quad_state"],
            "with_cansec_abstain": sc_unsigned["with_cansec"]["dual_axis"]["should_abstain"],
            "with_cansec_verdict": sc_unsigned["with_cansec"]["security_event"]["verdict"],
            "with_cansec_freshness": sc_unsigned["with_cansec"]["security_event"]["freshness_status"],
            "cel_passed": sc_unsigned["with_cansec"]["cel_verification"]["passed"],
        },
        "showcase_signed": {
            "with_cansec_abstain": sc_signed["with_cansec"]["dual_axis"]["should_abstain"],
            "with_cansec_verdict": sc_signed["with_cansec"]["security_event"]["verdict"],
            "with_cansec_freshness": sc_signed["with_cansec"]["security_event"]["freshness_status"],
            "cel_passed": sc_signed["with_cansec"]["cel_verification"]["passed"],
        },
    }

    if args.autohack_slice and args.profiles_dir and args.autohack_slice.exists():
        import math
        from cansec import ALL_BUSES, stream_can_file, verify_event_chain

        real_profs = {
            b: BusProfile.from_dict(json.loads((args.profiles_dir / f"{b}.json").read_text(encoding="utf-8")))
            for b in ALL_BUSES
        }
        rmon = MultiBusCANMonitor(real_profs)
        r_lats: list[float] = []
        r_events = []
        r_frames = 0
        tp = fp = fn = tn = 0
        buf = []
        cur_b = None
        tr0 = time.perf_counter()

        def _rflush(bframes):
            nonlocal tp, fp, fn, tn
            if not bframes:
                return
            has_att = any(f.label and f.label != "Normal" for f in bframes)
            tw0 = time.perf_counter()
            ev = rmon.evaluate_window(bframes)
            r_lats.append((time.perf_counter() - tw0) * 1000.0)
            r_events.append(ev)
            pred = bool(ev.blocks_telemetry_trust)
            if has_att and pred:
                tp += 1
            elif (not has_att) and pred:
                fp += 1
            elif has_att and (not pred):
                fn += 1
            else:
                tn += 1

        for fr in stream_can_file(args.autohack_slice):
            r_frames += 1
            bi = int(math.floor(fr.timestamp / 0.25))
            if cur_b is None:
                cur_b = bi
            elif bi != cur_b:
                _rflush(buf)
                buf = []
                cur_b = bi
            buf.append(fr)
        _rflush(buf)
        r_elapsed = time.perf_counter() - tr0
        r_chain_ok, _ = verify_event_chain(r_events)
        rs = sorted(r_lats) if r_lats else [0.0]
        report["real_autohack_arm64_slice"] = {
            "frames": r_frames,
            "windows": len(r_events),
            "elapsed_s": round(r_elapsed, 4),
            "throughput_fps": round(r_frames / max(r_elapsed, 1e-6), 1),
            "window_latency_p50_ms": round(rs[int(0.50 * (len(rs) - 1))], 3),
            "window_latency_p95_ms": round(rs[int(0.95 * (len(rs) - 1))], 3),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "hash_chain_verified": r_chain_ok,
        }

    # Acceptance is computed from the measured values, never hardcoded.
    acceptance = {
        "unsigned_cansec_abstains": report["showcase_unsigned"]["with_cansec_abstain"] is True,
        "signed_cansec_abstains": report["showcase_signed"]["with_cansec_abstain"] is True,
        "unsigned_cel_passed": report["showcase_unsigned"]["cel_passed"] is True,
        "signed_cel_passed": report["showcase_signed"]["cel_passed"] is True,
    }
    if "real_autohack_arm64_slice" in report:
        acceptance["real_slice_hash_chain_verified"] = report["real_autohack_arm64_slice"]["hash_chain_verified"] is True
    report["acceptance_checks"] = acceptance
    report["ok"] = all(acceptance.values())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("machine", "throughput_fps", "window_latency_p50_ms", "window_latency_p95_ms", "ru_maxrss_mib", "ok")}))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
