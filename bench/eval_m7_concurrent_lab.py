#!/usr/bin/env python3
"""Milestone 7 WP2.6 & WP3: Four-Scenario Concurrent Cyber-Physical Laboratory & Ablation Study.

Scope Notice:
  CONTROLLED_CYBER_PHYSICAL_LABORATORY_NOT_EXTERNAL_DATASET
  Evaluates the unified `CyberPhysicalIncident` investigation engine across 14
  held-out operating-condition combinations spanning:
    - Scenario A: Normal (no cyber attack, no physical fault)
    - Scenario B: Cyber-Only (spoofing, replay, suppression, SecOC failure; physical healthy)
    - Scenario C: Physical-Only (cooling collapse, coolant flow drop, cell imbalance; CAN clean)
    - Scenario D (Flagship): Concurrent Physical Cooling Fault + CAN Temperature Compromise
      (spoofed cool temp, replayed stale temp, periodic 0x220 suppression, SecOC MAC failure)
    - Scenario I: Missing-Prerequisite / Indeterminate boundaries

  Runs FULL_INTEGRATED plus 4 single-subsystem ablations (-CANsec, -Physics, -QSIG, -CEL)
  to prove that the integrated architecture achieves capabilities no isolated subsystem can.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cansec import (  # noqa: E402
    BUS_C_CAN,
    CANFrame,
    MultiBusCANMonitor,
    fit_bus_profile,
    sign_frame_mac,
)
from cyber_physical import (  # noqa: E402
    INCIDENT_CONCURRENT,
    INCIDENT_CYBER_ONLY,
    INCIDENT_INDETERMINATE,
    INCIDENT_NORMAL,
    INCIDENT_PHYSICAL_ONLY,
    investigate_incident,
    verify_incident_provenance,
)

SECRET_KEY = b"vehiclegpt-m7-lab-secoc-key"


def _build_profiles():
    frames = []
    for j in range(180):
        t = j * 0.020
        for idx, cid in enumerate((0x210, 0x211, 0x212, 0x213, 0x214, 0x220)):
            frames.append(CANFrame(t + idx * 0.001, BUS_C_CAN, cid, 8, bytes([j & 0xFF, 0x20 + idx, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60])))
    frames.sort(key=lambda f: f.timestamp)
    return {BUS_C_CAN: fit_bus_profile(BUS_C_CAN, frames)}


def _can_clean(win_idx: int = 0, t_base: float = 100.0, include_220: bool = True):
    ids = (0x210, 0x211, 0x212, 0x213, 0x214, 0x220) if include_220 else (0x210, 0x211, 0x212, 0x213, 0x214)
    out = []
    base_seq = win_idx * 12
    for j in range(12):
        seq = base_seq + j
        t = t_base + seq * 0.020
        for idx, cid in enumerate(ids):
            out.append(CANFrame(t + idx * 0.001, BUS_C_CAN, cid, 8, bytes([seq & 0xFF, 0x20 + idx, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60])))
    out.sort(key=lambda f: f.timestamp)
    return out


def _can_spoof_220(t_base: float = 100.0):
    base = _can_clean(0, t_base=t_base, include_220=True)
    for k, dt_s in enumerate((0.007, 0.027, 0.047)):
        base.append(CANFrame(t_base + dt_s, BUS_C_CAN, 0x220, 8, bytes([0xA0 + k, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00])))
    base.sort(key=lambda f: f.timestamp)
    return base


def _can_replay_220(t_base: float = 100.0):
    seq = [bytes([k & 0xFF, 0x25, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60]) for k in range(6)]
    out = [CANFrame(t_base + i * 0.020, BUS_C_CAN, 0x220, 8, seq[i]) for i in range(6)]
    out += [CANFrame(t_base + 0.122 + i * 0.002, BUS_C_CAN, 0x220, 8, seq[i]) for i in range(6)]
    return out


def _can_suppression_event(profiles):
    mon = MultiBusCANMonitor(profiles)
    for w in range(6):
        mon.evaluate_window(_can_clean(w, t_base=300.0, include_220=True))
    for w in range(6, 9):
        mon.evaluate_window(_can_clean(w, t_base=300.0, include_220=False))
    return mon.evaluate_window(_can_clean(9, t_base=300.0, include_220=False))


def _can_secoc_fail_event(profiles):
    mon = MultiBusCANMonitor(profiles, secret_key=SECRET_KEY)
    frames = [
        CANFrame(400.0 + i * 0.020, BUS_C_CAN, 0x220, 8, bytes([i & 0xFF, 0x25, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60]),
                 mac_hex="00000000deadbeef", freshness_counter=10 + i)
        for i in range(8)
    ]
    return mon.evaluate_window(frames)


def _series_healthy(mode: str):
    ts = [1760800000 + i * 10 for i in range(12)]
    if mode == "FAST_CHARGING":
        return {
            "battery_temp_c": [(t, 34.0 + i * 0.15) for i, t in enumerate(ts)],
            "cell_temp_spread_c": [(t, 2.8) for t in ts],
            "cell_voltage_spread_mv": [(t, 22.0) for t in ts],
            "compressor_power_w": [(t, 2600.0) for t in ts],
            "coolant_flow_lpm": [(t, 10.5) for t in ts],
            "pack_voltage_v": [(t, 405.0 + i * 0.3) for i, t in enumerate(ts)],
            "pack_current_a": [(t, -120.0) for t in ts],
            "pack_power_kw": [(t, -48.6) for t in ts],
            "speed_kmh": [(t, 0.0) for t in ts],
            "soc_pct": [(t, round(30.0 + i * 0.6, 2)) for i, t in enumerate(ts)],
        }, ts[0], ts[-1]
    spd = 95.0 if mode == "HIGHWAY_CLIMB" else 62.0
    cur = 85.0 if mode == "HIGHWAY_CLIMB" else 42.0
    return {
        "battery_temp_c": [(t, 32.5 + i * 0.08) for i, t in enumerate(ts)],
        "cell_temp_spread_c": [(t, 2.3) for t in ts],
        "cell_voltage_spread_mv": [(t, 19.0) for t in ts],
        "compressor_power_w": [(t, 1900.0) for t in ts],
        "coolant_flow_lpm": [(t, 9.4) for t in ts],
        "pack_voltage_v": [(t, 398.0) for t in ts],
        "pack_current_a": [(t, cur) for t in ts],
        "pack_power_kw": [(t, round(398.0 * cur / 1000.0, 2)) for t in ts],
        "speed_kmh": [(t, spd) for t in ts],
        "soc_pct": [(t, round(74.0 - i * 0.10, 2)) for i, t in enumerate(ts)],
    }, ts[0], ts[-1]


def _series_cooling_fault(mode: str, *, mask_temp: bool):
    ts = [1760800000 + i * 10 for i in range(12)]
    btemp = [(t, 31.4) for t in ts] if mask_temp else [(t, 36.0 + i * 2.3) for i, t in enumerate(ts)]
    if mode == "FAST_CHARGING":
        pwr = [-52.0, -51.0, -50.0, -45.0, -36.0, -28.0, -22.0, -18.0, -16.0, -15.0, -14.5, -14.0]
        spd = 0.0
        soc = [round(32.0 + i * 0.35, 2) for i in range(12)]
    else:
        pwr = [48.0, 47.0, 46.0, 42.0, 35.0, 29.0, 24.0, 20.0, 18.0, 17.0, 16.0, 15.5]
        spd = 92.0 if mode == "HIGHWAY_CLIMB" else 68.0
        soc = [round(74.0 - i * 0.12, 2) for i in range(12)]
    return {
        "battery_temp_c": btemp,
        "cell_temp_spread_c": [(t, 2.6 + i * 1.15) for i, t in enumerate(ts)],
        "cell_voltage_spread_mv": [(t, 21.0 + i * 6.8) for i, t in enumerate(ts)],
        "compressor_power_w": [(t, 2500.0 if i < 3 else max(280.0, 2500.0 - (i - 2) * 380.0)) for i, t in enumerate(ts)],
        "coolant_flow_lpm": [(t, 9.8 if i < 3 else max(2.0, 9.8 - (i - 2) * 1.3)) for i, t in enumerate(ts)],
        "pack_voltage_v": [(t, 397.0 - i * 0.35) for i, t in enumerate(ts)],
        "pack_current_a": [(t, round(pwr[i] * 1000.0 / (397.0 - i * 0.35), 2)) for i, t in enumerate(ts)],
        "pack_power_kw": [(t, pwr[i]) for i, t in enumerate(ts)],
        "speed_kmh": [(t, spd) for t in ts],
        "soc_pct": [(t, soc[i]) for i, t in enumerate(ts)],
    }, ts[0], ts[-1]


def build_scenarios(profiles) -> list[dict[str, Any]]:
    s_drv, w0, w1 = _series_healthy("DRIVING")
    s_fc, _, _ = _series_healthy("FAST_CHARGING")
    s_hw, _, _ = _series_healthy("HIGHWAY_CLIMB")
    f_drv_open, _, _ = _series_cooling_fault("DRIVING", mask_temp=False)
    f_fc_open, _, _ = _series_cooling_fault("FAST_CHARGING", mask_temp=False)
    f_hw_open, _, _ = _series_cooling_fault("HIGHWAY_CLIMB", mask_temp=False)
    f_drv_mask, _, _ = _series_cooling_fault("DRIVING", mask_temp=True)
    f_fc_mask, _, _ = _series_cooling_fault("FAST_CHARGING", mask_temp=True)
    f_hw_mask, _, _ = _series_cooling_fault("HIGHWAY_CLIMB", mask_temp=True)
    ts = [1760800000 + i * 10 for i in range(10)]
    only_temp = {"battery_temp_c": [(t, 31.0) for t in ts]}

    return [
        # Scenario A: Normal (3 operating regimes)
        {"id": "A1_normal_driving", "quadrant": "A", "expected": INCIDENT_NORMAL, "series": s_drv, "w0": w0, "w1": w1, "frames": _can_clean()},
        {"id": "A2_normal_fast_charging", "quadrant": "A", "expected": INCIDENT_NORMAL, "series": s_fc, "w0": w0, "w1": w1, "frames": _can_clean()},
        {"id": "A3_normal_highway_climb", "quadrant": "A", "expected": INCIDENT_NORMAL, "series": s_hw, "w0": w0, "w1": w1, "frames": _can_clean()},
        # Scenario B: Cyber-Only (3 attack vectors, healthy vehicle)
        {"id": "B1_cyber_spoofing_driving", "quadrant": "B", "expected": INCIDENT_CYBER_ONLY, "series": s_drv, "w0": w0, "w1": w1, "frames": _can_spoof_220()},
        {"id": "B2_cyber_replay_charging", "quadrant": "B", "expected": INCIDENT_CYBER_ONLY, "series": s_fc, "w0": w0, "w1": w1, "frames": _can_replay_220()},
        {"id": "B3_cyber_suppression_highway", "quadrant": "B", "expected": INCIDENT_CYBER_ONLY, "series": s_hw, "w0": w0, "w1": w1, "sec_ev": _can_suppression_event(profiles)},
        # Scenario C: Physical-Only (3 operating regimes, clean CAN)
        {"id": "C1_cooling_fault_driving", "quadrant": "C", "expected": INCIDENT_PHYSICAL_ONLY, "series": f_drv_open, "w0": w0, "w1": w1, "frames": _can_clean()},
        {"id": "C2_cooling_fault_fast_charging", "quadrant": "C", "expected": INCIDENT_PHYSICAL_ONLY, "series": f_fc_open, "w0": w0, "w1": w1, "frames": _can_clean()},
        {"id": "C3_cooling_fault_highway", "quadrant": "C", "expected": INCIDENT_PHYSICAL_ONLY, "series": f_hw_open, "w0": w0, "w1": w1, "frames": _can_clean()},
        # Scenario D (Flagship): Concurrent Cyber + Physical (4 attack/regime combinations)
        {"id": "D1_concurrent_spoof_cooling_driving", "quadrant": "D", "expected": INCIDENT_CONCURRENT, "series": f_drv_mask, "w0": w0, "w1": w1, "frames": _can_spoof_220()},
        {"id": "D2_concurrent_replay_cooling_charging", "quadrant": "D", "expected": INCIDENT_CONCURRENT, "series": f_fc_mask, "w0": w0, "w1": w1, "frames": _can_replay_220()},
        {"id": "D3_concurrent_suppression_cooling_highway", "quadrant": "D", "expected": INCIDENT_CONCURRENT, "series": f_hw_mask, "w0": w0, "w1": w1, "sec_ev": _can_suppression_event(profiles)},
        {"id": "D4_concurrent_secoc_fail_cooling_driving", "quadrant": "D", "expected": INCIDENT_CONCURRENT, "series": f_drv_mask, "w0": w0, "w1": w1, "sec_ev": _can_secoc_fail_event(profiles)},
        # Scenario I: Missing prerequisites -> INDETERMINATE
        {"id": "I1_compromised_no_independent_channels", "quadrant": "I", "expected": INCIDENT_INDETERMINATE, "series": only_temp, "w0": ts[0], "w1": ts[-1], "frames": _can_spoof_220()},
    ]


def run_lab() -> dict[str, Any]:
    profiles = _build_profiles()
    scenarios = build_scenarios(profiles)
    arms = {
        "FULL_INTEGRATED": {"use_cansec": True, "use_physics": True, "use_qsig": True, "use_cel": True},
        "ABLATE_NO_CANSEC": {"use_cansec": False, "use_physics": True, "use_qsig": True, "use_cel": True},
        "ABLATE_NO_PHYSICS": {"use_cansec": True, "use_physics": False, "use_qsig": True, "use_cel": True},
        "ABLATE_NO_QSIG": {"use_cansec": True, "use_physics": True, "use_qsig": False, "use_cel": True},
        "ABLATE_NO_CEL": {"use_cansec": True, "use_physics": True, "use_qsig": True, "use_cel": False},
    }

    arm_summaries: dict[str, Any] = {}
    full_details: list[dict[str, Any]] = []

    for arm_name, flags in arms.items():
        correct = 0
        cel_ok = 0
        prov_ok = 0
        op_known = 0
        by_quad: dict[str, list[int]] = {}
        for sc in scenarios:
            inc = investigate_incident(
                vehicle_id="EV-M7-LAB",
                target_signal="battery_temp_c",
                series=sc["series"],
                window_start=sc["w0"],
                window_end=sc["w1"],
                can_frames=sc.get("frames"),
                can_monitor=MultiBusCANMonitor(profiles),
                security_event=sc.get("sec_ev"),
                can_id_to_signal={"0x220": "battery_temp_c"},
                **flags,
            )
            hit = inc.incident_class == sc["expected"]
            p_ok = verify_incident_provenance(inc)[0]
            if hit:
                correct += 1
            if inc.cel_verification_passed:
                cel_ok += 1
            if p_ok:
                prov_ok += 1
            if inc.operating_state != "UNKNOWN":
                op_known += 1
            q = sc["quadrant"]
            by_quad.setdefault(q, [0, 0])
            by_quad[q][1] += 1
            if hit:
                by_quad[q][0] += 1
            if arm_name == "FULL_INTEGRATED":
                full_details.append({
                    "id": sc["id"],
                    "quadrant": q,
                    "expected": sc["expected"],
                    "predicted": inc.incident_class,
                    "passed": hit and inc.cel_verification_passed and p_ok,
                    "axes": inc.axes.to_dict(),
                    "compromised_channels": list(inc.compromised_channels),
                    "trustworthy_channels_count": len(inc.trustworthy_channels),
                    "top_hypothesis": inc.ranked_hypotheses[0].hypothesis_id if inc.ranked_hypotheses else None,
                    "next_action": inc.next_best_evidence[0].target_component if inc.next_best_evidence else None,
                    "cel_passed": inc.cel_verification_passed,
                    "provenance_verified": p_ok,
                    "graph_nodes": len(inc.evidence_graph.nodes),
                    "graph_edges": len(inc.evidence_graph.edges),
                })
        arm_summaries[arm_name] = {
            "accuracy": round(correct / len(scenarios), 4),
            "correct": correct,
            "total": len(scenarios),
            "operating_state_known": op_known,
            "cel_verified_count": cel_ok,
            "provenance_verified_count": prov_ok,
            "by_quadrant": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_quad.items())},
        }

    return {
        "benchmark_scope": "CONTROLLED_CYBER_PHYSICAL_LABORATORY_NOT_EXTERNAL_DATASET",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_scenarios": len(scenarios),
        "arms": arm_summaries,
        "full_integrated_cases": full_details,
        "all_full_passed": all(c["passed"] for c in full_details),
    }


def _render_md(rep: dict[str, Any]) -> str:
    lines = [
        "# Milestone 7 WP2.6 & WP3 — Concurrent Cyber-Physical Laboratory & Ablation Study",
        "",
        f"> **Scope Notice:** `{rep['benchmark_scope']}` · Generated `{rep['generated_utc']}` · Controlled 4-quadrant laboratory (A: Normal, B: Cyber-Only, C: Physical-Only, D: Concurrent Cooling + CAN Compromise, I: Indeterminate) across `DRIVING`, `FAST_CHARGING`, and `HIGHWAY_CLIMB` regimes.",
        "",
        "## 1. Subsystem Ablation Matrix (`14` Scenarios)",
        "",
        "| Configuration | Accuracy | A (Normal) | B (Cyber) | C (Physical) | D (Concurrent) | I (Indet.) | OpState Known | CEL Verified |",
        "| --- | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |",
    ]
    for arm, st in rep["arms"].items():
        bq = st["by_quadrant"]
        lines.append(
            f"| `{arm}` | **{st['correct']}/{st['total']} ({st['accuracy']*100:.1f}%)** | {bq.get('A','-')} | {bq.get('B','-')} | {bq.get('C','-')} | {bq.get('D','-')} | {bq.get('I','-')} | {st['operating_state_known']}/{st['total']} | {st['cel_verified_count']}/{st['total']} |"
        )
    lines.extend([
        "",
        "## 2. Full Integrated Results (`FULL_INTEGRATED`)",
        "",
        "| Scenario | Expected | Predicted | Target Trust | Indep. Phys Abn. | Cyber Status | Top Hypothesis | CEL | Pass |",
        "| --- | --- | --- | ---: | ---: | --- | --- | :---: | :---: |",
    ])
    for c in rep["full_integrated_cases"]:
        ax = c["axes"]
        lines.append(
            f"| `{c['id']}` | `{c['expected']}` | `{c['predicted']}` | {ax['measurement_trust']:.2f} | {ax['independent_physical_abnormality']:.2f} | `{ax['cyber_integrity_status']}` | `{c['top_hypothesis']}` | `{c['cel_passed']}` | `{c['passed']}` |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "results/phase2/milestone7_concurrent_lab.json")
    ap.add_argument("--out-md", type=Path, default=REPO_ROOT / "results/phase2/MILESTONE7_CONCURRENT_LAB.md")
    args = ap.parse_args(argv)

    rep = run_lab()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(_render_md(rep), encoding="utf-8")
    print(json.dumps({"all_full_passed": rep["all_full_passed"], "arms": rep["arms"]}, indent=2))
    return 0 if rep["all_full_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
