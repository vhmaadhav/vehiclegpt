#!/usr/bin/env python3
"""Milestone 7 WP4: Operational Incident Lifecycle Evaluation Harness (8 Mandatory Experiments)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cansec import MultiBusCANMonitor  # noqa: E402
from cyber_physical import (  # noqa: E402
    INCIDENT_CONCURRENT,
    INCIDENT_CYBER_ONLY,
    INCIDENT_INDETERMINATE,
    SEVERITY_CRITICAL,
    SEVERITY_HIGH,
    STATE_CONFIRMED,
    STATE_INVESTIGATING,
    STATE_OPEN,
    STATE_REOPENED,
    STATE_RESOLVED,
    OperationalIncidentManager,
    investigate_incident,
)
from tests.test_cyber_physical import (  # noqa: E402
    _clean_can_window,
    _cooling_fault_series,
    _healthy_series,
    _spoofed_can_window,
    _train_profile,
)


def run_wp4_suite() -> dict[str, Any]:
    t0 = time.perf_counter()
    profiles = _train_profile()

    def mk_cyber(t_base: float, vid: str = "EV-WP4", target: str = "battery_temp_c"):
        s, w0, w1 = _healthy_series()
        return investigate_incident(
            vehicle_id=vid, target_signal=target, series=s, window_start=w0, window_end=w1,
            can_frames=_spoofed_can_window(t_base=t_base), can_monitor=MultiBusCANMonitor(profiles),
            can_id_to_signal={"0x220": target},
        )

    def mk_norm(t_base: float, vid: str = "EV-WP4", target: str = "battery_temp_c"):
        s, w0, w1 = _healthy_series()
        return investigate_incident(
            vehicle_id=vid, target_signal=target, series=s, window_start=w0, window_end=w1,
            can_frames=_clean_can_window(0, t_base=t_base), can_monitor=MultiBusCANMonitor(profiles),
            can_id_to_signal={"0x220": target},
        )

    def mk_conc(t_base: float, vid: str = "EV-WP4"):
        s, w0, w1 = _cooling_fault_series(mask_battery_temp=True)
        return investigate_incident(
            vehicle_id=vid, target_signal="battery_temp_c", series=s, window_start=w0, window_end=w1,
            can_frames=_spoofed_can_window(t_base=t_base), can_monitor=MultiBusCANMonitor(profiles),
            can_id_to_signal={"0x220": "battery_temp_c"},
        )

    def mk_indet(t_base: float, vid: str = "EV-WP4"):
        ts = [1760700000 + i * 10 for i in range(10)]
        return investigate_incident(
            vehicle_id=vid, target_signal="battery_temp_c",
            series={"battery_temp_c": [(t, 31.0) for t in ts]}, window_start=ts[0], window_end=ts[-1],
            can_frames=_spoofed_can_window(t_base=t_base), can_monitor=MultiBusCANMonitor(profiles),
            can_id_to_signal={"0x220": "battery_temp_c"},
        )

    experiments: list[dict[str, Any]] = []

    # 1. Duplicate event ingestion
    with OperationalIncidentManager(":memory:") as m:
        obs = mk_cyber(100.0)
        r1 = m.ingest(obs, event_ts=1000.0)
        r2 = m.ingest(obs, event_ts=1000.0)
        r3 = m.ingest(obs, event_ts=1002.0)
        inc = m.get_incident(r1.op_incident_id)
        ok = r1.accepted and (not r1.duplicate) and r2.duplicate and r3.duplicate and len(m.list_incidents()) == 1 and inc.observation_count == 1
        experiments.append({"id": "exp1_duplicate_event_ingestion", "passed": ok, "incidents": len(m.list_incidents()), "observations": inc.observation_count})

    # 2. Repeated CAN alerts from same attack
    with OperationalIncidentManager(":memory:") as m:
        ids, sts = set(), []
        for k in range(5):
            r = m.ingest(mk_cyber(100.0 + k * 10.0), event_ts=2000.0 + k * 5.0)
            ids.add(r.op_incident_id)
            sts.append(r.current_state)
        inc = m.get_incident(next(iter(ids)))
        ok = len(ids) == 1 and sts[0] == STATE_OPEN and sts[-1] == STATE_CONFIRMED and inc.observation_count == 5 and inc.severity == SEVERITY_HIGH
        experiments.append({"id": "exp2_repeated_can_alerts_same_attack", "passed": ok, "transitions": sts, "severity": inc.severity})

    # 3. Concurrent cooling fault + manipulated temperature
    with OperationalIncidentManager(":memory:") as m:
        r = m.ingest(mk_conc(150.0), event_ts=3000.0)
        inc = m.get_incident(r.op_incident_id)
        ok = r.current_state == STATE_CONFIRMED and r.severity == SEVERITY_CRITICAL and inc.incident_class == INCIDENT_CONCURRENT and inc.contradictory_evidence_count > 0 and "battery_temp_c" in inc.compromised_channels and "cell_voltage_spread_mv" in inc.trustworthy_channels
        experiments.append({"id": "exp3_concurrent_cooling_and_temp_manipulation", "passed": ok, "state": inc.state, "severity": inc.severity, "contradictory_edges": inc.contradictory_evidence_count})

    # 4. Multiple unrelated incidents on same vehicle
    with OperationalIncidentManager(":memory:") as m:
        r1 = m.ingest(mk_conc(100.0, vid="EV-MULTI"), event_ts=4000.0)
        r2 = m.ingest(mk_cyber(110.0, vid="EV-MULTI", target="speed_kmh"), event_ts=4005.0)
        ok = r1.op_incident_id != r2.op_incident_id and len(m.list_incidents(vehicle_id="EV-MULTI")) == 2
        experiments.append({"id": "exp4_multiple_unrelated_incidents_same_vehicle", "passed": ok, "distinct_incidents": len(m.list_incidents(vehicle_id="EV-MULTI"))})

    # 5. Vehicle / process restart during open incident
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "restart_test.sqlite"
        o1, o2 = mk_cyber(100.0), mk_conc(120.0)
        with OperationalIncidentManager(db) as m1:
            r1 = m1.ingest(o1, event_ts=5000.0)
            op_id = r1.op_incident_id
        with OperationalIncidentManager(db) as m2:
            rec = m2.get_incident(op_id)
            r_dup = m2.ingest(o1, event_ts=5000.0)
            r2 = m2.ingest(o2, event_ts=5020.0)
            int_ok, _ = m2.verify_store_integrity()
            ok = rec is not None and rec.state == STATE_OPEN and r_dup.duplicate and r2.op_incident_id == op_id and r2.current_state == STATE_CONFIRMED and r2.severity == SEVERITY_CRITICAL and int_ok
            experiments.append({"id": "exp5_vehicle_restart_during_open_incident", "passed": ok, "post_restart_state": r2.current_state, "integrity_verified": int_ok})

    # 6. Recovery after temporary sensor dropout
    with OperationalIncidentManager(":memory:") as m:
        r1 = m.ingest(mk_indet(100.0), event_ts=6000.0)
        r2 = m.ingest(mk_indet(110.0), event_ts=6010.0)
        r3 = m.ingest(mk_norm(120.0), event_ts=6020.0)
        r4 = m.ingest(mk_norm(130.0), event_ts=6030.0)
        ok = r1.current_state == STATE_OPEN and r2.current_state == STATE_INVESTIGATING and r3.current_state == STATE_INVESTIGATING and r4.current_state == STATE_RESOLVED
        experiments.append({"id": "exp6_recovery_after_temporary_sensor_dropout", "passed": ok, "states": [r1.current_state, r2.current_state, r3.current_state, r4.current_state]})

    # 7. Resolution followed by recurrence
    with OperationalIncidentManager(":memory:") as m:
        r1 = m.ingest(mk_conc(100.0), event_ts=7000.0)
        m.ingest(mk_norm(110.0), event_ts=7010.0)
        r_res = m.ingest(mk_norm(120.0), event_ts=7020.0)
        r_re = m.ingest(mk_conc(140.0), event_ts=7040.0)
        inc = m.get_incident(r1.op_incident_id)
        tl = [e.event_type for e in m.get_timeline(r1.op_incident_id)]
        ok = r_res.current_state == STATE_RESOLVED and r_re.current_state == STATE_REOPENED and inc.reopen_count == 1 and tl == ["DETECTED", "EVIDENCE_ADDED", "RESOLVED", "REOPENED"]
        experiments.append({"id": "exp7_resolution_followed_by_recurrence", "passed": ok, "timeline": tl, "reopen_count": inc.reopen_count})

    # 8. Tampered or invalid provenance
    with OperationalIncidentManager(":memory:") as m:
        bad = mk_conc(100.0).to_dict()
        bad["incident_class"] = "NORMAL"
        r = m.ingest(bad, event_ts=8000.0)
        ok = (not r.accepted) and ("tampered" in r.reason) and len(m.list_incidents()) == 0
        experiments.append({"id": "exp8_tampered_or_invalid_provenance", "passed": ok, "rejected_reason": r.reason})

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "scope": "M7_WP4_OPERATIONAL_INCIDENT_LIFECYCLE",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_ms": elapsed_ms,
        "total_experiments": len(experiments),
        "passed_experiments": sum(1 for e in experiments if e["passed"]),
        "all_passed": all(e["passed"] for e in experiments),
        "experiments": experiments,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "results/phase2/milestone7_wp4_lifecycle.json")
    args = ap.parse_args(argv)
    rep = run_wp4_suite()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": rep["passed_experiments"], "total": rep["total_experiments"], "all_passed": rep["all_passed"], "elapsed_ms": rep["elapsed_ms"]}))
    return 0 if rep["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
