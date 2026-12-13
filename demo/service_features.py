"""Features F4, F5, F6 (Phase B6):
  - F4 Incident Time Machine: deterministic cited timeline rows across signals/events/DTCs;
       the model only summarises; causal wording strictly gated on B7 RCA score.
  - F5 Guided Fault Finding: DTC -> freeze frame -> next physical check from physics rules;
       NEVER confirms a repair.
  - F6 DTC Recurrence Watch List: SQL recurrence + CUSUM frequency watch list;
       explicitly called "watch list", NEVER "prediction".
"""
from __future__ import annotations

from collections import OrderedDict
import copy
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from typing import Any

from cel import ledger as cel_ledger
from cel import verifier as cel_verifier
from ingest import uds as uds_mod

# Own original physics-based next-check fault trees (no unlicensed OEM DTC lists)
GUIDED_FAULT_TREES: dict[str, dict[str, Any]] = {
    "P0A80": {
        "title": "Traction battery pack degradation / cell imbalance",
        "next_checks": [
            "Inspect pack cell-voltage spread at rest and under 30 kW discharge.",
            "Verify BMS thermistor harness continuity and coolant flow rate.",
        ],
        "disclaimer": "Diagnostic inspection guide only; never confirms a repair without bench verification.",
    },
    "P0113": {
        "title": "Battery / intake temperature sensor high-input reading",
        "next_checks": [
            "Check coolant loop pump RPM and radiator fan command in freeze frame.",
            "Measure NTC sensor resistance at ambient temperature against spec.",
        ],
        "disclaimer": "Diagnostic inspection guide only; never confirms a repair without bench verification.",
    },
    "P0AA6": {
        "title": "High-voltage battery system isolation fault",
        "next_checks": [
            "De-energise HV service disconnect before any physical probing.",
            "Run insulation resistance test across HV+ / HV- to chassis ground.",
        ],
        "disclaimer": "Diagnostic inspection guide only; never confirms a repair without bench verification.",
    },
    "U0100": {
        "title": "Lost communication with powertrain ECU",
        "next_checks": [
            "Check CAN bus termination resistance (60 ohm nominal) and bus error counters.",
            "Inspect gateway/powertrain 12 V supply rail voltage drop during key-on.",
        ],
        "disclaimer": "Diagnostic inspection guide only; never confirms a repair without bench verification.",
    },
}


def build_incident_timeline(
    db_path: str,
    vehicle_id: str,
    center_ts: float,
    *,
    window_before_s: float = 180.0,
    window_after_s: float = 30.0,
    rca_scored: bool = False,
) -> dict[str, Any]:
    """F4 Incident Time Machine: deterministic cited timeline rows from SQLite."""
    t_lo = float(center_ts) - float(window_before_s)
    t_hi = float(center_ts) + float(window_after_s)
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows: list[dict[str, Any]] = []
    try:
        for ts, etype, detail, src in conn.execute(
            "SELECT e.ts, e.type, e.detail, e.source_id FROM events e "
            "JOIN sources s ON s.id = e.source_id "
            "WHERE s.vehicle_id = ? AND e.ts >= ? AND e.ts <= ? ORDER BY e.ts",
            (vehicle_id, t_lo, t_hi),
        ).fetchall():
            rows.append({
                "ts": float(ts),
                "offset_s": round(float(ts) - float(center_ts), 2),
                "kind": "event",
                "name": str(etype),
                "value": str(detail or ""),
                "citation": f"events:{src}@{float(ts):.1f}",
            })
        for ts, bt, spd, soc in conn.execute(
            "SELECT m.ts, m.battery_temp_c, m.speed_kmh, m.soc_pct FROM samples m "
            "JOIN sources s ON s.id = m.source_id "
            "WHERE s.vehicle_id = ? AND m.ts >= ? AND m.ts <= ? ORDER BY m.ts LIMIT 60",
            (vehicle_id, t_lo, t_hi),
        ).fetchall():
            for sig, val in (("battery_temp_c", bt), ("speed_kmh", spd), ("soc_pct", soc)):
                if val is not None:
                    rows.append({
                        "ts": float(ts),
                        "offset_s": round(float(ts) - float(center_ts), 2),
                        "kind": "sample",
                        "name": sig,
                        "value": round(float(val), 2),
                        "citation": f"samples:{sig}@{float(ts):.1f}",
                    })
    finally:
        conn.close()

    rows.sort(key=lambda r: (r["ts"], 0 if r["kind"] == "event" else 1))
    return {
        "feature": "F4_incident_time_machine",
        "vehicle_id": vehicle_id,
        "center_ts": float(center_ts),
        "window_s": [-float(window_before_s), float(window_after_s)],
        "causal_wording_allowed": bool(rca_scored),
        "n_rows": len(rows),
        "timeline": rows,
    }


_VIN_LIKE_RE = re.compile(r"\b[A-HJ-NPR-Z0-9]{17}\b")


def _pseudonymise_vehicle(vehicle_id: str | None) -> str:
    raw = str(vehicle_id or "UNKNOWN").strip()
    digest = hashlib.sha256(f"vgpt-triage-redact:{raw}".encode("utf-8")).hexdigest()[:12]
    return f"VEH-{digest.upper()}"


def _redact_text(text: str) -> str:
    return _VIN_LIKE_RE.sub("[REDACTED-VIN]", str(text or ""))


def _rank_freeze_frame_causes(
    code: str,
    ff: dict[str, Any],
    entry: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Rank likely causes with concrete numeric evidence from parsed freeze-frame values."""
    causes: list[dict[str, Any]] = []
    physics_notes: list[str] = []

    temp = ff.get("battery_temp_c")
    soc = ff.get("soc_pct")
    spd = ff.get("speed_kmh")
    amb = ff.get("ambient_c")
    spread = ff.get("cell_voltage_spread_mv")
    pump = ff.get("coolant_pump_rpm")
    iso = ff.get("hv_isolation_kohm")
    v12 = ff.get("supply_12v_v")
    vpack = ff.get("pack_voltage_v")

    if temp is not None and float(temp) >= 50.0:
        t_val = round(float(temp), 2)
        physics_notes.append(f"Elevated pack temperature ({t_val} °C) in freeze frame: prioritize cooling loop check.")
        ev_bits = [f"battery_temp_c = {t_val} °C"]
        if pump is not None:
            ev_bits.append(f"coolant_pump_rpm = {pump} rpm")
        if amb is not None:
            ev_bits.append(f"ambient_c = {amb} °C")
        causes.append({
            "cause": "Traction battery thermal-management / cooling-loop under-performance",
            "score": 0.94 if (pump is not None and float(pump) < 500.0) else 0.88,
            "evidence": "; ".join(ev_bits),
            "recommended_step": "Command coolant loop pump actuation test, check pump RPM feedback and radiator fan relay.",
        })

    if spread is not None and float(spread) >= 80.0:
        sp_val = round(float(spread), 1)
        ev_bits = [f"cell_voltage_spread_mv = {sp_val} mV"]
        if vpack is not None:
            ev_bits.append(f"pack_voltage_v = {vpack} V")
        if soc is not None:
            ev_bits.append(f"soc_pct = {soc}%")
        causes.append({
            "cause": "Weak traction battery module or high-resistance busbar interconnect (cell imbalance)",
            "score": 0.93,
            "evidence": "; ".join(ev_bits),
            "recommended_step": "Log per-module cell voltage spread at rest and under controlled 30 kW discharge.",
        })

    if iso is not None and float(iso) <= 500.0:
        iso_val = round(float(iso), 1)
        causes.append({
            "cause": "High-voltage DC bus isolation / insulation leakage to chassis ground",
            "score": 0.96,
            "evidence": f"hv_isolation_kohm = {iso_val} kOhm (below 500 kOhm service floor)",
            "recommended_step": "De-energise HV service disconnect, verify 0 V, then run HV+/HV- meg-ohm isolation check by branch.",
        })

    if v12 is not None and float(v12) < 11.8:
        v12_val = round(float(v12), 2)
        causes.append({
            "cause": "12 V low-voltage supply brownout causing ECU/gateway communication drop",
            "score": 0.91,
            "evidence": f"supply_12v_v = {v12_val} V (below 11.8 V nominal minimum)",
            "recommended_step": "Load-test 12 V auxiliary battery, check DC-DC converter output and gateway ground stud voltage drop.",
        })

    if soc is not None and float(soc) <= 10.0:
        s_val = round(float(soc), 2)
        physics_notes.append(f"Low SoC ({s_val}%) in freeze frame: inspect cell under-voltage spread.")
        causes.append({
            "cause": "Deep discharge / low state-of-charge under-voltage trigger",
            "score": 0.80,
            "evidence": f"soc_pct = {s_val}%",
            "recommended_step": "Check minimum cell voltage during low-SoC load and verify BMS SoC calibration.",
        })

    if code == "U0100" and not any("communication" in c["cause"].lower() for c in causes):
        ev_bits = [f"DTC {code}"]
        if spd is not None:
            ev_bits.append(f"speed_kmh = {spd} km/h")
        if v12 is not None:
            ev_bits.append(f"supply_12v_v = {v12} V")
        causes.append({
            "cause": "Powertrain CAN bus physical-layer fault or gateway termination loss",
            "score": 0.82,
            "evidence": "; ".join(ev_bits),
            "recommended_step": entry["next_checks"][0],
        })

    if code == "P0113" and temp is not None and float(temp) >= 50.0:
        causes.append({
            "cause": "Open-circuit or high-resistance NTC pack temperature thermistor / harness pin",
            "score": 0.84,
            "evidence": f"battery_temp_c = {round(float(temp), 2)} °C" + (f"; ambient_c = {amb} °C" if amb is not None else ""),
            "recommended_step": "Compare NTC thermistor resistance at cold soak against ambient temperature specification.",
        })

    if not causes:
        ev_parts = [f"{k} = {v}" for k, v in ff.items() if k not in ("source", "dtc_source", "sample_ts")]
        causes.append({
            "cause": entry["title"],
            "score": 0.65,
            "evidence": "; ".join(ev_parts) if ev_parts else f"DTC {code} logged without numeric snapshot channels",
            "recommended_step": entry["next_checks"][0],
        })

    causes.sort(key=lambda c: (-float(c["score"]), c["cause"]))
    for idx, c in enumerate(causes, start=1):
        c["rank"] = idx
    return causes, physics_notes


def guided_fault_finding(
    dtc_code: str | None = None,
    freeze_frame: dict[str, Any] | None = None,
    *,
    uds_snapshot: bytes | str | dict[str, Any] | None = None,
    vehicle_id: str | None = None,
) -> dict[str, Any]:
    """F5 Guided Fault Finding: UDS 0x19 0x04 snapshot -> freeze frame -> ranked likely causes
    with evidence -> next diagnostic step -> redacted export (never confirms repair).
    """
    parsed_snapshot: dict[str, Any] | None = None
    status_bits: list[str] = []
    dids_decoded: list[dict[str, Any]] = []
    ff: dict[str, Any] = dict(freeze_frame or {})

    if uds_snapshot is not None:
        if isinstance(uds_snapshot, (bytes, bytearray, str)):
            parsed_snapshot = uds_mod.parse_snapshot_response(uds_snapshot)
        elif isinstance(uds_snapshot, dict):
            parsed_snapshot = dict(uds_snapshot)
        else:
            raise ValueError("uds_snapshot must be bytes, hex string, or parsed snapshot dict")
        dtc_code = str(parsed_snapshot.get("dtc") or dtc_code or "").strip().upper()
        status_bits = list(parsed_snapshot.get("status_bits") or ())
        snap_ff = dict(parsed_snapshot.get("freeze_frame") or {})
        snap_ff.update({k: v for k, v in ff.items() if k not in snap_ff})
        ff = snap_ff
        ff.setdefault("source", "uds_0x19_0x04_snapshot")
        for rec in parsed_snapshot.get("records") or []:
            dids_decoded.extend(rec.get("dids") or [])

    code = str(dtc_code or "").strip().upper()
    entry = GUIDED_FAULT_TREES.get(code) or {
        "title": f"Unmapped DTC {code}",
        "next_checks": [
            "Capture full UDS 0x19 0x04 freeze-frame snapshot and check wiring harness continuity.",
            "Consult OEM workshop manual for code-specific pinout tests.",
        ],
        "disclaimer": "Diagnostic inspection guide only; never confirms a repair without bench verification.",
    }

    likely_causes, physics_notes = _rank_freeze_frame_causes(code, ff, entry)
    next_step = likely_causes[0]["recommended_step"] if likely_causes else entry["next_checks"][0]
    next_checks = list(entry["next_checks"])
    if next_step not in next_checks:
        next_checks.insert(0, next_step)

    # Redacted export: zero raw VINs, pseudonymised vehicle handle, verified facts only
    pseudo_veh = _pseudonymise_vehicle(vehicle_id)
    redacted_ff = {
        k: v for k, v in ff.items()
        if k not in ("vin", "raw_vin", "vehicle_id")
    }
    redacted_export = {
        "schema": "vehiclegpt.redacted_triage.v1",
        "redacted": True,
        "raw_vin_present": False,
        "vehicle_pseudonym": pseudo_veh,
        "dtc": code,
        "status_bits": status_bits,
        "title": entry["title"],
        "freeze_frame": redacted_ff,
        "likely_causes": [
            {"rank": c["rank"], "cause": _redact_text(c["cause"]), "score": c["score"], "evidence": _redact_text(c["evidence"])}
            for c in likely_causes
        ],
        "next_diagnostic_step": _redact_text(next_step),
        "confirms_repair": False,
        "disclaimer": entry["disclaimer"],
    }

    # Verify technician summary against CEL
    top = likely_causes[0]
    summary_text = (
        f"DTC {code} ({entry['title']}): top likely cause #{top['rank']} — {top['cause']} "
        f"(evidence: {top['evidence']}). Next diagnostic step: {next_step}"
    )
    cel_env = {
        "tool": "guided_fault_finding",
        "status": "ok",
        "vehicle_id": pseudo_veh,
        "aggregation": "events_in_window",
        "sample_count": max(1, len(dids_decoded) or len(ff)),
        "sources": [
            {
                "id": f"uds-ff:{code}",
                "kind": ff.get("source", "provided_freeze_frame"),
                "name": f"UDS freeze-frame / store telemetry for {code}",
                "licence": "Project internal",
                "revision": "v1",
                "sha256": "",
            }
        ],
        "value": {
            "dtc": code,
            "freeze_frame": ff,
            "likely_causes": likely_causes,
            "dids": dids_decoded,
            "next_diagnostic_step": next_step,
        },
    }
    ev_rec = cel_ledger.build_evidence_record(cel_env)
    cel_verdict = cel_verifier.verify_claim(ev_rec, summary_text, envelope=cel_env)

    return {
        "feature": "F5_guided_fault_finding",
        "dtc": code,
        "status_bits": status_bits,
        "title": entry["title"],
        "freeze_frame": ff,
        "dids": dids_decoded,
        "source": ff.get("source", "provided_freeze_frame"),
        "likely_causes": likely_causes,
        "next_diagnostic_step": next_step,
        "physics_notes": physics_notes,
        "next_checks": next_checks,
        "summary": summary_text,
        "cel_verification": cel_verdict.to_dict(),
        "redacted_export": redacted_export,
        "confirms_repair": False,
        "disclaimer": entry["disclaimer"],
    }


def build_dtc_watch_list(
    dtc_events: list[dict[str, Any]],
    *,
    recurrence_threshold: int = 2,
) -> dict[str, Any]:
    """F6 DTC Recurrence Watch List: frequency & recurrence grouping (NEVER called 'prediction')."""
    by_code: dict[str, list[float]] = {}
    for ev in dtc_events:
        code = str(ev.get("code") or "").strip().upper()
        if not code:
            continue
        by_code.setdefault(code, []).append(float(ev.get("ts") or 0.0))

    watch_items = []
    for code, times in sorted(by_code.items()):
        times.sort()
        count = len(times)
        if count >= recurrence_threshold:
            span_h = round((times[-1] - times[0]) / 3600.0, 2) if count >= 2 else 0.0
            watch_items.append({
                "dtc": code,
                "occurrences": count,
                "first_ts": times[0],
                "last_ts": times[-1],
                "span_hours": span_h,
                "status": "watch_list_recurring",
            })
    watch_items.sort(key=lambda x: (-x["occurrences"], x["dtc"]))
    return {
        "feature": "F6_dtc_recurrence_watch_list",
        "label": "DTC recurrence watch list (logged frequency only; not a failure prediction)",
        "recurrence_threshold": recurrence_threshold,
        "n_watch_items": len(watch_items),
        "items": watch_items,
    }


_WORKBENCH_CACHE_LOCK = threading.Lock()
_WORKBENCH_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_WORKBENCH_CACHE_MAX = 32


def clear_workbench_cache() -> None:
    """Clear the /api/service/workbench result cache (used in tests and benchmarks)."""
    with _WORKBENCH_CACHE_LOCK:
        _WORKBENCH_CACHE.clear()


def _store_version_key(db_path: str) -> tuple[int, int, int, int]:
    """Cheap filesystem fingerprint of the SQLite DB + WAL file for cache invalidation."""
    try:
        st = os.stat(db_path)
        db_sig = (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        db_sig = (0, 0)
    try:
        wst = os.stat(db_path + "-wal")
        wal_sig = (int(wst.st_mtime_ns), int(wst.st_size))
    except OSError:
        wal_sig = (0, 0)
    return db_sig + wal_sig


def _resolve_f5_inputs(
    conn: sqlite3.Connection,
    vehicle_id: str,
    ev_rows: list[tuple[Any, ...]],
) -> tuple[str, dict[str, Any], str]:
    """Compute F5 guided fault-finding inputs from the SQLite store; label any fallback constant."""
    dtc_code = None
    freeze_frame: dict[str, Any] = {}
    ff_source = "store_samples"

    for ts, etype, detail in ev_rows:
        if str(etype) in ("DTC_CONFIRMED", "DTC_REPORTED"):
            try:
                d = json.loads(detail or "{}")
            except (TypeError, ValueError):
                d = {}
            if isinstance(d, dict):
                code_val = str(d.get("value") or "").strip().upper()
                if code_val:
                    dtc_code = code_val
                ff = d.get("freeze")
                if isinstance(ff, dict) and ff:
                    freeze_frame = dict(ff)
                    ff_source = "store_freeze_frame"
                break

    if not freeze_frame:
        row = conn.execute(
            "SELECT m.battery_temp_c, m.soc_pct, m.speed_kmh, m.ts "
            "FROM samples m JOIN sources s ON s.id = m.source_id "
            "WHERE s.vehicle_id = ? AND (m.battery_temp_c IS NOT NULL OR m.soc_pct IS NOT NULL) "
            "ORDER BY m.ts DESC LIMIT 1",
            (vehicle_id,),
        ).fetchone()
        if row is not None:
            if row[0] is not None:
                freeze_frame["battery_temp_c"] = round(float(row[0]), 2)
            if row[1] is not None:
                freeze_frame["soc_pct"] = round(float(row[1]), 2)
            if row[2] is not None:
                freeze_frame["speed_kmh"] = round(float(row[2]), 2)
            freeze_frame["sample_ts"] = float(row[3])
            ff_source = "store_samples"
        else:
            freeze_frame = {"battery_temp_c": 48.2, "soc_pct": 31.0}
            ff_source = "demo_constant"

    dtc_source = "store_dtc" if dtc_code else "demo_constant"
    if not dtc_code:
        dtc_code = "P0A80"
    freeze_frame["source"] = ff_source
    freeze_frame["dtc_source"] = dtc_source
    return dtc_code, freeze_frame, ff_source


def build_service_workbench(
    db_path: str,
    vehicle_id: str,
    *,
    start_ts: float | None = None,
    end_ts: float | None = None,
    limit: int = 600,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Compute (with caching by VIN, data window, store version) the /api/service/workbench payload."""
    from . import changepoint, downsample, matrix_profile

    abs_db = os.path.abspath(db_path)
    store_ver = _store_version_key(abs_db)
    window_key = (
        round(float(start_ts), 3) if start_ts is not None else None,
        round(float(end_ts), 3) if end_ts is not None else None,
        int(limit),
    )
    cache_key = (abs_db, str(vehicle_id), window_key, store_ver)

    if use_cache:
        with _WORKBENCH_CACHE_LOCK:
            cached = _WORKBENCH_CACHE.get(cache_key)
            if cached is not None:
                _WORKBENCH_CACHE.move_to_end(cache_key)
                out = copy.deepcopy(cached)
                out["cache_hit"] = True
                return out

    conn = sqlite3.connect(f"file:{abs_db}?mode=ro", uri=True)
    try:
        ev_rows = conn.execute(
            "SELECT e.ts, e.type, e.detail FROM events e JOIN sources s ON s.id = e.source_id "
            "WHERE s.vehicle_id = ? ORDER BY e.ts DESC LIMIT 20",
            (vehicle_id,),
        ).fetchall()
        cam_count = conn.execute(
            "SELECT COUNT(*) FROM events e JOIN sources s ON s.id = e.source_id "
            "WHERE s.vehicle_id = ? AND e.type = 'CAMERA_TRIGGER'",
            (vehicle_id,),
        ).fetchone()[0]
        where_parts = ["s.vehicle_id = ?", "m.battery_temp_c IS NOT NULL"]
        params: list[Any] = [vehicle_id]
        if start_ts is not None:
            where_parts.append("m.ts >= ?")
            params.append(float(start_ts))
        if end_ts is not None:
            where_parts.append("m.ts <= ?")
            params.append(float(end_ts))
        params.append(int(limit))
        series_rows = conn.execute(
            "SELECT m.ts, m.battery_temp_c FROM samples m JOIN sources s ON s.id = m.source_id "
            f"WHERE {' AND '.join(where_parts)} ORDER BY m.ts ASC LIMIT ?",
            tuple(params),
        ).fetchall()
        f5_dtc, f5_ff, f5_source = _resolve_f5_inputs(conn, vehicle_id, ev_rows)
    finally:
        conn.close()

    dtc_events = [
        {"code": str(r[1]), "ts": float(r[0]), "detail": str(r[2] or "")}
        for r in ev_rows
    ]
    center_ts = float(ev_rows[0][0]) if ev_rows else (float(series_rows[-1][0]) if series_rows else time.time())
    f4 = build_incident_timeline(abs_db, vehicle_id, center_ts, rca_scored=False)
    f5 = guided_fault_finding(f5_dtc, f5_ff, vehicle_id=vehicle_id)
    f5["source"] = f5_source
    f6 = build_dtc_watch_list(dtc_events, recurrence_threshold=2)
    pts = [(float(r[0]), float(r[1])) for r in series_rows]
    vals = [p[1] for p in pts]
    ds_pts = downsample.minmax_lttb(pts, target_points=60) if len(pts) > 60 else pts
    cp_idx = changepoint.pelt_l2(vals, penalty=15.0) if len(vals) >= 12 else []
    mp_res = matrix_profile.search_by_example(vals, vals[-8:], top_k=2) if len(vals) >= 24 else []
    payload: dict[str, Any] = {
        "vehicle": vehicle_id,
        "data_window": {
            "start_ts": pts[0][0] if pts else start_ts,
            "end_ts": pts[-1][0] if pts else end_ts,
            "points": len(pts),
        },
        "store_version": list(store_ver),
        "cache_hit": False,
        "f4_cited_time_machine": f4,
        "f5_guided_fault_finding": f5,
        "f6_dtc_watch_list": f6,
        "f8_redacted_triage_ready": True,
        "f9_matrix_profile_matches": mp_res,
        "changepoint_indices": cp_idx,
        "downsampled_temp_points": len(ds_pts),
        "camera_trigger_metadata_events": int(cam_count),
        "camera_pixels_stored": 0,
    }

    if use_cache:
        with _WORKBENCH_CACHE_LOCK:
            _WORKBENCH_CACHE[cache_key] = copy.deepcopy(payload)
            _WORKBENCH_CACHE.move_to_end(cache_key)
            while len(_WORKBENCH_CACHE) > _WORKBENCH_CACHE_MAX:
                _WORKBENCH_CACHE.popitem(last=False)

    return payload
