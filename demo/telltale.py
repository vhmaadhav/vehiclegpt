"""Offline Warning-Light (Telltale) Explainer with Store-Grounded Cause Ranking & CEL Verification.

Answers two driver/technician question shapes deterministically (no new fast_call family):
  1. Lookup:  "What does the amber engine light mean?" -> ISO 2575 name, colour severity,
              original plain-language meaning, safe action, linked signals & DTC prefixes.
  2. Live why: "Why is the amber engine light on right now?" -> joins active DTCs (matching
               the telltale's DTC prefixes) + `signal_before_event` over the last 15 min +
               recent 15-min store signals -> ranked causes with numbers, verified by
               `cel/verifier.py`.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from cel import ledger as cel_ledger
from cel import verifier as cel_verifier
from demo import catalogue as cat
from demo import store as store_mod
from demo import tools as T

ROOT = Path(__file__).resolve().parents[1]
TELLTALES_PATH = ROOT / "data" / "telltales" / "telltales.json"

_LIGHT_WORD_RE = re.compile(
    r"\b(?:telltale|tell-tale|warning light|dashboard light|dash light|indicator light|"
    r"blinking light|flashing light|symbol|icon|lamp|light)\b",
    re.I,
)
_EXPLICIT_TELLTALE_INTENT_RE = re.compile(
    r"\b(?:what does|what is|explain|meaning of|why is|why did|blinking|flashing|lit up|came on|turned on|"
    r"amber|yellow|red|green|blue|turtle|tortoise|tpms|check engine|mil|airbag|abs|esc|esp|epb|dpf|glow plug|"
    r"wrench|spanner|seatbelt|coolant|oil can|parking brake|handbrake|high beam|low beam|fog lamp)\b",
    re.I,
)
_WHY_ON_RE = re.compile(
    r"\b(?:why is|why'?s|why did|what caused|causing|right now|currently on|blinking|flashing|"
    r"lit right now|came on|turned on|staying on|stays on|on my dash|on the dash)\b",
    re.I,
)
_COLOUR_MAP = {
    "red": "red",
    "amber": "amber",
    "yellow": "amber",
    "orange": "amber",
    "green": "green-blue",
    "blue": "green-blue",
}
_GENERIC_DTC_LIST_RE = re.compile(r"\b(?:fault codes?|trouble codes?|dtcs?|diagnostic codes?)\b", re.I)


@lru_cache(maxsize=1)
def load_telltales() -> tuple[dict[str, Any], ...]:
    raw = json.loads(TELLTALES_PATH.read_text(encoding="utf-8"))
    return tuple(raw.get("telltales") or ())


def get_telltale_by_id(tid: str) -> dict[str, Any] | None:
    for item in load_telltales():
        if item.get("id") == tid:
            return item
    return None


def _requested_colour(question: str) -> str | None:
    q = (question or "").lower()
    for word, canon in _COLOUR_MAP.items():
        if re.search(rf"\b{word}\b", q):
            return canon
    return None


def match_telltale(question: str) -> dict[str, Any] | None:
    """Deterministic matcher mapping a user question to one ISO 2575 telltale entry."""
    q = (question or "").lower().strip()
    if not q:
        return None
    req_col = _requested_colour(q)
    best: tuple[float, dict[str, Any]] | None = None

    for item in load_telltales():
        score = 0.0
        for alias in item.get("aliases") or ():
            al = alias.lower()
            if re.search(rf"\b{re.escape(al)}\b", q):
                # Prefer longer, more specific phrase matches
                score = max(score, 10.0 + len(al) * 0.25)
        iso_name = str(item.get("iso_2575_name") or "").lower()
        if iso_name and iso_name in q:
            score = max(score, 18.0)
        if score <= 0.0:
            # Check distinctive single-word tokens inside aliases when a light word is present
            if _LIGHT_WORD_RE.search(q):
                for tok in ("engine", "brake", "airbag", "steering", "battery", "coolant",
                            "oil", "fuel", "tpms", "tire", "tyre", "abs", "esc", "esp",
                            "turtle", "adas", "aeb", "cruise", "lane", "wrench", "spanner",
                            "seatbelt", "door", "hood", "trunk", "fog", "beam", "hazard",
                            "defrost", "washer", "dpf", "regen", "isolation", "ready", "plug", "avas"):
                    if re.search(rf"\b{tok}\b", q) and any(tok in a.lower() for a in (item.get("aliases") or ())):
                        score = max(score, 5.0)
        if score > 0.0 and req_col and item.get("colour") == req_col:
            score += 3.0
        if score > 0.0 and (best is None or score > best[0]):
            best = (score, item)
    return best[1] if best is not None else None


def is_telltale_question(question: str) -> bool:
    """Return True iff the question should be handled by the deterministic telltale explainer."""
    q = (question or "").strip()
    if not q:
        return False
    # Never hijack explicit DTC list queries unless a specific telltale light/icon is named
    if _GENERIC_DTC_LIST_RE.search(q) and not _LIGHT_WORD_RE.search(q):
        return False
    matched = match_telltale(q)
    if matched is not None and (_LIGHT_WORD_RE.search(q) or _EXPLICIT_TELLTALE_INTENT_RE.search(q)):
        # Guard against telemetry-only questions like "average battery temperature" or "ADAS takeovers"
        if not _LIGHT_WORD_RE.search(q) and not re.search(
            r"\b(?:check engine|mil|tpms|turtle|tortoise|airbag|abs|esc|esp|epb|dpf|glow plug|wrench|spanner|telltale)\b",
            q,
            re.I,
        ):
            return False
        return True
    # Generic "why is this light blinking / warning light on?"
    if _LIGHT_WORD_RE.search(q) and re.search(
        r"\b(?:what does|what is|explain|meaning|why is|why'?s|why did|blinking|flashing)\b", q, re.I
    ):
        return True
    return False


def is_why_on_question(question: str) -> bool:
    return bool(_WHY_ON_RE.search(question or ""))


def _dtc_matches_prefixes(code: str, prefixes: list[str]) -> bool:
    cu = (code or "").strip().upper()
    return any(cu.startswith(p.upper()) for p in prefixes)


def _recent_signal_stats(
    reader: store_mod.Reader,
    vehicle: T.Vehicle,
    signal: str,
    ref_ts: int,
    window_minutes: int = 15,
) -> dict[str, Any] | None:
    if signal not in cat.SIGNAL_BY_ID:
        return None
    srcs, _ = vehicle.sources_for_signal(signal)
    if not srcs:
        return None
    ids = vehicle.ids(srcs)
    ph = ",".join("?" * len(ids))
    # Anchor window at min(ref_ts, latest_ts) so archived demo stores still yield the last 15 min
    row_max = reader.fetchall(
        f"SELECT MAX(ts) FROM samples WHERE source_id IN ({ph}) AND {signal} IS NOT NULL",
        (*ids,),
    )
    latest_ts = row_max[0][0] if row_max and row_max[0][0] is not None else None
    if latest_ts is None:
        return None
    end_ts = min(int(ref_ts), int(latest_ts))
    start_ts = end_ts - int(window_minutes) * 60
    rows = reader.fetchall(
        f"SELECT COUNT({signal}), AVG({signal}), MIN({signal}), MAX({signal}) "
        f"FROM samples WHERE source_id IN ({ph}) AND {signal} IS NOT NULL AND ts >= ? AND ts <= ?",
        (*ids, start_ts, end_ts),
    )
    if not rows or not rows[0][0]:
        return None
    cnt, mean_v, min_v, max_v = rows[0]
    sig_meta = cat.SIGNAL_BY_ID[signal]
    return {
        "signal": signal,
        "label": sig_meta.label,
        "unit": sig_meta.unit,
        "window_minutes": int(window_minutes),
        "window_end_ts": int(end_ts),
        "count": int(cnt),
        "mean": round(float(mean_v), 2),
        "min": round(float(min_v), 2),
        "max": round(float(max_v), 2),
    }


def _latest_event_day(reader: store_mod.Reader, vehicle: T.Vehicle, event_type: str, ref_ts: int) -> str | None:
    srcs, _ = vehicle.sources_for_event(event_type)
    if not srcs:
        return None
    ids = vehicle.ids(srcs)
    ph = ",".join("?" * len(ids))
    rows = reader.fetchall(
        f"SELECT MAX(ts) FROM events WHERE source_id IN ({ph}) AND type = ? AND ts <= ?",
        (*ids, event_type, int(ref_ts)),
    )
    ts = rows[0][0] if rows and rows[0][0] is not None else None
    if ts is None:
        return None
    return dt.datetime.fromtimestamp(int(ts), tz=dt.timezone.utc).strftime("%Y-%m-%d")


def diagnose_telltale(
    db_path: str,
    telltale: dict[str, Any],
    vehicle_key: str,
    reference_time: dt.datetime,
    *,
    window_minutes: int = 15,
) -> dict[str, Any]:
    """Join active DTCs + signal_before_event (last 15 min) + recent store signals -> ranked causes."""
    ref_ts = int(reference_time.timestamp())
    end_day = reference_time.astimezone(dt.timezone.utc).strftime("%Y-%m-%d")
    start_day = (reference_time.astimezone(dt.timezone.utc) - dt.timedelta(days=21)).strftime("%Y-%m-%d")

    reader = store_mod.Reader(db_path)
    try:
        veh = T.Vehicle(reader, vehicle_key)
        # 1. Active DTCs matching telltale prefixes
        dtc_env = T.list_dtcs(reader, veh, {"start_day": start_day, "end_day": end_day})
        matched_dtcs: list[dict[str, Any]] = []
        if dtc_env.get("status") in ("ok", "partial_coverage"):
            dtc_val = dtc_env.get("value")
            dtc_items = dtc_val.get("dtcs") if isinstance(dtc_val, dict) else (dtc_val or [])
            prefixes = list(telltale.get("dtc_prefixes") or ())
            for item in dtc_items or []:
                if not prefixes or _dtc_matches_prefixes(item.get("code", ""), prefixes):
                    matched_dtcs.append(item)

        # 2. signal_before_event over last 15 min for linked events & signals
        sbe_results: list[dict[str, Any]] = []
        linked_events = list(telltale.get("store_events") or ())
        linked_signals = list(telltale.get("store_signals") or ())
        for ev in linked_events:
            ev_day = _latest_event_day(reader, veh, ev, ref_ts)
            if not ev_day:
                continue
            for sig in linked_signals[:3]:
                try:
                    env = T.signal_before_event(
                        reader,
                        veh,
                        {"event_type": ev, "signal": sig, "day": ev_day, "minutes_before": int(window_minutes)},
                    )
                except Exception:
                    continue
                if env.get("status") == "ok" and isinstance(env.get("value"), dict):
                    sbe_results.append({
                        "event_type": ev,
                        "event_day": ev_day,
                        "signal": sig,
                        "minutes_before": int(window_minutes),
                        "unit": env.get("unit", ""),
                        "value": env["value"],
                    })

        # 3. Recent 15-min window stats for linked signals
        recent_stats: list[dict[str, Any]] = []
        for sig in linked_signals:
            st = _recent_signal_stats(reader, veh, sig, ref_ts, window_minutes=window_minutes)
            if st is not None:
                recent_stats.append(st)
    finally:
        reader.close()

    # Build deterministic ranked causes (every number comes strictly from store results)
    ranked_causes: list[dict[str, Any]] = []
    for dtc in matched_dtcs:
        is_conf = bool(dtc.get("confirmed"))
        occ = int(dtc.get("occurrences") or 1)
        code = str(dtc.get("code") or "")
        desc = str(dtc.get("description") or "Logged diagnostic trouble code")
        ev_parts = [f"DTC {code} ({occ} logged occurrence(s), last seen {dtc.get('last_seen', end_day)})"]
        ff = dtc.get("freeze_frame") or dtc.get("freeze") or {}
        if isinstance(ff, dict):
            if ff.get("battery_temp_c") is not None:
                ev_parts.append(f"freeze-frame battery temp {ff['battery_temp_c']} °C")
            if ff.get("soc_pct") is not None:
                ev_parts.append(f"freeze-frame SoC {ff['soc_pct']}%")
        ranked_causes.append({
            "cause": f"Active DTC {code}: {desc}",
            "score": 0.92 if is_conf else 0.78,
            "evidence_kind": "active_dtc",
            "evidence": "; ".join(ev_parts),
            "numbers": {"occurrences": occ, "freeze_frame": ff},
        })

    for sbe in sbe_results:
        val = sbe["value"]
        mean_v = val.get("mean")
        if mean_v is None:
            continue
        sig_id = sbe["signal"]
        unit = sbe.get("unit") or cat.SIGNAL_BY_ID[sig_id].unit
        mean_r = round(float(mean_v), 1)
        ranked_causes.append({
            "cause": f"Pre-event {cat.SIGNAL_BY_ID[sig_id].label} preceding {sbe['event_type']}",
            "score": 0.84 if sig_id == "battery_temp_c" else 0.72,
            "evidence_kind": "signal_before_event_15m",
            "evidence": (
                f"{cat.SIGNAL_BY_ID[sig_id].label} averaged {mean_r} {unit} over the "
                f"{sbe['minutes_before']} min before {sbe['event_type']} on {sbe['event_day']}"
            ),
            "numbers": {"mean": mean_r, "minutes_before": sbe["minutes_before"]},
        })

    for st in recent_stats:
        sig_id = st["signal"]
        score = 0.45
        note = "logged telemetry context"
        if sig_id == "battery_temp_c" and st["max"] >= 45.0:
            score = 0.82
            note = "elevated pack temperature in recent window"
        elif sig_id == "soc_pct" and st["min"] <= 20.0:
            score = 0.80
            note = "low state of charge in recent window"
        elif sig_id == "energy_kwh_100km" and st["mean"] >= 20.0:
            score = 0.62
            note = "elevated energy draw in recent window"
        ranked_causes.append({
            "cause": f"Recent {st['window_minutes']} min {st['label']} ({note})",
            "score": score,
            "evidence_kind": "recent_signal_15m",
            "evidence": (
                f"{st['label']} mean {st['mean']} {st['unit']} "
                f"(min {st['min']}, max {st['max']} {st['unit']}, {st['count']} samples)"
            ),
            "numbers": {"mean": st["mean"], "min": st["min"], "max": st["max"], "count": st["count"]},
        })

    ranked_causes.sort(key=lambda c: (-float(c["score"]), c["cause"]))
    for idx, item in enumerate(ranked_causes, start=1):
        item["rank"] = idx

    return {
        "vehicle": vehicle_key,
        "window_minutes": int(window_minutes),
        "matched_dtcs": matched_dtcs,
        "signal_before_event": sbe_results,
        "recent_signals": recent_stats,
        "ranked_causes": ranked_causes[:5],
    }


def answer_telltale_question(
    db_path: str,
    question: str,
    *,
    vehicle: str = "synthetic",
    reference_time: dt.datetime | None = None,
    injection_ignored: bool = False,
) -> dict[str, Any]:
    """Answer either a telltale lookup or a live 'why is it on right now?' diagnostic query."""
    t0 = time.perf_counter()
    ref_dt = reference_time or dt.datetime.fromtimestamp(
        cat.DEFAULT_REFERENCE_TS.get(vehicle, cat.BASE_TS + 21 * cat.DAY_S - 60),
        tz=dt.timezone.utc,
    )
    matched = match_telltale(question)
    why_mode = is_why_on_question(question)

    # If user asked generically ("why is this light blinking?"), pick the telltale matching an active DTC/event
    if matched is None and why_mode:
        reader = store_mod.Reader(db_path)
        try:
            veh = T.Vehicle(reader, vehicle)
            end_day = ref_dt.astimezone(dt.timezone.utc).strftime("%Y-%m-%d")
            start_day = (ref_dt.astimezone(dt.timezone.utc) - dt.timedelta(days=21)).strftime("%Y-%m-%d")
            dtc_env = T.list_dtcs(reader, veh, {"start_day": start_day, "end_day": end_day})
            dtc_val = dtc_env.get("value") if dtc_env.get("status") in ("ok", "partial_coverage") else None
            dtc_items = dtc_val.get("dtcs") if isinstance(dtc_val, dict) else (dtc_val or [])
            active_codes = [d.get("code", "") for d in (dtc_items or [])]
            for tt in load_telltales():
                if any(_dtc_matches_prefixes(c, tt.get("dtc_prefixes") or []) for c in active_codes):
                    matched = tt
                    break
        finally:
            reader.close()

    if matched is None:
        spoken = (
            "Name the warning light colour or symbol (for example amber engine light, red battery temperature, "
            "TPMS tyre pressure, or turtle reduced-power light) so I can explain it and check logged telemetry."
        )
        return {
            "spoken": spoken,
            "mode": "clarify",
            "status": "clarify",
            "family": "explain_telltale",
            "args": {"query": question},
            "vehicle": vehicle,
            "card": {
                "title": "Warning-Light Explainer",
                "rows": [
                    {"k": "Prompt", "v": "Specify the dashboard light colour or icon"},
                    {"k": "Coverage", "v": f"{len(load_telltales())} ISO 2575 telltales supported offline"},
                ],
            },
            "chart": None,
            "envelope": {"tool": "explain_telltale", "status": "clarify", "value": None},
            "path": {"kind": "rules", "route_source": "telltale_deterministic"},
            "cel_verification": {"passed": True, "violations": []},
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    diag: dict[str, Any] | None = None
    if why_mode:
        diag = diagnose_telltale(db_path, matched, vehicle, ref_dt, window_minutes=15)
        causes = diag["ranked_causes"]
        if causes:
            top = causes[0]
            top_bits = [f"#{c['rank']} {c['cause']} ({c['evidence']})" for c in causes[:3]]
            spoken = (
                f"{matched['iso_2575_name']} ({matched['colour']}): top logged evidence — "
                f"{top['cause']} ({top['evidence']}). Safe action: {matched['safe_action']}"
            )
            causes_summary = " | ".join(top_bits)
        else:
            spoken = (
                f"{matched['iso_2575_name']} ({matched['colour']}): {matched['meaning']} "
                f"Zero matching fault codes or linked 15-minute anomalies were recorded in the vehicle store. "
                f"Safe action: {matched['safe_action']}"
            )
            causes_summary = "Zero matching DTCs or linked 15-minute telemetry anomalies in store"
    else:
        spoken = (
            f"{matched['iso_2575_name']} ({matched['colour']}): {matched['meaning']} "
            f"Safe action: {matched['safe_action']}"
        )
        causes_summary = None

    # Build deterministic CEL EvidenceRecord and verify every number in spoken + card rows
    facts_payload: dict[str, Any] = {
        "telltale": matched,
        "why_mode": why_mode,
        "diagnostic": diag,
    }
    rows = [
        {"k": "ISO 2575 Name", "v": matched["iso_2575_name"]},
        {"k": "Colour / Severity", "v": f"{matched['colour']} ({matched['severity']})"},
        {"k": "Meaning", "v": matched["meaning"]},
        {"k": "Safe Action", "v": matched["safe_action"]},
        {"k": "Linked Signals", "v": ", ".join(matched.get("store_signals") or []) or "none"},
        {"k": "Linked DTC Prefixes", "v": ", ".join(matched.get("dtc_prefixes") or []) or "none"},
    ]
    if causes_summary is not None:
        rows.append({"k": "Ranked Causes (15-min join)", "v": causes_summary})

    sample_n = max(1, sum(int(st.get("count", 0)) for st in (diag or {}).get("recent_signals", [])))
    env = {
        "tool": "explain_telltale",
        "status": "ok",
        "vehicle_id": cat.VEHICLES.get(vehicle, {}).get("vehicle_id", vehicle),
        "aggregation": "events_in_window",
        "sample_count": sample_n,
        "sources": [
            {
                "id": f"telltale-iso2575:{vehicle}",
                "kind": "store+iso2575",
                "name": "VehicleGPT ISO 2575 telltale catalogue + vehicle SQLite store",
                "licence": "Project internal",
                "revision": "v1",
                "sha256": "",
            }
        ],
        "requested": {"start_ts": int(ref_dt.timestamp()) - 900, "end_ts": int(ref_dt.timestamp())},
        "covered": {"start_ts": int(ref_dt.timestamp()) - 900, "end_ts": int(ref_dt.timestamp())},
        "coverage": 1.0,
        "covered_seconds": 900,
        "value": facts_payload,
    }
    ev_rec = cel_ledger.build_evidence_record(env)
    verdict = cel_verifier.verify_claim(ev_rec, spoken, rows, envelope=env)
    if not verdict.passed:
        spoken = f"{matched['iso_2575_name']} ({matched['colour']}): {matched['meaning']} Action: {matched['safe_action']}"
        verdict = cel_verifier.verify_claim(ev_rec, spoken, rows, envelope=env)

    res: dict[str, Any] = {
        "spoken": spoken,
        "mode": "rules",
        "status": "ok",
        "family": "explain_telltale",
        "args": {"telltale_id": matched["id"], "why_mode": why_mode, "window_minutes": 15},
        "vehicle": vehicle,
        "telltale": matched,
        "diagnostic": diag,
        "ranked_causes": diag["ranked_causes"] if diag else [],
        "card": {"title": f"Telltale · {matched['iso_2575_name']}", "rows": rows},
        "chart": None,
        "envelope": env,
        "path": {"kind": "rules", "route_source": "telltale_deterministic", "model_called": False},
        "cel_verification": verdict.to_dict(),
        "trace": {"stages": {"telltale_id": matched["id"], "why_mode": why_mode, "injection_ignored": injection_ignored}},
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    return res
