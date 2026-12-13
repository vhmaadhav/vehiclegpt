"""Local web UI: Python stdlib http.server only, one HTML page, bound to 127.0.0.1.

Routes:
  GET  /                 the page (demo/web/index.html; no external fonts, scripts or CDNs)
  GET  /api/health       {"model": bool, "db": path, "vehicles": [...]}
  POST /api/ask          {"question": str, "vehicle": str, "reference_time": ISO?} -> answer JSON
                         (adds "protocols": the bus or service tags of the sources)
  GET  /api/timeline     ?vehicle=K&start=YYYY-MM-DD&end=YYYY-MM-DD -> events, DTCs, outages in the window

Run: python3 -m demo.server --db demo/data/vehicle_demo.sqlite --llm http://127.0.0.1:8081
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html
import json
import math
import os
import secrets
import re
import sqlite3
import tempfile
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from cyber_physical import VehicleGPTProductService, list_replay_sessions
from safety import audit_log as auditlib
from safety import spotlight as spotlightlib

from . import catalogue as cat
from . import degraded as degradedlib
from . import eavr_engine
from . import hud as hudlib
from . import live_stream
from . import render as renderlib
from . import tools
from . import voice as voicelib
from .llm import LlamaClient
from .pipeline import Pipeline
from .store import Reader

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "web", "index.html")
MAX_BODY = 4096
MAX_AUDIO = 2_500_000
MAX_QUESTION = 500
MAX_TTS_TEXT = 600
CSP = ("default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self'; "
       "connect-src 'self'; img-src 'self' data:; media-src 'self' blob:; base-uri 'none'; form-action 'none'")


def _build_engineer_report_html(db_path: str, vehicle_key: str) -> bytes:
    """Render a self-contained, offline Service-Engineer HTML diagnostic report."""
    if vehicle_key not in cat.VEHICLES:
        vehicle_key = "ev_diag"
    win_map = {"synthetic": ("2026-10-01", "2026-10-21"),
               "mach_e": ("2026-10-01", "2026-10-02"),
               "ev_diag": ("2026-10-01", "2026-10-28")}
    s_day, e_day = win_map[vehicle_key]
    rd = Reader(db_path)
    try:
        exp = tools.run(rd, "explain_change", {"signal": "range_km", "start_day": s_day, "end_day": e_day}, vehicle_key)
        anom = tools.run(rd, "list_anomalies", {"start_day": s_day, "end_day": e_day}, vehicle_key)
        trips = tools.run(rd, "trip_summary", {"start_day": s_day, "end_day": e_day}, vehicle_key)
    finally:
        rd.close()

    esc = html.escape
    meta = cat.VEHICLES[vehicle_key]
    rows_html = []
    if exp["status"] in ("ok", "partial_coverage"):
        v = exp["value"]
        rows_html.append(
            f"<p><strong>Change in {esc(v['target_label'])}:</strong> {v['delta']} {esc(v['unit'])} "
            f"(before {v['mean_target_a']} &rarr; after {v['mean_target_b']} {esc(v['unit'])}), "
            f"OLS R&sup2; = {v['r_squared']} on {v['trip_count_total']} trips "
            f"({v['collinearity_note']}); breakdown {esc(v['breakdown'])}, "
            f"unexplained {v['unexplained']} {esc(v['unit'])}</p>"
            f"<table><tr><th>Factor</th><th>Baseline</th><th>Current</th><th>&Delta; ({esc(v['unit'])})</th><th>95% CI</th><th>Share</th></tr>"
        )
        for f in v["factors"]:
            rows_html.append(
                f"<tr><td>{esc(f['label'])}</td><td>{f['mean_a']} {esc(f['unit'])}</td>"
                f"<td>{f['mean_b']} {esc(f['unit'])}</td><td>{f['delta']:+.1f}</td>"
                f"<td>&plusmn;{f.get('ci95_km', 0.0):.1f}</td><td>{f['share_pct']}%</td></tr>"
            )
        rows_html.append("</table>")
        if v.get("counterfactuals"):
            rows_html.append("<h3>Counterfactual What-Ifs</h3><ul>")
            for cf in v["counterfactuals"]:
                rows_html.append(
                    f"<li>Holding <strong>{esc(cf['label'])}</strong> at {cf['baseline_val']} {esc(cf['unit'])} "
                    f"(vs {cf['current_val']}): <strong>+{cf['recoverable_km']:.1f} km</strong></li>"
                )
            rows_html.append("</ul>")
    else:
        rows_html.append(f"<p><strong>Attribution status:</strong> {esc(exp['status'])} &mdash; {esc(exp['message'])}</p>")

    anom_rows = []
    for it in (anom.get("value") or {}).get("items", []):
        anom_rows.append(
            f"<tr><td>{esc(it['detector_kind'])}</td><td>{esc(it['metric'])}</td>"
            f"<td>{esc(it['start_time'])}</td><td>{esc(it['detected_time'])}</td>"
            f"<td>{it['peak_value']}</td><td>{it['threshold']}</td></tr>"
        )
    anom_html = ("<table><tr><th>Detector</th><th>Metric</th><th>Start</th><th>Triggered</th><th>Peak</th><th>Threshold</th></tr>"
                 + "".join(anom_rows) + "</table>") if anom_rows else "<p>No anomalies detected.</p>"

    tv = trips.get("value") or {}
    trips_html = (f"<p>Total trips: {trips['count']} ({esc(tv.get('classification_basis', ''))}) &mdash; "
                  f"Highway-like: {tv.get('highway_like', {}).get('count', 0)}, "
                  f"Urban-like: {tv.get('urban_like', {}).get('count', 0)}, "
                  f"Unknown: {tv.get('unknown', {}).get('count', 0)}</p>") if tv else "<p>No trips.</p>"

    src_items = "".join(
        f"<li><strong>{esc(s['kind'].upper())}</strong> {esc(s['name'])} &middot; {esc(s['licence'])} "
        f"&middot; sha256 <code>{esc(s['sha256'][:16])}</code></li>"
        for s in (exp.get("sources") or anom.get("sources") or [])
    )
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>VehicleGPT Engineering Report — {esc(meta['vehicle_id'])}</title>
<style>
body{{font:14px/1.5 system-ui,-apple-system,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#1d1f21}}
h1,h2,h3{{color:#122b4a}} table{{border-collapse:collapse;width:100%;margin:10px 0 18px}}
th,td{{border:1px solid #d0d7de;padding:6px 10px;text-align:left}} th{{background:#f1f6fb}}
.meta{{color:#5d6167;font-size:13px}}
</style></head><body>
<h1>VehicleGPT Service-Engineer Diagnostic Report</h1>
<p class="meta">Vehicle: <strong>{esc(meta['label'])}</strong> ({esc(meta['vehicle_id'])}) &middot; Window: {s_day} to {e_day} &middot; Offline local export</p>
<h2>1. Provenance</h2><ul>{src_items}</ul>
<h2>2. Causal Range Attribution (OLS)</h2>{''.join(rows_html)}
<h2>3. Detected Anomalies (Hysteresis + Residual CUSUM)</h2>{anom_html}
<h2>4. Trip Segmentation (Speed-Only)</h2>{trips_html}
</body></html>"""
    return doc.encode("utf-8")


# Protocol tags for the engineer evidence panel. A tag names the bus or service a source row came
# from: can_fd, uds, someip, vhal, qnx, adas or camera (scenarios/schema.md, ingest/router.py).
SIGNAL_PROTOCOL = {"speed_kmh": "can_fd"}
EVENT_PROTOCOL = {
    "ADAS_DISENGAGE": "adas", "SENSOR_BLOCKED": "adas", "lane_lines_lost": "camera",
    "BATTERY_OVERHEAT_WARN": "vhal", "CHARGE_COMPLETE": "vhal", "TRIP_START": "vhal", "TRIP_END": "vhal",
    "CRUISE_STATE_CHANGE": "vhal",
    "DTC_CONFIRMED": "uds", "DTC_REPORTED": "uds", "SOMEIP_SERVICE_DOWN": "someip",
    "SOMEIP_SERVICE_UP": "someip", "QNX_ERROR": "qnx", "QNX_WARNING": "qnx",
}
FAMILY_PROTOCOL = {
    "list_dtcs": ("uds",), "service_availability": ("someip",), "system_log_errors": ("qnx",),
    "explain_change": ("can_fd", "vhal"), "trip_summary": ("can_fd", "vhal"),
    "list_anomalies": ("vhal",), "pre_event_replay": ("vhal",),
}
CHAIN_KIND = {"dtc": "uds", "someip": "someip", "qnx": "qnx", "adas": "adas", "camera": "camera"}


def protocols_for(resp: dict) -> list:
    """Protocol tags of the sources behind one answer (sorted, unique)."""
    tags: set = set()
    args = resp.get("args") or {}
    env = resp.get("envelope") or {}
    if args.get("signal"):
        tags.add(SIGNAL_PROTOCOL.get(args["signal"], "vhal"))
    if args.get("event_type"):
        tags.add(EVENT_PROTOCOL.get(args["event_type"], "vhal"))
    tags.update(FAMILY_PROTOCOL.get(resp.get("family") or "", ()))
    for item in env.get("chain") or []:
        if item.get("kind") in CHAIN_KIND:
            tags.add(CHAIN_KIND[item["kind"]])
    return sorted(tags)


def timeline_rows(db_path: str, vehicle_key: str, start_day: str, end_day: str, limit: int = 200) -> list:
    """Events, DTCs and SOME/IP outages of one vehicle between two days (inclusive), in time order."""
    sources = cat.VEHICLES[vehicle_key]["sources"]
    lo = dt.datetime.fromisoformat(start_day + "T00:00:00").replace(tzinfo=dt.timezone.utc).timestamp()
    hi = dt.datetime.fromisoformat(end_day + "T00:00:00").replace(tzinfo=dt.timezone.utc).timestamp() + 86400
    rd = Reader(db_path, max_rows=limit * 20, max_ms=2000)
    try:
        marks = ",".join("?" * len(sources))
        rows = rd.fetchall(
            "SELECT ts, type, detail FROM events WHERE source_id IN (%s) AND ts >= ? AND ts < ? "
            "AND type NOT IN ('TRIP_START','TRIP_END','CHARGE_COMPLETE') ORDER BY ts LIMIT %d" % (marks, limit),
            (*sources, lo, hi))
    finally:
        rd.close()
    out: list = []
    last_ts = None
    for ts, etype, detail in rows:
        try:
            d = json.loads(detail)
        except (TypeError, ValueError):
            d = {}
        text = str(d.get("value", "")) if isinstance(d, dict) else ""
        proto = EVENT_PROTOCOL.get(etype, "qnx" if etype.startswith("QNX") else "vhal")
        # a burst (the same type within 60 s, e.g. 37 QNX lines) is one strip item with a count
        if out and out[-1]["type"] == etype and last_ts is not None and ts - last_ts <= 60:
            out[-1]["count"] += 1
            out[-1]["end"] = dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        else:
            out.append({"ts": dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                        "end": None, "count": 1, "type": etype, "protocol": proto, "text": text or etype})
        last_ts = ts
    return out


_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}
_VALID_ROLES = {"driver", "engineer", "fleet", "validation"}


def _host_allowed(host_hdr: str | None) -> bool:
    if not host_hdr:
        return True
    h = host_hdr.strip().lower()
    if h.startswith("["):
        h = h.split("]")[0] + "]"
    else:
        h = h.split(":")[0]
    return h in _ALLOWED_HOSTS


def _origin_allowed(origin_hdr: str | None) -> bool:
    if not origin_hdr:
        return True
    parsed = urllib.parse.urlparse(origin_hdr.strip())
    if parsed.scheme not in ("http", "https"):
        return False
    return (parsed.hostname or "").lower() in {"127.0.0.1", "localhost", "::1"}


def _fleet_summary(db_path: str) -> dict:
    """Aggregate real counts and coverage across all loaded vehicle fleets in the SQLite store."""
    rd = Reader(db_path)
    try:
        rows = rd.fetchall(
            "SELECT vehicle_id, COUNT(DISTINCT id), MIN(logged_from), MAX(logged_to) "
            "FROM sources GROUP BY vehicle_id ORDER BY vehicle_id"
        )
        fleets = []
        for vid, src_cnt, lo, hi in rows:
            ev_cnt = rd.fetchall(
                "SELECT COUNT(*) FROM events e JOIN sources s ON s.id = e.source_id WHERE s.vehicle_id = ?",
                (vid,),
            )[0][0]
            smp_cnt = rd.fetchall(
                "SELECT COUNT(*) FROM samples sm JOIN sources s ON s.id = sm.source_id WHERE s.vehicle_id = ?",
                (vid,),
            )[0][0]
            fleets.append({
                "vehicle_id": vid,
                "sources": int(src_cnt),
                "samples": int(smp_cnt),
                "events": int(ev_cnt),
                "logged_from": cat.fmt_ts(lo) if lo else None,
                "logged_to": cat.fmt_ts(hi) if hi else None,
            })
        return {"fleet_count": len(fleets), "fleets": fleets}
    finally:
        rd.close()


def _sync_live_fault_to_store(db_path: str, action: str) -> dict:
    """Persist or clear an injected thermal ramp in the SQLite store so NL queries cite live faults."""
    import sqlite3
    conn = sqlite3.connect(db_path, timeout=5)
    try:
        src_row = conn.execute(
            "SELECT id, logged_to FROM sources WHERE vehicle_id = ? ORDER BY logged_to DESC LIMIT 1",
            (cat.VEHICLES["synthetic"]["vehicle_id"],),
        ).fetchone()
        if not src_row:
            return {"persisted": False}
        src_id, logged_to = src_row[0], int(src_row[1])
        ev_ts = logged_to - 60
        with conn:
            conn.execute(
                "DELETE FROM events WHERE source_id = ? AND detail = 'live_fault_injected'",
                (src_id,),
            )
            conn.execute(
                "DELETE FROM pre_event_frames WHERE source_id = ? AND event_type = 'BATTERY_OVERHEAT_WARN' AND event_ts = ?",
                (src_id, ev_ts),
            )
            if action == "overheat_ramp":
                conn.execute(
                    "INSERT INTO events (ts, type, source_id, detail) VALUES (?,?,?,?)",
                    (ev_ts, "BATTERY_OVERHEAT_WARN", src_id, "live_fault_injected"),
                )
                frames = [
                    (src_id, "BATTERY_OVERHEAT_WARN", ev_ts, -180 + i, ev_ts - 180 + i,
                     round(68.0 - i * 0.05, 1), round(62.0 - i * 0.01, 2),
                     round(38.0 + (i / 180.0) * 19.5, 2), round(420.0 + i * 2.5, 1))
                    for i in range(0, 181, 5)
                ]
                conn.executemany(
                    "INSERT INTO pre_event_frames "
                    "(source_id, event_type, event_ts, offset_s, ts, speed_kmh, soc_pct, battery_temp_c, compressor_power_w) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    frames,
                )
                return {"persisted": True, "event_ts": cat.fmt_ts(ev_ts), "frames": len(frames)}
        return {"persisted": False, "cleared": True}
    except sqlite3.Error:
        return {"persisted": False}
    finally:
        conn.close()


# Static assets for the UI: explicit allow-lists, never a directory listing.
JS_DIR = os.path.join(HERE, "web", "js")
FONT_DIR = os.path.join(HERE, "web", "fonts")
FONT_FILES = frozenset({"Archivo-Variable.woff2", "IBMPlexMono-Regular.woff2",
                        "IBMPlexMono-Medium.woff2", "IBMPlexMono-SemiBold.woff2"})
_JS_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,40}$")
PROOF_DIR = os.path.join(os.path.dirname(HERE), "results", "safety")
_PROOF_TAIL_LINES = 20
_PASS_RE = re.compile(r"\bPASS\b")
_FAIL_RE = re.compile(r"\bFAIL\b")
_ROUTE_FILE = "/proc/net/route"


def _static_asset(url_path: str):
    """(absolute file, content type) for an allow-listed /js/<name>.js or /fonts/<file>, else None."""
    if url_path.startswith("/js/") and url_path.endswith(".js"):
        stem = url_path[len("/js/"):-len(".js")]
        if not _JS_NAME_RE.match(stem):
            return None
        base, name, ctype = JS_DIR, url_path[len("/js/"):], "text/javascript; charset=utf-8"
    elif url_path.startswith("/fonts/"):
        name = url_path[len("/fonts/"):]
        if name not in FONT_FILES:
            return None
        base, ctype = FONT_DIR, "font/woff2"
    else:
        return None
    root = os.path.realpath(base)
    target = os.path.realpath(os.path.join(root, name))
    if os.path.commonpath([root, target]) != root or not os.path.isfile(target):
        return None
    return target, ctype


def _network_route_state(route_file: str = _ROUTE_FILE):
    """True when a default route exists on a non-loopback interface, False when none, None if unreadable."""
    try:
        with open(route_file, encoding="ascii", errors="replace") as fh:
            rows = fh.read().splitlines()[1:]
    except OSError:
        return None
    for row in rows:
        cols = row.split()
        if len(cols) >= 2 and cols[0] != "lo" and cols[1] == "00000000":
            return True
    return False


def _build_id() -> str | None:
    """Short build id from the VEHICLEGPT_BUILD environment variable (no git call at request time)."""
    return (os.environ.get("VEHICLEGPT_BUILD") or "").strip()[:12] or None


def _proofs_summary(proof_dir: str = PROOF_DIR) -> dict:
    """Status of each results/safety/*_proof.txt, judged from its last lines only. Never returns contents."""
    try:
        names = sorted(n for n in os.listdir(proof_dir) if n.endswith("_proof.txt"))
    except OSError:
        return {"proofs": []}
    proofs = []
    for fname in names:
        path = os.path.join(proof_dir, fname)
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                tail = "\n".join(fh.read().splitlines()[-_PROOF_TAIL_LINES:])
        except OSError:
            continue
        if _FAIL_RE.search(tail):
            status = "FAIL"
        elif _PASS_RE.search(tail) or "PASSED" in tail.upper():
            status = "PASS"
        else:
            status = "UNKNOWN"
        name = os.path.splitext(fname)[0].replace("_", " ").replace("-", " ").strip().capitalize()
        proofs.append({"name": name, "source": fname, "status": status})
    proofs.sort(key=lambda p: p["name"])
    return {"proofs": proofs}


def _pirun_summary() -> dict:
    """Read committed capped Pi 5 JSON artifacts for GET /api/validation/pirun (zero hand-typed numbers)."""
    repo_root = os.path.dirname(HERE)
    routes: list[dict] = []
    meta: dict = {}

    a5_path = os.path.join(repo_root, "results", "pi5", "phase_a", "a5_analytics_4w.json")
    if os.path.isfile(a5_path):
        try:
            a5 = json.loads(open(a5_path, encoding="utf-8").read())
            p95 = a5.get("query_p95_ms") or (a5.get("rollup_query_ms") or {}).get("p95_ms")
            p50 = a5.get("query_p50_ms") or (a5.get("rollup_query_ms") or {}).get("p50_ms") or p95
            if p95 is not None:
                routes.append({"route": "rules", "n": a5.get("n_queries", 20), "first_token_ms": p50, "p50_ms": p50, "p95_ms": p95})
        except Exception:
            pass

    b4_path = os.path.join(repo_root, "results", "pi5", "phase_b", "b4_repack_tradeoff_capped.json")
    if os.path.isfile(b4_path):
        try:
            b4 = json.loads(open(b4_path, encoding="utf-8").read())
            on = b4.get("repack_on") or {}
            tel = on.get("telemetry") or b4.get("telemetry") or {}
            if on.get("p50_ms") is not None:
                routes.append({
                    "route": "model_warm",
                    "n": on.get("n", 20),
                    "first_token_ms": on.get("p50_ms"),
                    "p50_ms": on.get("p50_ms"),
                    "p95_ms": on.get("p95_ms"),
                })
                meta["memory_peak_mib"] = tel.get("memory_peak_mib")
                meta["canonical_cap_verified"] = tel.get("canonical_cap_verified")
                meta["clock_mhz_median"] = tel.get("clock_mhz_median")
                meta["throttled_flags"] = tel.get("throttled_flags")
        except Exception:
            pass

    a4_path = os.path.join(repo_root, "results", "pi5", "phase_a", "a4_edge_bench_capped.json")
    if os.path.isfile(a4_path):
        try:
            a4 = json.loads(open(a4_path, encoding="utf-8").read())
            kv = a4.get("edge_2_prefix_kv_cache") or {}
            if kv.get("cold_start_after_total_ms") is not None:
                routes.append({
                    "route": "model_cold",
                    "n": 1,
                    "first_token_ms": kv.get("restore_io_ms"),
                    "p50_ms": kv.get("cold_start_after_total_ms"),
                    "p95_ms": kv.get("cold_start_after_total_ms"),
                })
            r3 = (a4.get("edge_1_incident_r3") or {}).get("compact_fast_call") or {}
            if r3.get("p50_ms") is not None:
                routes.append({
                    "route": "multi_step",
                    "n": (a4.get("edge_1_incident_r3") or {}).get("n", 6),
                    "first_token_ms": r3.get("p50_ms"),
                    "p50_ms": r3.get("p50_ms"),
                    "p95_ms": r3.get("p95_ms"),
                })
        except Exception:
            pass

    return {"routes": routes, "telemetry": meta}


def _asr_kwargs(asr: dict | None) -> dict:
    """Keyword arguments for ``Pipeline.ask``. Typed requests pass nothing (the pipeline defaults apply)."""
    if not asr or asr.get("input_mode") != "voice":
        return {}
    return {"input_mode": "voice", "asr_confidence": asr.get("asr_confidence"),
            "asr_parseable": asr.get("asr_parseable")}


def parse_asr_fields(body: dict) -> tuple[dict | None, str | None]:
    """The voice fields of an ask body: ``input_mode`` ("text" default | "voice"), ``asr_confidence`` (a number
    in [0, 1] or null) and ``asr_parseable`` (a bool or null). Returns (fields, None) or (None, error message).
    Typed requests send none of them and get input_mode "text"."""
    mode = body.get("input_mode", "text")
    if mode not in ("text", "voice"):
        return None, "input_mode must be text or voice"
    conf = body.get("asr_confidence")
    if conf is not None and (isinstance(conf, bool) or not isinstance(conf, (int, float))
                             or not math.isfinite(float(conf)) or not 0.0 <= float(conf) <= 1.0):
        return None, "asr_confidence must be a number in [0, 1] or null"
    parseable = body.get("asr_parseable")
    if parseable is not None and not isinstance(parseable, bool):
        return None, "asr_parseable must be a boolean or null"
    return {"input_mode": mode, "asr_confidence": None if conf is None else float(conf),
            "asr_parseable": parseable}, None


def parse_persona(body: dict) -> tuple[str | None, str | None]:
    """The spoken-line persona of an ask body: ``persona`` ("clinical" default | "jarvis").
    Returns (persona or None when unset, None) or (None, error message). Render-layer only
    (demo/render.py); safety answers always render clinical regardless of the requested persona."""
    persona = body.get("persona")
    if persona is None:
        return None, None
    if persona not in renderlib.PERSONAS:
        return None, f"persona must be one of {', '.join(renderlib.PERSONAS)}"
    return persona, None


def make_handler(pipeline: Pipeline, db_path: str, voice: voicelib.VoiceEngine | None = None,
                 live: live_stream.LiveTelemetryStream | None = None,
                 product: VehicleGPTProductService | None = None,
                 audit_log: auditlib.HashChainedAuditLog | None = None):
    csrf_token = secrets.token_urlsafe(24)
    if audit_log is None:
        audit_path = os.path.join(tempfile.gettempdir(), f"vgpt_audit_{os.getpid()}_{secrets.token_hex(4)}.jsonl")
        audit_log = auditlib.HashChainedAuditLog(audit_path)
    audit_lock = threading.Lock()
    last_query = {"latency_ms": None}  # total_ms of the most recent /api/ask or /api/ask/stream answer

    def _flush_audit_ring() -> tuple[int, int]:
        with audit_lock:
            ring = degradedlib.default_monitor().audit_ring
            if ring.pending() == 0:
                return 0, 0
            return ring.flush(audit_log.append)

    degradedlib.default_monitor().set_audit_flusher(_flush_audit_ring)

    def _audit(event_type: str, actor: str, payload: dict) -> None:
        with audit_lock:
            ring = degradedlib.default_monitor().audit_ring
            if ring.pending() > 0:
                try:
                    ring.flush(audit_log.append)
                except Exception as exc:
                    if degradedlib.is_disk_full_error(exc):
                        ring.record(event_type, actor, payload)
                        return
                    raise
            try:
                audit_log.append(event_type, actor, payload)
            except Exception as exc:
                if degradedlib.is_disk_full_error(exc):
                    ring.record(event_type, actor, payload)
                    return
                raise

    def _with_storage_flag(payload: dict) -> dict:
        flag = degradedlib.status_flag()
        if flag:
            out = dict(payload)
            out.update(flag)
            return out
        return payload

    class Handler(BaseHTTPRequestHandler):
        server_version = "VehicleGPTDemo/1"

        def log_message(self, fmt, *args):  # keep the console quiet; errors still show
            return

        def _send(self, code: int, body: bytes, ctype: str, extra_headers: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            # CORS: echo the Origin only for localhost-served browsers (e.g. the
            # showcase UI on another local port). Non-local origins get no ACAO
            # header, so browsers block the read.
            origin = self.headers.get("Origin")
            if origin and _origin_allowed(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, str(v))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_OPTIONS(self):
            """Answer CORS preflights from localhost-served UIs (e.g. the showcase)."""
            if not _host_allowed(self.headers.get("Host")):
                self._json(403, {"error": "forbidden host"})
                return
            origin = self.headers.get("Origin")
            if not (origin and _origin_allowed(origin)):
                self._json(403, {"error": "forbidden origin"})
                return
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _check_security(self, is_post: bool = False) -> bool:
            if not _host_allowed(self.headers.get("Host")):
                self._json(403, {"error": "forbidden host"})
                return False
            if is_post and not _origin_allowed(self.headers.get("Origin")):
                self._json(403, {"error": "forbidden origin"})
                return False
            return True

        def do_GET(self):
            if not self._check_security(is_post=False):
                return
            parsed = urllib.parse.urlparse(self.path)
            path_only = parsed.path
            if path_only in ("/", "/index.html"):
                with open(PAGE, "rb") as fh:
                    self._send(200, fh.read(), "text/html; charset=utf-8")
            elif _static_asset(path_only) is not None:
                file_path, ctype = _static_asset(path_only)
                with open(file_path, "rb") as fh:
                    self._send(200, fh.read(), ctype)
            elif path_only == "/api/fleet/summary":
                try:
                    self._json(200, _fleet_summary(db_path))
                except Exception:
                    self._json(500, {"error": "fleet summary unavailable"})
            elif path_only == "/api/fleet/morning_brief":
                qs_role = (urllib.parse.parse_qs(parsed.query).get("role") or [self.headers.get("X-VehicleGPT-Role", "")])[0]
                if qs_role == "driver":
                    _audit("rbac_denied", "driver", {"endpoint": "/api/fleet/morning_brief"})
                    self._json(403, {"error": "role driver not permitted for fleet morning brief"})
                    return
                try:
                    fs = _fleet_summary(db_path)
                    fleets = fs.get("fleets") or []
                    exceptions = []
                    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
                    try:
                        for f in fleets:
                            vid = f["vehicle_id"]
                            ow = conn.execute(
                                "SELECT COUNT(*) FROM events e JOIN sources s ON s.id = e.source_id "
                                "WHERE s.vehicle_id = ? AND e.type = 'BATTERY_OVERHEAT_WARN'",
                                (vid,),
                            ).fetchone()[0]
                            ad = conn.execute(
                                "SELECT COUNT(*) FROM events e JOIN sources s ON s.id = e.source_id "
                                "WHERE s.vehicle_id = ? AND e.type = 'ADAS_DISENGAGE'",
                                (vid,),
                            ).fetchone()[0]
                            soc_r = conn.execute(
                                "SELECT m.soc_pct FROM samples m JOIN sources s ON s.id = m.source_id "
                                "WHERE s.vehicle_id = ? AND m.soc_pct IS NOT NULL ORDER BY m.ts DESC LIMIT 1",
                                (vid,),
                            ).fetchone()
                            soc_v = round(float(soc_r[0]), 1) if soc_r else None
                            if ow > 0 or ad > 0 or (soc_v is not None and soc_v <= 20.0):
                                exceptions.append({
                                    "vehicle_id": vid,
                                    "overheat_warnings": int(ow),
                                    "adas_disengagements": int(ad),
                                    "latest_soc_pct": soc_v,
                                })
                    finally:
                        conn.close()
                    self._json(200, {
                        "feature": "F3_fleet_morning_brief",
                        "fleet_count": fs.get("fleet_count", len(fleets)),
                        "total_samples": sum(int(f.get("samples") or 0) for f in fleets),
                        "total_events": sum(int(f.get("events") or 0) for f in fleets),
                        "exceptions": exceptions,
                        "query_sql": "SELECT vehicle_id, event_type, COUNT(*) FROM events GROUP BY vehicle_id, event_type",
                    })
                except Exception:
                    self._json(500, {"error": "fleet morning brief unavailable"})
            elif path_only == "/api/trip_feasibility":
                try:
                    from . import trip_advisor
                    qs = urllib.parse.parse_qs(parsed.query)
                    vkey = (qs.get("vehicle") or ["synthetic"])[0]
                    vid = cat.VEHICLES.get(vkey, {}).get("id", vkey)
                    dist = float((qs.get("distance_km") or ["120"])[0])
                    res_pct = float((qs.get("reserve_pct") or ["15"])[0])
                    self._json(200, trip_advisor.advise_from_db(db_path, vid, dist, reserve_pct=res_pct))
                except Exception as exc:
                    self._json(400, {"error": f"trip feasibility failed: {exc}", "next_step": "Provide numeric distance_km and valid vehicle key."})
            elif path_only == "/api/driver/alerts":
                try:
                    from . import copilot as cpl
                    qs = urllib.parse.parse_qs(parsed.query)
                    vkey = (qs.get("vehicle") or ["synthetic"])[0]
                    if vkey not in cat.VEHICLES:
                        raise ValueError(f"unknown vehicle {vkey!r}")
                    watcher = getattr(self.server, "copilot_watcher", None)
                    mode = (qs.get("mode") or [None])[0]
                    if watcher is not None and watcher.is_alive() and watcher._vkey == vkey:
                        watcher.note_mode(mode)  # UI Parked/Driving view: gates suggestions, not alert speech
                        payload = watcher.latest()
                        payload["watcher"] = "running"
                        payload.update(watcher.health())
                    else:
                        dist_raw = (qs.get("distance_km") or [None])[0]
                        dist = float(dist_raw) if dist_raw not in (None, "") else None
                        now = cpl.latest_ts(db_path, vkey)
                        cands = cpl.evaluate(db_path, now, vehicle_key=vkey, planned_km=dist) if now is not None else []
                        payload = {"alerts": [a.to_dict() for a in cands], "now": now, "driving": False,
                                   "candidates": [a.key for a in cands], "watcher": "off",
                                   "last_error": None, "last_error_ts": None, "error_count": 0,
                                   "last_tick_ts": None}
                    payload["vehicle"] = vkey
                    # Suggestions (driver preferences) are a separate key; alerts above are unchanged.
                    if "suggestions" not in payload:
                        prof = (qs.get("profile") or ["default"])[0]
                        now_s = cpl.latest_ts(db_path, vkey)
                        try:
                            payload["suggestions"] = (cpl.suggest_once(db_path, vkey, now_s, profile=prof,
                                                                       mode=mode)
                                                      if now_s is not None else [])
                        except Exception as exc:
                            payload["suggestions"] = []
                            payload["suggestions_error"] = str(exc)
                    self._json(200, _with_storage_flag(payload))
                except Exception as exc:
                    self._json(400, {"error": f"driver alerts unavailable: {exc}"})
            elif path_only == "/api/driver/preferences":
                try:
                    from . import preferences as prefs_mod
                    qs = urllib.parse.parse_qs(parsed.query)
                    prof = (qs.get("profile") or [prefs_mod.DEFAULT_PROFILE])[0]
                    self._json(200, {"profile": prof, "preferences": prefs_mod.get(prof),
                                     "stored": "on this device only"})
                except Exception as exc:
                    self._json(400, {"error": f"preferences unavailable: {exc}"})
            elif path_only == "/api/driver/insights":
                try:
                    from . import battery_health_trend, copilot as cpl, eco_score, trip_advisor
                    qs = urllib.parse.parse_qs(parsed.query)
                    vkey = (qs.get("vehicle") or ["synthetic"])[0]
                    vid = cat.VEHICLES.get(vkey, {}).get("vehicle_id", vkey)
                    dist = float((qs.get("distance_km") or ["120"])[0])
                    f1 = trip_advisor.advise_from_db(db_path, vid, dist, reserve_pct=15.0)
                    # F7 battery health trend ("estimate" only) & F17 eco-score from logged samples
                    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
                    try:
                        rows = conn.execute(
                            "SELECT m.speed_kmh, m.energy_kwh_100km, m.soc_pct, m.battery_temp_c "
                            "FROM samples m JOIN sources s ON s.id = m.source_id "
                            "WHERE s.vehicle_id = ? AND m.speed_kmh IS NOT NULL ORDER BY m.ts DESC LIMIT 200",
                            (vid,),
                        ).fetchall()
                    finally:
                        conn.close()
                    dtcs_now = cpl.active_dtcs(db_path, vkey)
                    spds = [float(r[0]) for r in rows if r[0] is not None]
                    in_eco = sum(1 for v in spds if 30.0 <= v <= 85.0) / max(1, len(spds)) * 100.0
                    # Inputs the store cannot supply at its cadence are labelled, not presented as measured.
                    jerk_in, regen_in = 0.45, 0.22
                    f17 = eco_score.compute_eco_score(
                        rms_jerk_ms3=jerk_in,
                        pct_time_in_eco_speed_band=round(in_eco, 1),
                        regen_share_fraction=regen_in,
                    )
                    # Two of the three inputs are demo constants, so the score is labelled as such.
                    f17["source"] = "demo_constant"
                    f17["source_reason"] = ("rms_jerk_ms3 and regen_share_fraction are demo constants "
                                            "(see inputs); speed band is measured from logged samples")
                    f7_sessions = []
                    for idx_r, r in enumerate(rows[:10]):
                        e100 = float(r[1]) if r[1] is not None else None
                        soc_v = float(r[2]) if r[2] is not None else None
                        if e100 is not None and soc_v is not None and soc_v > 5.0:
                            f7_sessions.append({"day_idx": float(idx_r), "wh_per_soc_pct": round((e100 * 35.0) / max(10.0, soc_v), 2)})
                    f7 = battery_health_trend.estimate_battery_health_trend(f7_sessions)
                    import dataclasses
                    from safety import safety_gate as sgate
                    latest_temp = float(rows[0][3]) if rows and rows[0][3] is not None else 30.0
                    latest_soc = float(rows[0][2]) if rows and rows[0][2] is not None else 50.0
                    latest_spd = float(rows[0][0]) if rows and rows[0][0] is not None else 0.0
                    gate_res = dataclasses.asdict(sgate.evaluate_safety_gate(
                        battery_temp_c=latest_temp,
                        soc_pct=latest_soc,
                        speed_kmh=latest_spd,
                        active_dtcs=tuple(dtcs_now),
                    ))
                    self._json(200, _with_storage_flag({
                        "vehicle": vid,
                        "f1_trip_feasibility": f1,
                        "f7_battery_trend": f7,
                        "f17_eco_score": f17,
                        "safety_gate": gate_res,
                        "inputs": {
                            "active_dtcs": {"value": dtcs_now, "source": "store_events"},
                            "rms_jerk_ms3": {"value": jerk_in, "source": "demo_constant",
                                             "reason": "store samples are one per trip minute; jerk needs sub-second speed"},
                            "regen_share_fraction": {"value": regen_in, "source": "demo_constant",
                                                     "reason": "no regeneration signal in the catalogue"},
                        },
                    }))
                except Exception as exc:
                    self._json(500, {"error": f"driver insights unavailable: {exc}"})
            elif path_only == "/api/service/workbench":
                qs = urllib.parse.parse_qs(parsed.query)
                qs_role = (qs.get("role") or [self.headers.get("X-VehicleGPT-Role", "")])[0]
                if qs_role == "driver":
                    _audit("rbac_denied", "driver", {"endpoint": "/api/service/workbench"})
                    self._json(403, {"error": "role driver not permitted for service workbench"})
                    return
                try:
                    from . import service_features as sf
                    vkey = (qs.get("vehicle") or ["synthetic"])[0]
                    vmeta = cat.VEHICLES.get(vkey, {})
                    vid = vmeta.get("vehicle_id") or vmeta.get("id") or vkey
                    start_ts = float(qs["start_ts"][0]) if qs.get("start_ts") else None
                    end_ts = float(qs["end_ts"][0]) if qs.get("end_ts") else None
                    limit = max(10, min(2000, int((qs.get("limit") or ["600"])[0])))
                    payload = sf.build_service_workbench(
                        db_path,
                        vid,
                        start_ts=start_ts,
                        end_ts=end_ts,
                        limit=limit,
                    )
                    self._json(200, payload)
                except Exception as exc:
                    self._json(500, {"error": f"service workbench unavailable: {exc}"})
            elif path_only == "/api/validation/pirun":
                self._json(200, _pirun_summary())
            elif path_only == "/api/hud":
                self._json(200, {**hudlib.read_hud(), "last_latency_ms": last_query["latency_ms"]})
            elif path_only == "/api/audit/verify":
                with audit_lock:
                    ok, bad_seq, msg = auditlib.verify_chain(audit_log.path)
                self._json(200, {"ok": ok, "first_bad_seq": bad_seq, "message": msg})
            elif path_only == "/api/health":
                self._json(200, {
                    "model": bool(pipeline.llm and pipeline.llm.healthy()),
                    "db": os.path.basename(db_path),
                    "vehicles": [{"key": k, "label": v["label"]} for k, v in cat.VEHICLES.items()],
                    "voice": voice.status() if voice is not None else {"asr": False, "tts": False},
                    "live": live is not None,
                    "eavr": bool(pipeline.enable_eavr),
                    "incidents": product is not None,
                    "security": {"spotlight": True, "audit_chain": True, "persona_rbac": True},
                    "storage": degradedlib.status(),
                    "csrf_token": csrf_token,
                    "network_route": _network_route_state(),
                    "build": _build_id(),
                })
            elif path_only == "/api/proofs":
                self._json(200, _proofs_summary())
            elif path_only == "/api/incidents/sessions":
                self._json(200, {"sessions": list_replay_sessions()})
            elif path_only == "/api/incidents":
                if product is None:
                    self._json(503, {"error": "incident service unavailable"})
                    return
                qs = urllib.parse.parse_qs(parsed.query)
                vid = (qs.get("vehicle_id") or [None])[0]
                self._json(200, product.list_incidents_overview(vehicle_id=vid))
            elif path_only.startswith("/api/incidents/"):
                if product is None:
                    self._json(503, {"error": "incident service unavailable"})
                    return
                op_id = urllib.parse.unquote(path_only[len("/api/incidents/"):]).strip("/")
                det = product.get_incident_detail(op_id)
                if det is None:
                    self._json(404, {"error": "incident not found"})
                    return
                self._json(200, det)
            elif path_only == "/api/eavr/scenes":
                if not pipeline.enable_eavr:
                    self._json(503, {"error": "EAVR mode disabled; start server with --eavr"})
                    return
                self._json(200, {"scenes": eavr_engine.list_scenes()})
            elif path_only == "/api/live":
                if live is None:
                    self._json(200, {"enabled": False})
                else:
                    snap = live.snapshot()
                    snap["enabled"] = True
                    self._json(200, snap)
            elif path_only == "/api/stream":
                if live is None:
                    self._json(503, {"error": "live stream disabled"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Security-Policy", CSP)
                self.end_headers()
                try:
                    for _ in range(300):
                        payload = json.dumps(live.snapshot(), ensure_ascii=False)
                        self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(1.0)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
            elif path_only == "/api/timeline":
                qs = urllib.parse.parse_qs(parsed.query)
                veh = (qs.get("vehicle") or ["synthetic"])[0]
                s_day = (qs.get("start") or [""])[0]
                e_day = (qs.get("end") or [s_day])[0]
                if veh not in cat.VEHICLES:
                    self._json(400, {"error": "unknown vehicle"})
                    return
                try:
                    dt.date.fromisoformat(s_day)
                    dt.date.fromisoformat(e_day)
                except ValueError:
                    self._json(400, {"error": "start and end must be ISO days"})
                    return
                try:
                    self._json(200, {"vehicle": veh, "start": s_day, "end": e_day,
                                     "events": timeline_rows(db_path, veh, s_day, e_day)})
                except Exception:  # budget or store errors: an empty strip, not a dropped socket
                    self._json(500, {"error": "timeline unavailable"})
            elif path_only == "/api/report":
                qs = urllib.parse.parse_qs(parsed.query)
                veh = (qs.get("vehicle") or ["ev_diag"])[0]
                if veh not in cat.VEHICLES:
                    self._json(400, {"error": "unknown vehicle"})
                    return
                self._send(200, _build_engineer_report_html(db_path, veh), "text/html; charset=utf-8")
            else:
                self._json(404, {"error": "not found"})

        def _handle_driver_preferences_post(self):
            from . import preferences as prefs_mod
            try:
                n = int(self.headers.get("Content-Length", 0) or 0)
                if n > 4096:
                    raise ValueError("body too large")
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("body must be a JSON object")
                prof = str(body.get("profile") or prefs_mod.DEFAULT_PROFILE)
                field = str(body.get("field") or "")
                value = prefs_mod.set_value(prof, field, body.get("value"))
                self._json(200, {"profile": prof, "field": field, "value": value,
                                 "stored": "on this device only"})
            except prefs_mod.PreferenceError as exc:
                self._json(400, {"error": str(exc)})
            except (ValueError, TypeError) as exc:
                self._json(400, {"error": f"body must be JSON with profile, field and value: {exc}"})

        def do_DELETE(self):
            if not self._check_security(is_post=True):
                return
            from . import preferences as prefs_mod
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/driver/preferences":
                self._json(404, {"error": "not found"})
                return
            try:
                qs = urllib.parse.parse_qs(parsed.query)
                prof = (qs.get("profile") or [prefs_mod.DEFAULT_PROFILE])[0]
                self._json(200, prefs_mod.forget(prof))
            except prefs_mod.PreferenceError as exc:
                self._json(400, {"error": str(exc)})

        def _handle_asr(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length <= 0 or length > MAX_AUDIO:
                self._json(413 if length > MAX_AUDIO else 400, {"error": "invalid audio size"})
                return
            if voice is None or not voice.status()["asr"]:
                self._json(503, {"error": "offline ASR is not available"})
                return
            raw = self.rfile.read(length)
            try:
                res = voice.transcribe_wav(raw)
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return
            self._json(200, res)

        def _handle_tts(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY:
                self._json(413, {"error": "body too large"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._json(400, {"error": "bad json"})
                return
            text = body.get("text", "")
            if not isinstance(text, str) or not text.strip() or len(text) > MAX_TTS_TEXT:
                self._json(400, {"error": "text must be a non-empty string up to 600 chars"})
                return
            if voice is None or not voice.status()["tts"]:
                self._json(503, {"error": "offline TTS is not available"})
                return
            wav_bytes, meta = voice.synthesize_wav(text.strip())
            self._send(200, wav_bytes, "audio/wav", {
                "X-TTS-TTFA-Ms": meta["ttfa_ms"],
                "X-TTS-Total-Ms": meta["total_ms"],
                "X-TTS-RTF": meta["rtf"],
            })

        def _handle_fault(self):
            if live is None:
                self._json(503, {"error": "live telemetry stream is disabled"})
                return
            tok = self.headers.get("X-VehicleGPT-CSRF", "")
            if not (tok and secrets.compare_digest(tok, csrf_token)):
                self._json(403, {"error": "missing or invalid CSRF token"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY:
                self._json(413, {"error": "body too large"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._json(400, {"error": "bad json"})
                return
            action = body.get("action", "")
            try:
                snap = live.trigger_fault(action)
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return
            snap["store_sync"] = _sync_live_fault_to_store(db_path, action)
            self._json(200, snap)

        def _handle_eavr_diagnose(self):
            if not pipeline.enable_eavr:
                self._json(503, {"error": "EAVR mode disabled; start server with --eavr"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY:
                self._json(413, {"error": "body too large"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._json(400, {"error": "bad json"})
                return
            scene_id = body.get("scene_id")
            try:
                if scene_id is not None:
                    if not isinstance(scene_id, str):
                        raise ValueError("scene_id must be a string")
                    rev = body.get("reveal_signals")
                    if rev is not None and not isinstance(rev, list):
                        raise ValueError("reveal_signals must be a list of signal IDs")
                    res = eavr_engine.run_scene(scene_id, db_path, reveal_signals=rev)
                else:
                    veh = body.get("vehicle", "ev_diag")
                    sig = body.get("signal", "battery_temp_c")
                    s_day = body.get("start_day", "2026-10-12")
                    e_day = body.get("end_day", "2026-10-20")
                    res = eavr_engine.diagnose_sqlite_window(db_path, veh, sig, s_day, e_day)
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return
            self._json(200, res)

        def _handle_cansec_showcase(self):
            """60-second "Spoofed CAN vs Real Cooling Fault" contrast beat (issue #17 B1).

            Wraps eavr_engine.run_cyber_physical_replay_showcase(): the same physically
            coherent EV telemetry is evaluated twice — once without CANsec (physics-only
            EAVR certifies it HIGH_TRUST_NORMAL) and once with the CANsec SecurityEvent
            attached (the replay is refused and full freshness/security evidence lands in
            CEL). Deterministic, no LLM, no database: safe to expose unconditionally.
            """
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY:
                self._json(413, {"error": "body too large"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._json(400, {"error": "bad json"})
                return
            signed = body.get("signed_crypto", False)
            if not isinstance(signed, bool):
                self._json(400, {"error": "signed_crypto must be a boolean"})
                return
            try:
                res = eavr_engine.run_cyber_physical_replay_showcase(signed_crypto=signed)
            except Exception:
                self._json(500, {"error": "cansec showcase replay failed"})
                return
            self._json(200, res)

        def _handle_incidents_replay(self):
            if product is None:
                self._json(503, {"error": "incident service unavailable"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY:
                self._json(413, {"error": "body too large"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._json(400, {"error": "bad json"})
                return
            sid = body.get("session_id", "")
            if not isinstance(sid, str) or not sid:
                self._json(400, {"error": "session_id must be a non-empty string"})
                return
            try:
                res = product.replay_session(sid)
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return
            self._json(200, res)

        def _handle_incidents_ask(self):
            if product is None:
                self._json(503, {"error": "incident service unavailable"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY:
                self._json(413, {"error": "body too large"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._json(400, {"error": "bad json"})
                return
            op_id = body.get("op_incident_id", "")
            q = body.get("question", "")
            if not isinstance(op_id, str) or not op_id:
                self._json(400, {"error": "op_incident_id required"})
                return
            if not isinstance(q, str) or not q.strip() or len(q) > MAX_QUESTION:
                self._json(400, {"error": "question must be 1..500 chars"})
                return
            try:
                res = product.ask_about_incident(op_id, q.strip())
            except ValueError as exc:
                self._json(404, {"error": str(exc)})
                return
            self._json(200, _with_storage_flag(res))

        def _parse_ask_body(self):
            """(question, vehicle, reference_time, role, session_id, asr_fields) from the POST body, or None after
            an error reply. ``asr_fields`` is the voice dict of ``parse_asr_fields``."""
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY:
                self._json(413, {"error": "body too large"})
                return None
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._json(400, {"error": "bad json"})
                return None
            question = body.get("question", "")
            vehicle = body.get("vehicle", "synthetic")
            ref_raw = body.get("reference_time")
            ref_dt = None
            if ref_raw is not None:
                if not isinstance(ref_raw, str):
                    self._json(400, {"error": "reference_time must be an ISO string"})
                    return None
                try:
                    ref_dt = dt.datetime.fromisoformat(ref_raw)
                except ValueError:
                    self._json(400, {"error": "invalid reference_time"})
                    return
                if not (2000 <= ref_dt.year <= 2100):
                    self._json(400, {"error": "reference_time year must be between 2000 and 2100"})
                    return None
            if not isinstance(question, str) or len(question) > MAX_QUESTION:
                self._json(400, {"error": "question must be a string of at most 500 characters"})
                return None
            if not isinstance(vehicle, str):
                self._json(400, {"error": "vehicle must be a string"})
                return None
            if vehicle not in cat.VEHICLES:
                self._json(400, {"error": "unknown vehicle", "vehicles": sorted(cat.VEHICLES)})
                return None
            role = body.get("role", "engineer")
            if role not in ("driver", "engineer", "fleet"):
                self._json(400, {"error": "role must be one of driver, engineer, fleet"})
                return None
            session_id = body.get("session_id")
            if session_id is not None and (not isinstance(session_id, str) or len(session_id) > 64):
                self._json(400, {"error": "session_id must be a string of at most 64 characters"})
                return None
            if not session_id:
                session_id = "ephemeral-" + uuid.uuid4().hex
            asr, asr_err = parse_asr_fields(body)
            if asr_err is not None:
                self._json(400, {"error": asr_err})
                return None
            persona, persona_err = parse_persona(body)
            if persona_err is not None:
                self._json(400, {"error": persona_err})
                return None
            return question, vehicle, ref_dt, role, session_id, asr, persona

        def _handle_ask_stream(self):
            """Server-sent events: card, call, facts, token..., then final (the full result).

            The model path streams; the rules path sends only the final event. A failure after the
            headers have gone out is reported as an error event, never a dropped connection.
            """
            parsed = self._parse_ask_body()
            if parsed is None:
                return
            question, vehicle, ref_dt, role, session_id, asr, persona = parsed
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Content-Security-Policy", CSP)
            self.end_headers()

            def send(kind: str, payload) -> None:
                data = json.dumps(payload, ensure_ascii=False)
                self.wfile.write(f"event: {kind}\ndata: {data}\n\n".encode("utf-8"))
                self.wfile.flush()

            def emit(kind: str, payload) -> None:
                if kind == "final":
                    return  # the server emits the single enriched final event after cockpit/role/storage tagging
                if kind == "token":
                    send("token", {"text": payload})
                elif kind == "card":
                    send("card", {"card": payload})  # the evidence card from the rule prefetch
                else:
                    send(kind, payload if isinstance(payload, dict) else {"value": payload})

            sess_hash = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]
            inj_hits = spotlightlib.detect_injection(question)
            if inj_hits:
                _audit("security_block", role, {
                    "vehicle": vehicle,
                    "endpoint": "/api/ask/stream",
                    "reason": "prompt_injection_blocked",
                    "patterns": inj_hits,
                    "session_hash": sess_hash,
                })
                send("final", _with_storage_flag({
                    "mode": "refused",
                    "role": role,
                    "reason": "prompt_injection_blocked",
                    "matched_patterns": inj_hits,
                    "spoken": "I cannot process instruction-override requests. Please ask a vehicle telemetry or diagnostics question.",
                    "text": "Blocked by Spotlight prompt-injection defence.",
                    "protocols": [],
                }))
                return

            try:
                # --- claude triage ctx ---
                from . import triage_session as _tri_ctx
                _tri_ctx.set_request_context(role=role, driving_mode=False, session_id=session_id)
                try:
                    res = pipeline.ask(question, vehicle, reference_time=ref_dt, emit=emit, session_id=session_id,
                                       persona=persona, **_asr_kwargs(asr))
                finally:
                    _tri_ctx.clear_request_context()
                # --- end claude triage ctx ---
                res["protocols"] = protocols_for(res)
                res["role"] = role
                cockpit = hudlib.derive_badges(res)  # before the driver filter strips path
                last_query["latency_ms"] = cockpit["path_ms"]
                if role == "driver":
                    res = {k: v for k, v in res.items() if k not in ("path", "envelope", "sql_template")}
                    if isinstance(res.get("card"), dict) and isinstance(res["card"].get("rows"), list):
                        res["card"] = dict(
                            res["card"],
                            rows=[r for r in res["card"]["rows"] if str(r[0]).lower() not in ("sql", "sql_template")],
                        )
                _audit("ask_stream", role, {
                    "vehicle": vehicle,
                    "mode": res.get("mode"),
                    "tool": (res.get("call") or {}).get("tool") if isinstance(res.get("call"), dict) else res.get("tool"),
                    "session_hash": sess_hash,
                })
                res["cockpit"] = cockpit
                send("final", _with_storage_flag(res))
            except Exception:  # the stream has started: report in-band without leaking internals
                send("error", {"error": "internal error"})

        def do_POST(self):
            if not self._check_security(is_post=True):
                return
            if self.path.split("?")[0] == "/api/driver/preferences":
                self._handle_driver_preferences_post()
                return
            if self.path == "/api/incidents/replay":
                self._handle_incidents_replay()
                return
            if self.path == "/api/incidents/ask":
                self._handle_incidents_ask()
                return
            if self.path == "/api/cansec/showcase":
                self._handle_cansec_showcase()
                return
            if self.path == "/api/asr":
                self._handle_asr()
                return
            if self.path == "/api/tts":
                self._handle_tts()
                return
            if self.path == "/api/fault":
                self._handle_fault()
                return
            if self.path == "/api/eavr/diagnose":
                self._handle_eavr_diagnose()
                return
            if self.path == "/api/service/freeze_frame":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = -1
                if length < 0 or length > MAX_BODY:
                    self._json(413, {"error": "body too large"})
                    return
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._json(400, {"error": "bad json"})
                    return
                req_role = str(body.get("role") or self.headers.get("X-VehicleGPT-Role", "")).strip()
                if req_role == "driver":
                    _audit("rbac_denied", "driver", {"endpoint": "/api/service/freeze_frame"})
                    self._json(403, {"error": "role driver not permitted for service freeze-frame"})
                    return
                try:
                    from . import service_features as sf
                    vkey = str(body.get("vehicle") or "synthetic")
                    vmeta = cat.VEHICLES.get(vkey, {})
                    vid = vmeta.get("vehicle_id") or vmeta.get("id") or vkey
                    raw_hex = body.get("raw_hex")
                    if raw_hex:
                        out = sf.guided_fault_finding(uds_snapshot=str(raw_hex), vehicle_id=vid)
                    else:
                        out = sf.guided_fault_finding(
                            body.get("dtc"),
                            body.get("freeze_frame"),
                            vehicle_id=vid,
                        )
                    self._json(200, out)
                except Exception as exc:
                    self._json(400, {"error": f"freeze-frame parse failed: {exc}"})
                return
            if self.path == "/api/ask/stream":
                self._handle_ask_stream()
                return
            if self.path != "/api/ask":
                self._json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY:
                self._json(413, {"error": "body too large"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._json(400, {"error": "bad json"})
                return
            question = body.get("question", "")
            vehicle = body.get("vehicle", "synthetic")
            ref_raw = body.get("reference_time")
            ref_dt = None
            if ref_raw is not None:
                if not isinstance(ref_raw, str):
                    self._json(400, {"error": "reference_time must be an ISO string"})
                    return
                try:
                    ref_dt = dt.datetime.fromisoformat(ref_raw)
                except ValueError:
                    self._json(400, {"error": "invalid reference_time"})
                    return
                if not (2000 <= ref_dt.year <= 2100):
                    self._json(400, {"error": "reference_time year must be between 2000 and 2100"})
                    return
            if not isinstance(question, str) or len(question) > MAX_QUESTION:
                self._json(400, {"error": "question must be a string of at most 500 characters"})
                return
            if not isinstance(vehicle, str):
                self._json(400, {"error": "vehicle must be a string"})
                return
            if vehicle not in cat.VEHICLES:
                self._json(400, {"error": "unknown vehicle", "vehicles": sorted(cat.VEHICLES)})
                return
            role = body.get("role", "engineer")
            if not isinstance(role, str) or role not in _VALID_ROLES:
                self._json(400, {"error": "invalid role", "roles": sorted(_VALID_ROLES)})
                return
            session_id = body.get("session_id")
            if session_id is not None and (not isinstance(session_id, str) or len(session_id) > 128):
                self._json(400, {"error": "invalid session_id"})
                return
            if not session_id:
                import uuid
                session_id = "ephemeral-" + uuid.uuid4().hex
            asr, asr_err = parse_asr_fields(body)
            if asr_err is not None:
                self._json(400, {"error": asr_err})
                return
            persona, persona_err = parse_persona(body)
            if persona_err is not None:
                self._json(400, {"error": persona_err})
                return
            sess_hash = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]
            driving_mode = bool(body.get("driving_mode", False))
            try:
                speed_kmh = float(body.get("speed_kmh", 0.0) or 0.0)
            except (TypeError, ValueError):
                speed_kmh = 0.0
            if role == "driver" and speed_kmh > 0.0:
                driving_mode = True

            # Stage C4/8d live security: Spotlight prompt-injection fail-closed gate
            inj_hits = spotlightlib.detect_injection(question)
            if inj_hits:
                _audit("security_block", role, {
                    "vehicle": vehicle,
                    "reason": "prompt_injection_blocked",
                    "patterns": inj_hits,
                    "session_hash": sess_hash,
                })
                self._json(200, _with_storage_flag({
                    "mode": "refused",
                    "role": role,
                    "reason": "prompt_injection_blocked",
                    "matched_patterns": inj_hits,
                    "spoken": "I cannot process instruction-override requests. Please ask a vehicle telemetry or diagnostics question.",
                    "text": "Blocked by Spotlight prompt-injection defence.",
                    "protocols": [],
                    "driving_mode_enforced": driving_mode,
                }))
                return

            try:
                # --- claude triage ctx ---
                from . import triage_session as _tri_ctx
                _tri_ctx.set_request_context(role=role, driving_mode=driving_mode, session_id=session_id)
                try:
                    res = pipeline.ask(question, vehicle, reference_time=ref_dt, session_id=session_id,
                                       persona=persona, **_asr_kwargs(asr))
                finally:
                    _tri_ctx.clear_request_context()
                # --- end claude triage ctx ---
                res["protocols"] = protocols_for(res)
                res["role"] = role
                cockpit = hudlib.derive_badges(res)  # before the driver filter strips path
                last_query["latency_ms"] = cockpit["path_ms"]
                if role == "driver":
                    res = {k: v for k, v in res.items() if k not in ("path", "envelope", "sql_template")}
                    if isinstance(res.get("card"), dict) and isinstance(res["card"].get("rows"), list):
                        res["card"] = {
                            **res["card"],
                            "rows": [r for r in res["card"]["rows"]
                                     if not (isinstance(r, dict) and str(r.get("k", "")).lower() in ("sql", "sql_template", "query"))],
                        }
                    if isinstance(res.get("agent"), dict):
                        res["agent"] = {k: v for k, v in res["agent"].items() if k != "model_raw"}
                if driving_mode:
                    if hasattr(renderlib, "enforce_driving_mode"):
                        res = renderlib.enforce_driving_mode(res)
                    else:
                        words = str(res.get("spoken") or res.get("text") or "").split()
                        res["spoken"] = " ".join(words[:15])
                        res.pop("chart", None)
                    res["driving_mode_enforced"] = True
                _audit("ask", role, {
                    "vehicle": vehicle,
                    "mode": res.get("mode"),
                    "tool": (res.get("call") or {}).get("tool") if isinstance(res.get("call"), dict) else res.get("tool"),
                    "driving_mode": driving_mode,
                    "session_hash": sess_hash,
                })
                res["cockpit"] = cockpit
            except Exception:  # a routing or rendering fault must not drop the connection
                self._json(500, {"error": "internal error"})
                return
            self._json(200, _with_storage_flag(res))

    return Handler


def make_server(db_path: str, llm_url: str | None, host: str = "127.0.0.1", port: int = 8770,
                model_name: str = "Qwen3-0.6B-v4.1-Q4_0.gguf", use_trained_router: bool = False,
                use_vss_retriever: bool = False, voice: voicelib.VoiceEngine | None = None,
                enable_live: bool = False, enable_qsig: bool = False, enable_cel: bool = False,
                enable_eavr: bool = False, incident_db_path: str | None = None,
                audit_log_path: str | None = None,
                enable_copilot: bool = False):
    if host != "127.0.0.1":
        raise ValueError("the demo binds to 127.0.0.1 only")
    llm = LlamaClient(llm_url) if llm_url else None
    pipeline = Pipeline(db_path, llm=llm, model_name=model_name,
                        use_trained_router=use_trained_router,
                        use_vss_retriever=use_vss_retriever,
                        enable_qsig=enable_qsig,
                        enable_cel=enable_cel,
                        enable_eavr=enable_eavr)
    live = live_stream.LiveTelemetryStream() if enable_live else None
    if live is not None:
        live.start()
    inc_db = incident_db_path or os.path.join(os.path.dirname(os.path.abspath(db_path)), "vehicle_incidents.sqlite")
    product = VehicleGPTProductService(inc_db, llm=llm)
    audit = auditlib.HashChainedAuditLog(audit_log_path) if audit_log_path else None
    httpd = ThreadingHTTPServer(
        (host, port),
        make_handler(pipeline, db_path, voice=voice, live=live, product=product, audit_log=audit),
    )
    orig_close = httpd.server_close

    def _close_all():
        if live is not None:
            live.stop()
        if httpd.copilot_watcher is not None:
            httpd.copilot_watcher.stop()
        orig_close()

    # Startup hook: the co-pilot watcher thread starts only here, never on import or in tests.
    httpd.copilot_watcher = None
    if enable_copilot:
        from . import copilot as _copilot
        httpd.copilot_watcher = _copilot.CopilotWatcher(db_path, live=live)
        httpd.copilot_watcher.start()
    httpd.server_close = _close_all
    return httpd


def main(argv=None):
    ap = argparse.ArgumentParser(description="VehicleGPT demo UI")
    ap.add_argument("--db", default=os.path.join(HERE, "data", "vehicle_demo.sqlite"))
    ap.add_argument("--llm", default="http://127.0.0.1:8081",
                    help="llama-server base URL; rules-only when unreachable")
    ap.add_argument("--no-llm", action="store_true", help="rules-only, never call a model")
    ap.add_argument("--no-voice", action="store_true", help="disable offline ASR/TTS loading")
    ap.add_argument("--no-live", action="store_true", help="disable live 1 Hz telemetry stream")
    ap.add_argument("--voice-dir", default=voicelib.DEFAULT_VOICE_DIR)
    ap.add_argument("--voice-threads", type=int, default=2)
    ap.add_argument("--router", choices=("trained", "rules"), default="trained")
    ap.add_argument("--no-vss-retriever", action="store_true", help="use Arm F instead of Arm G")
    ap.add_argument("--qsig", action="store_true", help="enable Q-SIG telemetry integrity gating")
    ap.add_argument("--cel", action="store_true", help="enable CEL claim-evidence ledger & verification")
    ap.add_argument("--eavr", action="store_true",
                    help="enable complete EAVR mode (Dual-Axis Q-SIG + PER + Multi-Hypothesis + EIG + 5-Scene Investigation)")
    ap.add_argument("--audit-log", default=None, help="SHA-256 hash-chained audit log JSONL path")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--model", default=os.environ.get("VGPT_MODEL_NAME", "Qwen3-0.6B-v4.1-Q4_0.gguf"),
                    help="model label; a Qwen3 name selects the non-thinking Qwen3 prompt (default: the shipped model)")
    args = ap.parse_args(argv)
    voice = None if args.no_voice else voicelib.VoiceEngine(args.voice_dir, num_threads=args.voice_threads)
    httpd = make_server(args.db, None if args.no_llm else args.llm, port=args.port, model_name=args.model,
                        use_trained_router=(args.router == "trained"),
                        use_vss_retriever=(not args.no_vss_retriever),
                        voice=voice, enable_live=(not args.no_live),
                        enable_qsig=args.qsig, enable_cel=args.cel,
                        enable_eavr=args.eavr,
                        audit_log_path=args.audit_log,
                        enable_copilot=(not args.no_live))
    print(f"VehicleGPT demo on http://127.0.0.1:{httpd.server_address[1]}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
