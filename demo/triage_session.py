"""Technician fault triage with follow-up turns (deterministic, no LLM).

Flow: "triage P0A80" starts a session. The ranked causes come from the existing F5 Guided Fault
Finding (`service_features.guided_fault_finding`), and the reply gives the top cause, its numeric
evidence and ONE next check. The technician answers in plain words ("pump RPM normal", "coolant
level low", "skip", "back", "end triage"). Each answer maps to an outcome for the current check:

  pass    -> that cause is ruled out and drops to the bottom of the ranking
  fail    -> that cause is supported by a check result; the session concludes
  unknown -> the check is deferred once and retried after the other open checks
  skip    -> the same as unknown for ordering, no evidence either way
  back    -> undo the last outcome (state snapshot restore)
  end     -> close the session

Sessions live in memory with a TTL and a maximum count. Everything shown comes from the F5 output
or the store. Each reply is checked with cel.verifier before it is returned. Wording is "likely" or
"ranked by evidence", never certainty. Service roles only; blocked in driving mode.

The tool name below is not in catalogue.TOOLS, so the GBNF grammar is unchanged.
"""
from __future__ import annotations

import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from cel import ledger as cel_ledger
from cel import verifier as cel_verifier
from . import catalogue as cat
from . import service_features as sf

TOOL_NAME = "guided_triage_session"
TTL_S = 900.0
MAX_SESSIONS = 8
# "engineer" is the server's workshop role (the only non-driver role the ask endpoints accept).
ALLOWED_ROLES = frozenset({"technician", "service", "engineer"})
FREEZE_LABELS = {
    "store_freeze_frame": "stored_freeze_frame",
    "store_samples": "reconstructed_from_logged_samples",
    "demo_constant": "demo_constant",
    "provided_freeze_frame": "provided",
    "none": "none",
}
FREEZE_NOTE = {
    "reconstructed_from_logged_samples": "Freeze frame reconstructed from logged samples. ",
    "demo_constant": "Demo constant freeze frame, not a logged record. ",
    "none": "No freeze frame available. ",
}
DEFAULT_SESSION = "default"
OUTCOMES = ("pass", "fail", "unknown", "skip")

# Stable keys for the F5 cause labels (the rules in service_features are not edited).
CAUSE_KEYS = {
    "Traction battery thermal-management / cooling-loop under-performance": "cooling_loop",
    "Weak traction battery module or high-resistance busbar interconnect (cell imbalance)": "cell_imbalance",
    "High-voltage DC bus isolation / insulation leakage to chassis ground": "hv_isolation",
    "12 V low-voltage supply brownout causing ECU/gateway communication drop": "supply_12v",
    "Deep discharge / low state-of-charge under-voltage trigger": "low_soc",
    "Powertrain CAN bus physical-layer fault or gateway termination loss": "can_physical",
    "Open-circuit or high-resistance NTC pack temperature thermistor / harness pin": "ntc_sensor",
}

# ---- request context (set by the request handler; fail closed when unset) -------------------
_CTX = threading.local()


def set_request_context(*, role: str | None = None, driving_mode: bool = False,
                        session_id: str | None = None) -> None:
    """Set the role, driving mode and session id for the current request thread."""
    _CTX.value = {"role": role, "driving_mode": bool(driving_mode), "session_id": session_id}


def clear_request_context() -> None:
    _CTX.value = None


def _context() -> dict[str, Any]:
    return getattr(_CTX, "value", None) or {"role": None, "driving_mode": False, "session_id": None}


# ---- session model -------------------------------------------------------------------------
@dataclass
class Candidate:
    key: str
    cause: str
    score: float
    evidence: str
    check: str
    status: str = "open"  # open | deferred | supported | ruled_out | untested
    visits: int = 0


@dataclass
class TriageSession:
    sid: str
    dtc: str
    vehicle_id: str
    freeze_source: str
    created: float
    last_seen: float
    candidates: list[Candidate] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    audit: list[dict[str, Any]] = field(default_factory=list)
    turn: int = 0
    concluded: bool = False
    conclusion: str = ""


_LOCK = threading.Lock()
_SESSIONS: dict[str, TriageSession] = {}
_EXPIRED: dict[str, float] = {}
_EXPIRED_MAX = 64
_STATUS_ORDER = {"supported": 0, "open": 1, "deferred": 1, "untested": 2, "ruled_out": 3}


def _purge(now: float) -> None:
    for sid in [s for s, sess in _SESSIONS.items() if now - sess.last_seen > TTL_S]:
        del _SESSIONS[sid]
        _EXPIRED[sid] = now
    while len(_EXPIRED) > _EXPIRED_MAX:
        _EXPIRED.pop(next(iter(_EXPIRED)))


def reset_store() -> None:
    """Drop all sessions (used by tests and the eval)."""
    with _LOCK:
        _SESSIONS.clear()
        _EXPIRED.clear()


def _key_for(cause: str) -> str:
    return CAUSE_KEYS.get(cause) or "other:" + cause


def _ranked(sess: TriageSession) -> list[Candidate]:
    return sorted(sess.candidates, key=lambda c: (_STATUS_ORDER[c.status], -c.score, c.key))


def _active(sess: TriageSession) -> list[Candidate]:
    return [c for c in sess.candidates if c.status in ("open", "deferred")]


def _next_candidate(sess: TriageSession) -> Candidate | None:
    for want in ("open", "deferred"):
        for c in sess.candidates:
            if c.status == want:
                return c
    return None


def _cel_check(sess: TriageSession, text: str) -> dict[str, Any]:
    pseudo = sf._pseudonymise_vehicle(sess.vehicle_id)
    causes = [{"cause": c.cause, "score": c.score, "evidence": c.evidence, "check": c.check,
               "status": c.status} for c in _ranked(sess)]
    env = {
        "tool": TOOL_NAME,
        "status": "ok",
        "vehicle_id": pseudo,
        "aggregation": "events_in_window",
        "sample_count": max(1, len(causes)),
        "sources": [{
            "id": f"triage:{sess.dtc}",
            "kind": sess.freeze_source,
            "name": f"UDS freeze-frame / store telemetry for {sess.dtc}",
            "licence": "Project internal",
            "revision": "v1",
            "sha256": "",
        }],
        "value": {"dtc": sess.dtc, "turn": sess.turn, "likely_causes": causes,
                  "freeze_source": FREEZE_LABELS.get(sess.freeze_source, sess.freeze_source),
                  "audit_steps": len(sess.audit)},
    }
    rec = cel_ledger.build_evidence_record(env)
    verdict = cel_verifier.verify_claim(rec, text, [{"k": "Reply", "v": text}], envelope=env)
    return verdict.to_dict()


def _reply(sess: TriageSession, text: str, *, status: str, prefix: str = "") -> dict[str, Any]:
    full = (prefix + text).strip()
    return {
        "status": status,
        "freeze_source": FREEZE_LABELS.get(sess.freeze_source, sess.freeze_source),
        "session_id": sess.sid,
        "dtc": sess.dtc,
        "turn": sess.turn,
        "concluded": sess.concluded,
        "spoken": full,
        "card": _card(sess),
        "cel_verification": _cel_check(sess, full),
        "audit": [dict(a) for a in sess.audit],
    }


def _card(sess: TriageSession) -> list[dict[str, str]]:
    ranked = [c for c in _ranked(sess) if c.status != "ruled_out"]
    rows = [{"k": "DTC", "v": sess.dtc}, {"k": "Turn", "v": str(sess.turn)}]
    if ranked:
        rows.append({"k": "Top cause", "v": ranked[0].cause})
        rows.append({"k": "Evidence", "v": ranked[0].evidence})
    nxt = _next_candidate(sess)
    if nxt is not None and not sess.concluded:
        rows.append({"k": "Next check", "v": nxt.check})
    rows.append({"k": "Status", "v": sess.conclusion if sess.concluded else "in progress"})
    return rows


def _step_text(sess: TriageSession) -> str:
    if sess.concluded:
        return sess.conclusion + " Say back to undo the last result, or end triage."
    ranked = [c for c in _ranked(sess) if c.status != "ruled_out"]
    nxt = _next_candidate(sess)
    if not ranked or nxt is None:
        return "No open checks remain. Say back or end triage."
    top = ranked[0]
    return (f"Ranked by evidence, the top likely cause is {top.cause} (evidence: {top.evidence}). "
            f"Next check: {nxt.check} Reply pass, fail, unknown, skip, back or end triage.")


def _conclude(sess: TriageSession) -> None:
    supported = [c for c in sess.candidates if c.status == "supported"]
    if supported:
        c = supported[0]
        sess.concluded = True
        sess.conclusion = (f"Most likely: {c.cause} (evidence: {c.evidence}). A check result "
                           "supports this cause; it is not a repair confirmation.")
        return
    if _next_candidate(sess) is None:
        sess.concluded = True
        remaining = [c for c in _ranked(sess) if c.status != "ruled_out"]
        if remaining:
            top = remaining[0]
            sess.conclusion = (f"No check supported a cause. Highest remaining by evidence: "
                               f"{top.cause} (evidence: {top.evidence}); not supported by a check.")
        else:
            sess.conclusion = ("All checked causes were ruled out. Capture a fuller freeze frame "
                               "or escalate to the workshop manual.")


def _snapshot(sess: TriageSession) -> dict[str, Any]:
    return {
        "cands": [(c.key, c.status, c.visits) for c in sess.candidates],
        "turn": sess.turn,
        "concluded": sess.concluded,
        "conclusion": sess.conclusion,
        "audit_len": len(sess.audit),
    }


# Topic words that let a reply about another active cause (e.g. "coolant level low" while the
# current check is the isolation test) apply to that cause instead of the current check.
_TOPIC_RE = {
    "cooling_loop": re.compile(r"\b(?:pump|rpm|coolant|fan|radiator|cooling|thermal)\b", re.I),
    "cell_imbalance": re.compile(r"\b(?:cells?|spread|module|busbar)\b", re.I),
    "hv_isolation": re.compile(r"\b(?:isolation|insulation|meg\w*|hv)\b", re.I),
    "supply_12v": re.compile(r"\b(?:12\s*v|12 volt|supply|brownout|aux\w*|dc-dc)\b", re.I),
    "low_soc": re.compile(r"\b(?:soc|state of charge|charge level)\b", re.I),
    "can_physical": re.compile(r"\b(?:can|bus|termination)\b", re.I),
    "ntc_sensor": re.compile(r"\b(?:ntc|thermistor|sensor)\b", re.I),
}


def _named_candidate(sess: TriageSession, text: str | None) -> Candidate | None:
    if text:
        for c in sess.candidates:
            rx = _TOPIC_RE.get(c.key)
            if rx is not None and rx.search(text):
                return c
    return None


def _target_for(sess: TriageSession, text: str | None) -> Candidate | None:
    cur = _next_candidate(sess)
    if text:
        for c in _active(sess):
            rx = _TOPIC_RE.get(c.key)
            if rx is not None and rx.search(text):
                return c
    return cur


def _foreign_topic(cur: Candidate, text: str | None) -> str | None:
    """A component or measurement the reply names that is NOT the current check's topic (or None)."""
    if not text:
        return None
    own = _TOPIC_RE.get(cur.key)
    if own is not None and own.search(text):
        return None
    own_text = f"{cur.cause} {cur.check}"  # a candidate without a topic regex is matched by its own wording
    for key, rx in _TOPIC_RE.items():
        if key == cur.key:
            continue
        m = rx.search(text)
        if m and not re.search(r"\b" + re.escape(m.group(0)) + r"\b", own_text, re.I):
            return m.group(0).lower()
    return None


def apply_outcome(sess: TriageSession, outcome: str, now: float | None = None,
                  text: str | None = None) -> dict[str, Any]:
    """Apply pass/fail/unknown/skip to the check the reply names (else the current check)."""
    if outcome not in OUTCOMES:
        raise ValueError(f"unknown outcome: {outcome}")
    if sess.concluded or _next_candidate(sess) is None:
        return _reply(sess, "Triage already concluded. Say back to undo, or end triage.", status="triage_noop")
    named = _named_candidate(sess, text)
    if named is not None and named.status not in ("open", "deferred"):
        return _reply(sess, f"That cause was already {named.status.replace('_', ' ')}: {named.cause}. "
                            "Say back to change it, or name a check still open.", status="triage_step")
    cur = _target_for(sess, text)
    if named is None:
        # The reply names something that is not the current check and not an active cause: ask, don't record.
        foreign = _foreign_topic(cur, text)
        if foreign is not None:
            return _reply(sess, f"That sounds like the {foreign}; the current check is: "
                                f"{cur.check.rstrip('.')}. Result of that check?", status="triage_step")
    prev_check = cur.check
    sess.history.append(_snapshot(sess))
    sess.turn += 1
    if outcome == "pass":
        cur.status = "ruled_out"
        effect = "ruled out"
    elif outcome == "fail":
        cur.status = "supported"
        effect = "supported by check"
    else:
        cur.visits += 1
        if cur.visits == 1 and cur.status == "open":
            cur.status = "deferred"
            effect = "deferred"
        else:
            cur.status = "untested"
            effect = "untested after repeat"
    sess.audit.append({"turn": sess.turn, "check": prev_check, "cause": cur.cause,
                       "outcome": outcome, "effect": effect})
    _conclude(sess)
    label = {"pass": "Recorded pass", "fail": "Recorded fail", "unknown": "Recorded unknown",
             "skip": "Skipped"}[outcome]
    return _reply(sess, _step_text(sess), status="triage_step" if not sess.concluded else "triage_concluded",
                  prefix=f"{label} for the check: {prev_check} ")


def go_back(sess: TriageSession) -> dict[str, Any]:
    if not sess.history:
        return _reply(sess, "Nothing to go back to. " + _step_text(sess), status="triage_step")
    snap = sess.history.pop()
    by_key = {k: (status, visits) for k, status, visits in snap["cands"]}
    for c in sess.candidates:
        c.status, c.visits = by_key[c.key]
    sess.turn = snap["turn"]
    sess.concluded = snap["concluded"]
    sess.conclusion = snap["conclusion"]
    del sess.audit[snap["audit_len"]:]
    return _reply(sess, _step_text(sess), status="triage_step", prefix="Went back one step. ")


def end_session(sess: TriageSession) -> dict[str, Any]:
    ranked = [c for c in _ranked(sess) if c.status != "ruled_out"]
    top = f"Top ranked remaining cause: {ranked[0].cause}." if ranked else "No remaining causes."
    reply = _reply(sess, top, status="triage_ended", prefix="Triage ended. ")
    with _LOCK:
        _SESSIONS.pop(sess.sid, None)
    return reply


# ---- starting a session ---------------------------------------------------------------------
def build_session(dtc: str, freeze_frame: dict[str, Any] | None, *, vehicle_id: str,
                  sid: str = DEFAULT_SESSION, now: float = 0.0) -> TriageSession:
    """Build a session from a DTC and freeze frame, using the F5 ranking as the initial state."""
    code = str(dtc or "").strip().upper()
    ff = dict(freeze_frame or {})
    gf = sf.guided_fault_finding(code, ff, vehicle_id=vehicle_id)
    cands = [Candidate(key=_key_for(c["cause"]), cause=c["cause"], score=float(c["score"]),
                       evidence=c["evidence"], check=c["recommended_step"])
             for c in gf["likely_causes"]]
    return TriageSession(sid=sid, dtc=code, vehicle_id=vehicle_id,
                         freeze_source=str(gf.get("source") or ff.get("source") or "provided_freeze_frame"),
                         created=now, last_seen=now, candidates=cands)


def start_session(dtc: str, freeze_frame: dict[str, Any] | None, *, vehicle_id: str,
                  sid: str = DEFAULT_SESSION, now: float | None = None) -> dict[str, Any]:
    """Start and store a session; the reply names the top cause and the next check."""
    now = time.monotonic() if now is None else now
    sess = build_session(dtc, freeze_frame, vehicle_id=vehicle_id, sid=sid, now=now)
    with _LOCK:
        _purge(now)
        if sid not in _SESSIONS and len(_SESSIONS) >= MAX_SESSIONS:
            return {"status": "triage_refused", "session_id": sid, "dtc": sess.dtc, "turn": 0,
                    "concluded": False,
                    "spoken": "Too many active triage sessions. End one first, then start again.",
                    "card": [{"k": "Status", "v": "refused: session limit"}], "audit": [],
                    "cel_verification": None}
        _SESSIONS[sid] = sess
    top = sess.candidates[0]
    title = sf.GUIDED_FAULT_TREES.get(sess.dtc, {}).get("title") or f"Unmapped DTC {sess.dtc}"
    label = FREEZE_LABELS.get(sess.freeze_source, sess.freeze_source)
    text = (FREEZE_NOTE.get(label, "") + f"Triage {sess.dtc} ({title}). Ranked by evidence, the top likely cause is "
            f"{top.cause} (evidence: {top.evidence}). Next check: {_next_candidate(sess).check} "
            "Reply pass, fail, unknown, skip, back or end triage.")
    return _reply(sess, text, status="triage_started")


# ---- reply classification (deterministic lexicon) -----------------------------------------
_END_RE = re.compile(r"\b(?:end|stop|close|finish|cancel)\s+triage\b|\btriage\s+(?:band|khatam|end)\b"
                     r"|triage\s+(?:ko\s+)?(?:band|khatam)\s+karo", re.I)
_TRIAGE_WORD_RE = re.compile(r"\b(?:triage|jaanch|jaach)\b", re.I)
_DTC_RE = re.compile(r"\b([PBCU][0-9A-F]{4})\b")
_BACK_RE = re.compile(r"\b(?:back|go back|previous|undo|pichla|pichhla|wapas|wapis)\b", re.I)
_SKIP_RE = re.compile(r"\b(?:skip|later|chhodo|chhod do|chodo|agla|next one)\b", re.I)
_UNKNOWN_RE = re.compile(r"\b(?:not sure|unsure|don'?t know|dont know|can'?t (?:check|tell|measure|say)|"
                         r"cannot (?:check|measure|tell)|unknown|no idea|pata nahi|nahi pata)\b", re.I)
_NEG_FAIL_RE = re.compile(r"\b(?:not|no|nahi|nhi)\s+(?:low|leak\w*|high|faulty|broken|open|short|bad|kharab)\b"
                          r"|\bno (?:fault|issue|problem)s?\b", re.I)
_NOT_WORKING_RE = re.compile(r"\b(?:not working|doesn'?t work|does not work|isn'?t working|nahi chal\w*)\b", re.I)
_FAIL_RE = re.compile(r"\b(?:failed|fail|faulty|broken|low|leak\w*|high|open|short|stuck|dead|kharab|bekaar|"
                      r"damaged|wrong|burnt|burned|seized|bad|error|fault|tripped|missing)\b", re.I)
_PASS_RE = re.compile(r"\b(?:normal|fine|ok|okay|good|works|working|within spec|within range|sahi|theek|"
                      r"thik|chal raha|chalta|passed|pass|yes|spinning)\b", re.I)


def classify_reply(text: str) -> str | None:
    """Map a technician reply to pass, fail, unknown, skip or back. None if no clear outcome."""
    t = (text or "").strip()
    if not t:
        return None
    if _BACK_RE.search(t):
        return "back"
    if _SKIP_RE.search(t):
        return "skip"
    if _UNKNOWN_RE.search(t):
        return "unknown"
    marked = _NOT_WORKING_RE.sub(" FAILMARK ", t)
    marked = _NEG_FAIL_RE.sub(" POSMARK ", marked)
    fail = bool(_FAIL_RE.search(marked)) or "FAILMARK" in marked
    pos = bool(_PASS_RE.search(marked)) or "POSMARK" in marked
    if fail:
        return "fail"
    if pos:
        return "pass"
    return None


def _is_short_reply(text: str) -> bool:
    return "?" not in text and len(text.split()) <= 8


# ---- routing from the pipeline ------------------------------------------------------------
def _refusal(text: str, status: str = "triage_refused") -> dict[str, Any]:
    return {"status": status, "session_id": None, "dtc": None, "turn": 0, "concluded": False,
            "spoken": text, "card": [{"k": "Status", "v": "refused"}], "audit": [],
            "cel_verification": None}


def _freeze_frame_from_store(db_path: str | None, vehicle_id: str) -> tuple[dict[str, Any], str]:
    """Latest store values for the F5 inputs (read-only). Demo constants stay labelled."""
    if not db_path:
        return {"source": "none"}, "none"
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            _code, ff, src = sf._resolve_f5_inputs(conn, vehicle_id, [])
        finally:
            conn.close()
    except Exception:  # store missing or schema differs: no numeric evidence
        return {"source": "none"}, "none"
    ff = {k: v for k, v in ff.items() if k not in ("sample_ts", "dtc_source")}
    ff["source"] = src
    return ff, src


def route(question: str, *, vehicle: str, db_path: str | None = None,
          now: float | None = None) -> dict[str, Any] | None:
    """Return a triage reply dict for triage text, or None to let the normal pipeline answer."""
    text = (question or "").strip()
    if not text:
        return None
    now = time.monotonic() if now is None else now
    ctx = _context()
    role, driving = ctx["role"], ctx["driving_mode"]
    sid = ctx["session_id"] or DEFAULT_SESSION

    is_end = bool(_END_RE.search(text))
    is_triage = bool(_TRIAGE_WORD_RE.search(text))
    outcome = classify_reply(text)
    with _LOCK:
        _purge(now)
        sess = _SESSIONS.get(sid)
        expired = sess is None and sid in _EXPIRED
        if sess is not None:
            sess.last_seen = now

    if sess is None:
        if not (is_end or is_triage):
            if expired and outcome is not None and _is_short_reply(text):
                return _refusal("Triage timed out. Start again with triage and the fault code.")
            return None
    elif not (is_end or is_triage or _is_short_reply(text) or outcome is not None):
        return None  # long unrelated question during a session: normal pipeline answers it

    if role not in ALLOWED_ROLES:
        if role == "driver":
            return _refusal("Triage is for the service technician. Ask the workshop to run it.")
        return _refusal("Triage needs an authenticated technician or service role.")
    if driving:
        return _refusal("Triage is unavailable while the vehicle is in driving mode. Stop the vehicle first.")

    if is_end:
        if sess is None:
            return _refusal("No active triage session.", status="triage_noop")
        return end_session(sess)

    dtc_m = _DTC_RE.search(text.upper()) if is_triage else None
    if sess is not None and dtc_m is None:
        if outcome == "back":
            with _LOCK:
                return go_back(sess)
        if outcome in OUTCOMES:
            with _LOCK:
                return apply_outcome(sess, outcome, now, text=text)
        return _reply(sess, "I did not get a result. " + _step_text(sess), status="triage_step")

    if dtc_m is not None:
        vmeta = cat.VEHICLES.get(vehicle, {})
        vid = vmeta.get("vehicle_id") or vmeta.get("id") or vehicle
        ff, _src = _freeze_frame_from_store(db_path, vid)
        return start_session(dtc_m.group(1), ff, vehicle_id=vid, sid=sid, now=now)

    return _refusal("Name the fault code to triage, for example: triage P0A80.", status="triage_prompt")


def to_pipeline_result(reply: dict[str, Any], *, question: str, vehicle: str, t0: float) -> dict[str, Any]:
    """Shape a triage reply like Pipeline._result output so callers keep working."""
    ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "question": question,
        "family": TOOL_NAME,
        "vehicle": vehicle,
        "args": {},
        "status": reply["status"],
        "path": {"kind": "triage_rules", "model_called": False},
        "spoken": reply["spoken"],
        "card": reply["card"],
        "chart": None,
        "envelope": {"tool": TOOL_NAME, "status": reply["status"], "value": None,
                     "source": reply.get("freeze_source")},
        "timings": {"model_ms": 0.0, "query_ms": 0.0, "total_ms": ms},
        "trace": {"intent": TOOL_NAME, "route": "triage_rules", "turn": reply.get("turn", 0)},
        "triage": {k: reply[k] for k in ("session_id", "dtc", "turn", "concluded", "audit")},
        "cel_verification": reply.get("cel_verification"),
    }
