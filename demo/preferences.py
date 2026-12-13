"""Driver preferences: on-device memory for a driver profile, plus deterministic NL commands (no LLM).

Storage is a separate SQLite file (default ``demo/data/preferences.sqlite``, override with the
``VGPT_PREFERENCES_PATH`` environment variable or the ``path`` argument). Rows are keyed by driver
profile id. There is no location, GPS or trip-identity data here: the fields are only

  reserve_pct        battery reserve the driver wants to keep, 5 to 50 %
  alert_verbosity    "quiet" or "normal" (quiet suppresses non-critical suggestions)
  units              "km" or "mi" (display preference; suggestion text stays in km)
  comfort_temp_c     cabin comfort temperature, 16 to 28 C (stored only, no demo rule reads it yet)
  eco_preference     true or false (enables the eco tip in copilot suggestions)
  typical_daily_km   usual distance per day in km, 1 to 1000

Privacy hook (for privacy/forget.py, which this module does not edit):
  ``forget(profile_id, path=None)`` deletes every stored preference of that profile and returns the
  count; ``export(profile_id, path=None)`` returns the stored preferences as a plain dict. A forget
  of a profile with no file or no rows is a no-op that returns ``deleted: 0``.

NL commands (``parse_command``) are matched by fixed patterns. Questions (anything with a question
mark or a question word) never write a preference. Telemetry questions fall through to the normal
pipeline because they do not match any pattern here.
"""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from typing import Any

from . import catalogue as cat

TOOL = cat.PREFERENCES_TOOL
DEFAULT_PROFILE = "default"
_HERE = os.path.dirname(os.path.abspath(__file__))


def default_path() -> str:
    return os.environ.get("VGPT_PREFERENCES_PATH") or os.path.join(_HERE, "data", "preferences.sqlite")


class PreferenceError(ValueError):
    """Invalid field, value or profile id. The message is safe to speak."""


# field -> (kind, low, high) for floats, (kind, options) for choices, (kind,) for booleans
FIELDS: dict[str, tuple] = {
    "reserve_pct": ("float", 5.0, 50.0),
    "alert_verbosity": ("choice", ("quiet", "normal")),
    "units": ("choice", ("km", "mi")),
    "comfort_temp_c": ("float", 16.0, 28.0),
    "eco_preference": ("bool",),
    "typical_daily_km": ("float", 1.0, 1000.0),
}
LABELS = {
    "reserve_pct": "reserve",
    "alert_verbosity": "alert style",
    "units": "units",
    "comfort_temp_c": "comfort temperature",
    "eco_preference": "eco preference",
    "typical_daily_km": "usual daily distance",
}
PROFILE_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_TRUE = {"true", "yes", "on", "1", "y"}
_FALSE = {"false", "no", "off", "0", "n"}


def _check_profile(profile: str) -> str:
    if not isinstance(profile, str) or not PROFILE_RE.match(profile):
        raise PreferenceError("profile id must be 1 to 64 letters, digits, '-' or '_'")
    return profile


def validate(field: str, value: Any) -> Any:
    """Return the normalised value or raise PreferenceError. Never coerces out-of-range numbers."""
    spec = FIELDS.get(field)
    if spec is None:
        raise PreferenceError(f"unknown preference {field!r}")
    kind = spec[0]
    if kind == "float":
        if isinstance(value, bool):
            raise PreferenceError(f"{LABELS[field]} must be a number")
        try:
            v = float(value)
        except (TypeError, ValueError):
            raise PreferenceError(f"{LABELS[field]} must be a number") from None
        if not math.isfinite(v):
            raise PreferenceError(f"{LABELS[field]} must be a number")
        lo, hi = spec[1], spec[2]
        if not lo <= v <= hi:
            raise PreferenceError(f"{LABELS[field]} must be between {lo:g} and {hi:g}")
        return round(v, 1)
    if kind == "choice":
        s = str(value).strip().lower()
        if s not in spec[1]:
            raise PreferenceError(f"{LABELS[field]} must be one of: {', '.join(spec[1])}")
        return s
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in _TRUE:
        return True
    if s in _FALSE:
        return False
    raise PreferenceError(f"{LABELS[field]} must be yes or no")


# ---------------------------------------------------------------- storage

_DDL = ("CREATE TABLE IF NOT EXISTS driver_preferences (profile_id TEXT NOT NULL, field TEXT NOT NULL, "
        "value TEXT NOT NULL, updated_ts INTEGER NOT NULL, PRIMARY KEY (profile_id, field))")


def _open(path: str | None, *, write: bool) -> sqlite3.Connection | None:
    p = path or default_path()
    if write:
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
        new = not os.path.exists(p)
        conn = sqlite3.connect(p, timeout=5)
        conn.execute(_DDL)
        conn.commit()
        if new:
            os.chmod(p, 0o600)
        return conn
    if not os.path.exists(p):
        return None
    return sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=5)


def set_value(profile: str, field: str, value: Any, *, path: str | None = None,
              now: int | None = None) -> Any:
    _check_profile(profile)
    v = validate(field, value)
    conn = _open(path, write=True)
    try:
        conn.execute(
            "INSERT INTO driver_preferences (profile_id, field, value, updated_ts) VALUES (?,?,?,?) "
            "ON CONFLICT(profile_id, field) DO UPDATE SET value=excluded.value, updated_ts=excluded.updated_ts",
            (profile, field, json.dumps(v), int(now if now is not None else time.time())))
        conn.commit()
    finally:
        conn.close()
    return v


def get(profile: str = DEFAULT_PROFILE, *, path: str | None = None) -> dict[str, Any]:
    """Stored preferences of one profile as {field: value}. Empty when nothing is stored."""
    return {k: v for k, (v, _ts) in _rows(profile, path).items()}


def _rows(profile: str, path: str | None) -> dict[str, tuple[Any, int]]:
    _check_profile(profile)
    conn = _open(path, write=False)
    if conn is None:
        return {}
    try:
        rows = conn.execute("SELECT field, value, updated_ts FROM driver_preferences WHERE profile_id = ?",
                            (profile,)).fetchall()
    except sqlite3.OperationalError:  # file exists without the table
        return {}
    finally:
        conn.close()
    out: dict[str, tuple[Any, int]] = {}
    for field, raw, ts in rows:
        if field in FIELDS:  # ignore anything this build does not know
            out[field] = (json.loads(raw), int(ts))
    return out


def forget(profile: str = DEFAULT_PROFILE, *, path: str | None = None) -> dict[str, Any]:
    """Delete every stored preference of ``profile``. Other profiles are untouched."""
    _check_profile(profile)
    p = path or default_path()
    if not os.path.exists(p):
        return {"profile_id": profile, "deleted": 0, "remaining": 0,
                "message": "There were no saved preferences to forget."}
    conn = _open(p, write=True)
    try:
        n = conn.execute("DELETE FROM driver_preferences WHERE profile_id = ?", (profile,)).rowcount
        conn.commit()
        left = conn.execute("SELECT COUNT(*) FROM driver_preferences WHERE profile_id = ?",
                            (profile,)).fetchone()[0]
    finally:
        conn.close()
    msg = (f"Forgot all {n} saved preferences for this profile. Nothing is kept now." if n
           else "There were no saved preferences to forget.")
    return {"profile_id": profile, "deleted": int(n), "remaining": int(left), "message": msg}


def export(profile: str = DEFAULT_PROFILE, *, path: str | None = None) -> dict[str, Any]:
    """Every stored preference of ``profile`` as a plain dict, with the time each was last set."""
    rows = _rows(profile, path)
    return {"profile_id": profile, "preferences": {k: v for k, (v, _) in rows.items()},
            "updated_ts": {k: ts for k, (_, ts) in rows.items()}, "stored": "on this device only"}


# ---------------------------------------------------------------- NL commands

@dataclass(frozen=True)
class Command:
    kind: str                  # set | recall | forget | unrecognised
    field: str | None = None
    value: Any = None


_NUM = r"(\d{1,4}(?:\.\d+)?)"
LEAD_RE = re.compile(r"^\s*(?:please\s+|pls\s+|plz\s+)?(?:remember|yaad|mujhe yaad|note)\b")
REMEMBER_RE = re.compile(r"\b(remember|yaad|yaad rakh\w*|rakh lo|rakho|note|save|store|keep in mind|pasand|prefer)\b")
QUESTION_RE = re.compile(r"\?|\b(can|could|will|would|how|what|which|if|whether|should|kitna|kitni|kya|kaise|kab)\b")
RECALL_RE = re.compile(
    r"\b(what (?:do|did) you (?:remember|know)|what (?:are|is) my (?:preferences|settings)|"
    r"show my (?:preferences|settings)|mere (?:preferences|settings) (?:dikhao|batao|batayein)|"
    r"kya yaad hai|tum (?:mujhe )?kya yaad)\b")
FORGET_VERB_RE = re.compile(r"\b(forget|erase|wipe|delete|clear|bhool\w*|bhul\w*|mita\w*|hata\w*)\b")
FORGET_TARGET_RE = re.compile(
    r"\b(preferences?|prefs?|everything about me|my data|my memory|sab kuch|meri yaad|yaad sab)\b")
RESERVE_RE = re.compile(
    rf"\b(?:reserve|buffer)\b\D{{0,20}}?{_NUM}\s*(?:%|percent|per cent|pct)?"
    rf"|\b{_NUM}\s*(?:%|percent|per cent|pct)\s*(?:reserve|buffer)\b")
DAILY_KM_RE = re.compile(rf"\b{_NUM}\s*(?:km|kms|kilomet(?:er|re)s?)\b")
DRIVE_RE = re.compile(r"\b(drive|drives|driving|commute|commutes|chalat\w*|chalana|travel|jaata|jaati)\b")
DAILY_SCOPE_RE = re.compile(r"\b(a day|per day|daily|each day|every day|a din|per din|roz|rozana|har din)\b")
COMFORT_RE = re.compile(
    rf"\b(?:comfort|cabin|temperature|temp)\b\D{{0,25}}?(\d{{1,2}}(?:\.\d+)?)\s*(?:°|degrees?|deg|c\b|celsius)")
VERBOSITY_WORD_RE = re.compile(r"\b(quiet|silent|normal|chup)\b")
ALERT_WORD_RE = re.compile(r"\b(alerts?|suggestions?|notifications?|warnings?)\b")


def parse_command(text: str) -> Command | None:
    """Deterministic NL parse. None means 'not a preference command, let the pipeline answer'."""
    low = " ".join((text or "").lower().split())
    if not low:
        return None
    if FORGET_VERB_RE.search(low) and FORGET_TARGET_RE.search(low):
        return Command("forget")
    if RECALL_RE.search(low):
        return Command("recall")
    has_remember = bool(REMEMBER_RE.search(low))
    is_question = bool(QUESTION_RE.search(low))
    if not is_question:
        if has_remember:
            m = RESERVE_RE.search(low)
            if m:
                return Command("set", "reserve_pct", float(m.group(1) or m.group(2)))
            m = COMFORT_RE.search(low)
            if m:
                return Command("set", "comfort_temp_c", float(m.group(1)))
            if VERBOSITY_WORD_RE.search(low) and ALERT_WORD_RE.search(low):
                word = VERBOSITY_WORD_RE.search(low).group(1)
                return Command("set", "alert_verbosity", "quiet" if word in ("quiet", "silent", "chup") else "normal")
        if DAILY_KM_RE.search(low) and DRIVE_RE.search(low) and DAILY_SCOPE_RE.search(low):
            return Command("set", "typical_daily_km", float(DAILY_KM_RE.search(low).group(1)))
    if LEAD_RE.search(low):
        return Command("unrecognised")
    return None


def _card(rows: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"k": k, "v": v} for k, v in rows]


def _fmt(field: str, v: Any) -> str:
    if field == "reserve_pct":
        return f"{v:g}%"
    if field == "typical_daily_km":
        return f"{v:g} km a day"
    if field == "comfort_temp_c":
        return f"{v:g} °C"
    if field == "eco_preference":
        return "on" if v else "off"
    return str(v)


def handle(cmd: Command, *, profile: str = DEFAULT_PROFILE, path: str | None = None,
           now: int | None = None) -> dict[str, Any]:
    """Execute one parsed command against the store. Returns a reply dict (spoken, card, status)."""
    if cmd.kind == "set":
        try:
            v = set_value(profile, cmd.field, cmd.value, path=path, now=now)
        except PreferenceError as exc:
            msg = str(exc)
            return {"status": "rejected", "spoken": f"{msg[:1].upper()}{msg[1:]}. Nothing was saved.",
                    "card": _card([("Preference", LABELS.get(cmd.field, cmd.field)), ("Saved", "no")]),
                    "data": {}}
        return {"status": "saved", "spoken": f"Saved: your {LABELS[cmd.field]} is {_fmt(cmd.field, v)}.",
                "card": _card([("Saved", _fmt(cmd.field, v)), ("Stored", "on this device only")]),
                "data": {cmd.field: v}}
    if cmd.kind == "recall":
        prefs = get(profile, path=path)
        if not prefs:
            return {"status": "empty", "spoken": ("I don't have any saved preferences yet. For example, say: "
                                                 "remember my reserve is 20%."),
                    "card": _card([("Stored", "nothing saved")]), "data": {}}
        parts = [f"{LABELS.get(k, k)} {_fmt(k, v)}" for k, v in prefs.items()]
        return {"status": "recall", "spoken": "I remember: " + ", ".join(parts) + ". Stored on this device only.",
                "card": _card([(LABELS.get(k, k), _fmt(k, v)) for k, v in prefs.items()]), "data": prefs}
    if cmd.kind == "forget":
        res = forget(profile, path=path)
        return {"status": "forgotten", "spoken": res["message"],
                "card": _card([("Deleted", str(res["deleted"])), ("Remaining", str(res["remaining"]))]),
                "data": {"deleted": res["deleted"]}}
    return {"status": "unrecognised",
            "spoken": ("I can remember your reserve, usual daily distance, comfort temperature or alert style. "
                       "For example: remember my reserve is 20%."),
            "card": _card([("Status", "not a preference")]), "data": {}}


def to_pipeline_result(reply: dict[str, Any], *, question: str, vehicle: str, t0: float) -> dict[str, Any]:
    """Shape a preference reply like Pipeline._result output so callers keep working."""
    ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "question": question,
        "family": TOOL,
        "vehicle": vehicle,
        "args": {},
        "status": reply["status"],
        "path": {"kind": "preference_rules", "model_called": False},
        "spoken": reply["spoken"],
        "card": reply["card"],
        "chart": None,
        "envelope": {"tool": TOOL, "status": reply["status"], "value": reply.get("data") or None},
        "timings": {"model_ms": 0.0, "query_ms": 0.0, "total_ms": ms},
        "trace": {"intent": TOOL, "route": "preference_rules"},
        "preferences": reply.get("data") or {},
    }
