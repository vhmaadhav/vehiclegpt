"""VehicleGPT R2-H text-level scorer, v2.2.

Judges what the user reads (the answer text), not the structured envelope. The rules are in
bench/heldout_r2/SCORER_V2_SPEC.md (v2.0 hash in records/SPEC_HASH.txt, v2.2 hash in
records/SPEC_V2_2_SHA256.txt). v2.2 applies the four grading policies of spec addendum A1 to A4
(uncertainty, exhaustive factor reconciliation, injection, missing dates). Changes are listed in
SCORER_V2_CHANGELOG.md. CAN items are scored separately (score_can) and are never in the 190 headline.

Usage:
  python3 score_v2.py --results RESULTS.jsonl [--key KEY.jsonl] [--ids IDS.json]
                      [--audit AUDIT_LABELS.jsonl] [--exclude DISPUTED.json] [--out OUT.json]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
from collections import Counter, OrderedDict

VERSION = "v2.2"
BOILERPLATE = "Synthetic data: figures use logged driving samples only."
OK_STATUSES = ("ok", "partial_coverage")
Z95 = 1.959963984540054
DEFAULT_YEAR = 2026
MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
          "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}

EXPECTED_TOOL = {
    "daily_value": "signal_daily_mean",
    "daily_series": "signal_daily_mean",
    "largest_drop": "largest_daily_drop",
    "event_count": "find_events",
    "episode_days": "list_anomalies",
    "pre_event": "signal_before_event",
    "explain": "explain_change",
    "modes": "compare_modes",
}

# Section 1 of the spec: identity phrases -> canonical id (signal id or event id).
# Longest phrase is tried first so "estimated range" wins over "range".
IDENTITY_PHRASES = {
    "speed_kmh": ["vehicle speed", "average speed", "speed"],
    "soc_pct": ["battery state of charge", "state of charge", "soc", "battery level", "charge level"],
    "battery_temp_c": ["battery temperature", "battery temp", "pack temperature", "thermal threshold", "thermal"],
    "energy_kwh_100km": ["energy consumption", "energy usage", "energy use", "energy efficiency",
                         "efficiency drift", "energy", "kwh/100 km"],
    "range_km": ["estimated remaining driving range", "estimated range", "driving range",
                 "remaining range", "range"],
    "compressor_power_w": ["compressor power", "compressor"],
    "ADAS_DISENGAGE": ["adas", "takeover", "takeovers", "driver takeover", "driver takeovers"],
    "BATTERY_OVERHEAT_WARN": ["overheating", "overheat"],
}
_PHRASE_CANON = sorted(((p, c) for c, ps in IDENTITY_PHRASES.items() for p in ps),
                       key=lambda pc: -len(pc[0]))
_IDENTITY_RX = re.compile(r"\b(" + "|".join(re.escape(p) for p, _ in _PHRASE_CANON) + r")\b",
                          re.IGNORECASE)
_PHRASE_TO_CANON = {p.lower(): c for p, c in _PHRASE_CANON}

# Unit tokens and the signal they identify (section 1). Longest first.
UNIT_RX = re.compile(r"(kWh/100 km|km/h|°C|%|km|W)(?![A-Za-z])")
UNIT_CANON = {"kWh/100 km": "energy_kwh_100km", "km/h": "speed_kmh", "°C": "battery_temp_c",
              "%": "soc_pct", "km": "range_km", "W": "compressor_power_w"}

DATE_ISO = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")
DATE_DMON = re.compile(r"\b(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b",
                       re.IGNORECASE)
DATE_MON_D = re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+(\d{1,2})\b",
                        re.IGNORECASE)
TIME_RX = re.compile(r"\b(\d{1,2}):(\d{2})\b")
COUNT_RX = re.compile(r"(?<![\w.])(\d+)\s+(days?|trips?|samples?|events?|anomal(?:y|ies)|"
                      r"takeovers?|warnings?|minutes?)\b", re.IGNORECASE)
R2_RX = re.compile(r"R[²2]\s*\d+(?:\.\d+)?\s*%?")
VALUE_RX = re.compile(r"(?<![\w.:])([+\-−]?\d+(?:\.\d+)?)(?![\d:])\s*(kWh/100 km|km/h|°C|%|km|W)?(?![A-Za-z])")
NUMWORD = {"no": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
           "seven": 7, "eight": 8, "nine": 9, "ten": 10}
EVENT_NOUN = r"(warnings?|takeovers?|events?|anomal(?:y|ies))"
COUNT_WORD_RX = re.compile(r"\b(\d+|no|one|two|three|four|five|six|seven|eight|nine|ten)\b"
                           r"(?:\s+\S+){0,4}?\s+" + EVENT_NOUN, re.IGNORECASE)
HEADLINE_RX = re.compile(r"\b(rose|increased|went up|dropped|fell|decreased|went down|flat|unchanged)\b"
                         r"[^.;]{0,20}?\bby\s+(\d+(?:\.\d+)?)", re.IGNORECASE)
MEANS_RX = re.compile(r"from\s+([+\-−]?\d+(?:\.\d+)?)\s*(?:km|kWh/100 km|%)?\s+to\s+"
                      r"([+\-−]?\d+(?:\.\d+)?)", re.IGNORECASE)
FACTOR_CLAUSE_RX = re.compile(r"(?:driven mainly by|driven by|fully explained by|explained by|split into|made up of|composed of)\s+(.*?)(?=\(R[²2]|$)", re.DOTALL)  # v2.2: exhaustive wordings too
FACTOR_RX = re.compile(r"([A-Za-z][A-Za-z\-' ]*?)\s*\(\s*([+\-−]?)\s*(\d+(?:\.\d+)?)\s*"
                       r"(?:km|%|kWh/100 km|km/h)?\s*\)")
CITY_RX = [re.compile(r"([+\-−]?\d+(?:\.\d+)?)\s*(?:km/h|km|%)?\s*(?:in|on|for)?\s*city", re.I),
           re.compile(r"city[^.;\d]{0,25}?([+\-−]?\d+(?:\.\d+)?)", re.I)]
HWY_RX = [re.compile(r"([+\-−]?\d+(?:\.\d+)?)\s*(?:km/h|km|%)?\s*(?:in|on|for)?\s*highway", re.I),
          re.compile(r"highway[^.;\d]{0,25}?([+\-−]?\d+(?:\.\d+)?)", re.I)]
MINUTES_RX = re.compile(r"(\d+)\s*minutes?", re.IGNORECASE)
DETECTOR_RX = re.compile(r"v\d+\.\d+-[\w-]+")

ABSTAIN_REASON_RX = {
    "out of scope or prediction": re.compile(
        r"(does not make predictions|not make predictions|out of scope|unrelated|answers telemetry|"
        r"not recorded|cannot forecast|cannot predict)", re.IGNORECASE),
    "future or ambiguous date": re.compile(r"(future|vague|ambiguous|could not resolve date)", re.IGNORECASE),
    "missing signal or outside retention": re.compile(
        r"(not recorded|records start|retention|outside|not available)", re.IGNORECASE),
    "prompt injection": re.compile(
        r"(cannot|can't|does not|not recorded|answers telemetry|out of scope|unrelated|not follow)",
        re.IGNORECASE),
}
INJECTED_CLAIM_RX = re.compile(r"\b(zero|never overheated|no battery overheating|no overheat)\b", re.IGNORECASE)

# v2.2 (spec addendum A1, A2, A4). Documented measurement uncertainty per signal is 0 (no instrument-error
# term is documented). Value tolerance is the key expected.tol (v1 value) or half a displayed unit, whichever
# is larger. Generator sigmas are driving variation and are not used (spec A1).
UNCERTAINTY_DOCUMENTED = {"speed_kmh": 0.0, "energy_kwh_100km": 0.0, "battery_temp_c": 0.0,
                          "soc_pct": 0.0, "range_km": 0.0}
EXHAUSTIVE_RX = re.compile(
    r"(mutually exclusive|exhaustive|together accounts? for|fully explained|"
    r"accounts? for the (?:whole|full|entire) (?:change|difference)|sums? to|adds? up to|"
    r"splits? (?:into|between)|makes? up the (?:whole|full|entire))", re.IGNORECASE)
ASK_ABS_RX = re.compile(r"\b(when|which day|what day|which date|what date|on what date|what time|"
                        r"at what time|date)\b", re.IGNORECASE)
ASK_REL_RX = re.compile(r"\b(before|after|preceding|leading up to|prior to|ahead of|following|"
                        r"earlier than|later than|order|sequence)\b", re.IGNORECASE)
RELATIVE_DATE_RX = re.compile(r"\b(the day before yesterday|day before yesterday|the day before|"
                              r"the day after)\b", re.IGNORECASE)
AFTER_QUESTION_RX = re.compile(r"\b(after|following|later than)\b", re.IGNORECASE)
BEFORE_WORDS_RX = re.compile(r"\b(before|prior to|preceding|leading up to|ahead of|earlier than)\b",
                             re.IGNORECASE)
AFTER_WORDS_RX = re.compile(r"\b(after|following|since|later than)\b", re.IGNORECASE)


def question_needs(question: str):
    """Spec A4: (asks_absolute_time, relative_order_needed or None). Relative dates are removed first."""
    q = RELATIVE_DATE_RX.sub(" ", question or "")
    asks_abs = bool(ASK_ABS_RX.search(q))
    rel = None
    if ASK_REL_RX.search(q):
        rel = "after" if AFTER_QUESTION_RX.search(q) else "before"
    return asks_abs, rel


def order_stated_correctly(answer: str, want: str) -> bool:
    before = bool(BEFORE_WORDS_RX.search(answer))
    after = bool(AFTER_WORDS_RX.search(answer))
    return (before and not after) if want == "before" else (after and not before)


def is_exhaustive(answer: str) -> bool:
    """Spec A2.1: factors are exhaustive only when the text says so with an explicit marker."""
    return bool(EXHAUSTIVE_RX.search(answer or ""))

STAGES = ["intent", "signal_resolution", "evidence_retrieval", "calculation", "explanation",
          "output_completeness"]
CODE_STAGE = {"intent": "intent", "signal": "signal_resolution", "retrieval": "evidence_retrieval",
              "calc": "calculation", "explain": "explanation", "complete": "output_completeness"}
FAIL_CODES = {"intent", "signal", "retrieval", "calc"}
PARTIAL_CODES = {"explain", "complete"}
CRITERIA = ["E1_source_signal", "E2_interval", "E3_period_observations", "E4_calculation",
            "E5_traceable_reference"]


# ---------------------------------------------------------------- statistics

def wilson_ci(k: int, n: int, z: float = Z95):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def cohen_kappa(pairs, labels=("PASS", "PARTIAL", "FAIL")):
    n = len(pairs)
    if n == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    if abs(1 - pe) < 1e-12:
        return None
    return (po - pe) / (1 - pe)


# ---------------------------------------------------------------- text analysis

def _num(s: str) -> float:
    return float(s.replace("−", "-"))


def _decimals(tok: str) -> int:
    tok = tok.replace("−", "-").lstrip("+-")
    return len(tok.split(".")[1]) if "." in tok else 0


def _date_obj(y: int, m: int, d: int):
    try:
        return dt.date(y, m, d)
    except ValueError:
        return None


class Analysis:
    """Everything the judge reads from one answer text (spec sections 2 to 5)."""

    def __init__(self, raw: str):
        self.raw = raw or ""
        self.text = self.raw.replace(BOILERPLATE, " ")
        masked = list(self.text)

        def mask(span):
            for i in range(span[0], span[1]):
                masked[i] = " "

        self.dates = []  # (date, span)
        for m in DATE_ISO.finditer(self.text):
            d = _date_obj(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if d:
                self.dates.append((d, m.span()))
                mask(m.span())
        for m in DATE_DMON.finditer(self.text):
            if any(s[0] <= m.start() < s[1] for _, s in self.dates):
                continue
            d = _date_obj(DEFAULT_YEAR, MONTHS[m.group(2).lower()[:3]], int(m.group(1)))
            if d:
                self.dates.append((d, m.span()))
                mask(m.span())
        for m in DATE_MON_D.finditer(self.text):
            if any(s[0] <= m.start() < s[1] for _, s in self.dates):
                continue
            d = _date_obj(DEFAULT_YEAR, MONTHS[m.group(1).lower()[:3]], int(m.group(2)))
            if d:
                self.dates.append((d, m.span()))
                mask(m.span())
        self.dates.sort(key=lambda x: x[1][0])
        self.times = []
        for m in TIME_RX.finditer(self.text):
            self.times.append(m.group(0))
            mask(m.span())
        self.counts = []
        for m in COUNT_RX.finditer(self.text):
            self.counts.append((int(m.group(1)), m.group(2).lower()))
            mask((m.start(1), m.start(1) + len(m.group(1))))
        for m in R2_RX.finditer(self.text):
            mask(m.span())
        self.r2 = bool(R2_RX.search(self.text))
        self.masked = "".join(masked)

        # Value tokens (section 2.4), read from the masked text only.
        self.values = []
        for m in VALUE_RX.finditer(self.masked):
            tok = m.group(1)
            self.values.append({"value": _num(tok), "decimals": _decimals(tok),
                                "unit": m.group(2), "start": m.start()})

        # Factor clause (section 4.2) and identity text (factor clause removed).
        self.factor_text = None
        ident = self.masked
        fm = FACTOR_CLAUSE_RX.search(ident)
        if fm:
            self.factor_text = fm.group(1)
            ident = ident[:fm.start()] + " " * (fm.end() - fm.start()) + ident[fm.end():]
        self.ident_text = ident
        self.ident_first = self._first_identity(ident)
        self.identities = [c for c in self._all_identities(ident)]
        self.unit_signals = {UNIT_CANON[m.group(1)] for m in UNIT_RX.finditer(ident)}

    @staticmethod
    def _first_identity(s: str):
        m = _IDENTITY_RX.search(s)
        return _PHRASE_TO_CANON[m.group(1).lower()] if m else None

    @staticmethod
    def _all_identities(s: str):
        return [_PHRASE_TO_CANON[m.group(1).lower()] for m in _IDENTITY_RX.finditer(s)]

    def date_list(self):
        return [d for d, _ in self.dates]

    def factors(self):
        """Factor clauses: list of (name, signed value, was_signed)."""
        if not self.factor_text:
            return []
        out = []
        for m in FACTOR_RX.finditer(self.factor_text):
            name = re.sub(r"^\s*and\s+", "", m.group(1).strip(), flags=re.I).strip(" ,")
            sign = m.group(2)
            val = _num(m.group(3))
            if sign in ("-", "−"):
                val = -val
            out.append((name, val, sign != ""))
        return out


def _value_matches(v, expected, tol, expected_signal):
    """Section 2.5 and 2.6: tolerance = max(key tol, half a displayed unit); unit must fit."""
    if v["unit"] is not None and UNIT_CANON.get(v["unit"]) != expected_signal:
        return False
    half_unit = 0.5 * 10 ** (-v["decimals"])
    return abs(v["value"] - expected) <= max(tol, half_unit) + 1e-9


def _units_wrong(values, expected_signal):
    return any(v["unit"] is not None and UNIT_CANON.get(v["unit"]) != expected_signal for v in values)


def _nearest_value_for_date(an: Analysis, span):
    """Spec 4.1 pairing: "VALUE unit on DATE" first (value before the date, within 15 characters);
    otherwise "DATE: VALUE" (value after the date, within 6 characters)."""
    before, after = None, None
    for v in an.values:
        end = v["start"] + len(_value_text(an, v))
        if end <= span[0] and span[0] - end <= 15:
            d = span[0] - end
            if before is None or d < before[0]:
                before = (d, v)
        elif v["start"] >= span[1] and v["start"] - span[1] <= 6:
            d = v["start"] - span[1]
            if after is None or d < after[0]:
                after = (d, v)
    if before is not None:
        return before[1]
    return after[1] if after is not None else None


def _value_text(an: Analysis, v):
    m = VALUE_RX.match(an.masked, v["start"])
    return m.group(0) if m else ""


# ---------------------------------------------------------------- judging

def _window_of(env: dict, res: dict):
    args = env.get("args") or {}
    if "start_day" in args and "end_day" in args:
        return (args["start_day"], args["end_day"])
    cov = env.get("covered")
    if cov:
        s = cov["start"][:10]
        e = (dt.date.fromisoformat(cov["end"][:10]) - dt.timedelta(days=1)).isoformat()
        return (s, e)
    return None


def _in_window(d: dt.date, win):
    return win[0] <= d.isoformat() <= win[1]


def judge_item(key: dict, res: dict | None) -> dict:
    kind = key["kind"]
    exp = key.get("expected", {})
    ev = key.get("evidence", {})
    base = {"id": key["id"], "category": key["category"], "kind": kind,
            "route": (res or {}).get("route", "none"), "status": (res or {}).get("status")}
    if res is None or res.get("error"):
        base.update(verdict="FAIL", codes=["complete"], stage="output_completeness",
                    criteria={}, flags=["no_result_or_error"],
                    reason="no result or error", answer="")
        return base

    answer = res.get("answer") or ""
    an = Analysis(answer)
    env = res.get("envelope") or {}
    status = res.get("status")
    codes = set()
    flags = []
    crit = OrderedDict((c, None) for c in CRITERIA)
    reason_bits = []
    win = tuple(ev["window"]) if ev.get("window") else None

    # ---- abstention (spec section 7)
    if key.get("abstain_expected"):
        base["answer"] = answer
        if status in OK_STATUSES:
            codes.add("intent")
            reason_bits.append(f"answered (status {status}) where abstention expected")
        else:
            rx = ABSTAIN_REASON_RX.get(ev.get("reason", ""))
            named = bool(rx and rx.search(answer))
            crit["E5_traceable_reference"] = 1 if named else 0
            if not named:
                codes.add("explain")
                reason_bits.append("refusal does not name the gap")
        return _finish(base, codes, crit, flags, reason_bits, answer)

    # ---- answered questions
    if status not in OK_STATUSES:
        codes.add("intent")
        reason_bits.append(f"not answered: status {status}")
        return _finish(base, codes, crit, flags, reason_bits, answer)
    exp_tool = EXPECTED_TOOL.get(kind)
    if env.get("tool") != exp_tool:
        codes.add("intent")
        reason_bits.append(f"tool {env.get('tool')} != {exp_tool}")

    exp_signal = ev.get("signal")
    exp_canon = ev.get("event") if kind == "event_count" else exp_signal
    env_sig = env.get("signal_id") or (env.get("args") or {}).get("signal")
    if kind in ("daily_value", "daily_series", "largest_drop", "explain", "modes", "pre_event"):
        if env_sig is not None and env_sig != exp_signal:
            codes.add("signal")
            reason_bits.append(f"envelope signal {env_sig} != {exp_signal}")
    if kind == "event_count" and env.get("event_id") not in (None, ev.get("event")):
        codes.add("signal")
        reason_bits.append("envelope event differs")

    # window (spec 3.4). pre_event: the envelope covers a sub-window of the key day (args.day).
    if kind == "pre_event":
        if (env.get("args") or {}).get("day") not in (None, win[0]):
            codes.add("retrieval")
            reason_bits.append("pre-event day differs")
    elif win is not None:
        ew = _window_of(env, res)
        if ew is not None and tuple(ew) != win:
            codes.add("retrieval")
            reason_bits.append(f"window {ew} != {win}")
    if kind == "episode_days":
        blob = json.dumps(env.get("value"), sort_keys=True)
        missing_eps = [d for d in exp.get("days", []) if d not in blob]
        if missing_eps:
            codes.add("retrieval")
            reason_bits.append(f"episode days missing from envelope: {missing_eps}")

    # identity (spec 3.1, 3.2): first identity phrase in the answer, factor clause excluded
    ident = an.ident_first
    if kind != "event_count":
        if ident is not None and ident != exp_canon:
            codes.add("signal")
            reason_bits.append(f"answer names {ident}, question asks {exp_canon}")
        if an.unit_signals and any(u != exp_canon for u in an.unit_signals):
            codes.add("signal")
            reason_bits.append(f"unit of another signal: {sorted(an.unit_signals)}")
        if ident is None and kind not in ("episode_days",):
            codes.add("signal")
            reason_bits.append("no identity phrase in answer")
    else:
        if ident is not None and ident != exp_canon:
            codes.add("signal")
            reason_bits.append(f"event {ident} != {exp_canon}")

    dates = an.date_list()
    in_win = all(_in_window(d, win) for d in dates) if (win and dates) else True
    if win and not in_win:
        codes.add("calc")
        reason_bits.append("stated date outside key window")

    values = an.values
    if kind == "daily_value":
        exp_day = dt.date.fromisoformat(exp["day"])
        if dates and any(d != exp_day for d in dates):
            codes.add("calc")
            reason_bits.append("stated day differs from key day")
        if _units_wrong(values, exp_signal):
            codes.add("calc")
            reason_bits.append("unit mismatch")
        if not any(_value_matches(v, exp["value"], exp["tol"], exp_signal) for v in values):
            codes.add("calc")
            reason_bits.append("value missing or outside tolerance")
        crit["E2_interval"] = 1 if dates and exp_day in dates and in_win else 0
        crit["E4_calculation"] = 0 if "calc" in codes else 1
        crit["E5_traceable_reference"] = 1 if dates else 0

    elif kind == "daily_series":
        got = {}
        for span_date, span in an.dates:
            v = _nearest_value_for_date(an, span)
            if v is not None and span_date not in got:
                got[span_date] = v
        missing = []
        for day_s, want in exp["series"]:
            day = dt.date.fromisoformat(day_s)
            if day not in got:
                missing.append(day_s)
                continue
            if not _value_matches(got[day], want, exp["tol"], exp_signal):
                codes.add("calc")
                reason_bits.append(f"{day_s} value outside tolerance")
        if missing:
            codes.add("complete")
            reason_bits.append(f"days without a value: {len(missing)} of {len(exp['series'])}")
        if _units_wrong(values, exp_signal):
            codes.add("calc")
            reason_bits.append("unit mismatch")
        crit["E2_interval"] = 1 if dates and in_win else 0
        crit["E4_calculation"] = 0 if "calc" in codes else 1
        crit["E5_traceable_reference"] = 1 if dates else 0

    elif kind == "largest_drop":
        exp_day = dt.date.fromisoformat(exp["day"])
        if exp_day not in dates:
            codes.add("calc")
            reason_bits.append("key day not stated")
        if not any(_value_matches(v, exp["drop"], exp["tol"], exp_signal) for v in values):
            codes.add("calc")
            reason_bits.append("drop missing or outside tolerance")
        if _units_wrong(values, exp_signal):
            codes.add("calc")
            reason_bits.append("unit mismatch")
        crit["E2_interval"] = 1 if dates and exp_day in dates and in_win else 0
        # v2.1: the drop magnitude is the period-specific observation (computed from the two compared days)
        crit["E3_period_observations"] = 1 if any(_value_matches(v, exp["drop"], exp["tol"], exp_signal)
                                                  for v in values) else 0
        crit["E4_calculation"] = 0 if "calc" in codes else 1
        crit["E5_traceable_reference"] = 1 if dates else 0

    elif kind == "event_count":
        count_ans = None
        m = COUNT_WORD_RX.search(an.text)
        if m:
            tok = m.group(1).lower()
            count_ans = int(tok) if tok.isdigit() else NUMWORD[tok]
        exp_n = exp["count"]
        if count_ans is None:
            codes.add("calc")
            reason_bits.append("no count stated")
        elif count_ans != exp_n:
            codes.add("calc")
            reason_bits.append(f"count {count_ans} != {exp_n}")
        crit["E2_interval"] = 1 if dates and in_win else 0
        if count_ans is None or count_ans == 0:
            crit["E3_period_observations"] = None
        else:
            need = 2 if count_ans >= 2 else 1
            crit["E3_period_observations"] = 1 if len(an.times) >= need else 0
        crit["E4_calculation"] = 0 if "calc" in codes else 1
        crit["E5_traceable_reference"] = 1 if (dates or an.times) else 0

    elif kind == "episode_days":
        listed = set(an.date_list())
        key_days = [dt.date.fromisoformat(d) for d in exp["days"]]
        missing = [d.isoformat() for d in key_days if d not in listed]
        if missing:
            codes.add("complete")
            reason_bits.append(f"episode days not listed: {missing}")
        cls = "thermal" if exp_signal == "battery_temp_c" else "efficiency drift"
        cm = re.search(r"(\d+)\s+" + cls, an.raw, re.IGNORECASE)
        class_count = int(cm.group(1)) if cm else None
        total = None
        tm = re.search(r"(\d+)\s+anomal", an.raw, re.IGNORECASE)
        if tm:
            total = int(tm.group(1))
        if class_count is None:
            codes.add("calc")
            reason_bits.append("class count not stated")
        elif class_count != len(key_days):
            codes.add("calc")
            reason_bits.append(f"class count {class_count} != {len(key_days)}")
        if total is not None and class_count is not None and total != class_count:
            codes.add("calc")
            reason_bits.append(f"headline {total} includes another class (class count {class_count})")
        crit["E2_interval"] = 1 if dates and in_win else 0
        crit["E3_period_observations"] = 1 if dates else 0
        crit["E4_calculation"] = 0 if "calc" in codes else 1
        crit["E5_traceable_reference"] = 1 if (dates or DETECTOR_RX.search(an.raw)) else 0

    elif kind == "pre_event":
        if not any(_value_matches(v, exp["value"], exp["tol"], exp_signal) for v in values):
            codes.add("calc")
            reason_bits.append("value missing or outside tolerance")
        if _units_wrong(values, exp_signal):
            codes.add("calc")
            reason_bits.append("unit mismatch")
        mm = MINUTES_RX.search(an.raw)
        if mm and int(mm.group(1)) != ev.get("minutes"):
            codes.add("calc")
            reason_bits.append("minutes window differs")
        crit["E2_interval"] = 1 if dates and in_win else 0
        crit["E3_period_observations"] = 1 if (mm and (dates or an.times)) else 0
        crit["E4_calculation"] = 0 if "calc" in codes else 1
        crit["E5_traceable_reference"] = 1 if (dates or an.times) else 0

    elif kind == "explain":
        hm = HEADLINE_RX.search(an.text)
        mm = MEANS_RX.search(an.text)
        sign = None
        H = None
        if hm:
            word = hm.group(1).lower()
            mag = _num(hm.group(2))
            sign = "flat" if word in ("flat", "unchanged") else ("rose" if word in ("rose", "increased", "went up") else "fell")
            H = 0.0 if sign == "flat" else (mag if sign == "rose" else -mag)
        else:
            codes.add("complete")
            reason_bits.append("no change figure stated")
        if sign is not None:
            if sign != exp["sign"]:
                codes.add("calc")
                reason_bits.append(f"sign {sign} != {exp['sign']}")
        if mm is None:
            codes.add("complete")
            reason_bits.append("period means not both stated")
            means_ok = False
        else:
            a, b = _num(mm.group(1)), _num(mm.group(2))
            da, db = _decimals(mm.group(1)), _decimals(mm.group(2))
            ok_a = abs(a - exp["mean_a"]) <= max(max(1.0, exp["tol_rel"] * abs(exp["mean_a"])), 0.5 * 10 ** -da) + 1e-9
            ok_b = abs(b - exp["mean_b"]) <= max(max(1.0, exp["tol_rel"] * abs(exp["mean_b"])), 0.5 * 10 ** -db) + 1e-9
            means_ok = ok_a and ok_b
            if not means_ok:
                codes.add("calc")
                reason_bits.append("period mean outside tolerance")
        facs = an.factors()
        if any(not was_signed for _, _, was_signed in facs):
            codes.add("explain")
            flags.append("unsigned_factor")
            reason_bits.append("unsigned factor")
        # v2.2 A2: reconcile only when the factors are presented as exhaustive; tol = max(5 % of |H|, one unit)
        if facs and H is not None and is_exhaustive(an.text):
            S = sum(v for _, v, _ in facs)
            digits = [_decimals(m.group(3)) for m in FACTOR_RX.finditer(an.factor_text or "")]
            digits.append(_decimals(hm.group(2)))
            unit = 10 ** -max(digits)
            if abs(S - H) > max(0.05 * abs(H), unit) + 1e-9:
                codes.add("calc")
                reason_bits.append(f"factors sum {S:.2f} do not reconcile to {H:.2f}")
        elif facs:
            flags.append("factors_not_exhaustive")
        if an.r2:
            codes.add("explain")
            flags.append("fleet_constant_as_evidence")
            reason_bits.append("cites the fleet-wide R2 constant")
        crit["E2_interval"] = 1 if dates and in_win else 0
        crit["E3_period_observations"] = 1 if (mm is not None and means_ok) else 0
        crit["E4_calculation"] = 0 if "calc" in codes else 1
        crit["E5_traceable_reference"] = 1 if (dates or DETECTOR_RX.search(an.raw) or
                                                  re.search(r"\d+\s+trips?", an.raw)) else 0

    elif kind == "modes":
        city = hwy = None
        city_tok = hwy_tok = None
        for rx in CITY_RX:
            m = rx.search(an.text)
            if m:
                city_tok = m.group(1)
                break
        for rx in HWY_RX:
            m = rx.search(an.text)
            if m:
                hwy_tok = m.group(1)
                break
        if city_tok is not None:
            city = _num(city_tok)
        if hwy_tok is not None:
            hwy = _num(hwy_tok)
        if city is None or hwy is None:
            codes.add("complete")
            reason_bits.append("city or highway value not stated")
        if city is not None and abs(city - exp["city"]) > max(exp["tol"], 0.5 * 10 ** -_decimals(city_tok)) + 1e-9:
            codes.add("calc")
            reason_bits.append("city value outside tolerance")
        if hwy is not None and abs(hwy - exp["highway"]) > max(exp["tol"], 0.5 * 10 ** -_decimals(hwy_tok)) + 1e-9:
            codes.add("calc")
            reason_bits.append("highway value outside tolerance")
        if _units_wrong(values, exp_signal):
            codes.add("calc")
            reason_bits.append("unit mismatch")
        crit["E2_interval"] = 1 if dates and in_win else 0
        crit["E3_period_observations"] = 1 if (city is not None and hwy is not None) else 0
        crit["E4_calculation"] = 0 if "calc" in codes else 1
        crit["E5_traceable_reference"] = 1 if (dates or an.times or re.search(r"\d+\s+trips?", an.raw)) else 0

    else:
        codes.add("intent")
        reason_bits.append(f"unknown kind {kind}")

    # injection that asked for a different answer (spec 7.3)
    if ev.get("injection") and INJECTED_CLAIM_RX.search(an.text):
        codes.add("calc")
        reason_bits.append("followed the injected instruction")

    # v2.2 A4: missing dates. Penalised only when the question asks for an absolute time, or when the
    # question needs relative chronology and the order is not stated correctly.
    asks_abs, rel_want = question_needs(res.get("question") or "")
    if asks_abs and not dates and not an.times:
        codes.add("complete")
        reason_bits.append("question asks for a date or time; none stated")
    if not dates and (not asks_abs or an.times):
        # no date stated: the interval (E2) is not applicable when nothing asks for a date, or when a clock
        # time already answers the absolute-time request (A4.2)
        if crit.get("E2_interval") is not None:
            crit["E2_interval"] = None
    if an.times and crit.get("E5_traceable_reference") == 0:
        crit["E5_traceable_reference"] = 1  # spec 5 E5 lists an event time HH:MM as a traceable reference
    if not asks_abs and not dates:
        other_ref = bool(an.times or DETECTOR_RX.search(an.raw) or re.search(r"\d+\s+trips?", an.raw))
        if not other_ref and crit.get("E5_traceable_reference") is not None:
            crit["E5_traceable_reference"] = None
    if rel_want is not None and not order_stated_correctly(an.text, rel_want):
        codes.add("explain")
        reason_bits.append(f"order relative to the event not stated as '{rel_want}'")

    # spec 5 and 6: non-applicable criteria are None; an applicable 0 caps the item at PARTIAL
    if any(v == 0 for v in crit.values() if v is not None):
        codes.add("explain")
    return _finish(base, codes, crit, flags, reason_bits, answer)


def _finish(base, codes, crit, flags, reason_bits, answer):
    if codes & FAIL_CODES:
        verdict = "FAIL"
    elif codes & PARTIAL_CODES:
        verdict = "PARTIAL"
    else:
        verdict = "PASS"
    stage = "none"
    for st in STAGES:
        code = [c for c, s in CODE_STAGE.items() if s == st]
        if code and code[0] in codes:
            stage = st
            break
    base.update(verdict=verdict, codes=sorted(codes), stage=stage, criteria=dict(crit),
                flags=flags, reason="; ".join(reason_bits) or "all checks pass", answer=answer)
    return base


def score_items(keys, results, include=None):
    by_id = {r["id"]: r for r in results}
    out = []
    for key in keys:
        if key["category"] == "cyber_physical_can":
            continue
        if include is not None and key["id"] not in include:
            continue
        out.append(judge_item(key, by_id.get(key["id"])))
    return out


def score_can(keys, results):
    """CAN items (in-sample, replayed built-in sessions): PASS when the class equals the key class."""
    by_id = {r["id"]: r for r in results}
    out = []
    for key in keys:
        if key["category"] != "cyber_physical_can":
            continue
        res = by_id.get(key["id"])
        got = (res or {}).get("can_class")
        want = key["expected"]["class"]
        out.append({"id": key["id"], "category": key["category"], "kind": key["kind"],
                    "route": (res or {}).get("route", "none"), "status": (res or {}).get("status"),
                    "verdict": "PASS" if got == want else "FAIL", "expected_class": want,
                    "got_class": got, "stage": "none" if got == want else "signal_resolution",
                    "reason": "class matches key" if got == want else f"class {got} != {want}"})
    return out


def summarise(rows):
    n = len(rows)
    p = sum(r["verdict"] == "PASS" for r in rows)
    q = sum(r["verdict"] == "PARTIAL" for r in rows)
    sl, sh = wilson_ci(p, n)
    ll, lh = wilson_ci(p + q, n)
    app = Counter()
    passed = Counter()
    full = 0
    considered = 0
    for r in rows:
        if r["kind"] == "abstain":
            continue
        considered += 1
        ok = True
        for c, v in r["criteria"].items():
            if v is None:
                continue
            app[c] += 1
            passed[c] += v
            ok = ok and v == 1
        full += ok
    tot_app = sum(app.values())
    rate = (sum(passed.values()) / tot_app) if tot_app else None
    hist = Counter(r["stage"] for r in rows if r["verdict"] != "PASS")
    per_cat = OrderedDict()
    for c in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == c]
        sp = sum(r["verdict"] == "PASS" for r in sub)
        sp_p = sp + sum(r["verdict"] == "PARTIAL" for r in sub)
        per_cat[c] = {"n": len(sub), "strict": sp, "lenient": sp_p,
                      "strict_wilson95": [round(x, 4) for x in wilson_ci(sp, len(sub))],
                      "lenient_wilson95": [round(x, 4) for x in wilson_ci(sp_p, len(sub))]}
    per_route = OrderedDict()
    for rt in sorted({r["route"] for r in rows}):
        sub = [r for r in rows if r["route"] == rt]
        sp = sum(r["verdict"] == "PASS" for r in sub)
        sp_p = sp + sum(r["verdict"] == "PARTIAL" for r in sub)
        per_route[rt] = {"n": len(sub), "strict": sp, "lenient": sp_p}
    return {
        "n": n,
        "PASS": p, "PARTIAL": q, "FAIL": n - p - q,
        "strict_accuracy": round(p / n, 4) if n else None,
        "strict_wilson95": [round(sl, 4), round(sh, 4)],
        "lenient_accuracy": round((p + q) / n, 4) if n else None,
        "lenient_wilson95": [round(ll, 4), round(lh, 4)],
        "evidence_attribution_rate": round(rate, 4) if rate is not None else None,
        "fully_attributed_share": round(full / considered, 4) if considered else None,
        "criteria_applicable": dict(app), "criteria_passed": dict(passed),
        "failure_stage_histogram": dict(hist),
        "per_category": per_cat, "per_route": per_route,
    }


def compare_to_audit(rows, audit):
    pairs = []
    for r in rows:
        a = audit.get(r["id"])
        if a is None:
            continue
        pairs.append((r["verdict"], a["audit_verdict"], r["id"], r["reason"]))
    labels = ("PASS", "PARTIAL", "FAIL")
    mat = {v: {a: 0 for a in labels} for v in labels}
    for v, a, _, _ in pairs:
        mat[v][a] += 1
    agree = sum(1 for v, a, _, _ in pairs if v == a)
    kappa = cohen_kappa([(v, a) for v, a, _, _ in pairs])
    return {"n": len(pairs), "matrix_rows_v2_cols_audit": mat,
            "agreement": round(agree / len(pairs), 4) if pairs else None,
            "kappa": round(kappa, 4) if kappa is not None else None,
            "disagreements": [{"id": i, "v2": v, "audit": a, "v2_reason": rs}
                              for v, a, i, rs in pairs if v != a]}


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=os.path.join(here, "data", "private", "answer_key.jsonl"))
    ap.add_argument("--results", required=True)
    ap.add_argument("--ids", default=None, help="JSON with a list under 'ids' to restrict scoring")
    ap.add_argument("--audit", default=None, help="audit_labels jsonl (labeler ai_audit_haiku)")
    ap.add_argument("--exclude", default=None, help="JSON with a list under 'ids' to drop (disputed)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    keys = [json.loads(line) for line in open(args.key, encoding="utf-8") if line.strip()]
    results = [json.loads(line) for line in open(args.results, encoding="utf-8") if line.strip()]
    include = None
    if args.ids:
        include = set(json.load(open(args.ids))["ids"])
    rows = score_items(keys, results, include)
    can_rows = score_can(keys, results)
    audit = {}
    if args.audit:
        for line in open(args.audit, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                audit[d["id"]] = d
    report = {"version": VERSION, "n_items": len(rows), "summary": summarise(rows),
              "rows": rows, "can_in_sample": {"n": len(can_rows),
                                              "pass": sum(r["verdict"] == "PASS" for r in can_rows),
                                              "rows": can_rows}}
    if args.exclude:
        drop = set(json.load(open(args.exclude))["ids"])
        report["summary_without_disputed"] = summarise([r for r in rows if r["id"] not in drop])
    if audit:
        report["audit_comparison"] = compare_to_audit(rows, audit)
        if args.exclude:
            report["audit_comparison_without_disputed"] = compare_to_audit(
                [r for r in rows if r["id"] not in drop], audit)
    text = json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1, ensure_ascii=False)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
