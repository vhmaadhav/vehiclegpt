"""Answer verifier (LLM_CONTRACT.md s.1): every number and date in the ANSWER must appear in FACTS.

Checks, all of which must pass:
  1. No data: if FACTS carry no value, the ANSWER must say it has no data.
  2. Dates: every ISO date in the ANSWER appears in FACTS (the window it used).
  3. Window stated: with data, the ANSWER names the FACTS window (from or to).
  4. Numbers: every number is explained by a FACTS number, with rounding tolerance set by the
     answer's precision (0.5 of its last digit). Dates are excluded here (check 2).
  5. NumberAudit/CEL: cel.verifier's unexplained-number check on the ANSWER against FACTS (the
     existing gate; it runs in addition to checks 2 to 4, never instead of them).
  6. Status words ("safe to drive", "no faults", "normal") must appear in FACTS.
  7. Units: when imperial or Fahrenheit was requested, a metric unit in the ANSWER fails (no silent km).
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal

from cel.verifier import _find_unexplained_numbers, find_status_assertions

NO_DATA_RE = re.compile(r"(don'?t|do not|cannot|can'?t) have (any )?data|no (recorded )?data|no data", re.I)
# A refusal or a "nothing to report" claim. With FACTS that carry rows, these are wrong by definition.
REFUSAL_RE = re.compile(
    r"\b(i (can'?t|cannot|am unable to|am not able to|don'?t know|do not know)|unable to (answer|help|say)"
    r"|not able to (answer|help|say)|(there (are|were) )?no (active |recorded )?(faults?|fault codes?|events?|"
    r"warnings?|records?|errors?|outages?|dtcs?) (found|recorded|reported|present|active)?)\b", re.I)
ISO_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_\-])(-?\d+(?:[.,]\d+)?)"
    r"(?=(?:\s*(?:°\s?[CF]|deg\s?[CF]|km/h|mph|kWh/100|Wh/km|mi/kWh|kWh|km|miles?\b|mi\b|kPa|psi|bar\b|%|kW\b|W\b|K\b|mV|s\b|min\b|h\b))|(?![A-Za-z0-9_]))",
    re.I,
)
WINDOW_RE = re.compile(r"window=(\d{4}-\d{2}-\d{2})\.\.(\d{4}-\d{2}-\d{2})")
FACTS_UNIT_RE = re.compile(r'\bunit="?((?:kWh/100\s?(?:km|mi))|[^\s"]+)"?')
FACTS_SIGNAL_RE = re.compile(r'\bsignal="([^"]+)"')
METRIC_UNIT_RE = re.compile(r"\bkm\b|\bkm/h\b|°\s?C\b|\bkWh/100 km\b", re.I)

_UNIT_FAMILY = {
    "km/h": "speed", "mph": "speed",
    "°c": "temp", "°f": "temp", "degc": "temp", "degf": "temp", "k": "temp",
    "km": "distance", "mi": "distance", "mile": "distance", "miles": "distance",
    "%": "soc",
    "kwh/100": "energy", "kwh/100km": "energy", "kwh/100 km": "energy",
    "kwh/100mi": "energy", "kwh/100 mi": "energy", "wh/km": "energy", "mi/kwh": "energy",
    "w": "power", "kw": "power",
    "kpa": "pressure", "psi": "pressure", "bar": "pressure",
}
_UNIT_CANON = {
    "km/h": "km/h", "kph": "km/h", "mph": "mph",
    "°c": "°c", "degc": "°c", "°f": "°f", "degf": "°f", "k": "k",
    "km": "km", "mi": "mi", "mile": "mi", "miles": "mi",
    "%": "%",
    "kwh/100": "kwh/100km", "kwh/100km": "kwh/100km",
    "kwh/100mi": "kwh/100mi", "wh/km": "wh/km", "mi/kwh": "mi/kwh",
    "w": "w", "kw": "kw",
    "kpa": "kpa", "psi": "psi", "bar": "bar",
}
_ANS_UNIT_RE = re.compile(
    r"(kWh/100\s?(?:km|mi)|Wh/km|mi/kWh|km/h|mph|°\s?[CF]|deg\s?[CF]|kPa|psi|(?<=\d)\s?%|"
    r"(?<=\d\s)bar\b|(?<=\d)bar\b|(?<=\d\s)kW\b|(?<=\d)kW\b|(?<=\d\s)W\b|(?<=\d)W\b|"
    r"(?<=\d\s)K\b|(?<=\d)K\b|\b(?:km|miles?|mi)\b)",
)
_MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_DMY_DATE_RE = re.compile(
    r"\b(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(\d{4})\b",
    re.I,
)
_MDY_DATE_RE = re.compile(
    r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b",
    re.I,
)
_SIGNAL_FAMILIES = {
    "temp": ("temperature", "temp", "°c", "°f"),
    "speed": ("speed", "km/h", "mph"),
    "distance": ("range",),
    "soc": ("state of charge", "soc", "battery level", "charge"),
    "energy": ("energy", "consumption", "efficiency", "kwh"),
    "power": ("compressor", "power"),
}


@dataclass
class Verdict:
    passed: bool
    reasons: list = field(default_factory=list)


TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
ROW_LABEL_RE = re.compile(r"(?m)^F\d+\s+")
F0_LINE_RE = re.compile(r"(?m)^F0\b.*$")
EVID_LINE_RE = re.compile(r"(?m)^EVID\b.*$")


def _facts_value_text(facts_text: str) -> str:
    """Strip non-value metadata (F0 timestamp, F1/F2/F3 labels, windows, dates, times, EVID line)
    so row labels and clock times never pass as grounded numeric measurements."""
    t = F0_LINE_RE.sub(" ", facts_text or "")
    t = EVID_LINE_RE.sub(" ", t)
    t = ROW_LABEL_RE.sub("", t)
    t = WINDOW_RE.sub(" ", t)
    t = ISO_RE.sub(" ", t)
    t = TIME_RE.sub(" ", t)
    # Strip quoted timestamps/strings? Keep quoted numbers only if outside dates/times (already stripped above).
    return t


def _facts_numbers(facts_text: str) -> list[float]:
    cleaned = _facts_value_text(facts_text)
    out = []
    for tok in re.findall(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])", cleaned):
        try:
            out.append(float(tok))
        except ValueError:
            pass
    return out


def _decimals(tok: str) -> int:
    return len(tok.split(".")[1]) if "." in tok else 0


def _rounded_forms(value: float) -> str:
    """The value at 0, 1 and 2 decimals, rounded half-up and half-even (both are common)."""
    forms = set()
    for dp in (0, 1, 2):
        q = Decimal(1).scaleb(-dp)
        forms.add(str(Decimal(repr(value)).quantize(q, rounding=ROUND_HALF_UP)))
        forms.add(str(Decimal(repr(value)).quantize(q, rounding=ROUND_HALF_EVEN)))
    return " ".join(sorted(forms))


def _explained(value: float, dp: int, candidates: list[float]) -> bool:
    tol = 0.5 * 10 ** (-dp) + 1e-9
    return any(abs(value - c) <= tol for c in candidates)


def verify_answer(answer: str, facts_text: str, *, has_data: bool, units: dict | None = None) -> Verdict:
    reasons: list[str] = []
    text = answer or ""
    if not text.strip():
        return Verdict(False, ["empty answer"])

    if not has_data:
        if not NO_DATA_RE.search(text):
            reasons.append("no FACTS data, but the answer does not say so")
        if NUM_RE.search(ISO_RE.sub(" ", text)):
            reasons.append("no FACTS data, but the answer contains numbers")
        return Verdict(not reasons, reasons)

    # 0. FACTS carry rows: an answer that says there is no data, or refuses, is wrong (not a safe default).
    if NO_DATA_RE.search(text) or REFUSAL_RE.search(text):
        reasons.append("FACTS carry data, but the answer says there is none or refuses")
    # 2. dates & clock times (F0 now= clock is excluded; tool windows use exclusive end)
    facts_no_f0 = F0_LINE_RE.sub(" ", facts_text or "")
    window = WINDOW_RE.search(facts_no_f0)  # same pattern as facts.WINDOW_RE
    allowed_dates = set(ISO_RE.findall(facts_no_f0))
    row_lines = "\n".join(ln for ln in facts_no_f0.splitlines() if re.match(r"^F[3-9]\d*\b", ln))
    row_dates = set(ISO_RE.findall(row_lines))
    win_days: set[str] = set()
    excl_end_pair: tuple[str, str] | None = None
    if window:
        start_s, end_s = window.group(1), window.group(2)
        win_days.add(start_s)
        try:
            start_d = dt.date.fromisoformat(start_s)
            end_d = dt.date.fromisoformat(end_s)
            if end_d > start_d:
                inc_end = (end_d - dt.timedelta(days=1)).isoformat()
                allowed_dates.add(inc_end)
                win_days.add(inc_end)
                if end_s not in row_dates:
                    excl_end_pair = (start_s, end_s)
            else:
                win_days.add(end_s)
        except ValueError:
            win_days.add(end_s)
    # Check ISO dates in answer (exclusive window end is valid only when paired with start in a range)
    text_for_iso = text
    if excl_end_pair:
        s_iso, e_iso = excl_end_pair
        text_for_iso = re.sub(
            rf"\b{re.escape(s_iso)}\s*(?:\.\.|to|and|–|—|-)\s*{re.escape(e_iso)}\b",
            f" {s_iso} ",
            text,
            flags=re.I,
        )
    for iso in ISO_RE.findall(text_for_iso):
        if excl_end_pair and iso == excl_end_pair[1] and iso not in row_dates:
            reasons.append(f"date {iso} is the exclusive window end, not a covered date")
        elif iso not in allowed_dates:
            reasons.append(f"date {iso} is not in FACTS")
    # Also check explicit human-format dates (e.g. "13 Nov 2026", "Nov 13, 2026")
    for m in _DMY_DATE_RE.finditer(text):
        try:
            iso = dt.date(int(m.group(3)), _MONTH_MAP[m.group(2)[:3].lower()], int(m.group(1))).isoformat()
        except ValueError:
            reasons.append(f"invalid date {m.group(0)!r}")
            continue
        if (excl_end_pair and iso == excl_end_pair[1] and iso not in row_dates) or iso not in allowed_dates:
            reasons.append(f"date {m.group(0)!r} ({iso}) is not in FACTS")
    for m in _MDY_DATE_RE.finditer(text):
        try:
            iso = dt.date(int(m.group(3)), _MONTH_MAP[m.group(1)[:3].lower()], int(m.group(2))).isoformat()
        except ValueError:
            reasons.append(f"invalid date {m.group(0)!r}")
            continue
        if (excl_end_pair and iso == excl_end_pair[1] and iso not in row_dates) or iso not in allowed_dates:
            reasons.append(f"date {m.group(0)!r} ({iso}) is not in FACTS")
    for tm in TIME_RE.findall(text):
        if tm not in facts_no_f0:
            reasons.append(f"time {tm} is not in FACTS")
    # 3. window stated
    if window and not any(d in text for d in win_days):
        reasons.append("answer does not state the window it used")
    # 4. numbers (only valid FACTS dates & FACTS clock times removed; glued units like '12km/h' are checked)
    candidates = _facts_numbers(facts_text)
    ans_no_dt = ISO_RE.sub(" ", text)
    for tm in set(TIME_RE.findall(ans_no_dt)):
        if tm in facts_no_f0:
            ans_no_dt = ans_no_dt.replace(tm, " ")
    for tok in NUM_RE.findall(ans_no_dt):
        value = float(tok.replace(",", "."))
        if not _explained(value, _decimals(tok.replace(",", ".")), candidates):
            reasons.append(f"number {tok} is not in FACTS")
    # 5. CEL NumberAudit (the existing gate)
    rounded = " ".join(_rounded_forms(c) for c in candidates)
    unexplained = _find_unexplained_numbers([ans_no_dt], {"facts": _facts_value_text(facts_text) + " " + rounded})
    if unexplained:
        reasons.append(f"NumberAudit: unexplained {unexplained}")
    # 6. status words
    low_facts = facts_text.lower()
    for phrase in find_status_assertions(text):
        if phrase not in low_facts:
            reasons.append(f"status claim {phrase!r} is not in FACTS")
    # 7. units & signal identity consistency (exact canonical unit match, not broad family only)
    if units and METRIC_UNIT_RE.search(text):
        reasons.append("answer uses a metric unit although another unit was requested")
    fu = FACTS_UNIT_RE.search(facts_no_f0)
    if fu:
        raw_fu = fu.group(1).strip()
        fu_key = re.sub(r"\s+", "", raw_fu.lower())
        expected_canon = _UNIT_CANON.get(fu_key)
        expected_fam = _UNIT_FAMILY.get(fu_key)
        if expected_fam is None and fu_key.startswith("kwh"):
            expected_fam = "energy"
        if expected_canon or expected_fam:
            for um in _ANS_UNIT_RE.findall(text):
                ukey = re.sub(r"\s+", "", um.strip().lower())
                ucanon = _UNIT_CANON.get(ukey)
                ufam = _UNIT_FAMILY.get(ukey) or ("energy" if ukey.startswith("kwh") else None)
                if expected_canon and ucanon and ucanon != expected_canon:
                    reasons.append(f"unit {um.strip()!r} does not match FACTS unit {raw_fu!r}")
                    break
                if expected_fam and ufam and ufam != expected_fam:
                    reasons.append(f"unit {um.strip()!r} does not match FACTS unit {raw_fu!r}")
                    break
    fs = FACTS_SIGNAL_RE.search(facts_text)
    if fs:
        sig_lbl = fs.group(1).lower()
        low_ans = text.lower()
        exp_sig_fam = next((fam for fam, kws in _SIGNAL_FAMILIES.items() if any(k in sig_lbl for k in kws)), None)
        if exp_sig_fam == "temp" and re.search(r"\b(?:average |vehicle )?speed\b", low_ans) and not any(k in low_ans for k in ("temp", "temperature", "°c", "°f")):
            reasons.append(f"answer names speed but FACTS signal is {fs.group(1)!r}")
    return Verdict(not reasons, reasons)
