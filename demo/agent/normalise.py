"""Question normalisation, run before the CALL and before the rule prefetch (issue #30 robustness).

It does five things, and it never changes what the driver meant:
  1. dates: ISO, spoken "2026 10 08", DD/MM/YYYY (day first), "8 Oct 2026", "Oct 8, 2026" -> YYYY-MM-DD;
     today / aaj and yesterday / kal resolve against the reference day;
  2. numbers: number words next to a time or unit word become digits ("fifteen minutes" -> "15 minutes");
  3. spaced letters: "s o c" -> "SoC", "k m h" -> "kmh";
  4. Hinglish and synonyms: a small lexicon (kab gira -> drop, se pehle -> before, kitna -> how much,
     dikhao -> show) and event synonyms (handover, hand over, override -> takeover);
  5. units: the requested unit system (miles, mph, F, kWh/100 mi) is detected; unknown units are refused.

The original text is kept for display. The normalised text is the one that enters the data channel.
A date-like or unit-like token that survives normalisation unparsed makes ``refusal`` a clarifying
question. The caller must then refuse; it must never default a window silently.
"""
from __future__ import annotations

import datetime as dt
import os
import re
from dataclasses import dataclass, field

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
MONTH_RE = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"

NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
NUMBER_WORD_RE = re.compile(
    r"\b((?:" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r")(?:[\s-]+(?:one|two|three|four|five|six|seven|eight|nine))?)\s+"
    r"(?=(minutes?|mins?|seconds?|secs?|hours?|days?|km|kilomet\w*|miles?|mi|percent|degrees?)\b)",
    re.IGNORECASE)

# Words that name a unit or a quantity we cannot convert: a question with one is refused, not answered in km.
UNSUPPORTED_UNIT_RE = re.compile(
    r"\b(litres?|liters?|gallons?|psi|kelvin|bar(?!\s+(?:chart|graph|plot)s?)|kpa|pounds?|lbs?|ounces?|knots?|feet|ft|inches|yards?|"
    r"kwh/mi|kwh per mile|mpg|mpge)\b|\bK\b", re.IGNORECASE)
# Units we do convert, detected in the question. Negated phrases ("not in miles") are excluded.
IMPERIAL_RE = re.compile(
    r"(?<!not in )(?<!not )(?<!instead of )\b(miles?|mi|mph|per mile)\b"
    r"|(?<!not in )\bkwh/100\s?mi\b|(?<!not in )\bkwh per 100 (?:mi|miles)\b", re.IGNORECASE)
FAHRENHEIT_RE = re.compile(r"(?<!not in )(?<!not )(°\s?f\b|\bfahrenheit\b|\bdegrees? f\b)", re.IGNORECASE)

SPACED_LETTERS = {"soc": "SoC", "kmh": "kmh", "kwh": "kWh", "mph": "mph", "rpm": "rpm", "dtc": "DTC", "km": "km"}

HINGLISH = [
    (r"\bkab\s+gira\b", "drop"), (r"\bgira\b", "drop"), (r"\bgirna\b", "drop"), (r"\bgiraa?\b", "drop"),
    (r"\bse\s+pehle\b", "before"), (r"\bpehle\b", "before"),
    (r"\bkitna\b", "how much"), (r"\bkitni\b", "how much"),
    (r"\bkal\b", "yesterday"), (r"\baaj\b", "today"),
    (r"\bdikhao\b", "show"), (r"\bbatao\b", "tell"),
    (r"\bkyu[nm]?\b", "why"), (r"\bkyon\b", "why"),
    (r"\bpichle\s+do\s+hafte\b", "last two weeks"), (r"\bpichle\s+hafte\b", "last week"),
    (r"\bpichle\s+mahine\b", "last month"), (r"\bpichle\s+din\b", "last day"),
]
SYNONYMS = [
    (r"\bhandover\b", "takeover"), (r"\bhand[\s-]over\b", "takeover"), (r"\boverrides?\b", "takeover"),
]

DAY_FIRST_RE = re.compile(r"(?<![\d.])(\d{1,2})[/.-](\d{1,2})[/.-](\d{4}|\d{2})(?![\d])")
ISO_SPACED_RE = re.compile(r"(?<![\d])(\d{4})[-/ ](\d{1,2})[-/ ](\d{1,2})(?![\d])")
DAY_RANGE_MONTH_RE = re.compile(
    r"\b(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s*(?:[-–—]|to|through|thru|and|se)\s*"
    r"(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + MONTH_RE + r"\.?(?:,?\s+(\d{4}))?\b",
    re.I,
)
MONTH_DAY_RANGE_RE = re.compile(
    r"\b" + MONTH_RE + r"\.?\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s*(?:[-–—]|to|through|thru|and|se)\s*"
    r"(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b",
    re.I,
)
MONTH_DAY_YEAR_RE = re.compile(
    r"\b(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + MONTH_RE + r"\.?(?:,?\s+(\d{4}))?\b",
    re.I,
)
MONTH_FIRST_RE = re.compile(
    r"\b" + MONTH_RE + r"\.?\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b",
    re.I,
)
_UNAMBIG_MONTH_RE = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_ORDINAL_NON_DATE_FOLLOW = (
    r"(?!\s+(?:warning|warnings|alert|alerts|overheat|overheating|takeover|takeovers|"
    r"disengagement|disengagements|trip|trips|event|events|time|times|day|days|"
    r"week|weeks|hour|hours|minute|minutes|fault|faults|error|errors|outage|outages|"
    r"anomaly|anomalies|drop|drops|spike|spikes|charge|drive|gear|battery|cell|pack))"
)
LEFTOVER_DATE_RE = re.compile(
    r"(?<![\d.])\d{1,2}[/.-]\d{1,2}(?:[/.-]\d{2,4})?(?![\d])(?!\s*(?:°\s?[cfCF]\b|[cfCF]\b|%|km\b|km/h\b|mph\b|mi\b|kwh\b|w\b|v\b|a\b|s\b|min|minutes?\b|days?\b|hours?\b))"
    r"|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?" + MONTH_RE + r"\b"
    r"|\bmay\s+(?:the\s+)?\d{1,2}(?:st|nd|rd|th)?\b"
    r"|\b" + _UNAMBIG_MONTH_RE + r"\b"
    r"|\b(?:week\s+\d{1,2}|w\d{1,2}|q[1-4]|quarter\s+[1-4])\b"
    r"|\b(?:on|from|to|between|since|before|after|until|till)\s+(?:the\s+)?\d{1,2}(?:st|nd|rd|th)\b" + _ORDINAL_NON_DATE_FOLLOW,
    re.I,
)
DANGLING_RANGE_RE = re.compile(
    r"\b(?:between|from)\s+\d{4}-\d{2}-\d{2}\s+(?:and|to|through|thru|se)\s*(?:[?.!,;:]|\s)*$"
    r"|\b(?:between|from)\s+\d{4}-\d{2}-\d{2}\s+(?:and|to|through|thru)\s+(?!(?:the\s+)?\d{4}-\d{2}-\d{2}\b)(?:what|when|how|show|give|tell|list|compare|average|mean|why)\b",
    re.I,
)


@dataclass
class Normalised:
    original: str
    text: str
    dates: list = field(default_factory=list)        # ISO days, in order of appearance
    units: dict = field(default_factory=dict)        # {"distance": "mi", "speed": "mph", "temp": "F", "energy": "kWh/100 mi"}
    refusal: str | None = None                       # a clarifying question, when the question cannot be answered safely
    changes: list = field(default_factory=list)      # what was normalised, for the Engineer view


def _iso(y: int, m: int, d: int) -> str | None:
    try:
        return dt.date(y, m, d).isoformat()
    except ValueError:
        return None


def _year_hint(text: str) -> int | None:
    m = re.search(r"\b(20\d{2})\b", text)
    return int(m.group(1)) if m else None


def _number_words(text: str, changes: list) -> str:
    def repl(m):
        words = re.split(r"[\s-]+", m.group(1).lower())
        total = 0
        for w in words:
            total += NUMBER_WORDS[w]
        changes.append(f"number {m.group(1)!r}->{total}")
        return f"{total} "
    return NUMBER_WORD_RE.sub(repl, text)


def _spaced_letters(text: str, changes: list) -> str:
    def repl(m):
        joined = m.group(0).replace(" ", "").lower()
        if joined in SPACED_LETTERS:
            changes.append(f"spaced {m.group(0)!r}->{SPACED_LETTERS[joined]}")
            return SPACED_LETTERS[joined]
        return m.group(0)
    return re.sub(r"\b(?:[A-Za-z] ){1,5}[A-Za-z]\b", repl, text)


def _lexicon(text: str, changes: list) -> str:
    for pat, rep in HINGLISH + SYNONYMS:
        new = re.sub(pat, rep, text, flags=re.IGNORECASE)
        if new != text:
            changes.append(f"{pat}->{rep}")
            text = new
    return text


REL_WINDOW_RE = re.compile(
    r"\b(?:last|past)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:days?|weeks?|months?)\b"
    r"|\b(?:last|past)\s+(?:week|month)\b", re.IGNORECASE)


def _window(m, reference: dt.date, notes: list, stash, unparsed: list) -> str:
    """ISO start and end days of a relative window, resolved by demo/dates.py (the same resolver as the rules)."""
    from demo import dates as demo_dates  # the store's day as the reference; UTC like the store

    phrase = m.group(0)
    ref = dt.datetime(reference.year, reference.month, reference.day, 12, tzinfo=dt.timezone.utc)
    try:
        win = demo_dates.resolve(phrase.lower(), ref, "UTC")
    except demo_dates.DateRefusal:
        unparsed.append(phrase)
        return phrase
    start = win.start.date().isoformat()
    end = max(win.start, win.end - dt.timedelta(microseconds=1)).date().isoformat()
    notes.append(f"window {phrase!r} -> {start} to {end}")
    return stash(start) if start == end else f"{stash(start)} to {stash(end)}"


def _dates(text: str, year_default: int | None, reference: dt.date, notes: list):
    """Replace date spellings with ISO days. Returns (text, isos, unparsed)."""
    unparsed: list[str] = []
    marks: list[str] = []

    def stash(iso: str) -> str:  # a placeholder keeps later passes from re-reading an ISO date
        marks.append(iso)
        return f"@@D{len(marks) - 1}@@"

    def day_first(m):
        d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
        year = int(y) + (2000 if len(y) == 2 else 0)
        iso = _iso(year, mo, d)
        if iso is None:
            unparsed.append(m.group(0))
            return m.group(0)
        notes.append(f"date {m.group(0)!r}->{iso} (day first)")
        return stash(iso)

    def iso_spaced(m):
        iso = _iso(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if iso is None:
            unparsed.append(m.group(0))
            return m.group(0)
        notes.append(f"date {m.group(0)!r}->{iso}")
        return stash(iso)

    def _resolve_month_day(d: int, mon: int, year_group: str | None) -> str | None:
        if year_group:
            return _iso(int(year_group), mon, d)
        if year_default is not None:
            return _iso(year_default, mon, d)
        # No explicit year: use the reference/store year, rolling back one year if after reference.
        iso = _iso(reference.year, mon, d)
        if iso is None:
            return None
        if dt.date.fromisoformat(iso) > reference:
            return _iso(reference.year - 1, mon, d)
        return iso

    def month_range(m, d1_group, d2_group, mon_group, year_group):
        mon = MONTHS[mon_group[:3].lower()]
        iso1 = _resolve_month_day(int(d1_group), mon, year_group)
        iso2 = _resolve_month_day(int(d2_group), mon, year_group)
        if iso1 is None or iso2 is None:
            unparsed.append(m.group(0))
            return m.group(0)
        notes.append(f"date range {m.group(0)!r}->{iso1} to {iso2}")
        return f"{stash(iso1)} to {stash(iso2)}"

    def month_name(m, day_group, mon_group, year_group):
        mon = MONTHS[mon_group[:3].lower()]
        iso = _resolve_month_day(int(day_group), mon, year_group)
        if iso is None:
            unparsed.append(m.group(0))
            return m.group(0)
        notes.append(f"date {m.group(0)!r}->{iso}")
        return stash(iso)

    text = DAY_FIRST_RE.sub(day_first, text)
    text = ISO_SPACED_RE.sub(iso_spaced, text)
    text = DAY_RANGE_MONTH_RE.sub(
        lambda m: month_range(m, m.group(1), m.group(2), m.group(3), m.group(4)), text
    )
    text = MONTH_DAY_RANGE_RE.sub(
        lambda m: month_range(m, m.group(2), m.group(3), m.group(1), m.group(4)), text
    )
    text = MONTH_DAY_YEAR_RE.sub(lambda m: month_name(m, m.group(1), m.group(2), m.group(3)), text)
    text = MONTH_FIRST_RE.sub(lambda m: month_name(m, m.group(2), m.group(1), m.group(3)), text)
    # relative days
    for word, delta in (("today", 0), ("yesterday", -1)):
        if re.search(rf"\b{word}\b", text, re.IGNORECASE):
            iso = (reference + dt.timedelta(days=delta)).isoformat()
            text = re.sub(rf"\b{word}\b", stash(iso), text, flags=re.IGNORECASE)
            notes.append(f"{word}->{iso}")
    # relative windows ("last two weeks", "last week", "last 3 days") resolve against the store's 'now'
    text = REL_WINDOW_RE.sub(lambda m: _window(m, reference, notes, stash, unparsed), text)
    # keep stash markers as plain ISO text, then look for date-like tokens that were not parsed
    text = re.sub(r"@@D(\d+)@@", lambda m: marks[int(m.group(1))], text)
    plain = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", text)
    unparsed.extend(m.group(0) for m in LEFTOVER_DATE_RE.finditer(plain))
    if DANGLING_RANGE_RE.search(text):
        unparsed.append("incomplete date range")
    isos = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text)
    return text, isos, unparsed


def scrub_vins(text: str) -> tuple[str, int]:
    """Replace every VIN-shaped token with its pseudonym (privacy/pseudonym.py, device-keyed HMAC).

    Returns (text, count). The raw VIN never leaves this function: no caller logs or returns it.
    The ISO 3779 pattern (17 characters, no I, O or Q) is the privacy package's; the check digit is
    not tested, so a random 17-character token is also pseudonymised (the safe direction).
    """
    from privacy import keys as _keys
    from privacy import pseudonym as _pseud

    if not _pseud.VIN_RE.search(text or ""):
        return text or "", 0
    key = _keys.load_or_create(os.environ.get("VEHICLEGPT_DEVICE_KEY"))
    count = len(_pseud.VIN_RE.findall(text))
    return _pseud.scrub_text(text, key), count


def normalise(question: str, reference: dt.date | None = None) -> Normalised:
    """Normalise one question. ``reference`` is the store's 'now' day (F0)."""
    reference = reference or dt.date.today()
    changes: list[str] = []
    notes: list[str] = []
    original, vins = scrub_vins(question or "")
    text = " ".join(original.split())
    if vins:
        changes.append(f"pseudonymised {vins} VIN-shaped token(s)")
    from . import spoken_norm as _spoken_norm
    text, sp_changes = _spoken_norm.normalise_spoken_input(text)
    changes.extend(sp_changes)
    text = _number_words(text, changes)
    text = _spaced_letters(text, changes)
    text = _lexicon(text, changes)
    year = _year_hint(text)
    text, isos, unparsed = _dates(text, year, reference, notes)
    changes.extend(notes)

    units: dict = {}
    if IMPERIAL_RE.search(text):
        units["distance"] = "mi"
        units["speed"] = "mph"
        units["energy"] = "kWh/100 mi"
    if FAHRENHEIT_RE.search(text):
        units["temp"] = "F"
    refusal = None
    bad_units = UNSUPPORTED_UNIT_RE.findall(text)
    if bad_units:
        refusal = ("I can only answer in km, km/h, °C, kWh/100 km, miles, mph, °F and kWh/100 mi. "
                   f"I can't convert {bad_units[0]!r}. Which of those do you want?")
    elif unparsed:
        refusal = (f"I couldn't read the dates ({', '.join(sorted(set(unparsed)))}). "
                   "Please write them as YYYY-MM-DD, for example 2026-10-08 to 2026-10-10.")
    elif len(isos) == 2 and isos[0] > isos[1]:
        refusal = (f"The start date ({isos[0]}) is after the end date ({isos[1]}). "
                   f"Please give the range in chronological order, for example {isos[1]} to {isos[0]}.")
    return Normalised(original=original, text=text, dates=isos, units=units, refusal=refusal,
                      changes=changes)


def unit_label(units: dict) -> str:
    """Human label of the requested units, for the answer and the FACTS line."""
    parts = []
    if "distance" in units:
        parts.append("miles")
    if "temp" in units:
        parts.append("°F")
    return ", ".join(parts)


def convert_value(value, metric_unit: str, units: dict):
    """A metric value converted to the requested unit system. Returns (value, display_unit) or None."""
    if metric_unit == "km" and units.get("distance") == "mi":
        return value * 0.621371, "mi"
    if metric_unit == "km/h" and units.get("speed") == "mph":
        return value * 0.621371, "mph"
    if metric_unit == "°C" and units.get("temp") == "F":
        return value * 9 / 5 + 32, "°F"
    if metric_unit == "kWh/100 km" and units.get("energy") == "kWh/100 mi":
        return value * 1.609344, "kWh/100 mi"
    return None


def convert_envelope(env: dict, units: dict):
    """(env_copy, unit_view). unit_view is None when the requested units do not apply to this signal.

    Requested units that apply are converted; the copy keeps the metric envelope for the Engineer view.
    """
    if not units or env.get("unit") is None:
        return env, None
    conv = convert_value(1.0, env["unit"], units)
    if conv is None:
        return env, None
    display = conv[1]
    # Temperatures are affine: values convert with the offset, drops and deltas only with the scale.
    scale = conv[0] - 32 if env["unit"] == "°C" else conv[0]

    def conv_value(x):
        return convert_value(x, env["unit"], units)[0]

    _NON_CONVERT_KEYS = {
        "count", "trips", "trip_count_total", "frame_count", "cadence_s", "window_s",
        "r_squared", "r_squared_pct", "share_pct", "active_count", "confirmed_count",
        "errors", "warnings", "total_down_s", "cusum_count", "threshold_count",
    }
    _DELTA_KEYS = {"drop", "delta", "unexplained", "unexplained_km", "delta_temp_c"}

    def conv_dict(d: dict) -> dict:
        out = {}
        for k, v in d.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in _NON_CONVERT_KEYS:
                if k in _DELTA_KEYS:
                    out[k] = round(v * scale, 2)
                else:
                    out[k] = round(conv_value(v), 2)
            else:
                out[k] = v
        return out

    def conv_rows(value):
        if isinstance(value, list):
            out = []
            for item in value:
                if isinstance(item, list) and len(item) == 2 and isinstance(item[1], (int, float)):
                    out.append([item[0], round(conv_value(item[1]), 2)])
                elif isinstance(item, dict):
                    out.append(conv_dict(item))
                else:
                    out.append(item)
            return out
        if isinstance(value, dict):
            return conv_dict(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return round(conv_value(value), 2)
        return value

    view = {"display": display, "source": env["unit"], "values": conv_rows(env.get("value"))}
    return env, view
