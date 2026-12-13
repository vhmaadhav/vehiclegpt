"""Fast (<2 ms) rule-based spoken-form INPUT normaliser (Phase A3 / Voice #2).

Converts ASR transcripts and spoken-style typed queries (English + Hindi number words,
spoken dates, spoken automotive units, and spelled-out acronyms like B M S / D T C / E C U /
C A N / V I N / Q N X / S O C / A D A S) into clean canonical text BEFORE `normalise.py`.

Pure Python stdlib, zero external dependencies, deterministic.
"""
from __future__ import annotations

import re

# Spelled-out automotive / telemetry acronyms -> canonical tokens
_SPELLED_CODES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bB[\s.-]+M[\s.-]+S\b", re.I), "BMS"),
    (re.compile(r"\bD[\s.-]+T[\s.-]+C[\s.-]*s\b", re.I), "DTCs"),
    (re.compile(r"\bD[\s.-]+T[\s.-]+C\b", re.I), "DTC"),
    (re.compile(r"\bQ[\s.-]+N[\s.-]+X\b", re.I), "QNX"),
    (re.compile(r"\bE[\s.-]+C[\s.-]+U\b", re.I), "ECU"),
    (re.compile(r"\bC[\s.-]+A[\s.-]+N[\s.-]+F[\s.-]+D\b", re.I), "CAN-FD"),
    (re.compile(r"\bC[\s.-]+A[\s.-]+N\b", re.I), "CAN"),
    (re.compile(r"\bV[\s.-]+I[\s.-]+N\b", re.I), "VIN"),
    (re.compile(r"\bS[\s.-]+O[\s.-]+C\b", re.I), "SoC"),
    (re.compile(r"\bD[\s.-]+T[\s.-]+E\b", re.I), "DTE"),
    (re.compile(r"\bA[\s.-]+D[\s.-]+A[\s.-]+S\b", re.I), "ADAS"),
    (re.compile(r"\bU[\s.-]+D[\s.-]+S\b", re.I), "UDS"),
    (re.compile(r"\bO[\s.-]+B[\s.-]+D(?:\s+(?:two|2|ii))?\b", re.I), "OBD"),
    (re.compile(r"\bV[\s.-]+H[\s.-]+A[\s.-]+L\b", re.I), "VHAL"),
    (re.compile(r"\bH[\s.-]+V[\s.-]+A[\s.-]+C\b", re.I), "HVAC"),
    (re.compile(r"\bE[\s.-]+V\b", re.I), "EV"),
    (re.compile(r"\bA[\s.-]+E[\s.-]+B\b", re.I), "AEB"),
)

# Spoken units -> canonical unit strings
_SPOKEN_UNITS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bkilowatt[\s-]+hours?\s+per\s+(?:one\s+)?(?:hundred|100)\s+kilomet(?:er|re)s?\b", re.I), "kWh/100 km"),
    (re.compile(r"\bwatt[\s-]+hours?\s+per\s+kilomet(?:er|re)\b", re.I), "Wh/km"),
    (re.compile(r"\bkilomet(?:er|re)s?\s+per\s+hour\b", re.I), "km/h"),
    (re.compile(r"\bkilowatt[\s-]+hours?\b", re.I), "kWh"),
    (re.compile(r"\bdegrees?\s+celsius\b", re.I), "°C"),
    (re.compile(r"\b(\d+(?:\.\d+)?)\s+percent\b", re.I), r"\1%"),
)

# English ordinals and cardinals (1..31) for spoken dates and time windows
_EN_NUM_WORDS: dict[str, int] = {
    "zero": 0, "one": 1, "first": 1, "two": 2, "second": 2, "three": 3, "third": 3,
    "four": 4, "fourth": 4, "five": 5, "fifth": 5, "six": 6, "sixth": 6,
    "seven": 7, "seventh": 7, "eight": 8, "eighth": 8, "nine": 9, "ninth": 9,
    "ten": 10, "tenth": 10, "eleven": 11, "eleventh": 11, "twelve": 12, "twelfth": 12,
    "thirteen": 13, "thirteenth": 13, "fourteen": 14, "fourteenth": 14,
    "fifteen": 15, "fifteenth": 15, "sixteen": 16, "sixteenth": 16,
    "seventeen": 17, "seventeenth": 17, "eighteen": 18, "eighteenth": 18,
    "nineteen": 19, "nineteenth": 19, "twenty": 20, "twentieth": 20,
    "twenty-one": 21, "twenty one": 21, "twenty-first": 21, "twenty first": 21,
    "twenty-two": 22, "twenty two": 22, "twenty-second": 22, "twenty second": 22,
    "twenty-three": 23, "twenty three": 23, "twenty-third": 23, "twenty third": 23,
    "twenty-four": 24, "twenty four": 24, "twenty-fourth": 24, "twenty fourth": 24,
    "twenty-five": 25, "twenty five": 25, "twenty-fifth": 25, "twenty fifth": 25,
    "twenty-six": 26, "twenty six": 26, "twenty-sixth": 26, "twenty sixth": 26,
    "twenty-seven": 27, "twenty seven": 27, "twenty-seventh": 27, "twenty seventh": 27,
    "twenty-eight": 28, "twenty eight": 28, "twenty-eighth": 28, "twenty eighth": 28,
    "twenty-nine": 29, "twenty nine": 29, "twenty-ninth": 29, "twenty ninth": 29,
    "thirty": 30, "thirtieth": 30, "thirty-one": 31, "thirty one": 31,
    "thirty-first": 31, "thirty first": 31,
}

# Romanised Hindi number words (for typed Hinglish and spoken Hindi numbers)
_HI_NUM_WORDS: dict[str, int] = {
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5,
    "chhe": 6, "cheh": 6, "saat": 7, "sat": 7, "aath": 8, "ath": 8, "nau": 9,
    "das": 10, "gyarah": 11, "barah": 12, "terah": 13, "chaudah": 14,
    "pandrah": 15, "solah": 16, "satrah": 17, "atharah": 18, "unnis": 19,
    "bees": 20, "pachis": 25, "tees": 30, "pachas": 50, "sau": 100,
}

_MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|november|december|"
    "jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
)
_EN_ALT = "|".join(sorted(_EN_NUM_WORDS, key=len, reverse=True))
_HI_ALT = "|".join(sorted(_HI_NUM_WORDS, key=len, reverse=True))

# Spoken years: "twenty twenty six" / "two thousand twenty six" / "20 26" -> "2026"
_SPOKEN_YEAR_RX = re.compile(
    r"\b(?:twenty[\s-]+twenty[\s-]+(?P<y1>one|two|three|four|five|six|seven|eight|nine|\d)"
    r"|two\s+thousand(?:\s+and)?\s+twenty[\s-]+(?P<y2>one|two|three|four|five|six|seven|eight|nine|\d))\b",
    re.I,
)
_YR_DIGIT = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}

# Spoken English date patterns:
# 1. "thirteen to seventeen October" / "the fourteenth to the nineteenth of October"
_SPOKEN_RANGE_OF_MONTH_RX = re.compile(
    rf"\b(?:the\s+)?(?P<d1>{_EN_ALT})\s+(?:to|through|until|-)\s+(?:the\s+)?(?P<d2>{_EN_ALT})\s+(?:of\s+)?(?P<mon>{_MONTHS})\b",
    re.I,
)
# 2. "October five" / "October the eighth"
_SPOKEN_MONTH_DAY_RX = re.compile(
    rf"\b(?P<mon>{_MONTHS})\s+(?:the\s+)?(?P<d>{_EN_ALT})\b",
    re.I,
)
# 3. "twelfth of October" / "fifth October"
_SPOKEN_DAY_OF_MONTH_RX = re.compile(
    rf"\b(?:the\s+)?(?P<d>{_EN_ALT})\s+(?:of\s+)?(?P<mon>{_MONTHS})\b",
    re.I,
)
# 4. Spoken English number before time/duration units ("last two weeks", "fifteen minutes", "five days")
_EN_UNIT_NUM_RX = re.compile(
    rf"\b(?P<n>{_EN_ALT})\s+(?P<u>days?|weeks?|hours?|minutes?|mins?|seconds?|secs?|km|kilomet(?:er|re)s?)\b",
    re.I,
)
# 5. Hindi number word before time/date units ("saat din", "pandrah minute", "das october")
_HI_UNIT_NUM_RX = re.compile(
    rf"\b(?P<n>{_HI_ALT})\s+(?P<u>din(?:on)?|hafte|hafto|minute?s?|mins?|second?s?|ghante|{_MONTHS})\b",
    re.I,
)


def _en_int(tok: str) -> int:
    return _EN_NUM_WORDS[tok.lower().strip()]


def _hi_int(tok: str) -> int:
    return _HI_NUM_WORDS[tok.lower().strip()]


def normalise_spoken_input(text: str) -> tuple[str, list[str]]:
    """Normalise spoken English/Hindi input text to canonical form before `normalise.py`.

    Returns `(normalised_text, list_of_change_tags)`. Runs in <2 ms on Pi 5.
    """
    s = (text or "").strip()
    if not s:
        return "", []

    changes: list[str] = []

    # 1. Spelled-out codes (B M S -> BMS, D T C -> DTC, etc.)
    for pat, repl in _SPELLED_CODES:
        s2 = pat.sub(repl, s)
        if s2 != s:
            changes.append(f"code:{repl}")
            s = s2

    # 2. Spoken years ("twenty twenty six" -> "2026")
    def _yr_sub(m: re.Match) -> str:
        tok = (m.group("y1") or m.group("y2") or "").lower()
        d = int(tok) if tok.isdigit() else _YR_DIGIT.get(tok, 6)
        return str(2020 + d)

    s2 = _SPOKEN_YEAR_RX.sub(_yr_sub, s)
    if s2 != s:
        changes.append("spoken_year")
        s = s2

    # 3. Spoken date ranges ("thirteen to seventeen October" -> "13-17 October")
    s2 = _SPOKEN_RANGE_OF_MONTH_RX.sub(
        lambda m: f"{_en_int(m.group('d1'))}-{_en_int(m.group('d2'))} {m.group('mon')}",
        s,
    )
    if s2 != s:
        changes.append("spoken_date_range")
        s = s2

    # 4. Spoken Month + Day ("October five" -> "October 5")
    s2 = _SPOKEN_MONTH_DAY_RX.sub(lambda m: f"{m.group('mon')} {_en_int(m.group('d'))}", s)
    if s2 != s:
        changes.append("spoken_month_day")
        s = s2

    # 5. Spoken Day of Month ("twelfth of October" -> "12 October")
    s2 = _SPOKEN_DAY_OF_MONTH_RX.sub(lambda m: f"{_en_int(m.group('d'))} {m.group('mon')}", s)
    if s2 != s:
        changes.append("spoken_day_month")
        s = s2

    # 6. Spoken English number + unit ("fifteen minutes" -> "15 minutes", "two weeks" -> "2 weeks")
    s2 = _EN_UNIT_NUM_RX.sub(lambda m: f"{_en_int(m.group('n'))} {m.group('u')}", s)
    if s2 != s:
        changes.append("spoken_en_num")
        s = s2

    # 7. Hindi number words before time/date units ("saat din" -> "7 din", "das october" -> "10 october")
    s2 = _HI_UNIT_NUM_RX.sub(lambda m: f"{_hi_int(m.group('n'))} {m.group('u')}", s)
    if s2 != s:
        changes.append("spoken_hi_num")
        s = s2

    # 8. Spoken units ("kilowatt hours per hundred kilometers" -> "kWh/100 km")
    for pat, repl in _SPOKEN_UNITS:
        s2 = pat.sub(repl, s)
        if s2 != s:
            changes.append("spoken_unit")
            s = s2

    s = re.sub(r"\s{2,}", " ", s).strip()
    return s, changes
