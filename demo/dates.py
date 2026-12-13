"""Resolve relative date phrases into explicit time windows.

resolve(phrase, reference, tz) turns phrasing such as "yesterday" or "last two weeks"
into a half-open window [start, end) of timezone-aware datetimes in tz.

Everything is relative to the reference instant. The wall clock is never read.

Conventions:
- A calendar day runs midnight to midnight in tz. Weeks start on Monday.
- No window extends past the reference. Partial periods ("today", "this morning",
  "since Monday", "on Sunday" when that is today) end at the reference.
- A window that starts after the reference is refused as future.
- "last N hours" is exact elapsed time back from the reference.
- "last N days" / "last N weeks" are rolling: the same local clock time N calendar
  days (7N for weeks) before the reference, up to the reference.
- "last week" is the previous Monday-to-Monday week; "last month" the previous
  calendar month.
- "last night" is 18:00 the previous day to 06:00 today; "this morning" is 00:00 to 12:00.
- An ISO date (YYYY-MM-DD) is taken literally as that calendar day in tz.
- Anything ambiguous or unsupported raises DateRefusal. Nothing is guessed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

__all__ = ["Window", "DateRefusal", "resolve", "extract_calendar_dates", "SUPPORTED_FORMS"]

SUPPORTED_FORMS = (
    "today, yesterday, the day before yesterday, this morning, last night, "
    "last N hours, last hour, last N days, last N weeks, last week, last month, "
    "since Monday (any weekday), since last <weekday>, on <weekday>, last <weekday>, "
    "N days ago, between YYYY-MM-DD and YYYY-MM-DD, YYYY-MM-DD, "
    "or calendar dates such as October 3, 2026 / 3 Oct / between Oct 3 and Oct 7"
)

_WEEKDAY_NAMES = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_WEEKDAYS = {name: i for i, name in enumerate(_WEEKDAY_NAMES)}
_WEEKDAYS.update({name[:3]: i for i, name in enumerate(_WEEKDAY_NAMES)})
_WEEKDAYS.update({"tues": 1, "thur": 3, "thurs": 3})
_WD = "|".join(sorted(_WEEKDAYS, key=len, reverse=True))

_NUMBERS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
_NUM = r"\d+|[a-z]+"
_ISO = r"\d{4}-\d{2}-\d{2}"
_MAX_DAYS = 3660  # about ten years; keeps timedelta arithmetic far from overflow

_ONE_DAY = timedelta(days=1)

_ISO_RX = re.compile(_ISO)
_BETWEEN_RX = re.compile(rf"between ({_ISO}) and ({_ISO})")
_LAST_N_RX = re.compile(rf"(?:last|past) ({_NUM}) (hours?|days?|weeks?)")
_AGO_RX = re.compile(rf"({_NUM}) days? ago")
_SINCE_LAST_WD_RX = re.compile(rf"since last ({_WD})")
_SINCE_WD_RX = re.compile(rf"since ({_WD})")
_ON_WD_RX = re.compile(rf"on ({_WD})")
_LAST_WD_RX = re.compile(rf"last ({_WD})")

_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_MON_ALT = "|".join(sorted(_MONTH_MAP, key=len, reverse=True))
# Month-first ("October 3, 2026", "Oct 3rd", or ASR-glued "October 32026")
# and day-first ("3 Oct 2026", "3rd of October")
_CAL_DATE_RX = re.compile(
    rf"(?P<mf_mon>\b(?:{_MON_ALT}))\s+(?P<mf_num>\d{{1,6}})(?:st|nd|rd|th)?(?:\s*,?\s*(?P<mf_yr>20\d{{2}}))?\b"
    rf"|\b(?P<df_day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<df_mon>{_MON_ALT})(?:\s*,?\s*(?P<df_yr>20\d{{2}}))?\b",
    re.IGNORECASE,
)
_CAL_BETWEEN_RX = re.compile(r"^(?:between|from)\s+(.+?)\s+(?:and|to|through)\s+(.+?)$", re.IGNORECASE)

# Checked before any pattern above matches. Order matters: first match wins.
_REFUSALS = [
    (
        re.compile(r"^(tomorrow|tonight|later today|next .+|in \d+ .+)$"),
        "it refers to a time after the reference or not yet finished",
    ),
    (
        re.compile(
            r"^(recent|recently|lately|a while( ago| back)?|some time ago|a bit ago|"
            r"a moment ago|earlier( today)?|soon|the other day)$"
        ),
        "vague: no fixed window; give a date, a count or a weekday",
    ),
    (
        re.compile(r".*\b(few|couple|several|many|some)\b.*"),
        "vague quantity; give a number",
    ),
    (
        re.compile(r"^last( one)?$"),
        "no referent: 'last' needs a unit or a day name",
    ),
    (
        re.compile(r"^(last|past) day$"),
        "ambiguous: 'yesterday' or 'last 24 hours'",
    ),
    (
        re.compile(r".*\b\w+ weeks? ago$"),
        "ambiguous: a single day or a calendar week; say 'N days ago' or 'last week'",
    ),
    (
        re.compile(r".*\bweekends?\b.*"),
        "ambiguous: which weekend?",
    ),
    (
        re.compile(rf"^({_WD})$"),
        "a bare weekday is ambiguous; say 'on <weekday>' or 'since <weekday>'",
    ),
]


@dataclass(frozen=True)
class Window:
    start: datetime  # inclusive, timezone-aware, in tz
    end: datetime  # exclusive, timezone-aware, in tz, never after the reference
    rule: str  # which rule matched, e.g. "yesterday" or "rolling_days"
    phrase: str  # normalised input


class DateRefusal(ValueError):
    """The phrase is ambiguous or unsupported. `reason` says why."""

    def __init__(self, phrase: str, reason: str):
        super().__init__(f"cannot resolve {phrase!r}: {reason}")
        self.phrase = phrase
        self.reason = reason


def resolve(phrase: str, reference: datetime, tz: str) -> Window:
    """Resolve `phrase` to a window relative to `reference`, in timezone `tz`.

    Raises ValueError for an unknown timezone or a naive reference (caller error),
    and DateRefusal for a phrase that is ambiguous or unsupported.
    """
    zone = _zone(tz)
    if not isinstance(reference, datetime) or reference.utcoffset() is None:
        raise ValueError("reference must be a timezone-aware datetime")
    ref = reference.astimezone(zone)
    if not isinstance(phrase, str):
        raise DateRefusal(repr(phrase), "phrase must be a string")
    text = _normalise(phrase)
    if not text:
        raise DateRefusal(phrase, "empty phrase")
    start, end, rule = _match(text, ref, zone)
    if start > ref:
        raise DateRefusal(text, "the window starts after the reference time (future)")
    return Window(start=start, end=min(end, ref), rule=rule, phrase=text)


# ---------- helpers -----------------------------------------------------------------


def _zone(tz: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz)
    except (ZoneInfoNotFoundError, ValueError, TypeError) as exc:
        raise ValueError(f"unknown timezone: {tz!r}") from exc


def _normalise(phrase: str) -> str:
    text = phrase.replace("’", "'").strip().lower()
    text = re.sub(r"[.?!,]+$", "", text).strip()
    return re.sub(r"\s+", " ", text)


def _midnight(d: date, zone: ZoneInfo) -> datetime:
    return datetime.combine(d, time.min, tzinfo=zone)


def _at(d: date, hour: int, zone: ZoneInfo) -> datetime:
    return datetime.combine(d, time(hour), tzinfo=zone)


def _day(d: date, zone: ZoneInfo) -> tuple[datetime, datetime]:
    return _midnight(d, zone), _midnight(d + _ONE_DAY, zone)


def _hours_back(ref: datetime, n: int, zone: ZoneInfo) -> tuple[datetime, datetime]:
    start = (ref.astimezone(timezone.utc) - timedelta(hours=n)).astimezone(zone)
    return start, ref


def _days_back(ref: datetime, n: int, zone: ZoneInfo) -> tuple[datetime, datetime]:
    start = datetime.combine(ref.date() - timedelta(days=n), ref.time(), tzinfo=zone)
    return start, ref


def _most_recent(today: date, weekday: int, *, inclusive: bool) -> date:
    delta = (today.weekday() - weekday) % 7
    if delta == 0 and not inclusive:
        delta = 7
    return today - timedelta(days=delta)


def _count(token: str, phrase: str) -> int:
    if token.isdigit():
        return int(token)
    if token in _NUMBERS:
        return _NUMBERS[token]
    raise DateRefusal(phrase, f"not a number: {token!r}")


def _iso(token: str, phrase: str) -> date:
    try:
        return date.fromisoformat(token)
    except ValueError as exc:
        raise DateRefusal(phrase, f"not a valid calendar date: {token}") from exc


def _limit(n: int, days_per_unit: int, phrase: str) -> None:
    if n < 0 or n * days_per_unit > _MAX_DAYS:
        raise DateRefusal(phrase, "the range is too large or negative")


def _parse_cal_match(m: re.Match, ref_date: date, phrase: str) -> date:
    if m.group("mf_mon"):
        month = _MONTH_MAP[m.group("mf_mon").lower()]
        num_s = m.group("mf_num")
        yr_s = m.group("mf_yr")
        if yr_s is None and len(num_s) in (5, 6) and num_s[-4:].startswith("20"):
            day = int(num_s[:-4])
            year = int(num_s[-4:])
        else:
            day = int(num_s)
            year = int(yr_s) if yr_s else ref_date.year
    else:
        month = _MONTH_MAP[m.group("df_mon").lower()]
        day = int(m.group("df_day"))
        yr_s = m.group("df_yr")
        year = int(yr_s) if yr_s else ref_date.year
    try:
        d = date(year, month, day)
    except ValueError as exc:
        raise DateRefusal(phrase, f"not a valid calendar date: {m.group(0)}") from exc
    if yr_s is None and not (len(m.group("mf_num") or "") in (5, 6) and (m.group("mf_num") or "")[-4:].startswith("20")):
        if d > ref_date:
            raise DateRefusal(phrase, "the calendar date is after the reference time (future)")
    return d


def extract_calendar_dates(question: str, reference: datetime, tz: str = "UTC") -> list[tuple[date, str]]:
    """Extract natural written/spoken calendar dates (e.g., 'October 3, 2026', '3 Oct') from text."""
    zone = _zone(tz)
    if not isinstance(reference, datetime) or reference.utcoffset() is None:
        raise ValueError("reference must be a timezone-aware datetime")
    ref_date = reference.astimezone(zone).date()
    out: list[tuple[date, str]] = []
    for m in _CAL_DATE_RX.finditer(question or ""):
        d = _parse_cal_match(m, ref_date, m.group(0))
        if d > ref_date:
            raise DateRefusal(m.group(0), "the calendar date starts after the reference time (future)")
        out.append((d, m.group(0)))
    return out


def _match(text: str, ref: datetime, zone: ZoneInfo) -> tuple[datetime, datetime, str]:
    today = ref.date()

    if text == "today":
        return (*_day(today, zone), "today")
    if text == "yesterday":
        return (*_day(today - _ONE_DAY, zone), "yesterday")
    if text == "the day before yesterday":
        return (*_day(today - 2 * _ONE_DAY, zone), "day_before_yesterday")
    if text == "this morning":
        return _midnight(today, zone), _at(today, 12, zone), "this_morning"
    if text == "last night":
        return _at(today - _ONE_DAY, 18, zone), _at(today, 6, zone), "last_night"
    if text in ("last hour", "past hour"):
        start, end = _hours_back(ref, 1, zone)
        return start, end, "rolling_hours"
    if text == "last week":
        monday = today - timedelta(days=today.weekday())
        return _midnight(monday - 7 * _ONE_DAY, zone), _midnight(monday, zone), "last_week"
    if text == "last month":
        first = today.replace(day=1)
        prev_first = (first - _ONE_DAY).replace(day=1)
        return _midnight(prev_first, zone), _midnight(first, zone), "last_month"

    for pattern, reason in _REFUSALS:
        if pattern.search(text):
            raise DateRefusal(text, reason)

    if _ISO_RX.fullmatch(text):
        return (*_day(_iso(text, text), zone), "iso_date")

    if m := _BETWEEN_RX.fullmatch(text):
        first, last = _iso(m.group(1), text), _iso(m.group(2), text)
        if last < first:
            raise DateRefusal(text, "the end date is before the start date")
        return _midnight(first, zone), _midnight(last + _ONE_DAY, zone), "between"

    if m := _LAST_N_RX.fullmatch(text):
        n = _count(m.group(1), text)
        if n < 1:
            raise DateRefusal(text, "the count must be at least 1")
        unit = m.group(2)[0]
        if unit == "h":
            if n > _MAX_DAYS * 24:
                raise DateRefusal(text, "the range is too large")
            start, end = _hours_back(ref, n, zone)
            return start, end, "rolling_hours"
        days = n if unit == "d" else 7 * n
        _limit(days, 1, text)
        start, end = _days_back(ref, days, zone)
        return start, end, "rolling_days"

    if m := _AGO_RX.fullmatch(text):
        n = _count(m.group(1), text)
        _limit(n, 1, text)
        return (*_day(today - timedelta(days=n), zone), "days_ago")

    if m := _SINCE_LAST_WD_RX.fullmatch(text):
        target = _most_recent(today, _WEEKDAYS[m.group(1)], inclusive=False)
        return _midnight(target, zone), ref, "since_last_weekday"

    if m := _SINCE_WD_RX.fullmatch(text):
        wd = _WEEKDAYS[m.group(1)]
        if wd == today.weekday():
            name = _WEEKDAY_NAMES[wd].capitalize()
            raise DateRefusal(
                text,
                f"ambiguous: today is {name}; say 'today' or 'since last {name}'",
            )
        target = _most_recent(today, wd, inclusive=True)
        return _midnight(target, zone), ref, "since_weekday"

    if m := _ON_WD_RX.fullmatch(text):
        target = _most_recent(today, _WEEKDAYS[m.group(1)], inclusive=True)
        return (*_day(target, zone), "weekday_on")

    if m := _LAST_WD_RX.fullmatch(text):
        target = _most_recent(today, _WEEKDAYS[m.group(1)], inclusive=False)
        return (*_day(target, zone), "last_weekday")

    if m := _CAL_DATE_RX.fullmatch(text):
        d = _parse_cal_match(m, today, text)
        return (*_day(d, zone), "calendar_date")

    if m := _CAL_BETWEEN_RX.fullmatch(text):
        m1 = _CAL_DATE_RX.fullmatch(m.group(1).strip())
        m2 = _CAL_DATE_RX.fullmatch(m.group(2).strip())
        if m1 and m2:
            d1 = _parse_cal_match(m1, today, text)
            d2 = _parse_cal_match(m2, today, text)
            if d2 < d1:
                raise DateRefusal(text, "the end date is before the start date")
            return _midnight(d1, zone), _midnight(d2 + _ONE_DAY, zone), "calendar_between"

    raise DateRefusal(text, f"unsupported phrase; supported forms: {SUPPORTED_FORMS}")
