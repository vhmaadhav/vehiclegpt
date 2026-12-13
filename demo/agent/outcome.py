"""CLARIFY or ABSTAIN instead of a value (docs/r2/ABSTAIN_TOOLS.md). No text holds a value."""

import datetime as dt
from dataclasses import dataclass
from typing import Literal

from privacy import pseudonym

DaySpan = tuple[dt.date, dt.date]  # inclusive first and last logged day
ABSTAIN_LINES = (
    "ABSTAIN outside_retention",
    "ABSTAIN unsupported_signal",
    "ABSTAIN unsupported_unit",
    "CLARIFY date_window",
    "CLARIFY minutes_before",
    "CLARIFY signal_ambiguous",
)
ASK_DATES = "Which dates should I use?"
OUTSIDE = "Your dates are not all inside the logged period."


@dataclass(frozen=True, slots=True)
class Clarify:
    ask: Literal["dates", "unit", "minutes", "signal"]
    text: str
    kind: Literal["clarify"] = "clarify"


@dataclass(frozen=True, slots=True)
class Abstain:
    why: Literal["no_rows", "not_recorded"]
    text: str
    kind: Literal["abstain"] = "abstain"


NonAnswer = Clarify | Abstain


def vin_check(question: str) -> Abstain | None:
    """A VIN-shaped token names a vehicle this store does not hold."""
    vin = "The question names a vehicle identification number."
    text = f"{vin} This assistant answers only for the selected vehicle."
    return Abstain("not_recorded", text) if pseudonym.VIN_RE.search(question) else None


def precheck(args: dict[str, object], label: str, span: DaySpan | None) -> NonAnswer | None:
    """Before any SQL: the store must hold data and the days asked for must lie inside it."""
    if span is None:
        return Abstain("not_recorded", f"No recorded data for {label}.")
    raw = [args[k] for k in ("start_day", "end_day", "day") if args.get(k) is not None]
    try:
        days = [dt.date.fromisoformat(r) for r in raw if isinstance(r, str)]
    except ValueError:
        return None  # an unreadable day is the tool's to reject
    if len(days) < len(raw) or not days or span[0] <= min(days) and max(days) <= span[1]:
        return None
    covers = f"{label} records cover {span[0]} to {span[1]}."
    asked = f"The dates asked for, {min(days)} to {max(days)}, are not all inside that period."
    return Clarify("dates", f"{covers} {asked} {ASK_DATES}")


def from_envelope(env: dict[str, object]) -> NonAnswer | None:
    """After a tool ran: None when its answer may be shown. An unknown status abstains."""
    status, text = env.get("status"), str(env.get("message") or "")
    if status in ("ok", "partial_coverage"):
        return None
    if status == "outside_retention":
        return Clarify("dates", f"{text or OUTSIDE} {ASK_DATES}")
    if status in ("signal_unavailable", "unsupported", "ambiguous"):
        not_recorded = "I can't answer that for this vehicle from its logged data."
        return Abstain("not_recorded", text or not_recorded)
    no_rows = "There are no logged rows for that question and window, so I can't give a value."
    return Abstain("no_rows", text or no_rows)


def from_line(line: str, span: DaySpan | None) -> NonAnswer:
    """The non-answer for one of the six ``ABSTAIN_LINES``."""
    logged = f" The logged period is {span[0]} to {span[1]}." if span else ""
    match line:
        case "ABSTAIN outside_retention":
            return Clarify("dates", f"{OUTSIDE}{logged} {ASK_DATES}")
        case "ABSTAIN unsupported_signal":
            text = "This vehicle does not record that signal, so I can't answer it."
            return Abstain("not_recorded", text)
        case "ABSTAIN unsupported_unit":
            units = "km, km/h, °C, kWh/100 km, miles, mph, °F and kWh/100 mi"
            return Clarify("unit", f"I can only answer in {units}. Which of those do you want?")
        case "CLARIFY date_window":
            return Clarify("dates", f"{ASK_DATES}{logged}")
        case "CLARIFY minutes_before":
            return Clarify("minutes", "How many minutes before the event should I look?")
        case "CLARIFY signal_ambiguous":
            return Clarify("signal", "Which signal do you mean?")
        case _:
            raise ValueError(line)
