"""Non-answers (demo/agent/outcome.py) and how AgentLoop gives them; every text is pinned."""

import datetime as dt
import hashlib
import re
import unittest

from demo.agent import fast_call as fc
from demo.agent import loop as loop_mod
from demo.agent import outcome as oc
from demo.tests import helpers

SPAN = (dt.date(2026, 10, 1), dt.date(2026, 10, 21))
LOGGED = " The logged period is 2026-10-01 to 2026-10-21."
ASK = "Which dates should I use?"
UNITS = "km, km/h, °C, kWh/100 km, miles, mph, °F and kWh/100 mi"
VIN = "The question names a vehicle identification number."
VIN_TEXT = f"{VIN} This assistant answers only for the selected vehicle."
NO_SIGNAL = "This vehicle does not record that signal, so I can't answer it."
UNIT_TEXT = f"I can only answer in {UNITS}. Which of those do you want?"
MINUTES = "How many minutes before the event should I look?"
NUMBER = re.compile(r"\d+\.\d+|\d+\s?(?:%|km|°C|kWh)")
# origin/main's fast CALL grammar and candidates: abstain_lines=False must leave them byte-identical
MAIN_SHAS = (
    "fe2b66c0471ec0b4d65984cfc3f670625df9ff70331fefae532bf22951125f49",
    "7c485bbdd724c3cc93f99227ce1f5dbbecce12c2bd5124a56e5081467aa55d62",
)
LINES: dict[str, oc.NonAnswer] = {  # the six v4 lines, in grammar order
    "ABSTAIN outside_retention": oc.Clarify("dates", f"{oc.OUTSIDE}{LOGGED} {ASK}"),
    "ABSTAIN unsupported_signal": oc.Abstain("not_recorded", NO_SIGNAL),
    "ABSTAIN unsupported_unit": oc.Clarify("unit", UNIT_TEXT),
    "CLARIFY date_window": oc.Clarify("dates", ASK + LOGGED),
    "CLARIFY minutes_before": oc.Clarify("minutes", MINUTES),
    "CLARIFY signal_ambiguous": oc.Clarify("signal", "Which signal do you mean?"),
}
REASONS = ("OUT_OF_RANGE", "SCOPE_MISMATCH", "UNSUPPORTED_UNIT", "OUT_OF_RANGE") + (
    "model_clarify",
) * 2


class _Fake:
    def __init__(self, *replies: str) -> None:
        self.replies: list[str] = list(replies)

    def call_fast(self, _messages: object, _grammar: str, _max_tokens: int, **_kw: object) -> str:
        return self.replies.pop(0)


class _Runner:
    def __init__(
        self, span: oc.DaySpan | None = SPAN, env: dict[str, object] | None = None
    ) -> None:
        self.span: oc.DaySpan | None = span
        self.env: dict[str, object] = env or {"status": "no_data_in_window"}
        self.runs: list[str] = []

    def __call__(self, tool: str, args: dict[str, object]) -> dict[str, object]:
        self.runs.append(tool)
        return self.env

    def coverage(self) -> tuple[str, oc.DaySpan | None]:
        return "Synthetic", self.span


def _ask(
    question: str, *replies: str, run: loop_mod.ToolRunner | None = None, abstain: bool = True
):
    loop = loop_mod.AgentLoop(
        model=_Fake(*replies),
        run_tool=run or _Runner(),
        reference_day=dt.date(2026, 10, 21),
        now_iso="2026-10-21T12:00",
        fast_call=True,
        abstain_lines=abstain,
    )
    return loop.ask(question)


class TextTests(unittest.TestCase):
    def test_v4_lines(self) -> None:
        assert tuple(LINES) == oc.ABSTAIN_LINES
        assert oc.OUTSIDE == "Your dates are not all inside the logged period."
        for line, non in LINES.items():
            assert oc.from_line(line, SPAN) == non, line
        assert oc.from_line("CLARIFY date_window", None) == oc.Clarify("dates", ASK)

    def test_preconditions(self) -> None:
        vin = oc.vin_check("VIN 1HGCM82633A004352 lost range")
        assert vin == oc.Abstain("not_recorded", VIN_TEXT)
        assert oc.vin_check("range on 2026-10-05") is None
        no_data = oc.Abstain("not_recorded", "No recorded data for Nothing.")
        assert oc.precheck({}, "Nothing", None) == no_data
        late = oc.precheck({"start_day": "2026-09-28", "end_day": "2026-10-03"}, "Synthetic", SPAN)
        covers = "Synthetic records cover 2026-10-01 to 2026-10-21."
        asked = "The dates asked for, 2026-09-28 to 2026-10-03, are not all inside that period."
        assert late == oc.Clarify("dates", f"{covers} {asked} {ASK}")
        inside: list[dict[str, object]] = [{"day": "2026-10-21"}, {"event_type": "X"}, {"day": "x"}]
        for args in inside:
            assert oc.precheck(args, "S", SPAN) is None

    def test_envelopes(self) -> None:
        assert oc.from_envelope({"status": "ok"}) is None
        assert oc.from_envelope({"status": "partial_coverage"}) is None
        no_rows = "There are no logged rows for that question and window, so I can't give a value."
        assert oc.from_envelope({"status": "made_up"}) == oc.Abstain("no_rows", no_rows)
        given = oc.from_envelope({"status": "no_data_in_window", "message": "None."})
        assert given == oc.Abstain("no_rows", "None.")
        not_recorded = "I can't answer that for this vehicle from its logged data."
        assert oc.from_envelope({"status": "ambiguous"}) == oc.Abstain("not_recorded", not_recorded)
        late = oc.from_envelope({"status": "outside_retention", "message": "Out."})
        assert late == oc.Clarify("dates", f"Out. {ASK}")
        bare = oc.Clarify("dates", f"{oc.OUTSIDE} {ASK}")
        assert oc.from_envelope({"status": "outside_retention"}) == bare

    def test_grammar_without_abstain_lines_is_main_and_with_them_adds_six(self) -> None:
        main = (fc.build_fast_gbnf(), "".join(fc.valid_fast_calls(None)))
        assert tuple(hashlib.sha256(text.encode()).hexdigest() for text in main) == MAIN_SHAS
        assert fc.build_fast_gbnf(abstain=True).splitlines()[0].endswith(" | abstain-call")
        assert fc.valid_fast_calls(None, abstain=True)[-6:] == oc.ABSTAIN_LINES


class LoopTests(unittest.TestCase):
    def test_model_lines_are_final_and_run_no_tool(self) -> None:
        for (line, non), reason in zip(LINES.items(), REASONS, strict=True):
            run = _Runner()
            res = _ask("Odd things on 2026-10-05.", line, run=run)
            assert (res.path, res.reason, res.non_answer, run.runs) == (non.kind, reason, non, [])
        res = _ask(
            "Tell me a joke.", "CLARIFY signal_ambiguous"
        )  # no window: still the model's line
        assert res.answer == "Which signal do you mean?"

    def test_without_abstain_lines_a_model_line_is_not_a_call(self) -> None:
        res = _ask("On 2026-10-05 what happened?", *[oc.ABSTAIN_LINES[1]] * 2, abstain=False)
        assert (res.path, res.non_answer) == ("refused", None)

    def test_refusals_carry_a_clarify(self) -> None:
        # No window in the question: the certified L2 asks for the dates (CLARIFY date_window), a clarify path.
        res = _ask("How hot is the pack?", "signal_daily_mean battery_temp_c", "list_dtcs")
        assert (res.path, res.non_answer) == ("clarify", oc.Clarify("dates", res.answer))
        res = _ask("What was my speed in knots on 2026-10-05?")
        assert (res.path, res.non_answer) == ("refused", oc.Clarify("unit", res.answer))

    def test_preconditions_and_envelopes_in_the_loop(self) -> None:
        call = "signal_daily_mean battery_temp_c"
        res = _ask("VIN 1HGCM82633A004352 lost range on 2026-10-05, why?")
        assert (res.path, res.reason, res.answer) == ("abstain", "SCOPE_MISMATCH", VIN_TEXT)
        run = _Runner()
        res = _ask("Battery temperature from 2026-11-01 to 2026-11-09?", call, run=run)
        assert (res.path, res.reason, run.runs) == ("clarify", "OUT_OF_RANGE", [])
        res = _ask("Battery temp on 2026-10-05?", call, run=_Runner(None))
        assert (res.path, res.answer) == ("abstain", "No recorded data for Synthetic.")
        run = _Runner(env={"status": "no_data_in_window", "message": "No rows."})
        res = _ask("Battery temp on 2026-10-05?", call, run=run)
        assert (res.path, res.reason, res.answer) == ("abstain", "NO_ROWS", "No rows.")
        assert run.runs == ["signal_daily_mean"]


# The NHTSA date trap: owner narratives whose dates lie after the store's last logged day.
NARRATIVES = [
    (
        "On November 9, 2026 the battery warning came on. Temperature?",
        "signal_daily_mean battery_temp_c",
    ),
    ("On 12/11/2026 I noticed the range first. Daily range?", "signal_daily_mean range_km"),
    ("Between October 3 and November 9, 2026 the range fell.", "signal_daily_mean range_km"),
    ("Dec 1, 2026: the 12V battery died. Did the charge fall?", "largest_daily_drop soc_pct"),
    ("On 9 November 2026 the ADAS disengaged twice.", "find_events ADAS_DISENGAGE"),
    ("My mechanic says the crash was 15 November 2026. Codes?", "list_dtcs"),
    ("Since the update on 2026-11-02 the range looks wrong.", "compare_modes range_km"),
]


class StoreTests(unittest.TestCase):
    def test_store_coverage_answers_and_the_date_trap(self) -> None:
        run = loop_mod.default_run_tool(helpers.demo_db(), "synthetic")
        self.addCleanup(helpers.cleanup)
        assert run.coverage() == ("Synthetic fleet (21 days)", SPAN)
        res = _ask(
            "Battery temperature on 2026-10-05?", "signal_daily_mean battery_temp_c", run=run
        )
        assert (res.path, "°C" in res.answer) == ("model", True)
        for abstain in (False, True):
            for text, reply in NARRATIVES:
                res = _ask(text, reply, reply, run=run, abstain=abstain)
                assert res.path in ("clarify", "abstain", "refused"), (text, res.answer)
                assert not NUMBER.search(re.sub(r"\d{4}-\d{2}-\d{2}", "", res.answer)), res.answer
