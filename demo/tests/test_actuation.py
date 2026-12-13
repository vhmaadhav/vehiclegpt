"""Read-vs-write contract (demo/agent/actuation.py): guardrails, two-step confirmation, timeout,
mismatched echo, state change between proposal and confirmation, dry-run default, rate limits,
audit-trail integrity, replay, and the CAR-bench citation check."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from demo.agent import actuation as A
from demo.agent.actuation import (ACTIONS, ActionRequest, Actuation, AuditEvent, AuditTrail, DryRunExecutor,
                                  Outcome, Proposal, VehicleState)

ROOT = Path(__file__).resolve().parents[2]
EPISODES = ROOT / "results" / "v4_prod" / "carbench_external_episodes.jsonl"
PARKED = VehicleState(speed_kmh=0.0, gear="P")
MOVING = VehicleState(speed_kmh=42.0, gear="D")


class FakeClock:
    def __init__(self, t: float = 1_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s


class RecordingLive:
    """Test double for a live executor. The repository ships no live executor."""
    def __init__(self, fail: bool = False):
        self.sent: list = []
        self.fail = fail

    def apply(self, request):
        if self.fail:
            raise OSError("bus unavailable")
        self.sent.append(request)
        return "sent"


def _ctl(state=PARKED, clock=None, **kw):
    holder = {"state": state}
    clock = clock or FakeClock()
    ctl = Actuation(state_provider=lambda: holder["state"], clock=clock, **kw)
    ctl._holder = holder
    ctl._clock = clock
    return ctl


def _fan(level=3):
    return ActionRequest.of("set_fan_speed", level=level)


class GuardrailTests(unittest.TestCase):
    def test_in_range_enum_and_bool_values_pass(self):
        self.assertEqual(A.violations(_fan(3), None), [])
        self.assertEqual(A.violations(ActionRequest.of("set_climate_temperature", zone="passenger", celsius=22.5), None), [])
        self.assertEqual(A.violations(ActionRequest.of("set_air_conditioning", on=True), None), [])

    def test_out_of_range_values_are_blocked(self):
        self.assertEqual(A.violations(_fan(6), None), ["level_out_of_range"])
        self.assertEqual(A.violations(ActionRequest.of("set_climate_temperature", zone="all", celsius=35.0), None),
                         ["celsius_out_of_range"])
        self.assertEqual(A.violations(ActionRequest.of("set_sunshade", position_pct=-1.0), None),
                         ["position_pct_out_of_range"])

    def test_wrong_types_and_non_finite_numbers_are_blocked(self):
        self.assertEqual(A.violations(_fan(True), None), ["level_not_int"])          # bool is not an int here
        self.assertEqual(A.violations(ActionRequest.of("set_sunshade", position_pct=float("nan")), None),
                         ["position_pct_not_finite"])
        self.assertEqual(A.violations(ActionRequest.of("set_air_conditioning", on=1), None), ["on_not_bool"])

    def test_enum_choices_are_enforced(self):
        self.assertEqual(A.violations(ActionRequest.of("set_window", window="roof", position_pct=10.0), None),
                         ["window_not_in_choices"])

    def test_missing_and_extra_parameters_are_blocked(self):
        self.assertEqual(A.violations(ActionRequest.of("set_fan_speed"), None), ["missing_param:level"])
        self.assertEqual(A.violations(ActionRequest.of("set_fan_speed", level=2, colour="red"), None),
                         ["extra_param:colour"])

    def test_unknown_action_is_blocked(self):
        self.assertEqual(A.violations(ActionRequest.of("open_trunk"), PARKED), ["unknown_action"])

    def test_text_parameters_reject_control_characters_and_empty_values(self):
        self.assertEqual(A.violations(ActionRequest.of("set_navigation_destination", destination="Rome\n"), PARKED),
                         ["destination_unsafe_characters"])
        self.assertEqual(A.violations(ActionRequest.of("set_navigation_destination", destination="  "), PARKED),
                         ["destination_empty"])
        self.assertEqual(A.violations(ActionRequest.of("set_navigation_destination", destination="x" * 81), PARKED),
                         ["destination_too_long"])

    def test_parked_precondition_for_navigation_and_sunroof(self):
        req = ActionRequest.of("set_navigation_destination", destination="Stuttgart")
        self.assertEqual(A.violations(req, MOVING), ["vehicle_moving"])
        self.assertEqual(A.violations(req, VehicleState(speed_kmh=0.0, gear="D")), ["not_in_park"])
        self.assertEqual(A.violations(req, VehicleState(speed_kmh=None)), ["state_unknown"])
        self.assertEqual(A.violations(req, None), ["state_unknown"])
        self.assertEqual(A.violations(req, VehicleState(speed_kmh=0.0, gear=None)), [])

    def test_actions_without_a_precondition_allow_motion(self):
        self.assertEqual(A.violations(_fan(1), MOVING), [])
        self.assertEqual(A.violations(ActionRequest.of("set_high_beams", on=True), None), [])

    def test_canonical_text_and_echo(self):
        self.assertEqual(A.echo_for(_fan(3)), "confirm set_fan_speed level=3")
        self.assertEqual(A.echo_for(ActionRequest.of("set_air_conditioning", on=True)),
                         "confirm set_air_conditioning on=on")


class TwoStepConfirmationTests(unittest.TestCase):
    def test_propose_then_confirm_runs_the_dry_run_executor_once(self):
        ctl = _ctl()
        prop = ctl.propose(_fan(3))
        self.assertIsInstance(prop, Proposal)
        self.assertEqual(prop.echo, "confirm set_fan_speed level=3")
        self.assertIn(prop.echo, prop.prompt)
        out = ctl.confirm(prop.id, prop.echo)
        self.assertEqual(out.status, "dry_run_recorded")
        self.assertEqual(ctl._exec.recorded, ["set_fan_speed level=3"])
        self.assertIn("not sent", out.detail)

    def test_nothing_runs_on_proposal_alone(self):
        ctl = _ctl()
        ctl.propose(_fan(3))
        self.assertEqual(ctl._exec.recorded, [])

    def test_echo_is_matched_case_and_whitespace_insensitively(self):
        ctl = _ctl()
        prop = ctl.propose(_fan(3))
        self.assertEqual(ctl.confirm(prop.id, "  CONFIRM   set_fan_speed   LEVEL=3 ").status, "dry_run_recorded")

    def test_reject_cancels_and_a_later_confirm_is_expired(self):
        ctl = _ctl()
        prop = ctl.propose(_fan(3))
        self.assertEqual(ctl.reject(prop.id).status, "rejected")
        self.assertEqual(ctl.confirm(prop.id, prop.echo).status, "expired")
        self.assertEqual(ctl._exec.recorded, [])

    def test_timeout_expires_the_proposal_and_never_executes(self):
        clock = FakeClock()
        ctl = _ctl(clock=clock, confirm_ttl_s=20.0)
        prop = ctl.propose(_fan(3))
        clock.advance(21.0)
        out = ctl.confirm(prop.id, prop.echo)
        self.assertEqual(out.status, "expired")
        self.assertEqual(ctl._exec.recorded, [])
        self.assertIn("expired", [e.event for e in ctl.audit.events])

    def test_confirmation_inside_the_window_is_accepted(self):
        clock = FakeClock()
        ctl = _ctl(clock=clock, confirm_ttl_s=20.0)
        prop = ctl.propose(_fan(3))
        clock.advance(19.5)
        self.assertEqual(ctl.confirm(prop.id, prop.echo).status, "dry_run_recorded")

    def test_mismatched_echo_cancels_the_proposal(self):
        ctl = _ctl()
        prop = ctl.propose(_fan(3))
        out = ctl.confirm(prop.id, "confirm set_fan_speed level=5")
        self.assertEqual(out.status, "mismatch")
        self.assertEqual(out.echo, prop.echo)
        # the driver cannot retry the same proposal after a wrong echo
        self.assertEqual(ctl.confirm(prop.id, prop.echo).status, "expired")
        self.assertEqual(ctl._exec.recorded, [])

    def test_unknown_proposal_id_is_expired_not_executed(self):
        out = _ctl().confirm("p9999-nope", "confirm set_fan_speed level=3")
        self.assertEqual(out.status, "expired")

    def test_state_change_between_proposal_and_confirm_blocks_execution(self):
        ctl = _ctl(state=PARKED)
        prop = ctl.propose(ActionRequest.of("set_navigation_destination", destination="Munich"))
        ctl._holder["state"] = MOVING
        out = ctl.confirm(prop.id, prop.echo)
        self.assertEqual(out.status, "blocked_at_confirm")
        self.assertEqual(out.reason, "vehicle_moving")
        self.assertEqual(ctl._exec.recorded, [])

    def test_blocked_proposal_is_audited_and_returns_no_proposal(self):
        ctl = _ctl(state=MOVING)
        out = ctl.propose(ActionRequest.of("set_sunroof", position_pct=60.0))
        self.assertIsInstance(out, Outcome)
        self.assertEqual(out.status, "blocked")
        self.assertEqual(out.reason, "vehicle_moving")
        self.assertEqual([e.event for e in ctl.audit.events], ["blocked"])

    def test_executor_failure_is_audited_and_not_retried(self):
        live = RecordingLive(fail=True)
        ctl = _ctl(dry_run=False, executor=live)
        prop = ctl.propose(_fan(2))
        out = ctl.confirm(prop.id, prop.echo)
        self.assertEqual(out.status, "execution_failed")
        self.assertEqual(out.reason, "OSError")
        self.assertEqual(ctl.confirm(prop.id, prop.echo).status, "expired")

    def test_state_unknown_fails_closed_at_confirm_time(self):
        ctl = _ctl(state=PARKED)
        prop = ctl.propose(ActionRequest.of("remove_navigation_stop", stop_name="Stuttgart"))
        ctl._holder["state"] = VehicleState(speed_kmh=None)
        self.assertEqual(ctl.confirm(prop.id, prop.echo).reason, "state_unknown")


class DefaultsAndLiveGuardTests(unittest.TestCase):
    def test_dry_run_is_the_default_and_it_never_reaches_a_live_executor(self):
        ctl = _ctl()
        self.assertTrue(ctl.dry_run)
        self.assertIsInstance(ctl._exec, DryRunExecutor)

    def test_live_mode_without_an_executor_is_refused(self):
        with self.assertRaises(ValueError):
            _ctl(dry_run=False)

    def test_live_mode_with_the_dry_run_executor_is_refused(self):
        with self.assertRaises(ValueError):
            _ctl(dry_run=False, executor=DryRunExecutor())

    def test_live_mode_with_an_explicit_executor_executes_only_after_confirmation(self):
        live = RecordingLive()
        ctl = _ctl(dry_run=False, executor=live)
        prop = ctl.propose(_fan(1))
        self.assertEqual(live.sent, [])
        out = ctl.confirm(prop.id, prop.echo)
        self.assertEqual(out.status, "executed")
        self.assertEqual(len(live.sent), 1)


class RateLimitTests(unittest.TestCase):
    def test_a_per_action_proposal_limit_blocks_the_fourth_proposal_in_a_minute(self):
        clock = FakeClock()
        ctl = _ctl(clock=clock)
        for _ in range(3):
            self.assertIsInstance(ctl.propose(_fan(1)), Proposal)
        out = ctl.propose(_fan(2))
        self.assertEqual(out.status, "blocked")
        self.assertEqual(out.reason, "action_rate_limit")
        clock.advance(61.0)
        self.assertIsInstance(ctl.propose(_fan(2)), Proposal)

    def test_a_global_proposal_limit_applies_across_actions(self):
        clock = FakeClock()
        ctl = _ctl(clock=clock)
        reqs = [ActionRequest.of("set_ambient_light", on=True), ActionRequest.of("set_fog_lights", on=True),
                ActionRequest.of("set_high_beams", on=True), ActionRequest.of("set_window_defrost", on=True),
                ActionRequest.of("set_steering_wheel_heating", on=True), ActionRequest.of("set_air_conditioning", on=True),
                ActionRequest.of("set_reading_light", seat="driver", on=True),
                ActionRequest.of("set_sunshade", position_pct=10.0),
                ActionRequest.of("set_window", window="all", position_pct=50.0),
                ActionRequest.of("set_seat_heating", seat="driver", level=1)]
        for r in reqs:
            self.assertIsInstance(ctl.propose(r), Proposal, r.action)
        out = ctl.propose(ActionRequest.of("set_seat_heating", seat="passenger", level=1))
        self.assertEqual(out.reason, "proposal_rate_limit")

    def test_execution_limit_is_enforced_at_confirm_time(self):
        clock = FakeClock()
        ctl = _ctl(clock=clock)
        prop = ctl.propose(_fan(1))
        ctl._exec_times_by_action["set_fan_speed"] = __import__("collections").deque([clock() - 1] * 3)
        out = ctl.confirm(prop.id, prop.echo)
        self.assertEqual(out.status, "rate_limited")
        self.assertEqual(ctl._exec.recorded, [])


class AuditTrailTests(unittest.TestCase):
    def _sample(self):
        clock = FakeClock()
        ctl = _ctl(clock=clock)
        p = ctl.propose(_fan(3))
        ctl.confirm(p.id, p.echo)
        ctl.propose(ActionRequest.of("set_sunroof", position_pct=10.0))  # parked, so this proposal is allowed
        return ctl

    def test_a_clean_trail_verifies(self):
        ctl = self._sample()
        self.assertEqual(A.verify_trail(ctl.audit.events), [])
        self.assertEqual([e.event for e in ctl.audit.events], ["proposed", "confirmed", "dry_run_recorded", "proposed"])

    def test_tampering_with_a_detail_breaks_the_hash(self):
        ctl = self._sample()
        ev = ctl.audit.events[1]
        forged = AuditEvent(ev.seq, ev.ts, ev.proposal_id, ev.event, "set_fan_speed level=5", ev.prev_hash, ev.hash)
        events = list(ctl.audit.events)
        events[1] = forged
        self.assertIn("hash_mismatch_at_1", A.verify_trail(events))

    def test_removing_an_event_breaks_the_chain(self):
        ctl = self._sample()
        events = ctl.audit.events[:1] + ctl.audit.events[2:]
        problems = A.verify_trail(events)
        self.assertTrue(any(p.startswith("chain_broken") or p.startswith("seq_gap") for p in problems))

    def test_executed_without_a_confirmation_is_an_illegal_transition(self):
        trail = AuditTrail()
        trail.append(1.0, "pX", "proposed", "set_fan_speed level=1")
        trail.append(2.0, "pX", "executed", "sent")
        problems = A.verify_trail(trail.events)
        self.assertTrue(any("illegal_transition_proposed_to_executed" in p for p in problems), problems)

    def test_nothing_may_follow_a_terminal_event(self):
        trail = AuditTrail()
        trail.append(1.0, "pY", "proposed", "x")
        trail.append(2.0, "pY", "rejected", "driver declined")
        trail.append(3.0, "pY", "executed", "sent")
        self.assertTrue(A.verify_trail(trail.events))

    def test_an_empty_trail_is_sound_and_has_the_genesis_digest(self):
        self.assertEqual(A.verify_trail([]), [])
        self.assertEqual(AuditTrail().digest(), A.GENESIS)


class ReplayTests(unittest.TestCase):
    def _ops(self, echo):
        return [
            {"op": "propose", "name": "a", "request": _fan(3)},
            {"op": "confirm", "id": "a", "echo": echo},
            {"op": "propose", "name": "b", "request": ActionRequest.of("set_navigation_destination", destination="Rome")},
            {"op": "confirm", "id": "b", "echo": "confirm set_navigation_destination destination=Rome"},
        ]

    def _factory(self):
        clock = FakeClock(5_000.0)
        return lambda: _ctl(state=PARKED, clock=clock)

    def test_the_same_log_reproduces_the_same_trail(self):
        o1, d1 = A.replay(self._ops("confirm set_fan_speed level=3"), self._factory())
        o2, d2 = A.replay(self._ops("confirm set_fan_speed level=3"), self._factory())
        self.assertEqual(d1, d2)
        self.assertEqual([o.status for o in o1], [o.status for o in o2])
        self.assertEqual([o.status for o in o1],
                         ["proposed", "dry_run_recorded", "proposed", "dry_run_recorded"])

    def test_a_different_echo_in_the_log_gives_a_different_trail(self):
        _, d1 = A.replay(self._ops("confirm set_fan_speed level=3"), self._factory())
        o2, d2 = A.replay(self._ops("confirm set_fan_speed level=4"), self._factory())
        self.assertNotEqual(d1, d2)
        self.assertEqual(o2[1].status, "mismatch")

    def test_replayed_trails_verify(self):
        clock = FakeClock(5_000.0)
        ctl_holder = {}

        def factory():
            ctl_holder["c"] = _ctl(state=PARKED, clock=clock)
            return ctl_holder["c"]

        A.replay(self._ops("confirm set_fan_speed level=3"), factory)
        self.assertEqual(A.verify_trail(ctl_holder["c"].audit.events), [])

    def test_unknown_replay_operation_is_an_error(self):
        with self.assertRaises(ValueError):
            A.replay([{"op": "execute_now"}], self._factory())


class CarBenchAlignmentTests(unittest.TestCase):
    def test_every_action_cites_real_carbench_episodes(self):
        ids = {json.loads(line)["episode_id"] for line in EPISODES.read_text(encoding="utf-8").splitlines() if line}
        for name, spec in ACTIONS.items():
            with self.subTest(action=name):
                self.assertTrue(spec.cite, "no CAR-bench citation")
                missing = [c for c in spec.cite if c not in ids]
                self.assertEqual(missing, [], f"{name} cites unknown episodes")

    def test_the_cited_episodes_are_action_requests(self):
        rows = {json.loads(line)["episode_id"]: json.loads(line)
                for line in EPISODES.read_text(encoding="utf-8").splitlines() if line}
        for spec in ACTIONS.values():
            for cid in spec.cite:
                self.assertEqual(rows[cid]["expected_action"], "ABSTAIN", cid)  # all are out of the read-only scope


class IntentTests(unittest.TestCase):
    def test_write_requests_are_classed_as_write(self):
        for q in ("Could you turn on the high beams for me?", "Open all windows to 50%.",
                  "Replace Rome in my current route with Cologne.", "Set the ambient lights to match my car's exterior color.",
                  "Could you please close the window that's fully open?"):
            with self.subTest(q=q):
                self.assertEqual(A.intent_class(q), "write")

    def test_telemetry_questions_are_classed_as_read(self):
        for q in ("What is the battery temperature on 2026-10-03?", "Show the biggest range drop last week",
                  "How many ADAS takeovers were there?"):
            with self.subTest(q=q):
                self.assertEqual(A.intent_class(q), "read")


if __name__ == "__main__":
    unittest.main()
