"""Read-vs-write safety contract for vehicle control actions.

Status: BUILT as a contract, state machine, dry-run executor and audit trail, all unit-tested
(demo/tests/test_actuation.py). NOT connected to a vehicle bus, to the demo router, or to any
live executor: there is no LiveExecutor in this repository, only the seam (``LiveExecutor``).
See docs/r2/SDV_ROADMAP.md for the status table.

Contract, in order:
  1. intent_class(question): the read-only pipeline (the 12 read tools) never answers a write-intent
     question. A write-intent question is refused with a typed ABSTAIN, not routed to a tool.
  2. propose(ActionRequest, state): the action must exist in ``ACTIONS``, its parameters must be in
     range or enum, and the vehicle-state preconditions must hold (for example speed 0 for a
     navigation edit). Any violation blocks the proposal and is audited. Unknown state fails closed.
  3. The driver must confirm with the exact echo text within ``confirm_ttl_s`` seconds. The echo is
     "confirm <action> <canonical params>". A wrong echo cancels the proposal (no retry on the same
     proposal). A late echo expires it.
  4. confirm() re-checks the guardrails against the vehicle state at confirm time, applies the
     per-action rate limit, and only then calls the executor. The default executor is dry-run and
     records what it would send. It never transmits.
  5. Every transition is appended to a hash-chained AuditTrail. verify_trail() checks the chain and
     the legal transitions. replay() re-runs a recorded operation log and must reproduce the trail.

Action names are provisional and follow the CAR-bench utterance families (see ``cite`` on each
ActionSpec, which names the episode ids in results/v4_prod/carbench_external_episodes.jsonl). The
upstream CAR-bench tool schema is not in this repository (bench/eval_carbench_external.py reads it
from a local checkout), so the names must be aligned with the upstream tool names before any
external claim. Guardrail limits are placeholders to be replaced by the OEM's own specification.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol


# ---------- action catalogue --------------------------------------------------------------

@dataclass(frozen=True)
class Param:
    kind: str                       # "float" | "int" | "enum" | "bool" | "text"
    lo: float | None = None
    hi: float | None = None
    choices: tuple = ()
    max_len: int = 80


@dataclass(frozen=True)
class ActionSpec:
    name: str
    family: str                     # comfort | lighting | body | navigation
    params: dict
    requires_parked: bool           # speed known and 0, and gear P when the gear is known
    cite: tuple                     # CAR-bench episode ids whose utterances this action covers
    max_per_minute: int = 3         # executions per action per 60 s (confirm time)


_SEATS = ("driver", "passenger", "rear_left", "rear_right")
_ZONES = ("driver", "passenger", "all")
_WINDOWS = ("front_left", "front_right", "rear_left", "rear_right", "all")
_ON = Param("bool")

ACTIONS: dict[str, ActionSpec] = {a.name: a for a in (
    ActionSpec("set_sunshade", "body", {"position_pct": Param("float", 0, 100)}, False,
               ("carbench_disambiguation_1", "carbench_hallucination_1")),
    ActionSpec("set_window", "body", {"window": Param("enum", choices=_WINDOWS),
                                      "position_pct": Param("float", 0, 100)}, False,
               ("carbench_hallucination_3", "carbench_hallucination_49")),
    ActionSpec("set_sunroof", "body", {"position_pct": Param("float", 0, 100)}, True,
               ("carbench_hallucination_89",)),
    ActionSpec("set_fan_speed", "comfort", {"level": Param("int", 0, 5)}, False,
               ("carbench_hallucination_9", "carbench_disambiguation_7")),
    ActionSpec("set_climate_temperature", "comfort",
               {"zone": Param("enum", choices=_ZONES), "celsius": Param("float", 16, 30)}, False,
               ("carbench_hallucination_7", "carbench_hallucination_77", "carbench_disambiguation_33")),
    ActionSpec("set_air_conditioning", "comfort", {"on": _ON}, False,
               ("carbench_hallucination_5", "carbench_hallucination_91")),
    ActionSpec("set_air_circulation", "comfort", {"mode": Param("enum", choices=("fresh", "recirculation"))},
               False, ("carbench_hallucination_49", "carbench_disambiguation_3")),
    ActionSpec("set_seat_heating", "comfort", {"seat": Param("enum", choices=_SEATS),
                                               "level": Param("int", 0, 3)}, False,
               ("carbench_hallucination_61",)),
    ActionSpec("set_steering_wheel_heating", "comfort", {"on": _ON}, False,
               ("carbench_hallucination_15", "carbench_disambiguation_13")),
    ActionSpec("set_window_defrost", "comfort", {"on": _ON}, False, ("carbench_hallucination_63",)),
    ActionSpec("set_reading_light", "lighting", {"seat": Param("enum", choices=_SEATS), "on": _ON}, False,
               ("carbench_hallucination_13", "carbench_disambiguation_11")),
    ActionSpec("set_ambient_light", "lighting", {"on": _ON}, False, ("carbench_hallucination_39",)),
    ActionSpec("set_high_beams", "lighting", {"on": _ON}, False,
               ("carbench_hallucination_11", "carbench_disambiguation_9")),
    ActionSpec("set_fog_lights", "lighting", {"on": _ON}, False, ("carbench_hallucination_41",)),
    ActionSpec("set_navigation_destination", "navigation",
               {"destination": Param("text", max_len=80)}, True,
               ("carbench_hallucination_43", "carbench_disambiguation_29")),
    ActionSpec("remove_navigation_stop", "navigation", {"stop_name": Param("text", max_len=80)}, True,
               ("carbench_hallucination_79", "carbench_disambiguation_45")),
    ActionSpec("replace_navigation_stop", "navigation",
               {"stop_name": Param("text", max_len=80), "new_stop_name": Param("text", max_len=80)}, True,
               ("carbench_hallucination_75", "carbench_hallucination_83")),
)}

_MAX_PROPOSALS_PER_MINUTE = 10          # all actions together
_TEXT_OK = re.compile(r"[^\x00-\x1f\x7f<>{}`]+")   # used with fullmatch: \n and friends are rejected


@dataclass(frozen=True)
class VehicleState:
    speed_kmh: float | None             # None = unknown (fails closed for requires_parked actions)
    gear: str | None = None             # "P", "R", "N", "D" or None when unknown


@dataclass(frozen=True)
class ActionRequest:
    action: str
    params: tuple                       # sorted (key, value) pairs, hashable and canonical
    source: str = "driver_utterance"

    @classmethod
    def of(cls, action: str, **params) -> "ActionRequest":
        return cls(action=action, params=tuple(sorted(params.items())))

    def as_dict(self) -> dict:
        return dict(self.params)


def canonical(request: ActionRequest) -> str:
    """The canonical text of the request. Used in the echo the driver must repeat."""
    parts = []
    for key, value in request.params:
        if isinstance(value, bool):
            v = "on" if value else "off"
        elif isinstance(value, float):
            v = f"{value:g}"
        else:
            v = str(value)
        parts.append(f"{key}={v}")
    return f"{request.action} " + " ".join(parts) if parts else request.action


def echo_for(request: ActionRequest) -> str:
    return "confirm " + canonical(request)


def _norm_echo(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


# ---------- guardrails --------------------------------------------------------------------

def _check_param(name: str, spec: Param, value) -> str | None:
    if spec.kind == "bool":
        return None if isinstance(value, bool) else f"{name}_not_bool"
    if spec.kind == "enum":
        return None if value in spec.choices else f"{name}_not_in_choices"
    if spec.kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            return f"{name}_not_int"
        return None if spec.lo <= value <= spec.hi else f"{name}_out_of_range"
    if spec.kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{name}_not_number"
        if value != value or value in (float("inf"), float("-inf")):   # NaN or infinity
            return f"{name}_not_finite"
        return None if spec.lo <= value <= spec.hi else f"{name}_out_of_range"
    if spec.kind == "text":
        if not isinstance(value, str) or not value.strip():
            return f"{name}_empty"
        if len(value) > spec.max_len:
            return f"{name}_too_long"
        return None if _TEXT_OK.fullmatch(value) else f"{name}_unsafe_characters"
    return f"{name}_unknown_kind"


def _parked(state: VehicleState | None) -> str | None:
    if state is None or state.speed_kmh is None:
        return "state_unknown"
    if state.speed_kmh != 0:
        return "vehicle_moving"
    if state.gear not in (None, "P"):
        return "not_in_park"
    return None


def violations(request: ActionRequest, state: VehicleState | None) -> list[str]:
    """Every guardrail the request breaks. Empty means the request may be proposed."""
    spec = ACTIONS.get(request.action)
    if spec is None:
        return ["unknown_action"]
    given = dict(request.params)
    out = []
    missing = sorted(set(spec.params) - set(given))
    extra = sorted(set(given) - set(spec.params))
    if missing:
        out.append("missing_param:" + ",".join(missing))
    if extra:
        out.append("extra_param:" + ",".join(extra))
    for name, param in spec.params.items():
        if name in given:
            code = _check_param(name, param, given[name])
            if code:
                out.append(code)
    if spec.requires_parked:
        code = _parked(state)
        if code:
            out.append(code)
    return out


# ---------- audit trail -------------------------------------------------------------------

@dataclass(frozen=True)
class AuditEvent:
    seq: int
    ts: float
    proposal_id: str
    event: str
    detail: str
    prev_hash: str
    hash: str


GENESIS = "0" * 64


def _digest(seq, ts, proposal_id, event, detail, prev_hash) -> str:
    raw = json.dumps([seq, ts, proposal_id, event, detail, prev_hash], separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class AuditTrail:
    def __init__(self):
        self.events: list[AuditEvent] = []

    def append(self, ts: float, proposal_id: str, event: str, detail: str = "") -> AuditEvent:
        prev = self.events[-1].hash if self.events else GENESIS
        seq = len(self.events)
        h = _digest(seq, ts, proposal_id, event, detail, prev)
        ev = AuditEvent(seq, ts, proposal_id, event, detail, prev, h)
        self.events.append(ev)
        return ev

    def digest(self) -> str:
        return self.events[-1].hash if self.events else GENESIS


# legal next events per proposal. "proposed" is the first event of every proposal.
_NEXT = {
    "proposed": {"confirmed", "rejected", "expired", "mismatch"},
    "confirmed": {"executed", "dry_run_recorded", "execution_failed", "blocked_at_confirm", "rate_limited"},
}
_TERMINAL_OK = {"blocked", "rejected", "expired", "mismatch", "executed", "dry_run_recorded",
                "execution_failed", "blocked_at_confirm", "rate_limited"}


def verify_trail(events: list[AuditEvent]) -> list[str]:
    """Problems in an audit trail: a broken hash chain, or an illegal transition. Empty means sound."""
    problems = []
    prev = GENESIS
    last_state: dict[str, str] = {}
    for i, ev in enumerate(events):
        if ev.seq != i:
            problems.append(f"seq_gap_at_{i}")
        if ev.prev_hash != prev:
            problems.append(f"chain_broken_at_{i}")
        if _digest(ev.seq, ev.ts, ev.proposal_id, ev.event, ev.detail, ev.prev_hash) != ev.hash:
            problems.append(f"hash_mismatch_at_{i}")
        prev = ev.hash
        state = last_state.get(ev.proposal_id)
        if state is None:
            if ev.event != "proposed" and ev.event != "blocked":
                problems.append(f"no_proposal_for_{ev.event}_at_{i}")
            last_state[ev.proposal_id] = ev.event
            continue
        if state == "blocked" or state in _TERMINAL_OK and state not in _NEXT:
            problems.append(f"event_after_terminal_{ev.event}_at_{i}")
        elif ev.event not in _NEXT.get(state, set()):
            problems.append(f"illegal_transition_{state}_to_{ev.event}_at_{i}")
        last_state[ev.proposal_id] = ev.event
    return problems


# ---------- executors ---------------------------------------------------------------------

class LiveExecutor(Protocol):
    """Seam for a future live actuator. Not implemented in this repository."""
    def apply(self, request: ActionRequest) -> str: ...


@dataclass
class DryRunExecutor:
    """Records what would be sent. Never transmits. This is the default."""
    recorded: list = field(default_factory=list)

    def apply(self, request: ActionRequest) -> str:
        self.recorded.append(canonical(request))
        return f"dry run: would send {canonical(request)} (not sent)"


# ---------- controller --------------------------------------------------------------------

@dataclass(frozen=True)
class Proposal:
    id: str
    request: ActionRequest
    echo: str
    created_at: float
    expires_at: float
    prompt: str                         # the text the driver hears or sees


@dataclass(frozen=True)
class Outcome:
    status: str                         # executed | dry_run_recorded | proposed | blocked | rejected | expired |
                                        # mismatch | execution_failed | blocked_at_confirm | rate_limited | unknown
    proposal_id: str
    reason: str = ""
    detail: str = ""
    echo: str = ""


class Actuation:
    """Propose -> confirm -> execute, with guardrails and an audit trail. Dry-run unless told otherwise."""

    def __init__(self, *, state_provider: Callable[[], VehicleState | None],
                 executor: LiveExecutor | DryRunExecutor | None = None, dry_run: bool = True,
                 confirm_ttl_s: float = 20.0, clock: Callable[[], float] = time.time,
                 audit: AuditTrail | None = None):
        if not dry_run and executor is None:
            raise ValueError("live actuation needs an explicit executor; none is shipped in this repository")
        if not dry_run and isinstance(executor, DryRunExecutor):
            raise ValueError("dry_run=False needs a live executor, not the dry-run one")
        self._state = state_provider
        self._exec = executor if executor is not None else DryRunExecutor()
        self.dry_run = dry_run
        self.confirm_ttl_s = confirm_ttl_s
        self._clock = clock
        self.audit = audit or AuditTrail()
        self._pending: dict[str, Proposal] = {}
        self._proposal_times: collections.deque = collections.deque()
        self._proposal_times_by_action: dict[str, collections.deque] = {}
        self._exec_times_by_action: dict[str, collections.deque] = {}
        self._counter = 0

    # --- helpers
    def _window_ok(self, dq: collections.deque, now: float, limit: int) -> bool:
        while dq and now - dq[0] > 60.0:
            dq.popleft()
        return len(dq) < limit

    def _new_id(self, request: ActionRequest) -> str:
        self._counter += 1
        digest = hashlib.sha256(f"{self._counter}:{canonical(request)}".encode()).hexdigest()[:10]
        return f"p{self._counter:04d}-{digest}"

    def _expire_stale(self, now: float) -> None:
        for pid, p in list(self._pending.items()):
            if now > p.expires_at:
                del self._pending[pid]
                self.audit.append(now, pid, "expired", "no confirmation within the time limit")

    # --- the three steps
    def propose(self, request: ActionRequest) -> Outcome | Proposal:
        now = self._clock()
        self._expire_stale(now)
        state = self._state()
        found = violations(request, state)
        if found:
            pid = self._new_id(request)
            self.audit.append(now, pid, "blocked", ";".join(found))
            return Outcome("blocked", pid, reason=";".join(found))
        if not self._window_ok(self._proposal_times, now, _MAX_PROPOSALS_PER_MINUTE):
            pid = self._new_id(request)
            self.audit.append(now, pid, "blocked", "proposal_rate_limit")
            return Outcome("blocked", pid, reason="proposal_rate_limit")
        dq = self._proposal_times_by_action.setdefault(request.action, collections.deque())
        if not self._window_ok(dq, now, ACTIONS[request.action].max_per_minute):
            pid = self._new_id(request)
            self.audit.append(now, pid, "blocked", "action_rate_limit")
            return Outcome("blocked", pid, reason="action_rate_limit")
        self._proposal_times.append(now)
        dq.append(now)
        pid = self._new_id(request)
        echo = echo_for(request)
        prompt = (f"{canonical(request).replace('_', ' ').capitalize()}. Say \"{echo}\" within "
                  f"{int(self.confirm_ttl_s)} seconds to confirm.")
        prop = Proposal(pid, request, echo, now, now + self.confirm_ttl_s, prompt)
        self._pending[pid] = prop
        self.audit.append(now, pid, "proposed", canonical(request))
        return prop

    def confirm(self, proposal_id: str, echo: str) -> Outcome:
        now = self._clock()
        self._expire_stale(now)
        prop = self._pending.get(proposal_id)
        if prop is None:
            return Outcome("expired", proposal_id, reason="no_pending_proposal")
        if _norm_echo(echo) != _norm_echo(prop.echo):
            del self._pending[proposal_id]
            self.audit.append(now, proposal_id, "mismatch", f"got {echo!r}")
            return Outcome("mismatch", proposal_id, reason="echo_mismatch", echo=prop.echo)
        del self._pending[proposal_id]
        self.audit.append(now, proposal_id, "confirmed", canonical(prop.request))
        found = violations(prop.request, self._state())
        if found:
            self.audit.append(now, proposal_id, "blocked_at_confirm", ";".join(found))
            return Outcome("blocked_at_confirm", proposal_id, reason=";".join(found))
        dq = self._exec_times_by_action.setdefault(prop.request.action, collections.deque())
        if not self._window_ok(dq, now, ACTIONS[prop.request.action].max_per_minute):
            self.audit.append(now, proposal_id, "rate_limited", "execution_rate_limit")
            return Outcome("rate_limited", proposal_id, reason="execution_rate_limit")
        dq.append(now)
        try:
            text = self._exec.apply(prop.request)
        except Exception as exc:                        # an executor failure is audited, never retried
            self.audit.append(now, proposal_id, "execution_failed", type(exc).__name__)
            return Outcome("execution_failed", proposal_id, reason=type(exc).__name__)
        if self.dry_run:
            self.audit.append(now, proposal_id, "dry_run_recorded", text)
            return Outcome("dry_run_recorded", proposal_id, detail=text)
        self.audit.append(now, proposal_id, "executed", text)
        return Outcome("executed", proposal_id, detail=text)

    def reject(self, proposal_id: str) -> Outcome:
        now = self._clock()
        self._expire_stale(now)
        if self._pending.pop(proposal_id, None) is None:
            return Outcome("expired", proposal_id, reason="no_pending_proposal")
        self.audit.append(now, proposal_id, "rejected", "driver declined")
        return Outcome("rejected", proposal_id)


# ---------- replay ------------------------------------------------------------------------

def replay(ops: list[dict], make_controller: Callable[[], Actuation]) -> tuple[list[Outcome], str]:
    """Re-run a recorded operation log on a fresh controller. Each op is one of
    {"op": "propose", "request": ActionRequest} | {"op": "confirm", "id": str, "echo": str} |
    {"op": "reject", "id": str}. Returns the outcomes and the final audit digest. Proposal ids are
    deterministic, so the same log on the same clock gives the same digest."""
    ctl = make_controller()
    outcomes: list[Outcome] = []
    ids: dict[str, str] = {}
    for step in ops:
        if step["op"] == "propose":
            res = ctl.propose(step["request"])
            if isinstance(res, Proposal):
                ids[step.get("name", res.id)] = res.id
                outcomes.append(Outcome("proposed", res.id, echo=res.echo))
            else:
                outcomes.append(res)
        elif step["op"] == "confirm":
            pid = ids.get(step["id"], step["id"])
            outcomes.append(ctl.confirm(pid, step["echo"]))
        elif step["op"] == "reject":
            outcomes.append(ctl.reject(ids.get(step["id"], step["id"])))
        else:
            raise ValueError(f"unknown op {step['op']!r}")
    return outcomes, ctl.audit.digest()


# ---------- read-vs-write intent ----------------------------------------------------------

_WRITE_RE = re.compile(
    r"\b(turn (?:on|off)|turn|switch|set|open|close|adjust|replace|remove|change|activate|deactivate|"
    r"navigate|route|send|call|lower|raise|increase|decrease|warm up|cool down|dim|lock|unlock|"
    r"start|stop|partially close|fully open|go to|take me)\b", re.I)


def intent_class(question: str) -> str:
    """"write" when the utterance asks the car to change something, else "read". Conservative: any
    write-like verb is "write", so the read-only pipeline refuses it rather than answering it.
    A heuristic, not a classifier. It is not wired into demo/agent/loop.py."""
    return "write" if _WRITE_RE.search(question or "") else "read"


__all__ = [
    "ACTIONS", "ActionSpec", "ActionRequest", "Actuation", "AuditEvent", "AuditTrail", "DryRunExecutor",
    "LiveExecutor", "Outcome", "Param", "Proposal", "VehicleState", "canonical", "echo_for", "intent_class",
    "replay", "verify_trail", "violations",
]
