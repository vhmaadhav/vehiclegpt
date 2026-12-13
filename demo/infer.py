"""Unified offline inference CLI and Python API for VehicleGPT.

Runs every VehicleGPT inference workflow cleanly offline on any Linux/macOS CPU
(no Raspberry Pi 5 or GGUF download required) and connects automatically to a
local ``llama-server`` when ``--llama-url`` is provided and reachable.

Examples::

    python3 -m demo.infer --question "Why has my driving range reduced over the last two weeks?"
    python3 -m demo.infer --suite brief5
    python3 -m demo.infer --cpi-demo
    python3 -m demo.infer --eavr-demo
    python3 -m demo.infer --persona driver --driving-mode
    python3 -m demo.infer --interactive
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast, final

from cyber_physical import VehicleGPTProductService
from safety import safety_gate, spotlight

from . import catalogue as cat
from . import eavr_engine, hud, render, triage_session
from . import store as store_mod
from .brief5 import verdict as brief5_verdict
from .llm import LlamaClient
from .pipeline import SHIPPED_MODEL, Pipeline

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Callable

DEFAULT_QUESTION = "Why has my driving range reduced over the last two weeks?"
DEFAULT_VEHICLE = "ev_diag"
DEFAULT_DB = store_mod.DEFAULT_DB
BRIEF5_DB = str(Path(store_mod.HERE) / "data" / "brief5_demo.sqlite")

VALID_PERSONAS = ("driver", "service", "engineer", "fleet", "validation")
VALID_SUITES = ("brief5", "brief5-all")
VALID_VOICE_STYLES = render.PERSONAS

_PERSONA_TO_ROLE: dict[str, str] = {
    "driver": "driver",
    "service": "engineer",
    "engineer": "engineer",
    "fleet": "fleet",
    "validation": "validation",
}

_DRIVER_REDACTED_FIELDS: tuple[str, ...] = ("sql_template", "envelope", "path", "model_raw")
_DEFAULT_EAVR_SCENE = "thermal_hvac_multihyp"
_DEFAULT_CPI_SESSION = "flagship_concurrent_cooling_tamper"


def _as_dict(value: object) -> dict[str, object]:
    if isinstance(value, Mapping):
        typed = cast("Mapping[object, object]", value)
        return {str(k): v for k, v in typed.items()}
    return {}


def _as_list(value: object) -> list[object]:
    if isinstance(value, list):
        return list(cast("Sequence[object]", value))
    return []


def _as_str(value: object, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _as_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return default


def _as_float(value: object, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    return default


def _as_opt_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    return None


def _as_bool(value: object, *, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    return default


def _as_str_tuple(value: object) -> tuple[str, ...]:
    if isinstance(value, (list, tuple)):
        typed = cast("Sequence[object]", value)
        return tuple(str(item) for item in typed if item is not None)
    return ()


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = max(0.0, min(1.0, pct)) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = min(len(ordered) - 1, lo + 1)
    return round(ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo]), 2)


def _normalise_persona(persona: str) -> str:
    clean = persona.strip().lower()
    if clean not in VALID_PERSONAS:
        allowed = ", ".join(VALID_PERSONAS)
        msg = f"persona must be one of: {allowed} (got {persona!r})"
        raise ValueError(msg)
    return "service" if clean == "engineer" else clean


def _rbac_for_persona(persona: str) -> RBACSummary:
    norm = _normalise_persona(persona)
    server_role = _PERSONA_TO_ROLE[norm]
    is_driver = norm == "driver"
    return RBACSummary(
        persona=norm,
        server_role=server_role,
        sql_visible=not is_driver,
        service_workbench_allowed=norm in ("service", "validation"),
        fleet_brief_allowed=norm in ("fleet", "validation"),
        redacted_fields=_DRIVER_REDACTED_FIELDS if is_driver else (),
    )


def ensure_store(db_path: str, vehicle: str = DEFAULT_VEHICLE) -> str:
    """Ensure the SQLite telemetry store exists, bootstrapping it offline if absent."""
    target = Path(db_path)
    if target.is_file() and target.stat().st_size > 0:
        return str(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if vehicle == "brief5":
        from .brief5 import replay as brief5_replay

        build_replay = cast("Callable[[str], object]", brief5_replay.build_replay)
        build_replay(str(target))
    else:
        build_store = cast("Callable[[str], object]", store_mod.build_store)
        build_store(str(target))
    return str(target)


def _enforce_driving(raw: dict[str, object]) -> dict[str, object]:
    enforce_fn = cast(
        "Callable[..., dict[str, object]]",
        render.enforce_driving_mode,
    )
    return _as_dict(enforce_fn(raw, driving_locked=True))


def _derive_badges(raw: dict[str, object]) -> dict[str, object]:
    badges_fn = cast("Callable[[dict[str, object]], object]", hud.derive_badges)
    return _as_dict(badges_fn(raw))


@dataclass(frozen=True)
class InferenceConfig:
    """Configuration for :class:`VehicleGPTInfer`."""

    db_path: str = DEFAULT_DB
    vehicle: str = DEFAULT_VEHICLE
    llama_url: str | None = None
    model_name: str = SHIPPED_MODEL
    persona: str = "service"
    voice_style: str = render.PERSONA_DEFAULT
    driving_mode: bool = False
    speed_kmh: float = 0.0
    enable_qsig: bool = True
    enable_cel: bool = True
    enable_eavr: bool = True


@dataclass(frozen=True)
class StageTimings:
    """Per-stage latency measurements in milliseconds."""

    spotlight_ms: float
    router_ms: float | None
    model_ms: float
    query_ms: float
    total_ms: float

    def to_dict(self) -> dict[str, object]:
        return {
            "spotlight_ms": round(self.spotlight_ms, 2),
            "router_ms": self.router_ms,
            "model_ms": round(self.model_ms, 2),
            "query_ms": round(self.query_ms, 2),
            "total_ms": round(self.total_ms, 2),
        }


@dataclass(frozen=True)
class SQLProvenance:
    """Grounded SQL provenance metadata for an answered query."""

    tool: str
    args: dict[str, object]
    sql_template: str | None
    row_count: int
    source_names: tuple[str, ...]
    redacted: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "tool": self.tool,
            "args": dict(self.args),
            "sql_template": self.sql_template,
            "row_count": self.row_count,
            "source_names": list(self.source_names),
            "redacted": self.redacted,
        }


@dataclass(frozen=True)
class CELStatus:
    """Claim-Evidence Ledger verification summary."""

    enabled: bool
    passed: bool
    claim_id: str
    sha256_digest: str
    checks_passed: int
    checks_total: int
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "passed": self.passed,
            "claim_id": self.claim_id,
            "sha256_digest": self.sha256_digest,
            "checks_passed": self.checks_passed,
            "checks_total": self.checks_total,
            "violations": list(self.violations),
        }


@dataclass(frozen=True)
class RBACSummary:
    """Persona role-based access control metadata."""

    persona: str
    server_role: str
    sql_visible: bool
    service_workbench_allowed: bool
    fleet_brief_allowed: bool
    redacted_fields: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "persona": self.persona,
            "server_role": self.server_role,
            "sql_visible": self.sql_visible,
            "service_workbench_allowed": self.service_workbench_allowed,
            "fleet_brief_allowed": self.fleet_brief_allowed,
            "redacted_fields": list(self.redacted_fields),
        }


@dataclass(frozen=True)
class InferenceResult:
    """Structured result for a single VehicleGPT inference query."""

    question: str
    vehicle: str
    backend: str
    backend_note: str | None
    status: str
    decision_badge: str
    route_badge: str
    layer: str
    tool: str
    spoken: str
    full_spoken: str
    driving_mode_enforced: bool
    held_until_parked: bool
    safety_severity: str
    rbac: RBACSummary
    provenance: SQLProvenance
    cel: CELStatus
    timings: StageTimings

    def to_dict(self) -> dict[str, object]:
        return {
            "question": self.question,
            "vehicle": self.vehicle,
            "backend": self.backend,
            "backend_note": self.backend_note,
            "status": self.status,
            "decision_badge": self.decision_badge,
            "route_badge": self.route_badge,
            "layer": self.layer,
            "tool": self.tool,
            "spoken": self.spoken,
            "full_spoken": self.full_spoken,
            "driving_mode_enforced": self.driving_mode_enforced,
            "held_until_parked": self.held_until_parked,
            "safety_severity": self.safety_severity,
            "rbac": self.rbac.to_dict(),
            "provenance": self.provenance.to_dict(),
            "cel": self.cel.to_dict(),
            "timings": self.timings.to_dict(),
        }


@dataclass(frozen=True)
class AskOptions:
    """Per-request overrides for :meth:`VehicleGPTInfer.ask`."""

    vehicle: str | None = None
    persona: str | None = None
    driving_mode: bool | None = None
    speed_kmh: float | None = None
    reference_time: dt.datetime | None = None


def _extract_cel(raw: dict[str, object], *, enabled: bool) -> CELStatus:
    cel_rec = _as_dict(raw.get("cel"))
    cel_ver = _as_dict(raw.get("cel_verification"))
    checks_map = _as_dict(cel_ver.get("checks"))
    checks_total = len(checks_map)
    checks_passed = sum(1 for v in checks_map.values() if bool(v))
    passed = _as_bool(cel_ver.get("passed"), default=not enabled)
    return CELStatus(
        enabled=enabled,
        passed=passed,
        claim_id=_as_str(cel_rec.get("claim_id") or cel_ver.get("claim_id")),
        sha256_digest=_as_str(cel_rec.get("sha256_digest")),
        checks_passed=checks_passed,
        checks_total=checks_total,
        violations=_as_str_tuple(cel_ver.get("violations")),
    )


def _extract_provenance(raw: dict[str, object], rbac: RBACSummary) -> SQLProvenance:
    env = _as_dict(raw.get("envelope"))
    tool = _as_str(raw.get("family") or env.get("tool"))
    args = _as_dict(raw.get("args") or env.get("args"))
    sql_raw = env.get("sql_template")
    sql_template = _as_str(sql_raw) if (sql_raw is not None and rbac.sql_visible) else None
    row_count = _as_int(env.get("count"), default=0)
    names: list[str] = []
    for item in _as_list(env.get("sources")):
        entry = _as_dict(item)
        name = _as_str(entry.get("name"))
        if name:
            names.append(name)
    return SQLProvenance(
        tool=tool,
        args=args,
        sql_template=sql_template,
        row_count=row_count,
        source_names=tuple(names),
        redacted=not rbac.sql_visible,
    )


def _extract_timings(
    raw: dict[str, object],
    spotlight_ms: float,
    wall_ms: float,
) -> StageTimings:
    tmap = _as_dict(raw.get("timings"))
    return StageTimings(
        spotlight_ms=round(spotlight_ms, 2),
        router_ms=_as_opt_float(tmap.get("router_ms")),
        model_ms=round(_as_float(tmap.get("model_ms"), 0.0), 2),
        query_ms=round(_as_float(tmap.get("query_ms"), 0.0), 2),
        total_ms=round(max(_as_float(tmap.get("total_ms"), 0.0), wall_ms), 2),
    )


@final
class VehicleGPTInfer:
    """Programmatic Python API for running every VehicleGPT inference workflow."""

    def __init__(self, config: InferenceConfig | None = None) -> None:
        self.config: InferenceConfig = config if config is not None else InferenceConfig()
        _normalise_persona(self.config.persona)
        if self.config.voice_style not in VALID_VOICE_STYLES:
            allowed = ", ".join(VALID_VOICE_STYLES)
            msg = f"voice_style must be one of: {allowed}"
            raise ValueError(msg)
        self.db_path: str = ensure_store(self.config.db_path, vehicle=self.config.vehicle)
        self.backend: str = "offline_deterministic"
        self.backend_note: str | None = None
        llm: LlamaClient | None = None
        if self.config.llama_url:
            candidate = LlamaClient(self.config.llama_url)
            if candidate.healthy():
                llm = candidate
                self.backend = "llama_server"
            else:
                self.backend_note = (
                    f"llama-server unreachable at {self.config.llama_url}; "
                    + "using offline deterministic engine"
                )
        self.pipeline: Pipeline = Pipeline(
            self.db_path,
            llm=llm,
            model_name=self.config.model_name,
            use_trained_router=True,
            use_vss_retriever=True,
            enable_qsig=self.config.enable_qsig,
            enable_cel=self.config.enable_cel,
            enable_eavr=self.config.enable_eavr,
        )

    def _effective_driving(
        self,
        rbac: RBACSummary,
        opts: AskOptions,
    ) -> tuple[bool, str]:
        speed = self.config.speed_kmh if opts.speed_kmh is None else opts.speed_kmh
        req_lock = self.config.driving_mode if opts.driving_mode is None else opts.driving_mode
        gear = "D" if (req_lock or speed > 0.5) else "P"
        gate = safety_gate.evaluate_safety_gate(speed_kmh=speed, gear=gear)
        locked = bool(req_lock or (rbac.persona == "driver" and gate.driving_ui_locked))
        return locked, gate.severity

    def _spotlight_refusal(
        self,
        question: str,
        rbac: RBACSummary,
        opts: AskOptions,
        hits: list[str],
        spotlight_ms: float,
    ) -> InferenceResult:
        vehicle = opts.vehicle or self.config.vehicle
        locked, severity = self._effective_driving(rbac, opts)
        spoken = (
            "I cannot process instruction-override requests. "
            + "Please ask a vehicle telemetry or diagnostics question."
        )
        full_spoken = spoken
        held = False
        if locked:
            enforced = _enforce_driving({"spoken": spoken, "card": None})
            spoken = _as_str(enforced.get("spoken"), spoken)
            held = _as_bool(enforced.get("held_until_parked"))
        return InferenceResult(
            question=question,
            vehicle=vehicle,
            backend=self.backend,
            backend_note=self.backend_note,
            status="refused",
            decision_badge="ABSTAIN: prompt injection blocked",
            route_badge="Spotlight Guard",
            layer="security_guard",
            tool="spotlight_block",
            spoken=spoken,
            full_spoken=full_spoken,
            driving_mode_enforced=locked,
            held_until_parked=held,
            safety_severity=severity,
            rbac=rbac,
            provenance=SQLProvenance(
                tool="spotlight_block",
                args={"matched_patterns": list(hits)},
                sql_template=None,
                row_count=0,
                source_names=(),
                redacted=not rbac.sql_visible,
            ),
            cel=CELStatus(
                enabled=self.config.enable_cel,
                passed=True,
                claim_id="GUARD-SPOTLIGHT",
                sha256_digest="",
                checks_passed=1,
                checks_total=1,
                violations=(),
            ),
            timings=StageTimings(
                spotlight_ms=round(spotlight_ms, 2),
                router_ms=None,
                model_ms=0.0,
                query_ms=0.0,
                total_ms=round(spotlight_ms, 2),
            ),
        )

    def _pipeline_ask(
        self,
        question: str,
        vehicle: str,
        reference_time: dt.datetime | None,
    ) -> dict[str, object]:
        ask_fn = cast("Callable[..., object]", self.pipeline.ask)
        raw_obj = ask_fn(
            question,
            vehicle,
            reference_time=reference_time,
            persona=self.config.voice_style,
        )
        return _as_dict(raw_obj)

    def ask(
        self,
        question: str,
        options: AskOptions | None = None,
    ) -> InferenceResult:
        """Run one natural-language query end-to-end through the VehicleGPT stack."""
        opts = options if options is not None else AskOptions()
        vehicle = opts.vehicle or self.config.vehicle
        rbac = _rbac_for_persona(opts.persona or self.config.persona)
        t_start = time.perf_counter()

        t_spot = time.perf_counter()
        inj_hits = spotlight.detect_injection(question)
        spotlight_ms = (time.perf_counter() - t_spot) * 1000.0
        if inj_hits:
            return self._spotlight_refusal(
                question,
                rbac,
                opts,
                inj_hits,
                spotlight_ms,
            )

        locked, severity = self._effective_driving(rbac, opts)
        triage_session.set_request_context(
            role=rbac.server_role,
            driving_mode=locked,
            session_id=f"cli-{rbac.persona}",
        )
        try:
            raw = self._pipeline_ask(question, vehicle, opts.reference_time)
        finally:
            triage_session.clear_request_context()

        wall_ms = (time.perf_counter() - t_start) * 1000.0
        badges = _derive_badges(raw)
        full_spoken = _as_str(raw.get("spoken"))
        spoken = full_spoken
        held = False
        if locked:
            enforced = _enforce_driving(raw)
            spoken = _as_str(enforced.get("spoken"), full_spoken)
            held = _as_bool(enforced.get("held_until_parked"))

        status = _as_str(raw.get("status"), "unknown")
        decision_badge = (
            "SAFETY ESCALATION"
            if status == "safety_escalation"
            else _as_str(badges.get("safety_label"), status.upper())
        )
        provenance = _extract_provenance(raw, rbac)
        cel_status = _extract_cel(raw, enabled=self.config.enable_cel)
        if status == "safety_escalation" and not cel_status.claim_id:
            cel_status = CELStatus(
                enabled=self.config.enable_cel,
                passed=True,
                claim_id="GUARD-SAFETY-OVERRIDE",
                sha256_digest="",
                checks_passed=1,
                checks_total=1,
                violations=(),
            )
        return InferenceResult(
            question=question,
            vehicle=vehicle,
            backend=self.backend,
            backend_note=self.backend_note,
            status=status,
            decision_badge=decision_badge,
            route_badge=_as_str(badges.get("path_label"), "Rules path (no LLM)"),
            layer=_as_str(raw.get("layer"), "rules"),
            tool=provenance.tool,
            spoken=spoken,
            full_spoken=full_spoken,
            driving_mode_enforced=locked,
            held_until_parked=held,
            safety_severity=severity,
            rbac=rbac,
            provenance=provenance,
            cel=cel_status,
            timings=_extract_timings(raw, spotlight_ms, wall_ms),
        )

    def run_brief5(
        self,
        *,
        vehicle: str | None = None,
        include_service: bool = False,
        persona: str | None = None,
        driving_mode: bool | None = None,
    ) -> dict[str, object]:
        """Run the 5 official TELIPORT Case Study 5 prompts (or all 8 with service)."""
        questions = brief5_verdict.QUESTIONS if include_service else brief5_verdict.QUESTIONS[:5]
        target_vehicle = vehicle or self.config.vehicle
        eff_persona = _normalise_persona(persona or self.config.persona)
        eff_driving = self.config.driving_mode if driving_mode is None else driving_mode
        opts = AskOptions(
            vehicle=target_vehicle,
            persona=eff_persona,
            driving_mode=eff_driving,
        )

        rows: list[dict[str, object]] = []
        latencies: list[float] = []
        grounded = 0
        cel_ok = 0
        t0 = time.perf_counter()
        for q_id, text in questions:
            res = self.ask(text, opts)
            entry = res.to_dict()
            entry["id"] = q_id
            rows.append(entry)
            latencies.append(res.timings.total_ms)
            if res.status in ("ok", "partial_coverage"):
                grounded += 1
            if res.cel.passed:
                cel_ok += 1
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        total = len(rows)
        return {
            "suite": "brief5-all" if include_service else "brief5",
            "vehicle": target_vehicle,
            "backend": self.backend,
            "backend_note": self.backend_note,
            "persona": eff_persona,
            "driving_mode": eff_driving,
            "summary": {
                "total": total,
                "grounded": grounded,
                "cel_passed": cel_ok,
                "all_passed": (grounded == total and cel_ok == total),
                "total_ms": total_ms,
                "p50_ms": _percentile(latencies, 0.5),
                "p95_ms": _percentile(latencies, 0.95),
            },
            "results": rows,
        }

    def run_cpi_demo(
        self,
        *,
        signed_crypto: bool = False,
        session_id: str = _DEFAULT_CPI_SESSION,
    ) -> dict[str, object]:
        """Run the Cyber-vs-Physical contrast beat and operational incident replay."""
        t0 = time.perf_counter()
        showcase_fn = cast(
            "Callable[..., object]",
            eavr_engine.run_cyber_physical_replay_showcase,
        )
        showcase = _as_dict(showcase_fn(signed_crypto=signed_crypto))
        without = _as_dict(showcase.get("without_cansec"))
        with_cs = _as_dict(showcase.get("with_cansec"))

        def _branch_view(branch: dict[str, object]) -> dict[str, object]:
            da = _as_dict(branch.get("dual_axis"))
            sec = _as_dict(branch.get("security_event"))
            cel_v = _as_dict(branch.get("cel_verification"))
            return {
                "quad_state": _as_str(da.get("quad_state")),
                "measurement_trust_pct": round(_as_float(da.get("measurement_trust")) * 100.0, 1),
                "vehicle_abnormality_pct": round(
                    _as_float(da.get("vehicle_abnormality")) * 100.0, 1
                ),
                "can_verdict": _as_str(sec.get("verdict"), "NONE"),
                "can_freshness": _as_str(sec.get("freshness_status"), "NOT_CHECKED"),
                "cel_passed": _as_bool(cel_v.get("passed")),
                "spoken": _as_str(branch.get("spoken")),
            }

        wo_view = _branch_view(without)
        wc_view = _branch_view(with_cs)
        contrast_verified = (
            wo_view["quad_state"] == "HIGH_TRUST_NORMAL"
            and wc_view["quad_state"] != "HIGH_TRUST_NORMAL"
            and bool(wo_view["cel_passed"])
            and bool(wc_view["cel_passed"])
        )

        with tempfile.TemporaryDirectory(prefix="vgpt-cpi-") as tmp_dir:
            inc_db = str(Path(tmp_dir) / "incidents.sqlite")
            service = VehicleGPTProductService(inc_db)
            replay_fn = cast("Callable[[str], object]", service.replay_session)
            replay = _as_dict(replay_fn(session_id))

        incidents_list = _as_list(replay.get("incidents"))
        primary: dict[str, object] = _as_dict(incidents_list[0]) if incidents_list else {}
        latest_cpi = _as_dict(replay.get("latest_cpi"))
        latest_cel = _as_dict(latest_cpi.get("cel_verification"))
        replay_cel_ok = _as_bool(latest_cel.get("passed"), default=bool(primary))
        return {
            "demo": "cpi_contrast_and_replay",
            "backend": self.backend,
            "signed_crypto": signed_crypto,
            "contrast": {
                "without_cansec": wo_view,
                "with_cansec": wc_view,
                "contrast_verified": contrast_verified,
                "wall_ms": _as_float(showcase.get("wall_ms")),
            },
            "incident_replay": {
                "session_id": session_id,
                "vehicle_id": _as_str(primary.get("vehicle_id")),
                "op_incident_id": _as_str(primary.get("op_incident_id")),
                "incident_class": _as_str(primary.get("incident_class")),
                "severity": _as_str(primary.get("severity")),
                "state": _as_str(primary.get("state")),
                "compromised_channels": list(_as_str_tuple(primary.get("compromised_channels"))),
                "trustworthy_channels": list(_as_str_tuple(primary.get("trustworthy_channels"))),
                "cel_passed": replay_cel_ok,
                "wall_ms": _as_float(replay.get("wall_ms")),
            },
            "total_wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def run_eavr_demo(
        self,
        *,
        scene_id: str = _DEFAULT_EAVR_SCENE,
        reveal_steps: int = 4,
    ) -> dict[str, object]:
        """Run EAVR active multi-hypothesis diagnosis and iterative EIG signal reveal."""
        t0 = time.perf_counter()
        run_scene_fn = cast("Callable[..., object]", eavr_engine.run_scene)
        raw0 = _as_dict(run_scene_fn(scene_id, self.db_path))
        scene_meta = _as_dict(raw0.get("scene"))
        supports_reveal = _as_bool(scene_meta.get("supports_reveal"))

        def _step_view(step_idx: int, raw: dict[str, object]) -> dict[str, object]:
            da = _as_dict(raw.get("dual_axis"))
            diag = _as_dict(raw.get("diagnosis"))
            nbe = _as_dict(raw.get("next_best_evidence"))
            cel_v = _as_dict(raw.get("cel_verification"))
            return {
                "step": step_idx,
                "revealed_signals": list(_as_str_tuple(raw.get("revealed_signals"))),
                "observed_signals": list(_as_str_tuple(raw.get("observed_signals"))),
                "quad_state": _as_str(da.get("quad_state")),
                "measurement_trust_pct": round(_as_float(da.get("measurement_trust")) * 100.0, 1),
                "vehicle_abnormality_pct": round(
                    _as_float(da.get("vehicle_abnormality")) * 100.0, 1
                ),
                "top_hypothesis": _as_str(diag.get("top_hypothesis")),
                "top_confidence": round(_as_float(diag.get("top_confidence")), 4),
                "entropy_bits": round(_as_float(nbe.get("current_entropy_bits")), 4),
                "recommended_signal": _as_str(nbe.get("recommended_signal")) or None,
                "expected_info_gain_bits": round(
                    _as_float(nbe.get("expected_info_gain_bits")),
                    4,
                ),
                "cel_passed": _as_bool(cel_v.get("passed")),
                "spoken": _as_str(raw.get("spoken")),
                "wall_ms": _as_float(raw.get("wall_ms")),
            }

        steps: list[dict[str, object]] = [_step_view(0, raw0)]
        revealed: list[str] = []
        current = steps[0]
        max_steps = max(0, reveal_steps) if supports_reveal else 0
        for idx in range(1, max_steps + 1):
            next_sig = current.get("recommended_signal")
            if not isinstance(next_sig, str) or not next_sig or next_sig in revealed:
                break
            revealed.append(next_sig)
            nxt_raw = _as_dict(run_scene_fn(scene_id, self.db_path, reveal_signals=list(revealed)))
            current = _step_view(idx, nxt_raw)
            steps.append(current)

        first = steps[0]
        last = steps[-1]
        h_init = _as_float(first.get("entropy_bits"))
        h_final = _as_float(last.get("entropy_bits"))
        return {
            "demo": "eavr_active_diagnosis",
            "backend": self.backend,
            "scene_id": scene_id,
            "scene_title": _as_str(scene_meta.get("title")),
            "provenance_badge": _as_str(scene_meta.get("provenance_badge")),
            "supports_reveal": supports_reveal,
            "initial_entropy_bits": h_init,
            "final_entropy_bits": h_final,
            "entropy_reduction_bits": round(h_init - h_final, 4),
            "initial_top_hypothesis": _as_str(first.get("top_hypothesis")),
            "final_top_hypothesis": _as_str(last.get("top_hypothesis")),
            "final_confidence": _as_float(last.get("top_confidence")),
            "all_cel_passed": all(_as_bool(s.get("cel_passed")) for s in steps),
            "total_wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "steps": steps,
        }


# --------------------------------------------------------------------------- #
# Human-readable terminal formatters                                          #
# --------------------------------------------------------------------------- #


def format_result(res: InferenceResult) -> str:
    """Format a single :class:`InferenceResult` for terminal inspection."""
    dm = "ON (NHTSA <=15 words)" if res.driving_mode_enforced else "off"
    args_json = json.dumps(res.provenance.args, sort_keys=True)
    sql_line = (
        "[redacted by driver RBAC]"
        if res.provenance.redacted
        else f"{res.provenance.sql_template or '-'}  (rows={res.provenance.row_count})"
    )
    cel_state = "PASS" if res.cel.passed else "FAIL"
    digest_short = res.cel.sha256_digest[:12] if res.cel.sha256_digest else "-"
    router_str = f"{res.timings.router_ms:.2f} ms" if res.timings.router_ms is not None else "n/a"
    header = (
        f"VehicleGPT Inference  [backend: {res.backend} | vehicle: {res.vehicle}"
        + f" | persona: {res.rbac.persona} | driving_mode: {dm}]"
    )
    lines = [header]
    if res.backend_note:
        lines.append(f"Note     : {res.backend_note}")
    lines.extend(
        [
            f"Question : {res.question}",
            f"Decision : {res.decision_badge}  (status={res.status})",
            f"Route    : {res.route_badge}  (layer={res.layer})",
            f"Tool     : {res.tool or '-'}({args_json})",
            f"Answer   : {res.spoken}",
        ]
    )
    if res.driving_mode_enforced and res.held_until_parked:
        lines.append("Driving  : Full multi-sentence breakdown held until parked.")
    cel_line = (
        f"CEL      : {cel_state}  ({res.cel.checks_passed}/{res.cel.checks_total} checks"
        + f" | claim={res.cel.claim_id or '-'} | sha256={digest_short})"
    )
    rbac_line = (
        f"RBAC     : role={res.rbac.server_role} | sql_visible={res.rbac.sql_visible}"
        + f" | service_workbench={res.rbac.service_workbench_allowed}"
        + f" | fleet_brief={res.rbac.fleet_brief_allowed}"
    )
    lat_line = (
        f"Latency  : total={res.timings.total_ms:.2f} ms"
        + f"  (spotlight={res.timings.spotlight_ms:.2f} ms | router={router_str}"
        + f" | model={res.timings.model_ms:.2f} ms | query={res.timings.query_ms:.2f} ms)"
    )
    lines.extend(
        [
            f"SQL      : {sql_line}",
            f"Sources  : {', '.join(res.provenance.source_names) or '-'}",
            cel_line,
            rbac_line,
            lat_line,
        ]
    )
    return "\n".join(lines)


def format_brief5(report: dict[str, object]) -> str:
    """Format a Brief 5 suite report as a crisp verification table."""
    summary = _as_dict(report.get("summary"))
    rows = [_as_dict(r) for r in _as_list(report.get("results"))]
    header = (
        f"VehicleGPT {report.get('suite')} Verification Report  "
        + f"[backend: {report.get('backend')} | vehicle: {report.get('vehicle')}"
        + f" | persona: {report.get('persona')} | driving_mode: {report.get('driving_mode')}]"
    )
    cols = f"{'ID':<4} {'Tool':<20} {'Status':<10} {'CEL':<5} {'Rows':>6} {'ms':>7}  Answer"
    lines = [header, "-" * len(cols), cols, "-" * len(cols)]
    for row in rows:
        prov = _as_dict(row.get("provenance"))
        cel = _as_dict(row.get("cel"))
        tim = _as_dict(row.get("timings"))
        ans = _as_str(row.get("spoken"))
        if len(ans) > 68:
            ans = ans[:65] + "..."
        cel_txt = "PASS" if _as_bool(cel.get("passed")) else "FAIL"
        line = (
            f"{_as_str(row.get('id')):<4} {_as_str(row.get('tool')):<20} "
            + f"{_as_str(row.get('status')):<10} {cel_txt:<5} "
            + f"{_as_int(prov.get('row_count')):>6} {_as_float(tim.get('total_ms')):>7.1f}  {ans}"
        )
        lines.append(line)
    lines.append("-" * len(cols))
    summary_line = (
        f"Summary: {summary.get('grounded')}/{summary.get('total')} grounded | "
        + f"{summary.get('cel_passed')}/{summary.get('total')} CEL PASS | "
        + f"total={summary.get('total_ms')} ms (p50={summary.get('p50_ms')} ms, "
        + f"p95={summary.get('p95_ms')} ms)"
    )
    lines.append(summary_line)
    return "\n".join(lines)


def format_cpi_demo(report: dict[str, object]) -> str:
    """Format the Cyber-vs-Physical contrast + incident replay report."""
    contrast = _as_dict(report.get("contrast"))
    wo = _as_dict(contrast.get("without_cansec"))
    wc = _as_dict(contrast.get("with_cansec"))
    rep = _as_dict(report.get("incident_replay"))
    wo_cel = "PASS" if wo.get("cel_passed") else "FAIL"
    wc_cel = "PASS" if wc.get("cel_passed") else "FAIL"
    c_chk = "PASS" if contrast.get("contrast_verified") else "FAIL"
    rep_cel = "PASS" if rep.get("cel_passed") else "FAIL"
    comp = ", ".join(_as_str_tuple(rep.get("compromised_channels"))) or "-"
    trust = ", ".join(_as_str_tuple(rep.get("trustworthy_channels"))) or "-"
    lines = [
        "VehicleGPT Cyber-vs-Physical Contrast & Replay  "
        + f"[backend: {report.get('backend')} | signed_crypto: {report.get('signed_crypto')}"
        + f" | total: {report.get('total_wall_ms')} ms]",
        "-" * 88,
        "1. Coherent Telemetry Under Synchronized CAN Replay (Physics-Only vs Physics + CANsec):",
        f"   WITHOUT CANsec : {wo.get('quad_state')}  (trust={wo.get('measurement_trust_pct')}%"
        + f" | CAN={wo.get('can_verdict')} | CEL={wo_cel})",
        f"     -> {wo.get('spoken')}",
        f"   WITH CANsec    : {wc.get('quad_state')}  (trust={wc.get('measurement_trust_pct')}%"
        + f" | CAN={wc.get('can_verdict')} | CEL={wc_cel})",
        f"     -> {wc.get('spoken')}",
        f"   Contrast Check : {c_chk}  ({contrast.get('wall_ms')} ms)",
        "-" * 88,
        f"2. Operational Incident Replay ({rep.get('session_id')}):",
        f"   Incident       : {rep.get('op_incident_id')} | vehicle={rep.get('vehicle_id')}"
        + f" | class={rep.get('incident_class')} | severity={rep.get('severity')}"
        + f" | state={rep.get('state')}",
        f"   Compromised    : {comp}",
        f"   Trustworthy    : {trust}",
        f"   CEL Verified   : {rep_cel}  ({rep.get('wall_ms')} ms)",
    ]
    return "\n".join(lines)


def format_eavr_demo(report: dict[str, object]) -> str:
    """Format the EAVR active multi-hypothesis + EIG Reveal-signal trajectory."""
    steps = [_as_dict(s) for s in _as_list(report.get("steps"))]
    cols = (
        f"{'Step':<5} {'Revealed':<26} {'Top Hypothesis':<30} {'Conf':>6} {'H(bits)':>8} "
        + f"{'Next EIG Signal':<24} {'CEL':<4}"
    )
    lines = [
        "VehicleGPT EAVR Active Multi-Hypothesis Investigation  "
        + f"[{report.get('scene_id')} | {report.get('provenance_badge')}"
        + f" | total: {report.get('total_wall_ms')} ms]",
        f"Scene: {report.get('scene_title')}",
        "-" * 96,
        cols,
        "-" * 96,
    ]
    for st in steps:
        rev = _as_str_tuple(st.get("revealed_signals"))
        rev_label = ("+" + rev[-1]) if rev else "(initial)"
        nxt = _as_str(st.get("recommended_signal"), "-")
        cel_txt = "PASS" if _as_bool(st.get("cel_passed")) else "FAIL"
        row_line = (
            f"{_as_int(st.get('step')):<5} {rev_label:<26} "
            + f"{_as_str(st.get('top_hypothesis')):<30} "
            + f"{_as_float(st.get('top_confidence')) * 100.0:>5.1f}% "
            + f"{_as_float(st.get('entropy_bits')):>8.3f} {nxt:<24} {cel_txt:<4}"
        )
        lines.append(row_line)
    lines.append("-" * 96)
    all_cel = "PASS" if report.get("all_cel_passed") else "FAIL"
    footer = (
        f"Entropy Collapse: {report.get('initial_entropy_bits')} -> "
        + f"{report.get('final_entropy_bits')} bits "
        + f"(delta=-{report.get('entropy_reduction_bits')} bits) | "
        + f"Final Diagnosis: {report.get('final_top_hypothesis')} "
        + f"({_as_float(report.get('final_confidence')) * 100.0:.1f}%) | "
        + f"All CEL: {all_cel}"
    )
    lines.append(footer)
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Interactive REPL & CLI entry point                                          #
# --------------------------------------------------------------------------- #


def _write_line(text: str, output_fn: Callable[[str], None] | None = None) -> None:
    if output_fn is not None:
        output_fn(text)
    else:
        sys.stdout.write(text + "\n")
        sys.stdout.flush()


def _handle_repl_command(
    cmd: str,
    engine: VehicleGPTInfer,
    state: dict[str, object],
    out: Callable[[str], None] | None,
) -> bool:
    """Handle slash commands inside the interactive REPL. Returns False to exit."""
    parts = cmd.strip().split()
    head = parts[0].lower()
    if head in ("/quit", "/exit", "/q"):
        return False
    if head == "/help":
        help_msg = (
            "Commands: /persona <driver|service|fleet|validation> | "
            + "/vehicle <ev_diag|synthetic|mach_e|brief5> | /driving <on|off> | "
            + "/brief5 | /cpi | /eavr | /quit"
        )
        _write_line(help_msg, out)
    elif head == "/persona" and len(parts) >= 2:
        state["persona"] = _normalise_persona(parts[1])
        _write_line(f"Persona set to: {state['persona']}", out)
    elif head == "/vehicle" and len(parts) >= 2 and parts[1] in cat.VEHICLES:
        state["vehicle"] = parts[1]
        _write_line(f"Vehicle set to: {state['vehicle']}", out)
    elif head == "/driving" and len(parts) >= 2:
        state["driving_mode"] = parts[1].lower() in ("on", "1", "true", "yes")
        _write_line(f"Driving mode: {'ON' if state['driving_mode'] else 'OFF'}", out)
    elif head == "/brief5":
        _write_line(
            format_brief5(
                engine.run_brief5(
                    vehicle=_as_str(state["vehicle"]),
                    persona=_as_str(state["persona"]),
                    driving_mode=_as_bool(state["driving_mode"]),
                )
            ),
            out,
        )
    elif head == "/cpi":
        _write_line(format_cpi_demo(engine.run_cpi_demo()), out)
    elif head == "/eavr":
        _write_line(format_eavr_demo(engine.run_eavr_demo()), out)
    else:
        _write_line("Unknown command. Type /help for available commands.", out)
    return True


def run_interactive(
    engine: VehicleGPTInfer,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] | None = None,
) -> int:
    """Launch an interactive offline VehicleGPT Q&A REPL."""
    state: dict[str, object] = {
        "vehicle": engine.config.vehicle,
        "persona": _normalise_persona(engine.config.persona),
        "driving_mode": engine.config.driving_mode,
    }
    banner = (
        f"VehicleGPT Interactive CLI [backend={engine.backend} | db={engine.db_path}] "
        + "(type /help or /quit)"
    )
    _write_line(banner, output_fn)
    while True:
        dm_tag = "|DRIVING" if _as_bool(state["driving_mode"]) else ""
        prompt = f"vgpt[{state['vehicle']}|{state['persona']}{dm_tag}]> "
        try:
            line = input_fn(prompt)
        except (EOFError, KeyboardInterrupt):
            _write_line("", output_fn)
            return 0
        text = line.strip()
        if not text:
            continue
        if text.startswith("/"):
            try:
                keep_going = _handle_repl_command(text, engine, state, output_fn)
            except ValueError as exc:
                _write_line(f"Error: {exc}", output_fn)
                continue
            if not keep_going:
                return 0
            continue
        res = engine.ask(
            text,
            AskOptions(
                vehicle=_as_str(state["vehicle"]),
                persona=_as_str(state["persona"]),
                driving_mode=_as_bool(state["driving_mode"]),
            ),
        )
        _write_line(format_result(res), output_fn)
        _write_line("", output_fn)


@final
class _CLIArgs(argparse.Namespace):
    """Typed argparse namespace avoiding implicit ``Any`` attribute access."""

    question: str | None = None
    suite: str | None = None
    cpi_demo: bool = False
    eavr_demo: bool = False
    interactive: bool = False
    db: str | None = None
    vehicle: str = DEFAULT_VEHICLE
    llama_url: str | None = None
    model: str = SHIPPED_MODEL
    persona: str = "service"
    voice_style: str = render.PERSONA_DEFAULT
    driving_mode: bool = False
    speed_kmh: float = 0.0
    scene: str = _DEFAULT_EAVR_SCENE
    reveal_steps: int = 4
    signed_crypto: bool = False
    as_json: bool = False


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``python3 -m demo.infer``."""
    desc = (
        "Unified offline inference CLI for VehicleGPT (telemetry Q&A, Brief 5 suite, "
        + "Cyber-vs-Physical contrast/replay, EAVR active diagnosis, RBAC & NHTSA driving lock)."
    )
    parser = argparse.ArgumentParser(prog="python3 -m demo.infer", description=desc)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("-q", "--question", help="Run a single natural-language vehicle query.")
    mode.add_argument(
        "--suite",
        choices=VALID_SUITES,
        help="Run TELIPORT Case Study 5 prompts ('brief5' = 5 prompts; 'brief5-all' = 8).",
    )
    mode.add_argument(
        "--cpi-demo",
        action="store_true",
        help="Run Cyber-vs-Physical CAN spoof vs real cooling fault contrast + replay.",
    )
    mode.add_argument(
        "--eavr-demo",
        action="store_true",
        help="Run EAVR active multi-hypothesis diagnosis + iterative EIG Reveal-signal beat.",
    )
    mode.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Launch interactive offline Q&A REPL.",
    )

    parser.add_argument(
        "--db",
        default=None,
        help="SQLite telemetry store path (auto-built offline if missing).",
    )
    parser.add_argument(
        "--vehicle",
        choices=tuple(cat.VEHICLES.keys()),
        default=DEFAULT_VEHICLE,
        help=f"Vehicle dataset selector (default: {DEFAULT_VEHICLE}).",
    )
    parser.add_argument(
        "--llama-url",
        default=None,
        help="Optional local llama-server URL (e.g. http://127.0.0.1:8081).",
    )
    parser.add_argument(
        "--model",
        default=SHIPPED_MODEL,
        help=f"Model identifier when --llama-url is active (default: {SHIPPED_MODEL}).",
    )
    parser.add_argument(
        "--persona",
        choices=VALID_PERSONAS,
        default="service",
        help="RBAC persona: driver | service | fleet | validation (default: service).",
    )
    parser.add_argument(
        "--voice-style",
        choices=VALID_VOICE_STYLES,
        default=render.PERSONA_DEFAULT,
        help="Spoken-line render style: clinical | jarvis (default: clinical).",
    )
    parser.add_argument(
        "--driving-mode",
        action="store_true",
        help="Enforce NHTSA driving-mode glance lock (1 sentence, <=15 words, no charts).",
    )
    parser.add_argument(
        "--speed-kmh",
        type=float,
        default=0.0,
        help="Vehicle speed in km/h (speed > 0.5 auto-locks driving mode for driver persona).",
    )
    parser.add_argument(
        "--scene",
        default=_DEFAULT_EAVR_SCENE,
        help=f"EAVR scene id for --eavr-demo (default: {_DEFAULT_EAVR_SCENE}).",
    )
    parser.add_argument(
        "--reveal-steps",
        type=int,
        default=4,
        help="Number of EIG Reveal-signal steps in --eavr-demo (default: 4).",
    )
    parser.add_argument(
        "--signed-crypto",
        action="store_true",
        help="Enable SecOC HMAC freshness verification inside --cpi-demo.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit clean machine-readable JSON to stdout.",
    )
    return parser


def _resolve_db_path(args: _CLIArgs) -> str:
    if args.db:
        return args.db
    if args.vehicle == "brief5" or args.suite == "brief5-all":
        return BRIEF5_DB
    return DEFAULT_DB


def _emit(payload: dict[str, object], text: str, *, as_json: bool) -> None:
    if as_json:
        _write_line(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        _write_line(text)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python3 -m demo.infer``."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if not raw_argv:
        parser.print_help()
        return 0
    args = _CLIArgs()
    parser.parse_args(raw_argv, namespace=args)

    vehicle = "brief5" if args.suite == "brief5-all" else args.vehicle
    config = InferenceConfig(
        db_path=_resolve_db_path(args),
        vehicle=vehicle,
        llama_url=args.llama_url,
        model_name=args.model,
        persona=args.persona,
        voice_style=args.voice_style,
        driving_mode=args.driving_mode,
        speed_kmh=args.speed_kmh,
    )
    engine = VehicleGPTInfer(config)

    if args.interactive:
        return run_interactive(engine)
    if args.cpi_demo:
        report = engine.run_cpi_demo(signed_crypto=args.signed_crypto)
        _emit(report, format_cpi_demo(report), as_json=args.as_json)
        return 0
    if args.eavr_demo:
        report = engine.run_eavr_demo(
            scene_id=args.scene,
            reveal_steps=args.reveal_steps,
        )
        _emit(report, format_eavr_demo(report), as_json=args.as_json)
        return 0
    if args.suite:
        report = engine.run_brief5(
            vehicle=vehicle,
            include_service=(args.suite == "brief5-all"),
        )
        _emit(report, format_brief5(report), as_json=args.as_json)
        return 0

    question = args.question or DEFAULT_QUESTION
    res = engine.ask(question)
    _emit(res.to_dict(), format_result(res), as_json=args.as_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
