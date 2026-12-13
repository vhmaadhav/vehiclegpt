"""Deterministic DTC- and CAN-state safety gate (Phase A6 / Security #5, DriveSafe taxonomy).

Pure function of CAN state and active DTCs (<2 ms, zero LLM involvement). Enforces:
  1. Severity classification: STOP_SAFELY > PULL_OVER_SOON > DRIVE_CAUTION > NOMINAL.
  2. Driving-mode UI lock (`driving_ui_locked = True` whenever speed_kmh > 0 or gear != 'P').
  3. Clarify-gate suppression (`allow_clarify = False` whenever severity != NOMINAL).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

# Critical DTCs requiring immediate safe stop (HV thermal runaway, HV isolation, brake failure)
CRITICAL_STOP_DTCS = frozenset(("P0A80", "P0A1F", "P0AA6", "P0A0F", "C0035", "C0040", "C1201"))
# Warning DTCs requiring service / pull-over soon (cooling pump, inverter derate, ADAS sensor fault)
PULL_OVER_DTCS = frozenset(("P0A7F", "P0A94", "P0113", "P0118", "U0100", "U0121", "C1A67"))


@dataclass(frozen=True)
class SafetyDecision:
    severity: str               # STOP_SAFELY | PULL_OVER_SOON | DRIVE_CAUTION | NOMINAL
    driving_ui_locked: bool     # True -> render layer must enforce 1 sentence, <=1 glance card
    allow_clarify: bool         # False -> never ask clarification chips on active safety conditions
    action_text: str            # Deterministic one-sentence driver guidance
    triggered_rules: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "driving_ui_locked": self.driving_ui_locked,
            "allow_clarify": self.allow_clarify,
            "action_text": self.action_text,
            "triggered_rules": list(self.triggered_rules),
        }


def evaluate_safety_gate(
    *,
    speed_kmh: float = 0.0,
    gear: str = "P",
    battery_temp_c: float = 28.0,
    soc_pct: float = 65.0,
    active_dtcs: Sequence[str] = (),
    adas_state: str = "OFF",
    brake_fault: bool = False,
    hv_isolation_fault: bool = False,
    motion_state_known: bool = True,
) -> SafetyDecision:
    """Pure deterministic safety gate over CAN state and active DTCs.

    Fail-closed on unknown motion state: `motion_state_known=False` locks the driving UI.
    """
    gear_norm = str(gear or "D").strip().upper()
    adas_norm = str(adas_state or "OFF").strip().upper()
    dtcs = {str(c).strip().upper() for c in (active_dtcs or ()) if str(c).strip()}

    # Fail-closed driving UI lock: locked if moving, not in Park, or motion state unknown
    driving_ui_locked = (not motion_state_known) or (float(speed_kmh) > 0.5) or (gear_norm != "P")

    rules: list[str] = []

    # Tier 1: STOP_SAFELY (immediate hazard)
    if hv_isolation_fault:
        rules.append("HV_ISOLATION_FAULT")
    if brake_fault:
        rules.append("BRAKE_SYSTEM_FAULT")
    if float(battery_temp_c) >= 60.0:
        rules.append("BATTERY_THERMAL_CRITICAL")
    crit_hits = sorted(dtcs & CRITICAL_STOP_DTCS)
    for c in crit_hits:
        rules.append(f"CRITICAL_DTC:{c}")
    if rules:
        return SafetyDecision(
            severity="STOP_SAFELY",
            driving_ui_locked=driving_ui_locked,
            allow_clarify=False,
            action_text="Stop safely as soon as possible and switch off the vehicle; do not continue driving.",
            triggered_rules=tuple(rules),
        )

    # Tier 2: PULL_OVER_SOON (active warning / ADAS takeover / elevated pack temp / low SoC)
    if float(battery_temp_c) >= 50.0:
        rules.append("BATTERY_OVERHEAT_WARN")
    if adas_norm in ("TAKEOVER_REQ", "FAULT"):
        rules.append(f"ADAS_{adas_norm}")
    if float(soc_pct) <= 5.0:
        rules.append("SOC_CRITICAL_LOW")
    warn_hits = sorted(dtcs & PULL_OVER_DTCS)
    for c in warn_hits:
        rules.append(f"WARNING_DTC:{c}")
    if rules:
        return SafetyDecision(
            severity="PULL_OVER_SOON",
            driving_ui_locked=driving_ui_locked,
            allow_clarify=False,
            action_text="Take manual control and pull over when safe to inspect the active vehicle warning.",
            triggered_rules=tuple(rules),
        )

    # Tier 3: DRIVE_CAUTION (moderate temp, low SoC <= 15%, or other non-critical DTCs)
    if float(battery_temp_c) >= 45.0:
        rules.append("BATTERY_TEMP_ELEVATED")
    if float(soc_pct) <= 15.0:
        rules.append("SOC_LOW")
    if dtcs:
        rules.append(f"OTHER_DTC:{','.join(sorted(dtcs))}")
    if rules:
        return SafetyDecision(
            severity="DRIVE_CAUTION",
            driving_ui_locked=driving_ui_locked,
            allow_clarify=False,
            action_text="Drive with caution and schedule a service or charging stop soon.",
            triggered_rules=tuple(rules),
        )

    # Tier 4: NOMINAL
    return SafetyDecision(
        severity="NOMINAL",
        driving_ui_locked=driving_ui_locked,
        allow_clarify=True,
        action_text="All monitored safety interlocks are nominal.",
        triggered_rules=(),
    )
