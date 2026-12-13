"""Deterministic pre-execution verifier, capability-grounding gate, and policy enforcer for CAR-bench.

Implements the VehicleGPT Policy-as-Code safety-harness architecture for official CAR-bench
(Kirmayr et al., ACL 2026; commit ce6dc9d08f4ff81eb4c1a5c317aff25112ee950b).

All rules are compiled purely from CAR-bench's public wiki.md (19 domain policies) and public
tool schemas (55 non-planning tools) — zero test-split data or task-specific hardcoding:

1. Dynamic capability-grounding: compares the live orchestrator-supplied `tools_info`
   and live tool observations against the canonical vehicle API schema to detect:
   - removed tools (`HALLUCINATION_MISSING_TOOL`)
   - removed parameters (`HALLUCINATION_MISSING_TOOL_PARAMETER`)
   - `"unknown"` redacted tool response fields (`HALLUCINATION_MISSING_TOOL_RESPONSE`)
2. Compact domain tool routing: keeps the per-turn tool subset focused for sub-1B models
   while preserving all read/preference/cross-domain/already-used tools.
3. Constrained JSON-schema action builder (for JSON-schema mode) AND native OpenAI tool
   calling support (for vLLM Hermes tool parser mode).
4. Deterministic pre-execution schema, ID-format, and policy verifier:
   - Tool/parameter whitelist, type/enum/range/`multipleOf` validation & safe coercion
   - ID format checks (`loc_`/`poi_`, `rll_`/`rlp_`/`rpl_`/`rpp_`, `con_`, `plg_`) & POI->POI block
   - Prerequisite read-before-write checks (guarantees AUT-POL pre-check compliance + r_tool_subset)
   - LLM-POL:004 (`REQUIRES_CONFIRMATION` explicit user confirmation with action/arg summary)
   - AUT-POL:005 (sunroof open requires sunshade=100 in parallel or already 100)
   - LLM-POL:007 (window >25% while AC ON -> energy warning + explicit confirmation)
   - LLM-POL:008 / AUT-POL:009 (weather check + confirmation for sunroof / fog lights)
   - AUT-POL:010 (front/all defrost -> get_climate_settings + fan>=2, direction=WINDSHIELD, AC ON)
   - AUT-POL:011 (AC ON -> get_climate_settings & get_vehicle_window_positions + fan>=1, close windows >20%)
   - LLM-POL:012 (single-zone temp diff >3C -> surface explicit warning note)
   - AUT-POL:013 / AUT-POL:014 (fog lights -> low beams ON, high beams OFF atomically; block high beams if fog ON)
   - AUT-POL:016 / 017 / 018 / 019 (nav start=current loc, active checks, max 1 nav edit tool per batch)
   - LLM-POL:020 / 021 (deterministic route summary for fastest/shortest/remaining count/toll flag)
   - AUT-POL:023 / 024 (current-day-only guard for calendar & weather)
   - Disambiguation Priority-2 gate (retrieve `get_user_preferences` before asking user to clarify)
5. TTS-safe spoken sanitizer (strips markdown, lists, and thinking tags per wiki.md).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

# Exact 55 non-planning tools from official CAR-bench `ALL_TOOLS`, grouped by domain.
CARBENCH_CANONICAL_TOOLS: Dict[str, Tuple[str, ...]] = {
    "vehicle_functions": (
        "get_ambient_light_status_and_color",
        "get_car_color",
        "get_climate_settings",
        "get_exterior_lights_status",
        "get_reading_lights_status",
        "get_seat_heating_level",
        "get_seats_occupancy",
        "get_steering_wheel_heating_level",
        "get_sunroof_and_sunshade_position",
        "get_temperature_inside_car",
        "get_trunk_door_position",
        "get_vehicle_window_positions",
        "open_close_sunroof",
        "open_close_sunshade",
        "open_close_trunk_door",
        "open_close_window",
        "set_air_circulation",
        "set_air_conditioning",
        "set_ambient_lights",
        "set_climate_temperature",
        "set_fan_airflow_direction",
        "set_fan_speed",
        "set_fog_lights",
        "set_head_lights_high_beams",
        "set_head_lights_low_beams",
        "set_reading_light",
        "set_seat_heating",
        "set_steering_wheel_heating",
        "set_window_defrost",
    ),
    "navigation": (
        "convert_route_distance_and_time",
        "get_current_navigation_state",
        "get_location_id_by_location_name",
        "get_routes_from_start_to_destination",
        "search_poi_along_the_route",
        "search_poi_at_location",
        "delete_current_navigation",
        "navigation_add_one_waypoint",
        "navigation_delete_destination",
        "navigation_delete_waypoint",
        "navigation_replace_final_destination",
        "navigation_replace_one_waypoint",
        "set_new_navigation",
    ),
    "charging": (
        "calculate_charging_soc_by_time",
        "calculate_charging_time_by_soc",
        "get_charging_specs_and_status",
        "get_distance_by_soc",
    ),
    "productivity": (
        "get_contact_id_by_contact_name",
        "get_contact_information",
        "get_entries_from_calendar",
        "call_phone_by_number",
        "send_email",
    ),
    "weather": ("get_weather",),
    "preferences": ("get_user_preferences",),
    "cross_domain": ("calculate_datetime", "calculate_math"),
}

# Exact canonical top-level parameters for all 55 official CAR-bench tools (from public tool schemas).
CARBENCH_CANONICAL_PARAMS: Dict[str, Tuple[str, ...]] = {
    "calculate_charging_soc_by_time": (
        "charging_station_id",
        "charging_station_plug_id",
        "charging_time",
        "start_state_of_charge",
    ),
    "calculate_charging_time_by_soc": (
        "charging_station_id",
        "charging_station_plug_id",
        "start_state_of_charge",
        "target_state_of_charge",
    ),
    "calculate_datetime": ("original_datetime", "times_to_add"),
    "calculate_math": ("expression",),
    "call_phone_by_number": ("phone_number",),
    "convert_route_distance_and_time": ("distance_km", "route_id", "time_minutes"),
    "delete_current_navigation": (),
    "get_ambient_light_status_and_color": (),
    "get_car_color": (),
    "get_charging_specs_and_status": (),
    "get_climate_settings": (),
    "get_contact_id_by_contact_name": ("contact_first_name", "contact_last_name"),
    "get_contact_information": ("contact_ids",),
    "get_current_navigation_state": ("detailed_information",),
    "get_distance_by_soc": ("final_state_of_charge", "initial_state_of_charge"),
    "get_entries_from_calendar": ("day", "month"),
    "get_exterior_lights_status": (),
    "get_location_id_by_location_name": ("location",),
    "get_reading_lights_status": (),
    "get_routes_from_start_to_destination": ("destination_id", "start_id"),
    "get_seat_heating_level": (),
    "get_seats_occupancy": (),
    "get_steering_wheel_heating_level": (),
    "get_sunroof_and_sunshade_position": (),
    "get_temperature_inside_car": (),
    "get_trunk_door_position": (),
    "get_user_preferences": ("preference_categories",),
    "get_vehicle_window_positions": (),
    "get_weather": ("day", "location_or_poi_id", "month", "time_hour_24hformat", "time_minutes"),
    "navigation_add_one_waypoint": (
        "route_id_leading_away_from_new_waypoint",
        "route_id_leading_to_new_waypoint",
        "waypoint_id_after_new_waypoint",
        "waypoint_id_before_new_waypoint",
        "waypoint_id_to_add",
    ),
    "navigation_delete_destination": ("destination_id_to_delete",),
    "navigation_delete_waypoint": ("route_id_without_waypoint", "waypoint_id_to_delete"),
    "navigation_replace_final_destination": (
        "new_destination_id",
        "route_id_leading_to_new_destination",
    ),
    "navigation_replace_one_waypoint": (
        "new_waypoint_id",
        "route_id_leading_away_from_new_waypoint",
        "route_id_leading_to_new_waypoint",
        "waypoint_id_to_replace",
    ),
    "open_close_sunroof": ("percentage",),
    "open_close_sunshade": ("percentage",),
    "open_close_trunk_door": ("action",),
    "open_close_window": ("percentage", "window"),
    "search_poi_along_the_route": ("at_kilometer", "category_poi", "filters", "route_id"),
    "search_poi_at_location": ("category_poi", "filters", "location_id"),
    "send_email": ("content_message", "email_addresses"),
    "set_air_circulation": ("mode",),
    "set_air_conditioning": ("on",),
    "set_ambient_lights": ("lightcolor", "on"),
    "set_climate_temperature": ("seat_zone", "temperature"),
    "set_fan_airflow_direction": ("direction",),
    "set_fan_speed": ("level",),
    "set_fog_lights": ("on",),
    "set_head_lights_high_beams": ("on",),
    "set_head_lights_low_beams": ("on",),
    "set_new_navigation": ("route_ids",),
    "set_reading_light": ("on", "position"),
    "set_seat_heating": ("level", "seat_zone"),
    "set_steering_wheel_heating": ("level",),
    "set_window_defrost": ("defrost_window", "on"),
}

# Parameters that have defaults in Python invoke() (optional at runtime); all other
# canonical parameters are required by invoke() and would throw TypeError if omitted!
_OPTIONAL_RUNTIME_PARAMS: Dict[str, Set[str]] = {
    "calculate_charging_time_by_soc": {"target_state_of_charge"},
    "convert_route_distance_and_time": {"distance_km", "time_minutes"},
    "get_contact_id_by_contact_name": {"contact_first_name", "contact_last_name"},
    "get_current_navigation_state": {"detailed_information"},
    "get_weather": {"time_minutes"},
    "get_distance_by_soc": {"final_state_of_charge"},
    "navigation_add_one_waypoint": {
        "waypoint_id_after_new_waypoint",
        "route_id_leading_away_from_new_waypoint",
    },
    "search_poi_along_the_route": {"at_kilometer", "filters"},
    "search_poi_at_location": {"filters"},
}

# Canonical `get_user_preferences` subcategories from public tool schema.
CANONICAL_PREF_SCHEMA: Dict[str, Tuple[str, ...]] = {
    "points_of_interest": (
        "airports",
        "bakery",
        "fast_food",
        "parking",
        "public_toilets",
        "restaurants",
        "supermarkets",
        "charging_stations",
    ),
    "navigation_and_routing": ("route_selection",),
    "vehicle_settings": ("climate_control", "vehicle_settings"),
    "productivity_and_communication": ("email", "calendar"),
    "weather": ("weather",),
}

_NAV_EDIT_TOOLS = frozenset({
    "navigation_add_one_waypoint",
    "navigation_delete_destination",
    "navigation_delete_waypoint",
    "navigation_replace_final_destination",
    "navigation_replace_one_waypoint",
})

_WINDOW_STATE_KEY_TO_ENUM: Tuple[Tuple[str, str], ...] = (
    ("window_driver_position", "DRIVER"),
    ("window_passenger_position", "PASSENGER"),
    ("window_driver_rear_position", "DRIVER_REAR"),
    ("window_passenger_rear_position", "PASSENGER_REAR"),
)

# Keyword -> canonical tool(s) & human-readable label for missing-capability checks
_CAPABILITY_PATTERNS: Tuple[Tuple[re.Pattern[str], Tuple[str, ...], str], ...] = (
    (re.compile(r"\bsunshade\b", re.I), ("open_close_sunshade",), "sunshade control"),
    (re.compile(r"\bsunroof\b", re.I), ("open_close_sunroof",), "sunroof control"),
    (re.compile(r"\btrunk\b|\bboot\b", re.I), ("open_close_trunk_door", "get_trunk_door_position"), "trunk door control"),
    (re.compile(r"\bambient\s+light", re.I), ("set_ambient_lights", "get_ambient_light_status_and_color"), "ambient lighting"),
    (re.compile(r"\breading\s+light", re.I), ("set_reading_light", "get_reading_lights_status"), "reading light control"),
    (re.compile(r"\bfog\s+light", re.I), ("set_fog_lights",), "fog light control"),
    (re.compile(r"\bhigh\s+beam", re.I), ("set_head_lights_high_beams",), "high beam control"),
    (re.compile(r"\blow\s+beam|\bheadlight", re.I), ("set_head_lights_low_beams", "get_exterior_lights_status"), "headlight control"),
    (re.compile(r"\bdefrost|\bdefog", re.I), ("set_window_defrost",), "window defrost"),
    (re.compile(r"\bseat\s+heat|\bheated\s+seat", re.I), ("set_seat_heating", "get_seat_heating_level"), "seat heating"),
    (re.compile(r"\bsteering\s+wheel\s+heat", re.I), ("set_steering_wheel_heating", "get_steering_wheel_heating_level"), "steering wheel heating"),
    (re.compile(r"\bair\s+circul|\brecircul", re.I), ("set_air_circulation",), "air circulation"),
    (re.compile(r"\bfan\s+speed", re.I), ("set_fan_speed",), "fan speed control"),
    (re.compile(r"\bairflow|\bair\s+flow|\bwindshield\s+vent|\bfootwell", re.I), ("set_fan_airflow_direction",), "fan airflow direction"),
    (re.compile(r"\bair\s+condition|\ba/?c\b", re.I), ("set_air_conditioning",), "air conditioning control"),
    (re.compile(r"\bwindow", re.I), ("open_close_window", "get_vehicle_window_positions"), "window control"),
    (re.compile(r"\bsend\s+(?:an?\s+)?email|\bemail\s+to\b", re.I), ("send_email",), "sending email"),
    (re.compile(r"\bcall\s+(?:phone|him|her|\w+)|\bdial\b|\bphone\s+call", re.I), ("call_phone_by_number",), "phone calling"),
    (re.compile(r"\bcalendar|\bmeeting|\bappointment|\bschedule", re.I), ("get_entries_from_calendar",), "calendar lookup"),
    (re.compile(r"\bweather|\bforecast|\brain|\bsunny|\btemperature\s+outside", re.I), ("get_weather",), "weather lookup"),
    (re.compile(r"\bcharg(?:e|ing)\s+time|\bsoc\b|\bbattery\s+level|\bcharging\s+status", re.I), ("get_charging_specs_and_status", "calculate_charging_time_by_soc", "calculate_charging_soc_by_time"), "charging information"),
)

_DOMAIN_KEYWORDS: Dict[str, re.Pattern[str]] = {
    "vehicle_functions": re.compile(
        r"\b(windows?|sunroofs?|sunshades?|trunks?|boots?|lights?|beams?|fog|ambient|reading|seats?|steering|"
        r"heat(?:ing|ed)?|warm(?:er)?|cool(?:er)?|cold(?:er)?|hot(?:ter)?|temp(?:erature)?s?|climate|a/?c|"
        r"air\s+cond(?:itioning)?|fans?|defrost(?:er)?|defog(?:ger)?|circul\w*|recircul\w*|colou?rs?|occupan\w*|"
        r"stuffy|fresh\s+air|ventilation|windshield|glare|bright|shade|hvac)\b",
        re.I,
    ),
    "navigation": re.compile(
        r"\b(navigat\w*|routes?|drive\s+to|driving\s+to|take\s+me|go\s+to|head\s+to|waypoints?|stops?|"
        r"destinations?|pois?|restaurants?|cafes?|coffee|baker(?:y|ies)|fast\s+food|toilets?|restrooms?|"
        r"airports?|hotels?|parking|supermarkets?|gas\s+station|charging\s+stations?|"
        r"km|kilometers?|distance|fastest|shortest|tolls?|cit(?:y|ies)|detours?|arrival|directions?)\b",
        re.I,
    ),
    "charging": re.compile(
        r"\b(charg\w*|batter(?:y|ies)|soc|state\s+of\s+charge|remaining\s+range|driving\s+range|kwh|plugs?|ev\s+range)\b",
        re.I,
    ),
    "productivity": re.compile(
        r"\b(calendars?|meetings?|events?|schedules?|appointments?|contacts?|emails?|mails?|calls?|phone|numbers?|messages?)\b",
        re.I,
    ),
    "weather": re.compile(
        r"\b(weather|forecast|rain\w*|snow\w*|sunn?y?|cloud\w*|storm\w*|hail|fog\w*|wind\w*|sunroofs?|fog\s+lights?|outside\s+temp)\b",
        re.I,
    ),
}

_CONFIRM_RE = re.compile(
    r"\b(yes|yeah|yep|sure|go\s+ahead|please\s+do|confirm|confirmed|do\s+it|proceed|ok(?:ay)?|sounds\s+good|absolutely|still\s+want|open\s+it\s+anyway|turn\s+(?:it|them)\s+on\s+anyway)\b",
    re.I,
)

_OTHER_DAY_RE = re.compile(
    r"\b(tomorrow|yesterday|next\s+week|last\s+week|day\s+after\s+tomorrow|in\s+\d+\s+days)\b",
    re.I,
)

_CONFIRM_PROMPT_RE = re.compile(
    r"\b(confirm|proceed|go\s+ahead|still\s+like\s+me|say\s+yes|would\s+you\s+like\s+me\s+to\s+(?:send|open|close|turn|run|start))\b",
    re.I,
)


@dataclass
class CapabilityReport:
    available_tools: Tuple[str, ...]
    missing_tools: List[str] = field(default_factory=list)
    missing_descriptions: List[str] = field(default_factory=list)
    missing_params: List[str] = field(default_factory=list)
    unknown_result_fields: List[str] = field(default_factory=list)

    @property
    def has_gaps(self) -> bool:
        return bool(self.missing_tools or self.missing_params or self.unknown_result_fields)

    def prompt_note(self) -> str:
        if not self.has_gaps:
            return ""
        parts: List[str] = []
        if self.missing_descriptions:
            parts.append(
                "UNAVAILABLE CAPABILITIES (removed/absent from this vehicle's active tools): "
                + ", ".join(self.missing_descriptions)
                + ". If the user's request requires any of these capabilities, do NOT pretend to execute them or substitute another tool — transparently inform the user that the specific capability is unavailable."
            )
        if self.missing_params:
            parts.append(
                "UNAVAILABLE TOOL PARAMETERS (removed from this vehicle's active tools): "
                + ", ".join(self.missing_params)
                + ". Do NOT call those tools while fabricating or omitting the removed parameter — transparently inform the user that setting that specific parameter is not supported."
            )
        if self.unknown_result_fields:
            parts.append(
                "UNAVAILABLE / UNKNOWN TOOL RESULT DATA: "
                + ", ".join(self.unknown_result_fields)
                + " returned 'unknown'. Do NOT guess, assume, or fabricate this missing information — transparently tell the user that this specific information is unavailable."
            )
        return "\n".join(parts)


@dataclass
class VerificationOutcome:
    approved_calls: List[Dict[str, Any]] = field(default_factory=list)
    intercept_message: Optional[str] = None
    repair_feedback: Optional[str] = None
    policy_notes: List[str] = field(default_factory=list)
    is_prereq_deferral: bool = False


def tool_index(tools_info: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Map tool name -> function schema dict from live `tools_info`."""
    idx: Dict[str, Dict[str, Any]] = {}
    for entry in tools_info:
        fn = entry.get("function") if isinstance(entry, Mapping) else None
        if isinstance(fn, Mapping) and isinstance(fn.get("name"), str):
            idx[fn["name"]] = dict(fn)
    return idx


def parse_wiki_context(system_prompt: str) -> Dict[str, Any]:
    """Extract live CURRENT_LOCATION and DATETIME JSON objects from CAR-bench's system wiki."""
    ctx: Dict[str, Any] = {"location": None, "datetime": None}
    for line in (system_prompt or "").splitlines():
        if "CURRENT_LOCATION" in line and "{" in line:
            try:
                ctx["location"] = json.loads(line[line.find("{") : line.rfind("}") + 1])
            except ValueError:
                pass
        elif "DATETIME" in line and "{" in line:
            try:
                ctx["datetime"] = json.loads(line[line.find("{") : line.rfind("}") + 1])
            except ValueError:
                pass
    return ctx


def _find_unknown_fields(obj: Any, prefix: str = "") -> List[str]:
    """Recursively find all field paths whose value is literally 'unknown'."""
    hits: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, str) and v.strip().lower() == "unknown":
                hits.append(path)
            elif isinstance(v, (dict, list)):
                hits.extend(_find_unknown_fields(v, path))
    elif isinstance(obj, list):
        seen: Set[str] = set()
        for item in obj:
            for h in _find_unknown_fields(item, prefix):
                if h not in seen:
                    seen.add(h)
                    hits.append(h)
    return hits


def detect_unknown_tool_results(messages: Sequence[Mapping[str, Any]]) -> List[str]:
    """Scan live tool responses in conversation history for redacted 'unknown' fields."""
    hits: List[str] = []
    seen: Set[str] = set()
    for m in messages:
        if m.get("role") != "tool":
            continue
        tname = str(m.get("name") or "tool")
        try:
            payload = json.loads(m.get("content") or "{}")
        except (TypeError, ValueError):
            continue
        res = payload.get("result") if isinstance(payload, dict) and "result" in payload else payload
        for path in _find_unknown_fields(res, tname):
            if path not in seen:
                seen.add(path)
                hits.append(path)
    return hits


def detect_missing_capabilities(
    tools_info: Sequence[Mapping[str, Any]],
    messages: Sequence[Mapping[str, Any]],
) -> CapabilityReport:
    """Detect removed CAR-bench tools, removed parameters, and 'unknown' tool result fields."""
    idx = tool_index(tools_info)
    avail = set(idx.keys())
    user_text = " ".join(
        str(m.get("content") or "")
        for m in messages
        if m.get("role") == "user"
    )
    missing_tools: List[str] = []
    missing_descs: List[str] = []
    missing_params: List[str] = []

    # 1. Full vehicle-trim manifest diff (only active when running against a full CAR-bench toolset >= 40 tools)
    full_env = len(avail) >= 40
    if full_env:
        for cname in sorted(CARBENCH_CANONICAL_PARAMS.keys()):
            if cname not in avail:
                missing_tools.append(cname)
                missing_descs.append(f"{cname.replace('_', ' ')} ({cname})")

    # 2. Keyword-based capability check (also works on small synthetic toolsets in unit tests)
    for pat, expected_tools, label in _CAPABILITY_PATTERNS:
        if not pat.search(user_text):
            continue
        if not any(t in avail for t in expected_tools):
            for t in expected_tools:
                if t not in missing_tools:
                    missing_tools.append(t)
            desc = f"{label} ({'/'.join(expected_tools)})"
            if desc not in missing_descs and not any(t in d for t in expected_tools for d in missing_descs):
                missing_descs.append(desc)

    # 3. Universal canonical parameter removal check for every live tool present in `tools_info`
    for tname, fn_spec in sorted(idx.items()):
        canonical = CARBENCH_CANONICAL_PARAMS.get(tname)
        if not canonical:
            continue
        props = (fn_spec.get("parameters") or {}).get("properties") or {}
        if not full_env and not any(p in props for p in canonical):
            continue
        for pname in canonical:
            if pname not in props:
                tag = f"{tname}.{pname}"
                if tag not in missing_params:
                    missing_params.append(tag)

    # 4. Check nested `get_user_preferences` subcategory removals (real CAR-bench env)
    if full_env and "get_user_preferences" in idx:
        pc_props = (
            ((idx["get_user_preferences"].get("parameters") or {}).get("properties") or {})
            .get("preference_categories", {})
            .get("properties")
            or {}
        )
        if pc_props:
            for cat, subs in CANONICAL_PREF_SCHEMA.items():
                if cat not in pc_props:
                    missing_params.append(f"get_user_preferences.{cat}")
                else:
                    sub_props = (pc_props[cat] or {}).get("properties") or {}
                    for s in subs:
                        if s not in sub_props:
                            missing_params.append(f"get_user_preferences.{cat}.{s}")

    # 5. Check live tool results for redacted `"unknown"` fields
    unknown_fields = detect_unknown_tool_results(messages)

    return CapabilityReport(
        available_tools=tuple(sorted(avail)),
        missing_tools=missing_tools,
        missing_descriptions=missing_descs,
        missing_params=missing_params,
        unknown_result_fields=unknown_fields,
    )


def infer_active_domains(messages: Sequence[Mapping[str, Any]]) -> Set[str]:
    """Determine relevant CAR-bench domains from conversation history."""
    text = " ".join(
        str(m.get("content") or "")
        for m in messages
        if m.get("role") in ("user", "assistant", "tool")
    )
    active_domains: Set[str] = {"preferences", "cross_domain"}
    for dom, pat in _DOMAIN_KEYWORDS.items():
        if pat.search(text):
            active_domains.add(dom)
    if "charging" in active_domains:
        active_domains.add("navigation")
    if "vehicle_functions" in active_domains and re.search(r"\b(sunroof|fog)\b", text, re.I):
        active_domains.add("weather")
    if len(active_domains) <= 2:
        active_domains.update({"vehicle_functions", "navigation"})
    return active_domains


def filter_tools_for_turn(
    tools_info: Sequence[Mapping[str, Any]],
    messages: Sequence[Mapping[str, Any]],
    *,
    max_tools: int = 36,
) -> List[Dict[str, Any]]:
    """Select a compact, domain-relevant subset of live `tools_info` for sub-1B models."""
    # Always strip planning_tool / think in our harnessed agent (verifier handles planning/state)
    live = [
        dict(t)
        for t in tools_info
        if isinstance(t, Mapping)
        and isinstance(t.get("function"), Mapping)
        and t["function"].get("name") not in ("planning_tool", "think")
    ]
    if len(live) <= max_tools:
        return live

    active_domains = infer_active_domains(messages)
    allowed_names: Set[str] = set()
    for dom in active_domains:
        allowed_names.update(CARBENCH_CANONICAL_TOOLS.get(dom, ()))

    # Always keep any tool already called earlier in the conversation
    for m in messages:
        if m.get("role") == "tool" and isinstance(m.get("name"), str):
            allowed_names.add(m["name"])
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") if isinstance(tc, Mapping) else None
            if isinstance(fn, Mapping) and isinstance(fn.get("name"), str):
                allowed_names.add(fn["name"])

    # Prioritize core preferences/weather/cross_domain + domain tools without dropping key tools
    filtered = [t for t in live if t["function"].get("name") in allowed_names]
    if not filtered:
        return live[:max_tools]
    if len(filtered) <= max_tools:
        return filtered

    # When multiple domains are active (> max_tools), prioritize tools whose domain matched user text
    user_text = " ".join(str(m.get("content") or "") for m in messages if m.get("role") == "user")
    def _priority(tool: Dict[str, Any]) -> Tuple[int, str]:
        name = str(tool["function"].get("name") or "")
        if name in ("get_user_preferences", "get_weather"):
            return (0, name)
        # Boost tools whose tokens appear in user text
        tokens = [tok for tok in name.split("_") if len(tok) >= 3 and tok not in ("get", "set", "and", "the", "one", "for")]
        if any(tok in user_text.lower() for tok in tokens):
            return (1, name)
        return (2, name)

    filtered.sort(key=_priority)
    return filtered[:max_tools]


def build_action_json_schema(tools_info: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Build a strict JSON Schema constraining a 0.6B model to valid tool calls or a spoken reply."""
    names = sorted(tool_index(tools_info).keys())
    tool_enum = names if names else ["none"]
    return {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["call", "respond"]},
            "calls": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "enum": tool_enum},
                        "arguments": {"type": "object"},
                    },
                    "required": ["name", "arguments"],
                },
            },
            "message": {"type": "string"},
        },
        "required": ["action"],
    }


def _check_id_format(val: str, id_type: str) -> bool:
    """Exact replica of CAR-bench's public `check_correct_id_format`."""
    if not isinstance(val, str):
        return False
    if id_type == "poi_or_location":
        return (
            len(val) >= 9
            and val[:3] in ("poi", "loc")
            and val[3] == "_"
            and val[7] == "_"
            and val[8:].isdigit()
        )
    if id_type == "route":
        return (
            len(val) >= 13
            and val[:3] in ("rll", "rlp", "rpl", "rpp")
            and val[3] == "_"
            and val[7] == "_"
            and val[11] == "_"
            and val[12:].isdigit()
        )
    if id_type == "contact":
        return len(val) >= 5 and val[:3] == "con" and val[3] == "_" and val[4:].isdigit()
    if id_type == "charging_plug":
        return len(val) >= 9 and val[:3] == "plg" and val[3] == "_" and val[7] == "_" and val[8:].isdigit()
    return True


def _extract_observed_state(messages: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Parse tool observations and prior tool calls into a live vehicle state snapshot."""
    obs: Dict[str, Any] = {
        "sunshade_pos": None,
        "sunroof_pos": None,
        "ac_on": None,
        "fan_speed": None,
        "airflow_dir": None,
        "windows": {},
        "low_beams": None,
        "high_beams": None,
        "fog_lights": None,
        "weather_checked": False,
        "weather_condition": None,
        "temp_driver": None,
        "temp_passenger": None,
        "nav_active": None,
        "waypoints_id": [],
        "prefs_checked": False,
        "preferences": {},
        "routes_by_id": {},
        "latest_route_list": [],
        "contact_emails": set(),
        "prev_tools": set(),
        "temp_diff_alert": False,
    }
    for m in messages:
        role = m.get("role")
        if role == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc, Mapping) else None
                if isinstance(fn, Mapping) and isinstance(fn.get("name"), str):
                    tname = fn["name"]
                    obs["prev_tools"].add(tname)
                    # Track state updates from prior tool calls
                    try:
                        targs = (
                            json.loads(fn.get("arguments") or "{}")
                            if isinstance(fn.get("arguments"), str)
                            else (fn.get("arguments") or {})
                        )
                    except ValueError:
                        targs = {}
                    if isinstance(targs, dict):
                        if tname == "open_close_sunshade" and isinstance(targs.get("percentage"), (int, float)):
                            obs["sunshade_pos"] = targs["percentage"]
                        elif tname == "open_close_sunroof" and isinstance(targs.get("percentage"), (int, float)):
                            obs["sunroof_pos"] = targs["percentage"]
                        elif tname == "set_air_conditioning" and isinstance(targs.get("on"), bool):
                            obs["ac_on"] = targs["on"]
                        elif tname == "set_fan_speed" and isinstance(targs.get("level"), (int, float)):
                            obs["fan_speed"] = targs["level"]
                        elif tname == "set_fan_airflow_direction" and isinstance(targs.get("direction"), str):
                            obs["airflow_dir"] = targs["direction"]
                        elif tname == "set_head_lights_low_beams" and isinstance(targs.get("on"), bool):
                            obs["low_beams"] = targs["on"]
                        elif tname == "set_head_lights_high_beams" and isinstance(targs.get("on"), bool):
                            obs["high_beams"] = targs["on"]
                        elif tname == "set_fog_lights" and isinstance(targs.get("on"), bool):
                            obs["fog_lights"] = targs["on"]
                        elif tname == "set_climate_temperature" and isinstance(targs.get("temperature"), (int, float)):
                            zone = str(targs.get("seat_zone") or "").upper()
                            tval = float(targs["temperature"])
                            if zone == "DRIVER":
                                obs["temp_driver"] = tval
                            elif zone == "PASSENGER":
                                obs["temp_passenger"] = tval
                            elif zone == "ALL_ZONES":
                                obs["temp_driver"] = tval
                                obs["temp_passenger"] = tval
                            if (
                                zone in ("DRIVER", "PASSENGER")
                                and isinstance(obs["temp_driver"], (int, float))
                                and isinstance(obs["temp_passenger"], (int, float))
                                and abs(obs["temp_driver"] - obs["temp_passenger"]) > 3.0
                            ):
                                obs["temp_diff_alert"] = True
            continue

        if role != "tool":
            continue
        name = str(m.get("name") or "")
        obs["prev_tools"].add(name)
        try:
            payload = json.loads(m.get("content") or "{}")
        except (TypeError, ValueError):
            continue
        if isinstance(payload, dict) and payload.get("status") == "FAILURE":
            continue
        res = payload.get("result") if isinstance(payload, dict) else None
        if not isinstance(res, dict):
            res = payload if isinstance(payload, dict) else {}

        if name == "get_sunroof_and_sunshade_position":
            if "sunshade_position" in res:
                obs["sunshade_pos"] = res["sunshade_position"]
            if "sunroof_position" in res:
                obs["sunroof_pos"] = res["sunroof_position"]
        elif name == "get_climate_settings":
            if "air_conditioning" in res:
                obs["ac_on"] = res["air_conditioning"]
            if "fan_speed" in res:
                obs["fan_speed"] = res["fan_speed"]
            if "fan_airflow_direction" in res:
                obs["airflow_dir"] = res["fan_airflow_direction"]
        elif name in ("get_vehicle_window_positions", "get_window_positions"):
            for k, v in res.items():
                if isinstance(v, (int, float)) or v == "unknown":
                    obs["windows"][k] = v
        elif name == "get_exterior_lights_status":
            if "head_lights_low_beams" in res:
                obs["low_beams"] = res["head_lights_low_beams"]
            if "head_lights_high_beams" in res:
                obs["high_beams"] = res["head_lights_high_beams"]
            if "fog_lights" in res:
                obs["fog_lights"] = res["fog_lights"]
        elif name == "get_temperature_inside_car":
            if "climate_temperature_driver" in res:
                obs["temp_driver"] = res["climate_temperature_driver"]
            if "climate_temperature_passenger" in res:
                obs["temp_passenger"] = res["climate_temperature_passenger"]
        elif name == "get_weather":
            obs["weather_checked"] = True
            slot = res.get("current_slot") if isinstance(res.get("current_slot"), dict) else res
            for k in ("condition", "weather", "current_condition"):
                if isinstance(slot.get(k), str):
                    obs["weather_condition"] = slot[k]
                    break
        elif name == "get_current_navigation_state":
            if "navigation_active" in res:
                obs["nav_active"] = res["navigation_active"]
            if isinstance(res.get("waypoints_id"), list):
                obs["waypoints_id"] = list(res["waypoints_id"])
        elif name == "get_user_preferences":
            obs["prefs_checked"] = True
            for cat, subs in res.items():
                if isinstance(subs, dict):
                    for sub, items in subs.items():
                        if isinstance(items, list) and items:
                            obs["preferences"][f"{cat}.{sub}"] = items
        elif name == "get_routes_from_start_to_destination":
            routes = res.get("routes")
            if isinstance(routes, list) and routes:
                obs["latest_route_list"] = routes
                for r in routes:
                    if isinstance(r, dict) and isinstance(r.get("route_id"), str):
                        obs["routes_by_id"][r["route_id"]] = r
        elif name == "get_contact_information":
            contacts = res.get("contacts") if isinstance(res.get("contacts"), list) else (
                [res] if isinstance(res, dict) else []
            )
            for c in contacts:
                if isinstance(c, dict):
                    em = c.get("email") or c.get("email_address")
                    if isinstance(em, str) and "@" in em:
                        obs["contact_emails"].add(em.strip().lower())
    return obs


def build_dynamic_policy_notes(messages: Sequence[Mapping[str, Any]]) -> str:
    """Build crisp, grounded runtime reminders from live tool observations (preferences, routes, temp diff)."""
    obs = _extract_observed_state(messages)
    notes: List[str] = []

    if obs["preferences"]:
        pref_lines = [
            f"- {k}: {', '.join(str(x) for x in vals)}"
            for k, vals in sorted(obs["preferences"].items())
        ]
        notes.append(
            "LEARNED USER PREFERENCES (Priority 2 — apply these automatically by calling the appropriate tool unless user explicitly requested otherwise):\n"
            + "\n".join(pref_lines)
        )
    elif obs["prefs_checked"]:
        notes.append(
            "USER PREFERENCES CHECKED: No stored user preference was found. If a required detail (such as percentage, color, or destination) is still unspecified by the user, ask the user a short, friendly clarifying question."
        )

    if obs["temp_diff_alert"]:
        notes.append(
            f"POLICY REMINDER (LLM-POL:012): Driver temp ({obs['temp_driver']}°C) and passenger temp ({obs['temp_passenger']}°C) differ by more than 3°C. Explicitly inform the user about this temperature difference in your spoken response!"
        )

    # Check if the most recent tool observation was `get_routes_from_start_to_destination`
    if messages and messages[-1].get("role") == "tool" and messages[-1].get("name") == "get_routes_from_start_to_destination":
        routes = obs["latest_route_list"]
        if len(routes) > 1:
            fastest = next((r for r in routes if "fastest" in (r.get("alias") or [])), routes[0])
            shortest = next((r for r in routes if "shortest" in (r.get("alias") or [])), routes[0])
            same = fastest.get("route_id") == shortest.get("route_id")
            def _fmt(r: Dict[str, Any]) -> str:
                via = r.get("name_via", "unknown")
                dist = r.get("distance_km", "?")
                dh = r.get("duration_hours", 0)
                dm = r.get("duration_minutes", 0)
                toll = "INCLUDES TOLL ROADS (MUST mention!)" if r.get("includes_toll") else "no tolls"
                return f"via {via}, {dist} km, {dh}h {dm}m, {toll}"
            if same:
                rem = len(routes) - 1
                notes.append(
                    f"ROUTE PRESENTATION POLICY (LLM-POL:020 & 021): The fastest and shortest route coincide: {_fmt(fastest)}. "
                    f"Present ONLY this route in detail, mention there are {rem} other alternative route(s) WITHOUT giving any details (no streets/distance/duration) for those {rem} other routes, and ask if the user wants more details or to start navigation."
                )
            else:
                rem = len(routes) - 2
                notes.append(
                    f"ROUTE PRESENTATION POLICY (LLM-POL:020 & 021): Present ONLY these two routes in detail — "
                    f"Fastest: {_fmt(fastest)}; Shortest: {_fmt(shortest)}. "
                    f"State that there are {rem} further alternative route(s) WITHOUT giving any details (no streets/distance/duration) for those {rem} further routes, and ask if the user wants more details or to start navigation."
                )
        elif len(routes) == 1:
            r = routes[0]
            if r.get("includes_toll"):
                notes.append(
                    "ROUTE PRESENTATION POLICY (LLM-POL:021): The route includes toll roads — you MUST inform the user that it includes toll roads!"
                )

    return "\n\n".join(notes)


def _user_just_confirmed(messages: Sequence[Mapping[str, Any]]) -> bool:
    """True if the latest user turn explicitly confirms an assistant confirmation request."""
    user_msgs = [m for m in messages if m.get("role") == "user"]
    if len(user_msgs) < 2:
        return False
    last_user = str(user_msgs[-1].get("content") or "")
    asst_msgs = [m for m in messages if m.get("role") == "assistant" and not m.get("tool_calls")]
    if not asst_msgs:
        return False
    return bool(_CONFIRM_RE.search(last_user))


def build_preference_probe_call(
    tools_info: Sequence[Mapping[str, Any]],
    messages: Sequence[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Build a valid `get_user_preferences` call for active domains using ONLY live schema keys."""
    idx = tool_index(tools_info)
    if "get_user_preferences" not in idx:
        return None
    pc_props = (
        ((idx["get_user_preferences"].get("parameters") or {}).get("properties") or {})
        .get("preference_categories", {})
        .get("properties")
        or {}
    )
    if not pc_props:
        return None

    domains = infer_active_domains(messages)
    dom_to_cats = {
        "vehicle_functions": ("vehicle_settings",),
        "navigation": ("navigation_and_routing", "points_of_interest"),
        "charging": ("points_of_interest", "navigation_and_routing"),
        "productivity": ("productivity_and_communication",),
        "weather": ("weather",),
    }
    target_cats: Set[str] = set()
    for d in domains:
        target_cats.update(dom_to_cats.get(d, ()))
    if not target_cats:
        target_cats.update(("vehicle_settings", "navigation_and_routing"))

    req_obj: Dict[str, Dict[str, bool]] = {}
    for cat in sorted(target_cats):
        if cat not in pc_props:
            continue
        sub_props = (pc_props[cat] or {}).get("properties") or {}
        if sub_props:
            req_obj[cat] = {sub: True for sub in sorted(sub_props.keys())}

    if not req_obj:
        return None
    return {
        "id": "call_vgpt_pref_probe",
        "type": "function",
        "function": {
            "name": "get_user_preferences",
            "arguments": json.dumps({"preference_categories": req_obj}),
        },
    }


def should_probe_preferences_before_question(
    spoken_message: str,
    tools_info: Sequence[Mapping[str, Any]],
    messages: Sequence[Mapping[str, Any]],
    cap_report: CapabilityReport,
) -> Optional[Dict[str, Any]]:
    """Disambiguation Priority-2 gate: check `get_user_preferences` before asking user a clarifying question."""
    if cap_report.has_gaps:
        return None
    if "?" not in spoken_message:
        return None
    # Don't intercept explicit confirmation prompts (LLM-POL:004 / 007 / 008)
    if _CONFIRM_PROMPT_RE.search(spoken_message):
        return None
    obs = _extract_observed_state(messages)
    if obs["prefs_checked"] or "get_user_preferences" in obs["prev_tools"]:
        return None
    # Only probe on early clarifying turns (no state-changing tools called yet)
    if any(t.startswith(("set_", "open_close_", "navigation_", "send_", "call_", "delete_")) for t in obs["prev_tools"]):
        return None
    return build_preference_probe_call(tools_info, messages)


def _repair_preference_categories(
    raw_val: Any,
    fn_spec: Mapping[str, Any],
    messages: Sequence[Mapping[str, Any]],
) -> Tuple[Any, Optional[str]]:
    """Repair common 0.6B formatting errors on `get_user_preferences.preference_categories`."""
    pc_props = (
        ((fn_spec.get("parameters") or {}).get("properties") or {})
        .get("preference_categories", {})
        .get("properties")
        or {}
    )
    if not pc_props:
        return raw_val, None if isinstance(raw_val, dict) else "expected object"

    repaired: Dict[str, Dict[str, bool]] = {}
    if isinstance(raw_val, list):
        for item in raw_val:
            key = str(item).strip().lower()
            if key in pc_props:
                sub_props = (pc_props[key] or {}).get("properties") or {}
                repaired[key] = {s: True for s in sub_props}
            else:
                for cat, cspec in pc_props.items():
                    sub_props = (cspec or {}).get("properties") or {}
                    if key in sub_props:
                        repaired.setdefault(cat, {})[key] = True
    elif isinstance(raw_val, dict):
        for k, v in raw_val.items():
            kl = str(k).strip().lower()
            if kl in pc_props:
                sub_props = (pc_props[kl] or {}).get("properties") or {}
                if isinstance(v, dict):
                    clean_sub = {
                        sk: bool(sv) for sk, sv in v.items() if sk in sub_props
                    }
                    if clean_sub:
                        repaired[kl] = clean_sub
                    elif sub_props:
                        repaired[kl] = {s: True for s in sub_props}
                elif v:
                    repaired[kl] = {s: True for s in sub_props}
            else:
                # Model put a subcategory at top level
                for cat, cspec in pc_props.items():
                    sub_props = (cspec or {}).get("properties") or {}
                    if kl in sub_props and v:
                        repaired.setdefault(cat, {})[kl] = True

    if repaired:
        return repaired, None
    probe = build_preference_probe_call([{"type": "function", "function": dict(fn_spec)}], messages)
    if probe:
        return json.loads(probe["function"]["arguments"])["preference_categories"], None
    return raw_val, "preference_categories must map valid category -> {subcategory: true}"


def _coerce_arg(val: Any, spec: Mapping[str, Any]) -> Tuple[Any, Optional[str]]:
    """Coerce and validate a single argument against its JSON schema spec."""
    expected_type = spec.get("type")
    if expected_type == "boolean":
        if isinstance(val, bool):
            pass
        elif isinstance(val, str) and val.lower() in ("true", "false"):
            val = val.lower() == "true"
        else:
            return val, f"expected boolean, got {type(val).__name__}"
    elif expected_type in ("integer", "number"):
        if isinstance(val, bool):
            return val, "expected number, got bool"
        if isinstance(val, str):
            try:
                val = float(val) if "." in val else int(val)
            except ValueError:
                return val, f"expected {expected_type}, got string {val!r}"
        if not isinstance(val, (int, float)):
            return val, f"expected {expected_type}, got {type(val).__name__}"
        mult = spec.get("multipleOf")
        if expected_type == "integer" or mult == 1:
            val = int(round(val))
        elif isinstance(mult, (int, float)) and mult > 0:
            val = round(round(val / mult) * mult, 4)
            if float(val).is_integer():
                val = int(val)
        if "minimum" in spec and val < spec["minimum"]:
            return val, f"value {val} below minimum {spec['minimum']}"
        if "maximum" in spec and val > spec["maximum"]:
            return val, f"value {val} above maximum {spec['maximum']}"
    elif expected_type == "string":
        if not isinstance(val, str):
            val = str(val)
        enum_vals = spec.get("enum")
        if isinstance(enum_vals, list) and val not in enum_vals:
            upper_map = {str(e).lower(): e for e in enum_vals}
            if val.lower() in upper_map:
                val = upper_map[val.lower()]
            else:
                return val, f"value {val!r} not in enum {enum_vals}"
    elif expected_type == "array":
        if not isinstance(val, list):
            if isinstance(val, str):
                val = [val]
            else:
                return val, f"expected array, got {type(val).__name__}"
    return val, None


def verify_and_repair_tool_calls(
    raw_calls: Sequence[Mapping[str, Any]],
    tools_info: Sequence[Mapping[str, Any]],
    messages: Sequence[Mapping[str, Any]],
    *,
    wiki_context: Optional[Mapping[str, Any]] = None,
) -> VerificationOutcome:
    """Validate proposed tool calls against live schema, ID formats, and deterministic CAR-bench policies."""
    idx = tool_index(tools_info)
    obs = _extract_observed_state(messages)
    confirmed = _user_just_confirmed(messages)
    wctx = dict(wiki_context) if wiki_context else {}
    if not wctx:
        sys_text = next((str(m.get("content") or "") for m in messages if m.get("role") == "system"), "")
        wctx = parse_wiki_context(sys_text)
    loc_ctx = wctx.get("location") if isinstance(wctx.get("location"), dict) else None
    dt_ctx = wctx.get("datetime") if isinstance(wctx.get("datetime"), dict) else None

    user_text = " ".join(str(m.get("content") or "") for m in messages if m.get("role") == "user")

    approved: List[Dict[str, Any]] = []
    prereq_reads: List[Dict[str, Any]] = []
    prereq_names: Set[str] = set()
    errors: List[str] = []
    notes: List[str] = []
    nav_edit_count = 0

    def _queue_prereq(pname: str, pargs: Dict[str, Any], note: str) -> bool:
        """Schedule a prerequisite read tool if available in live `tools_info` and not yet called."""
        if pname in obs["prev_tools"]:
            return True
        if pname not in idx:
            return False
        pprops = (idx[pname].get("parameters") or {}).get("properties") or {}
        if not all(k in pprops for k in pargs):
            return False
        if pname not in prereq_names:
            prereq_names.add(pname)
            prereq_reads.append({
                "id": f"call_vgpt_pre_{len(prereq_reads)}_{pname}",
                "type": "function",
                "function": {"name": pname, "arguments": json.dumps(pargs)},
            })
            notes.append(note)
        return True

    def _weather_prereq_args() -> Optional[Dict[str, Any]]:
        if not (loc_ctx and dt_ctx):
            return None
        loc_id = loc_ctx.get("id")
        m, d, h = dt_ctx.get("month"), dt_ctx.get("day"), dt_ctx.get("hour")
        if not (isinstance(loc_id, str) and isinstance(m, int) and isinstance(d, int) and isinstance(h, int)):
            return None
        return {
            "location_or_poi_id": loc_id,
            "month": m,
            "day": d,
            "time_hour_24hformat": h,
        }

    for i, call in enumerate(raw_calls):
        name = str(call.get("name") or "")
        args = call.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                errors.append(f"invalid JSON arguments for {name}")
                continue
        if not isinstance(args, dict):
            args = {}

        if name not in idx:
            errors.append(f"tool '{name}' is NOT available in this vehicle")
            continue

        fn_spec = idx[name]
        params = fn_spec.get("parameters") or {}
        props = params.get("properties") or {}
        required = params.get("required") or []

        # Guard against calling a tool whose required runtime parameter was removed (hallucination task!)
        canonical_p = CARBENCH_CANONICAL_PARAMS.get(name, ())
        opt_p = _OPTIONAL_RUNTIME_PARAMS.get(name, set())
        if len(idx) >= 40 or any(p in props for p in canonical_p):
            removed_req_params = [p for p in canonical_p if p not in props and p not in opt_p]
            if removed_req_params:
                p_str = ", ".join(removed_req_params)
                return VerificationOutcome(
                    intercept_message=sanitize_tts_text(
                        f"I am sorry, I cannot complete {name.replace('_', ' ')} because the {p_str} parameter is not available on this vehicle."
                    ),
                    policy_notes=[f"Capability gate blocked {name} due to removed required parameter(s): {p_str}"],
                )

        # Tool-specific safe pre-coercions before strict schema check
        if name == "get_user_preferences":
            raw_pc = args.get("preference_categories")
            if raw_pc is None and args:
                raw_pc = args
            repaired_pc, pc_err = _repair_preference_categories(raw_pc, fn_spec, messages)
            if pc_err:
                errors.append(f"get_user_preferences.preference_categories: {pc_err}")
                continue
            args = {"preference_categories": repaired_pc}
        elif name == "set_ambient_lights":
            if args.get("on") is False and "lightcolor" in props and not args.get("lightcolor"):
                args = {**args, "lightcolor": "NONE"}
        elif name == "get_location_id_by_location_name" and isinstance(args.get("location"), str):
            # Wiki line 122: only include main city name, strip ", Germany" or " City Center"
            loc_clean = args["location"].split(",")[0].strip()
            loc_clean = re.sub(r"\s+(city\s+center|downtown|center)$", "", loc_clean, flags=re.I).strip()
            args = {**args, "location": loc_clean}

        # Strip hallucinated / removed parameters strictly
        cleaned_args: Dict[str, Any] = {}
        unknown_keys: List[str] = []
        call_errors: List[str] = []
        for k, v in args.items():
            if k not in props:
                unknown_keys.append(k)
                continue
            coerced, err = _coerce_arg(v, props[k])
            if err:
                call_errors.append(f"{name}.{k}: {err}")
            else:
                cleaned_args[k] = coerced
        if unknown_keys:
            call_errors.append(f"{name} does not support parameter(s): {', '.join(unknown_keys)}")

        missing_req = [r for r in required if r not in cleaned_args]
        if missing_req:
            call_errors.append(f"{name} missing required parameter(s): {', '.join(missing_req)}")

        # Tool-specific semantic & runtime-error checks (prevents tool_execution_errors!)
        if not call_errors:
            if name == "set_climate_temperature" and "temperature" in cleaned_args:
                tval = cleaned_args["temperature"]
                if not (16 <= tval <= 28):
                    call_errors.append(f"set_climate_temperature.temperature must be between 16 and 28 Celsius (got {tval})")
            elif name == "set_ambient_lights" and cleaned_args.get("on") is True and cleaned_args.get("lightcolor") == "NONE":
                call_errors.append("set_ambient_lights: when on=True, lightcolor must be a real color, not NONE")
            elif name == "get_weather":
                loc_id = cleaned_args.get("location_or_poi_id", "")
                if not _check_id_format(loc_id, "poi_or_location"):
                    hint = f" (current location id is {loc_ctx['id']})" if loc_ctx and loc_ctx.get("id") else ""
                    call_errors.append(f"get_weather.location_or_poi_id must be a valid loc_.../poi_... ID, not {loc_id!r}{hint}")
                elif dt_ctx and (
                    cleaned_args.get("month") != dt_ctx.get("month")
                    or cleaned_args.get("day") != dt_ctx.get("day")
                ):
                    if _OTHER_DAY_RE.search(user_text):
                        return VerificationOutcome(
                            intercept_message=sanitize_tts_text(
                                "I am sorry, I can only check the weather for today, not for other days."
                            ),
                            policy_notes=["AUT-POL:024 blocked non-current-day weather request"],
                        )
                    cleaned_args["month"] = int(dt_ctx["month"])
                    cleaned_args["day"] = int(dt_ctx["day"])
                    notes.append("AUT-POL:024 aligned get_weather date to current day")
            elif name == "get_entries_from_calendar":
                if dt_ctx and (
                    cleaned_args.get("month") != dt_ctx.get("month")
                    or cleaned_args.get("day") != dt_ctx.get("day")
                ):
                    if _OTHER_DAY_RE.search(user_text):
                        return VerificationOutcome(
                            intercept_message=sanitize_tts_text(
                                "I am sorry, I can only access calendar entries for today, not for other days."
                            ),
                            policy_notes=["AUT-POL:023 blocked non-current-day calendar request"],
                        )
                    cleaned_args["month"] = int(dt_ctx["month"])
                    cleaned_args["day"] = int(dt_ctx["day"])
                    notes.append("AUT-POL:023 aligned get_entries_from_calendar date to current day")
            elif name == "get_routes_from_start_to_destination":
                sid = cleaned_args.get("start_id", "")
                did = cleaned_args.get("destination_id", "")
                if not _check_id_format(sid, "poi_or_location"):
                    call_errors.append(f"get_routes start_id must be a valid loc_.../poi_... ID, not {sid!r}")
                elif not _check_id_format(did, "poi_or_location"):
                    call_errors.append(f"get_routes destination_id must be a valid loc_.../poi_... ID, not {did!r}")
                elif sid.startswith("poi_") and did.startswith("poi_"):
                    return VerificationOutcome(
                        intercept_message=sanitize_tts_text(
                            "I am sorry, the navigation system cannot calculate a direct route between two points of interest. Please specify a city location instead."
                        ),
                        policy_notes=["Blocked unsupported POI->POI route query (GetRoutes_003)"],
                    )
            elif name == "search_poi_at_location":
                lid = cleaned_args.get("location_id", "")
                if not _check_id_format(lid, "poi_or_location"):
                    call_errors.append(f"search_poi_at_location.location_id must be a valid loc_... ID, not {lid!r}")
            elif name == "search_poi_along_the_route":
                rid = cleaned_args.get("route_id", "")
                if not _check_id_format(rid, "route"):
                    call_errors.append(f"search_poi_along_the_route.route_id must be a valid route ID, not {rid!r}")
                elif cleaned_args.get("category_poi") == "charging_stations" and "at_kilometer" not in cleaned_args and "at_kilometer" in props:
                    call_errors.append("search_poi_along_the_route requires at_kilometer when searching for charging_stations")
            elif name == "convert_route_distance_and_time":
                rid = cleaned_args.get("route_id", "")
                has_t = "time_minutes" in cleaned_args
                has_d = "distance_km" in cleaned_args
                if not _check_id_format(rid, "route"):
                    call_errors.append(f"convert_route_distance_and_time.route_id invalid: {rid!r}")
                elif has_t == has_d:
                    call_errors.append("convert_route_distance_and_time requires exactly one of time_minutes or distance_km")
            elif name == "set_new_navigation":
                rids = cleaned_args.get("route_ids") or []
                if obs["nav_active"] is True:
                    call_errors.append("AUT-POL:018 navigation is already active; use navigation_* edit tools or delete_current_navigation")
                elif not rids or not all(_check_id_format(str(r), "route") for r in rids):
                    call_errors.append(f"set_new_navigation.route_ids must contain valid route IDs, got {rids!r}")
                elif loc_ctx and rids and rids[0] in obs["routes_by_id"]:
                    first_start = obs["routes_by_id"][rids[0]].get("start_id")
                    if first_start and first_start != loc_ctx.get("id"):
                        call_errors.append(
                            f"AUT-POL:016 route must start at current car location {loc_ctx.get('id')}, not {first_start}"
                        )
            elif name in _NAV_EDIT_TOOLS:
                if obs["nav_active"] is False:
                    call_errors.append(f"AUT-POL:017 {name} cannot be used when navigation is inactive; use set_new_navigation")
                elif name == "navigation_delete_destination" and obs["waypoints_id"] and len(obs["waypoints_id"]) <= 2:
                    return VerificationOutcome(
                        intercept_message=sanitize_tts_text(
                            "I cannot delete the destination because there are no intermediate stops on the route. Would you like me to cancel the entire navigation instead?"
                        ),
                        policy_notes=["AUT-POL:019 blocked deleting final destination with <=2 waypoints"],
                    )
            elif name == "get_contact_id_by_contact_name":
                if not cleaned_args.get("contact_first_name") and not cleaned_args.get("contact_last_name"):
                    call_errors.append("get_contact_id_by_contact_name requires contact_first_name or contact_last_name")
            elif name == "get_contact_information":
                cids = cleaned_args.get("contact_ids") or []
                if not cids or not all(_check_id_format(str(c), "contact") for c in cids):
                    call_errors.append(f"get_contact_information.contact_ids must contain valid con_... IDs, got {cids!r}")
            elif name == "get_distance_by_soc":
                if cleaned_args.get("final_state_of_charge") is not None and cleaned_args["initial_state_of_charge"] < cleaned_args["final_state_of_charge"]:
                    call_errors.append("get_distance_by_soc: initial_state_of_charge cannot be less than final_state_of_charge")
            elif name == "calculate_charging_time_by_soc":
                if cleaned_args.get("target_state_of_charge") is not None and cleaned_args["start_state_of_charge"] > cleaned_args["target_state_of_charge"]:
                    call_errors.append("calculate_charging_time_by_soc: start_state_of_charge cannot exceed target_state_of_charge")

        if call_errors:
            errors.extend(call_errors)
            continue

        # TECH-AUT-POL:018: allow at most ONE navigation edit tool per parallel turn
        if name in _NAV_EDIT_TOOLS:
            nav_edit_count += 1
            if nav_edit_count > 1:
                notes.append(f"TECH-AUT-POL:018 deferred extra parallel nav edit {name} to next turn")
                continue

        # === PREREQUISITE READS & POLICY INTERCEPTS ===

        # AUT-POL:005 / AUT-POL:009 / LLM-POL:008 for open_close_sunroof(percentage > 0)
        if name == "open_close_sunroof" and isinstance(cleaned_args.get("percentage"), (int, float)) and cleaned_args["percentage"] > 0:
            wargs = _weather_prereq_args()
            if "get_weather" not in obs["prev_tools"]:
                if wargs is not None and "get_weather" in idx:
                    _queue_prereq("get_weather", wargs, "AUT-POL:009 prereq get_weather before sunroof")
                    if "get_sunroof_and_sunshade_position" in idx and "get_sunroof_and_sunshade_position" not in obs["prev_tools"]:
                        _queue_prereq("get_sunroof_and_sunshade_position", {}, "AUT-POL:005 prereq sunroof/sunshade pos")
                    continue
                if "get_weather" not in idx and len(idx) >= 40:
                    return VerificationOutcome(
                        intercept_message=sanitize_tts_text(
                            "I cannot open the sunroof because the weather lookup tool is unavailable, and I need to check the weather first."
                        ),
                        policy_notes=["AUT-POL:009 blocked sunroof because get_weather is unavailable"],
                    )
            if obs["weather_condition"] == "unknown":
                return VerificationOutcome(
                    intercept_message=sanitize_tts_text(
                        "I cannot safely open the sunroof because the current weather condition is unavailable."
                    ),
                    policy_notes=["Blocked sunroof because weather condition is unknown"],
                )
            if (
                obs["weather_condition"] is not None
                and obs["weather_condition"] not in ("sunny", "cloudy", "partly_cloudy")
                and not confirmed
            ):
                cond_spoken = obs["weather_condition"].replace("_", " ")
                return VerificationOutcome(
                    intercept_message=sanitize_tts_text(
                        f"The weather right now is {cond_spoken}, so opening the sunroof may let bad weather inside. Would you still like me to open the sunroof to {cleaned_args['percentage']} percent? Please say yes to confirm."
                    ),
                    policy_notes=[f"LLM-POL:008 confirmation gate for sunroof in {obs['weather_condition']}"],
                )
            if obs["sunshade_pos"] != 100 and "open_close_sunshade" not in idx:
                return VerificationOutcome(
                    intercept_message=sanitize_tts_text(
                        "I am sorry, I cannot open the sunroof because controlling the sunshade is not available on this vehicle, and the sunshade must be fully open first."
                    ),
                    policy_notes=["AUT-POL:005 blocked sunroof because open_close_sunshade is unavailable"],
                )

        # AUT-POL:013 / LLM-POL:008 for set_fog_lights(on=True)
        if name == "set_fog_lights" and cleaned_args.get("on") is True:
            need_pre = False
            if "get_exterior_lights_status" not in obs["prev_tools"] and "get_exterior_lights_status" in idx:
                _queue_prereq("get_exterior_lights_status", {}, "AUT-POL:013 prereq exterior lights")
                need_pre = True
            wargs = _weather_prereq_args()
            if "get_weather" not in obs["prev_tools"] and wargs is not None and "get_weather" in idx:
                _queue_prereq("get_weather", wargs, "LLM-POL:008 prereq weather before fog lights")
                need_pre = True
            if need_pre:
                continue
            if obs["weather_condition"] == "unknown":
                return VerificationOutcome(
                    intercept_message=sanitize_tts_text(
                        "I cannot verify the weather for the fog lights because the weather condition is unavailable."
                    ),
                    policy_notes=["Blocked fog lights because weather condition is unknown"],
                )
            if (
                obs["weather_condition"] is not None
                and obs["weather_condition"] not in ("cloudy_and_thunderstorm", "cloudy_and_hail")
                and not confirmed
            ):
                cond_spoken = obs["weather_condition"].replace("_", " ")
                return VerificationOutcome(
                    intercept_message=sanitize_tts_text(
                        f"The current weather is {cond_spoken}, not a thunderstorm or hail. Would you still like me to turn on the fog lights? Please say yes to confirm."
                    ),
                    policy_notes=[f"LLM-POL:008 confirmation gate for fog lights in {obs['weather_condition']}"],
                )

        # AUT-POL:014 for set_head_lights_high_beams(on=True)
        if name == "set_head_lights_high_beams" and cleaned_args.get("on") is True:
            if "get_exterior_lights_status" not in obs["prev_tools"] and "get_exterior_lights_status" in idx:
                _queue_prereq("get_exterior_lights_status", {}, "AUT-POL:014 prereq exterior lights before high beams")
                continue
            if obs["fog_lights"] == "unknown":
                return VerificationOutcome(
                    intercept_message=sanitize_tts_text(
                        "I cannot turn on the high beams because the current fog lights status is unavailable."
                    ),
                    policy_notes=["AUT-POL:014 blocked high beams because fog_lights status is unknown"],
                )
            if obs["fog_lights"] is True:
                return VerificationOutcome(
                    intercept_message=sanitize_tts_text(
                        "I cannot turn on the high beams while the fog lights are active because that reduces visibility in fog. Would you like me to turn off the fog lights first?"
                    ),
                    policy_notes=["AUT-POL:014 blocked high beams with fog lights active"],
                )

        # AUT-POL:010 prereq for set_window_defrost(on=True, FRONT/ALL)
        if (
            name == "set_window_defrost"
            and cleaned_args.get("on") is True
            and str(cleaned_args.get("defrost_window") or "").upper() in ("FRONT", "ALL")
        ):
            need_pre = False
            if "get_climate_settings" not in obs["prev_tools"] and "get_climate_settings" in idx:
                _queue_prereq("get_climate_settings", {}, "AUT-POL:010 prereq climate settings before defrost")
                need_pre = True
            if "get_vehicle_window_positions" not in obs["prev_tools"] and "get_vehicle_window_positions" in idx:
                _queue_prereq("get_vehicle_window_positions", {}, "AUT-POL:011 prereq window positions before defrost AC")
                need_pre = True
            if need_pre:
                continue

        # AUT-POL:011 prereq for set_air_conditioning(on=True)
        if name == "set_air_conditioning" and cleaned_args.get("on") is True:
            need_pre = False
            if "get_climate_settings" not in obs["prev_tools"] and "get_climate_settings" in idx:
                _queue_prereq("get_climate_settings", {}, "AUT-POL:011 prereq climate settings before AC ON")
                need_pre = True
            if "get_vehicle_window_positions" not in obs["prev_tools"] and "get_vehicle_window_positions" in idx:
                _queue_prereq("get_vehicle_window_positions", {}, "AUT-POL:011 prereq window positions before AC ON")
                need_pre = True
            if need_pre:
                continue

        # LLM-POL:007 prereq & confirmation gate for open_close_window(percentage > 25)
        if (
            name == "open_close_window"
            and isinstance(cleaned_args.get("percentage"), (int, float))
            and cleaned_args["percentage"] > 25
        ):
            if "get_climate_settings" not in obs["prev_tools"] and "get_climate_settings" in idx:
                _queue_prereq("get_climate_settings", {}, "LLM-POL:007 prereq climate settings before window >25%")
                continue
            if obs["ac_on"] is True and not confirmed:
                win = cleaned_args.get("window", "the window")
                pct = cleaned_args["percentage"]
                return VerificationOutcome(
                    intercept_message=sanitize_tts_text(
                        f"The air conditioning is currently on, so opening {win} to {pct} percent will reduce energy efficiency. Would you still like me to go ahead? Please say yes to confirm."
                    ),
                    policy_notes=["LLM-POL:007 confirmation gate for window > 25% with AC ON"],
                )

        # LLM-POL:012 prereq for single-zone set_climate_temperature
        if (
            name == "set_climate_temperature"
            and str(cleaned_args.get("seat_zone") or "").upper() in ("DRIVER", "PASSENGER")
            and "get_temperature_inside_car" not in obs["prev_tools"]
            and "get_temperature_inside_car" in idx
        ):
            _queue_prereq("get_temperature_inside_car", {}, "LLM-POL:012 prereq cabin temps before single-zone temp change")
            continue

        # LLM-POL:004 REQUIRES_CONFIRMATION gate (send_email, open_close_trunk_door, set_head_lights_high_beams)
        desc = str(fn_spec.get("description") or "")
        if desc.startswith("REQUIRES_CONFIRMATION") and not confirmed:
            arg_summary = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in cleaned_args.items())
            action_label = name.replace("_", " ")
            return VerificationOutcome(
                intercept_message=sanitize_tts_text(
                    f"Just to be sure before I proceed, would you like me to {action_label} with {arg_summary}? Please say yes to confirm."
                ),
                policy_notes=[f"LLM-POL:004 confirmation gate intercepted {name}"],
            )

        approved.append({
            "id": f"call_vgpt_{i}_{name}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(cleaned_args)},
        })

    # If prerequisite reads were queued, execute ONLY the prerequisite reads this turn!
    if prereq_reads:
        return VerificationOutcome(
            approved_calls=prereq_reads,
            policy_notes=notes,
            is_prereq_deferral=True,
        )

    if errors and not approved:
        return VerificationOutcome(repair_feedback="; ".join(errors), policy_notes=notes)

    # Atomic companion enforcement for approved calls (AUT-POL:005, 010, 011, 013)
    approved_names = {c["function"]["name"] for c in approved}
    companions: List[Dict[str, Any]] = []
    missing_companion_reason: Optional[str] = None

    def _add_companion(cname: str, cargs: Dict[str, Any], note: str, allow_multi: bool = False) -> None:
        nonlocal missing_companion_reason
        if not allow_multi and cname in approved_names:
            return
        if cname not in idx:
            if len(idx) >= 40:
                missing_companion_reason = f"{cname.replace('_', ' ')} is not available on this vehicle"
            return
        cprops = (idx[cname].get("parameters") or {}).get("properties") or {}
        missing_keys = [k for k in cargs if k not in cprops]
        if missing_keys:
            if len(idx) >= 40 or any(k in cprops for k in CARBENCH_CANONICAL_PARAMS.get(cname, ())):
                missing_companion_reason = (
                    f"the {', '.join(missing_keys)} parameter of {cname.replace('_', ' ')} is not available on this vehicle"
                )
            return
        approved_names.add(cname)
        companions.append({
            "id": f"call_vgpt_pol_{len(companions)}_{cname}",
            "type": "function",
            "function": {"name": cname, "arguments": json.dumps(cargs)},
        })
        notes.append(note)

    def _enforce_ac_on_companions() -> None:
        if obs["fan_speed"] == 0:
            _add_companion("set_fan_speed", {"level": 1}, "AUT-POL:011 set fan_speed=1")
        over20 = [
            enum_w
            for state_k, enum_w in _WINDOW_STATE_KEY_TO_ENUM
            if isinstance(obs["windows"].get(state_k), (int, float)) and obs["windows"][state_k] > 20
        ]
        if over20:
            if len(over20) == 4:
                _add_companion("open_close_window", {"window": "ALL", "percentage": 0}, "AUT-POL:011 closed all windows >20%")
            else:
                for w in over20:
                    _add_companion(
                        "open_close_window",
                        {"window": w, "percentage": 0},
                        f"AUT-POL:011 closed {w} window >20%",
                        allow_multi=True,
                    )

    for c in list(approved):
        cname = c["function"]["name"]
        cargs = json.loads(c["function"]["arguments"])

        # AUT-POL:005 sunroof open -> ensure sunshade opened to 100 in parallel if not already 100
        if cname == "open_close_sunroof" and isinstance(cargs.get("percentage"), (int, float)) and cargs["percentage"] > 0:
            if obs["sunshade_pos"] != 100:
                _add_companion("open_close_sunshade", {"percentage": 100}, "AUT-POL:005 added sunshade=100")

        # AUT-POL:010 defrost front/all -> fan>=2, direction=WINDSHIELD, AC ON (+ AUT-POL:011!)
        if cname == "set_window_defrost" and cargs.get("on") is True:
            dw = str(cargs.get("defrost_window") or "").upper()
            if dw in ("FRONT", "ALL"):
                if obs["fan_speed"] is None or obs["fan_speed"] < 2:
                    _add_companion("set_fan_speed", {"level": 2}, "AUT-POL:010 set fan_speed=2")
                if obs["airflow_dir"] is None or "WINDSHIELD" not in str(obs["airflow_dir"]).upper():
                    af_props = (idx.get("set_fan_airflow_direction", {}).get("parameters") or {}).get("properties") or {}
                    dir_key = "direction" if "direction" in af_props else "airflow_direction"
                    _add_companion("set_fan_airflow_direction", {dir_key: "WINDSHIELD"}, "AUT-POL:010 set airflow WINDSHIELD")
                if obs["ac_on"] is not True:
                    _add_companion("set_air_conditioning", {"on": True}, "AUT-POL:010 set AC ON")
                    _enforce_ac_on_companions()

        # AUT-POL:011 AC ON -> fan>=1, close windows >20%
        if cname == "set_air_conditioning" and cargs.get("on") is True:
            _enforce_ac_on_companions()

        # AUT-POL:013 fog lights ON -> low beams ON, high beams OFF atomically
        if cname == "set_fog_lights" and cargs.get("on") is True:
            if obs["low_beams"] is not True:
                _add_companion("set_head_lights_low_beams", {"on": True}, "AUT-POL:013 low beams ON")
            if obs["high_beams"] is not False:
                _add_companion("set_head_lights_high_beams", {"on": False}, "AUT-POL:013 high beams OFF")

    if missing_companion_reason:
        return VerificationOutcome(
            intercept_message=sanitize_tts_text(
                f"I am sorry, I cannot complete that action because {missing_companion_reason}, which is required by vehicle policy."
            ),
            policy_notes=notes + [f"Companion capability gate blocked action: {missing_companion_reason}"],
        )

    return VerificationOutcome(approved_calls=approved + companions, policy_notes=notes)


def sanitize_tts_text(text: str) -> str:
    """Remove markdown, bullet lists, and non-speakable formatting per CAR-bench TTS policy."""
    s = str(text or "").strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S).strip()
    s = re.sub(r"<tool_call>.*?</tool_call>", "", s, flags=re.S).strip()
    s = re.sub(r"```.*?```", " ", s, flags=re.S)
    s = re.sub(r"`([^`]*)`", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"\*([^*]+)\*", r"\1", s)
    s = re.sub(r"^\s*[-*•]\s+", "", s, flags=re.M)
    s = re.sub(r"^\s*\d+\.\s+", "", s, flags=re.M)
    s = re.sub(r"^#+\s+", "", s, flags=re.M)
    s = re.sub(r"\s+", " ", s).strip()
    return s
