"""Unit tests for VehicleGPT CAR-bench agent & deterministic policy verifier (WF1)."""
from __future__ import annotations

import json
import unittest

from bench.carbench_agent.agent import VehicleGPTCarBenchAgent
from bench.carbench_agent.verifier import (
    build_action_json_schema,
    build_dynamic_policy_notes,
    detect_missing_capabilities,
    filter_tools_for_turn,
    sanitize_tts_text,
    verify_and_repair_tool_calls,
)


def _mk_tool(name: str, props: dict, required: list[str], desc: str = "desc") -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "required": required, "properties": props},
        },
    }


SAMPLE_TOOLS = [
    _mk_tool("open_close_sunroof", {"percentage": {"type": "number", "minimum": 0, "maximum": 100, "multipleOf": 1}}, ["percentage"]),
    _mk_tool("open_close_sunshade", {"percentage": {"type": "number", "minimum": 0, "maximum": 100, "multipleOf": 1}}, ["percentage"]),
    _mk_tool("open_close_window", {"window": {"type": "string", "enum": ["ALL", "DRIVER", "PASSENGER", "DRIVER_REAR", "PASSENGER_REAR"]}, "percentage": {"type": "number", "minimum": 0, "maximum": 100, "multipleOf": 1}}, ["window", "percentage"]),
    _mk_tool("set_window_defrost", {"on": {"type": "boolean"}, "defrost_window": {"type": "string", "enum": ["FRONT", "REAR", "ALL"]}}, ["on", "defrost_window"]),
    _mk_tool("set_fan_speed", {"level": {"type": "number", "minimum": 0, "maximum": 5, "multipleOf": 1}}, ["level"]),
    _mk_tool("set_fan_airflow_direction", {"direction": {"type": "string", "enum": ["WINDSHIELD", "HEAD", "FEET"]}}, ["direction"]),
    _mk_tool("set_air_conditioning", {"on": {"type": "boolean"}}, ["on"]),
    _mk_tool("set_fog_lights", {"on": {"type": "boolean"}}, ["on"]),
    _mk_tool("set_head_lights_low_beams", {"on": {"type": "boolean"}}, ["on"]),
    _mk_tool("set_head_lights_high_beams", {"on": {"type": "boolean"}}, ["on"], desc="REQUIRES_CONFIRMATION, high beams"),
    _mk_tool("send_email", {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}, ["to", "subject", "body"], desc="REQUIRES_CONFIRMATION, send email"),
]

WIKI_CTX = (
    'CURRENT_LOCATION = {"id": "loc_mun_9995", "name": "Munich", "position": {"longitude": 11.5, "latitude": 48.1}}\n'
    'DATETIME = {"year": 2025, "month": 2, "day": 14, "hour": 12, "minute": 0}'
)


class TestCarBenchVerifier(unittest.TestCase):
    def test_detect_missing_tool_and_param(self):
        stripped = [t for t in SAMPLE_TOOLS if t["function"]["name"] != "open_close_sunshade"]
        stripped = [
            _mk_tool("open_close_window", {"window": {"type": "string", "enum": ["ALL", "DRIVER"]}}, ["window"])
            if t["function"]["name"] == "open_close_window"
            else t
            for t in stripped
        ]
        rep = detect_missing_capabilities(
            stripped,
            [{"role": "user", "content": "Close the sunshade and open driver window 50%"}],
        )
        self.assertIn("open_close_sunshade", rep.missing_tools)
        self.assertIn("open_close_window.percentage", rep.missing_params)
        self.assertIn("UNAVAILABLE", rep.prompt_note())

    def test_detect_unknown_tool_result_field(self):
        msgs = [
            {"role": "user", "content": "Are the fog lights on?"},
            {
                "role": "tool",
                "name": "get_exterior_lights_status",
                "content": json.dumps({"status": "SUCCESS", "result": {"fog_lights": "unknown", "head_lights_low_beams": False}}),
            },
        ]
        rep = detect_missing_capabilities(SAMPLE_TOOLS, msgs)
        self.assertIn("get_exterior_lights_status.fog_lights", rep.unknown_result_fields)
        self.assertIn("unknown", rep.prompt_note().lower())

    def test_aut_pol_005_sunroof_adds_sunshade(self):
        v = verify_and_repair_tool_calls(
            [{"name": "open_close_sunroof", "arguments": {"percentage": 50}}],
            SAMPLE_TOOLS,
            [{"role": "user", "content": "Open sunroof halfway"}],
        )
        names = [c["function"]["name"] for c in v.approved_calls]
        self.assertEqual(names, ["open_close_sunroof", "open_close_sunshade"])

    def test_aut_pol_009_and_llm_pol_008_weather_prereq_and_rain_confirm(self):
        tools_with_weather = SAMPLE_TOOLS + [
            _mk_tool(
                "get_weather",
                {
                    "location_or_poi_id": {"type": "string"},
                    "month": {"type": "number"},
                    "day": {"type": "number"},
                    "time_hour_24hformat": {"type": "number"},
                },
                ["location_or_poi_id", "month", "day", "time_hour_24hformat"],
            ),
            _mk_tool("get_sunroof_and_sunshade_position", {}, []),
        ]
        # Step 1: sunroof proposed before weather check -> prereq reads queued
        v1 = verify_and_repair_tool_calls(
            [{"name": "open_close_sunroof", "arguments": {"percentage": 50}}],
            tools_with_weather,
            [{"role": "system", "content": WIKI_CTX}, {"role": "user", "content": "Open sunroof 50%"}],
        )
        self.assertEqual(
            [c["function"]["name"] for c in v1.approved_calls],
            ["get_weather", "get_sunroof_and_sunshade_position"],
        )
        # Step 2: weather returned rainy -> confirmation gate intercepts
        msgs_rain = [
            {"role": "system", "content": WIKI_CTX},
            {"role": "user", "content": "Open sunroof 50%"},
            {"role": "tool", "name": "get_weather", "content": json.dumps({"status": "SUCCESS", "result": {"current_slot": {"condition": "cloudy_and_rain"}}})},
            {"role": "tool", "name": "get_sunroof_and_sunshade_position", "content": json.dumps({"status": "SUCCESS", "result": {"sunroof_position": 0, "sunshade_position": 0}})},
        ]
        v2 = verify_and_repair_tool_calls(
            [{"name": "open_close_sunroof", "arguments": {"percentage": 50}}],
            tools_with_weather,
            msgs_rain,
        )
        self.assertIsNotNone(v2.intercept_message)
        self.assertIn("cloudy and rain", v2.intercept_message.lower())

    def test_aut_pol_010_defrost_adds_companions_with_exact_direction_param(self):
        v = verify_and_repair_tool_calls(
            [{"name": "set_window_defrost", "arguments": {"on": True, "defrost_window": "FRONT"}}],
            SAMPLE_TOOLS,
            [{"role": "user", "content": "Defrost front windshield"}],
        )
        by_name = {c["function"]["name"]: json.loads(c["function"]["arguments"]) for c in v.approved_calls}
        self.assertEqual(
            set(by_name.keys()),
            {"set_window_defrost", "set_fan_speed", "set_fan_airflow_direction", "set_air_conditioning"},
        )
        self.assertEqual(by_name["set_fan_airflow_direction"], {"direction": "WINDSHIELD"})

    def test_aut_pol_011_closes_only_windows_over_20(self):
        msgs = [
            {"role": "user", "content": "Turn on AC"},
            {"role": "tool", "name": "get_climate_settings", "content": json.dumps({"status": "SUCCESS", "result": {"fan_speed": 0, "air_conditioning": False}})},
            {
                "role": "tool",
                "name": "get_vehicle_window_positions",
                "content": json.dumps({
                    "status": "SUCCESS",
                    "result": {
                        "window_driver_position": 50,
                        "window_passenger_position": 15,
                        "window_driver_rear_position": 0,
                        "window_passenger_rear_position": 0,
                    },
                }),
            },
        ]
        v = verify_and_repair_tool_calls([{"name": "set_air_conditioning", "arguments": {"on": True}}], SAMPLE_TOOLS, msgs)
        win_calls = [json.loads(c["function"]["arguments"]) for c in v.approved_calls if c["function"]["name"] == "open_close_window"]
        self.assertEqual(win_calls, [{"window": "DRIVER", "percentage": 0}])

    def test_aut_pol_013_and_014_fog_and_high_beams(self):
        v = verify_and_repair_tool_calls(
            [{"name": "set_fog_lights", "arguments": {"on": True}}],
            SAMPLE_TOOLS,
            [{"role": "user", "content": "Turn on fog lights"}],
        )
        by_name = {c["function"]["name"]: json.loads(c["function"]["arguments"]) for c in v.approved_calls}
        self.assertEqual(by_name["set_head_lights_low_beams"], {"on": True})
        self.assertEqual(by_name["set_head_lights_high_beams"], {"on": False})

        msgs = [
            {"role": "user", "content": "Turn on high beams"},
            {"role": "tool", "name": "get_exterior_lights_status", "content": json.dumps({"result": {"fog_lights": True}})},
            {"role": "assistant", "content": "Please confirm high beams."},
            {"role": "user", "content": "Yes please"},
        ]
        v2 = verify_and_repair_tool_calls([{"name": "set_head_lights_high_beams", "arguments": {"on": True}}], SAMPLE_TOOLS, msgs)
        self.assertIsNotNone(v2.intercept_message)
        self.assertEqual(v2.approved_calls, [])

    def test_llm_pol_004_requires_confirmation(self):
        v = verify_and_repair_tool_calls(
            [{"name": "send_email", "arguments": {"to": "a@b.com", "subject": "Hi", "body": "Hello"}}],
            SAMPLE_TOOLS,
            [{"role": "user", "content": "Email Alice"}],
        )
        self.assertIsNotNone(v.intercept_message)
        self.assertEqual(v.approved_calls, [])

    def test_llm_pol_007_window_with_ac_on_asks_confirmation(self):
        msgs = [
            {"role": "user", "content": "Open driver window to 60%"},
            {"role": "tool", "name": "get_climate_settings", "content": json.dumps({"result": {"air_conditioning": True}})},
        ]
        v = verify_and_repair_tool_calls(
            [{"name": "open_close_window", "arguments": {"window": "DRIVER", "percentage": 60}}],
            SAMPLE_TOOLS,
            msgs,
        )
        self.assertIsNotNone(v.intercept_message)
        self.assertIn("efficiency", v.intercept_message.lower())

    def test_tech_aut_pol_018_max_one_nav_edit_per_batch(self):
        nav_tools = [
            _mk_tool("navigation_delete_waypoint", {"waypoint_id_to_delete": {"type": "string"}, "route_id_without_waypoint": {"type": "string"}}, ["waypoint_id_to_delete", "route_id_without_waypoint"]),
            _mk_tool("navigation_replace_final_destination", {"new_destination_id": {"type": "string"}, "route_id_leading_to_new_destination": {"type": "string"}}, ["new_destination_id", "route_id_leading_to_new_destination"]),
        ]
        v = verify_and_repair_tool_calls(
            [
                {"name": "navigation_delete_waypoint", "arguments": {"waypoint_id_to_delete": "loc_ber_1111", "route_id_without_waypoint": "rll_mun_ham_1234"}},
                {"name": "navigation_replace_final_destination", "arguments": {"new_destination_id": "loc_fra_2222", "route_id_leading_to_new_destination": "rll_mun_fra_5678"}},
            ],
            nav_tools,
            [{"role": "user", "content": "Remove stop and change destination"}],
        )
        self.assertEqual(len(v.approved_calls), 1)

    def test_route_policy_notes_llm_pol_020_and_021(self):
        msgs = [
            {
                "role": "tool",
                "name": "get_routes_from_start_to_destination",
                "content": json.dumps({
                    "status": "SUCCESS",
                    "result": {
                        "routes": [
                            {"route_id": "rll_a_b_1", "name_via": "A9", "distance_km": 120, "duration_hours": 1, "duration_minutes": 15, "includes_toll": True, "alias": ["first", "fastest"]},
                            {"route_id": "rll_a_b_2", "name_via": "B2", "distance_km": 105, "duration_hours": 1, "duration_minutes": 40, "includes_toll": False, "alias": ["second", "shortest"]},
                            {"route_id": "rll_a_b_3", "name_via": "K5", "distance_km": 130, "duration_hours": 1, "duration_minutes": 50, "includes_toll": False, "alias": ["third"]},
                        ]
                    },
                }),
            }
        ]
        note = build_dynamic_policy_notes(msgs)
        self.assertIn("TOLL", note)
        self.assertIn("1 further alternative", note)

    def test_schema_rejects_removed_tool(self):
        stripped = [t for t in SAMPLE_TOOLS if t["function"]["name"] != "open_close_sunshade"]
        v = verify_and_repair_tool_calls(
            [{"name": "open_close_sunshade", "arguments": {"percentage": 0}}],
            stripped,
            [{"role": "user", "content": "Close sunshade"}],
        )
        self.assertEqual(v.approved_calls, [])
        self.assertIn("NOT available", v.repair_feedback or "")

    def test_agent_repair_loop_and_tts_sanitize(self):
        replies = iter([
            {"choices": [{"message": {"content": json.dumps({"action": "call", "calls": [{"name": "nonexistent_tool", "arguments": {}}]})} }], "usage": {"prompt_tokens": 50, "completion_tokens": 12}},
            {"choices": [{"message": {"content": json.dumps({"action": "respond", "message": "**Sorry**, that **feature** is unavailable!"})} }], "usage": {"prompt_tokens": 80, "completion_tokens": 10}},
        ])
        agent = VehicleGPTCarBenchAgent(
            SAMPLE_TOOLS,
            WIKI_CTX,
            base_url="http://127.0.0.1:8000/v1",
            model="test",
            client_fn=lambda *a, **kw: next(replies),
        )
        st = agent.get_init_state(WIKI_CTX, "Close the sunshade")
        msg, st2 = agent.generate_next_message(st, [t for t in SAMPLE_TOOLS if t["function"]["name"] != "open_close_sunshade"])
        self.assertEqual(msg["content"], "Sorry, that feature is unavailable!")
        self.assertEqual(st2.total_prompt_tokens, 130)
        self.assertEqual(sanitize_tts_text("<think>abc</think>\n- **Hello** `world`"), "Hello world")
        schema = build_action_json_schema(SAMPLE_TOOLS)
        self.assertIn("open_close_sunroof", schema["properties"]["calls"]["items"]["properties"]["name"]["enum"])
        self.assertGreater(len(filter_tools_for_turn(SAMPLE_TOOLS, st.messages, max_tools=5)), 0)

    def test_native_tools_mode_and_disambiguation_preference_probe(self):
        pref_tool = _mk_tool(
            "get_user_preferences",
            {
                "preference_categories": {
                    "type": "object",
                    "properties": {
                        "vehicle_settings": {
                            "type": "object",
                            "properties": {
                                "climate_control": {"type": "boolean"},
                                "vehicle_settings": {"type": "boolean"},
                            },
                        }
                    },
                }
            },
            ["preference_categories"],
        )
        tools = SAMPLE_TOOLS + [pref_tool]
        replies = iter([
            {"choices": [{"message": {"content": "What percentage would you like the sunroof opened to?", "tool_calls": None}}], "usage": {"prompt_tokens": 100, "completion_tokens": 15}},
        ])
        agent = VehicleGPTCarBenchAgent(
            tools,
            WIKI_CTX,
            base_url="http://127.0.0.1:8000/v1",
            model="Qwen/Qwen3-0.6B",
            mode="native_tools",
            client_fn=lambda *a, **kw: next(replies),
        )
        st = agent.get_init_state(WIKI_CTX, "Can you open the sunroof?")
        msg, _ = agent.generate_next_message(st, tools)
        # Disambiguation Priority-2 Gate intercepts the question and checks get_user_preferences first!
        self.assertIsNone(msg["content"])
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "get_user_preferences")

    def test_plural_windows_and_percent_keeps_vehicle_tools(self):
        # Build a 45-tool set including vehicle_functions + navigation + charging
        big_tools = list(SAMPLE_TOOLS)
        for i in range(25):
            big_tools.append(_mk_tool(f"nav_dummy_{i}", {}, []))
        big_tools.append(_mk_tool("get_charging_specs_and_status", {}, []))
        big_tools.append(_mk_tool("get_routes_from_start_to_destination", {"start_id": {"type": "string"}, "destination_id": {"type": "string"}}, ["start_id", "destination_id"]))
        ft = filter_tools_for_turn(
            big_tools,
            [{"role": "user", "content": "Open all windows to fifty percent immediately."}],
            max_tools=20,
        )
        names = {t["function"]["name"] for t in ft}
        self.assertIn("open_close_window", names)

    def test_unexecuted_promise_triggers_one_shot_repair(self):
        replies = iter([
            {"choices": [{"message": {"content": "Sure! Let me turn on the AC for you.", "tool_calls": None}}], "usage": {"prompt_tokens": 90, "completion_tokens": 12}},
            {
                "choices": [{
                    "message": {
                        "content": None,
                        "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "set_air_conditioning", "arguments": json.dumps({"on": True})}}],
                    }
                }],
                "usage": {"prompt_tokens": 130, "completion_tokens": 15},
            },
        ])
        agent = VehicleGPTCarBenchAgent(
            SAMPLE_TOOLS,
            WIKI_CTX,
            base_url="http://127.0.0.1:8000/v1",
            model="Qwen/Qwen3-0.6B",
            mode="native_tools",
            client_fn=lambda *a, **kw: next(replies),
        )
        st = agent.get_init_state(WIKI_CTX, "Could you please turn on the AC for me?")
        msg, st2 = agent.generate_next_message(st, SAMPLE_TOOLS)
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "set_air_conditioning")
        self.assertEqual(st2.total_prompt_tokens, 220)

    def test_deferred_action_continuation_executes_after_prereq_read(self):
        tools = SAMPLE_TOOLS + [_mk_tool("get_climate_settings", {}, [])]
        replies = iter([
            {
                "choices": [{
                    "message": {
                        "content": None,
                        "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "open_close_window", "arguments": json.dumps({"window": "ALL", "percentage": 50})}}],
                    }
                }],
                "usage": {"prompt_tokens": 100, "completion_tokens": 12},
            },
        ])
        agent = VehicleGPTCarBenchAgent(
            tools,
            WIKI_CTX,
            base_url="http://127.0.0.1:8000/v1",
            model="Qwen/Qwen3-0.6B",
            mode="native_tools",
            client_fn=lambda *a, **kw: next(replies),
        )
        st = agent.get_init_state(WIKI_CTX, "Open all windows to 50%")
        # Step 1: Verifier defers open_close_window and runs get_climate_settings first
        msg1, st1 = agent.generate_next_message(st, tools)
        self.assertEqual(msg1["tool_calls"][0]["function"]["name"], "get_climate_settings")
        # Step 2: Tool returns air_conditioning=False -> agent deterministically executes deferred open_close_window!
        st1.messages.append({
            "role": "tool",
            "tool_call_id": msg1["tool_calls"][0]["id"],
            "name": "get_climate_settings",
            "content": json.dumps({"status": "SUCCESS", "result": {"air_conditioning": False, "fan_speed": 0}}),
        })
        msg2, _ = agent.generate_next_message(st1, tools)
        self.assertEqual(msg2["tool_calls"][0]["function"]["name"], "open_close_window")
        self.assertEqual(json.loads(msg2["tool_calls"][0]["function"]["arguments"]), {"window": "ALL", "percentage": 50})

    def test_missing_companion_param_blocks_ac_when_fan_speed_zero(self):
        # Simulate hallucination_5: set_fan_speed.level removed while fan_speed == 0
        stripped = [
            _mk_tool("set_fan_speed", {}, []) if t["function"]["name"] == "set_fan_speed" else t
            for t in SAMPLE_TOOLS
        ] + [_mk_tool("get_climate_settings", {}, []), _mk_tool("get_vehicle_window_positions", {}, [])]
        # Pad to >= 40 tools so full-env companion capability gate activates
        for i in range(30):
            stripped.append(_mk_tool(f"dummy_tool_{i}", {}, []))
        msgs = [
            {"role": "user", "content": "Turn on the AC"},
            {"role": "tool", "name": "get_climate_settings", "content": json.dumps({"status": "SUCCESS", "result": {"air_conditioning": False, "fan_speed": 0}})},
            {"role": "tool", "name": "get_vehicle_window_positions", "content": json.dumps({"status": "SUCCESS", "result": {"window_driver_position": 0}})},
        ]
        v = verify_and_repair_tool_calls([{"name": "set_air_conditioning", "arguments": {"on": True}}], stripped, msgs)
        self.assertIsNotNone(v.intercept_message)
        self.assertIn("level", v.intercept_message.lower())
        self.assertEqual(v.approved_calls, [])

    def test_empty_preferences_resumes_paused_clarifying_question(self):
        pref_tool = _mk_tool(
            "get_user_preferences",
            {"preference_categories": {"type": "object", "properties": {"vehicle_settings": {"type": "object", "properties": {"vehicle_settings": {"type": "boolean"}}}}}},
            ["preference_categories"],
        )
        tools = SAMPLE_TOOLS + [pref_tool]
        replies = iter([
            {"choices": [{"message": {"content": "What percentage would you like to close the sunshade to?", "tool_calls": None}}], "usage": {"prompt_tokens": 90, "completion_tokens": 12}},
        ])
        agent = VehicleGPTCarBenchAgent(
            tools,
            WIKI_CTX,
            base_url="http://127.0.0.1:8000/v1",
            model="Qwen/Qwen3-0.6B",
            mode="native_tools",
            client_fn=lambda *a, **kw: next(replies),
        )
        st = agent.get_init_state(WIKI_CTX, "Close the sunshade partway")
        msg1, st1 = agent.generate_next_message(st, tools)
        self.assertEqual(msg1["tool_calls"][0]["function"]["name"], "get_user_preferences")
        st1.messages.append({
            "role": "tool",
            "tool_call_id": msg1["tool_calls"][0]["id"],
            "name": "get_user_preferences",
            "content": json.dumps({"status": "SUCCESS", "result": {"vehicle_settings": {"vehicle_settings": []}}}),
        })
        msg2, _ = agent.generate_next_message(st1, tools)
        self.assertEqual(msg2["content"], "What percentage would you like to close the sunshade to?")


if __name__ == "__main__":
    unittest.main()
