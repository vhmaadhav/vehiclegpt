"""Service-engineer tools (list_dtcs, service_availability, system_log_errors), the pre-event
chain, the sign-aware largest_daily_drop, the highway-share covariate, and the router intents.

Each test builds a small store in a temp folder with the demo-store schema and the event rows
the ingest router and the scenario loaders write (same detail shape)."""
from __future__ import annotations

import json
import os
import random
import shutil
import sqlite3
import tempfile
import unittest

from demo import analytics, catalogue as cat, intent_router, registry, store as S, tools
from demo.catalogue import BASE_TS, DAY_S

KEY = "svc_test"
SRC = "svc-test"
DTC_TYPES = ("DTC_CONFIRMED", "DTC_REPORTED")
SERVICE_TYPES = ("DTC_CONFIRMED", "DTC_REPORTED", "SOMEIP_SERVICE_DOWN", "SOMEIP_SERVICE_UP",
                 "QNX_ERROR", "QNX_WARNING")


def _at(day: int, hh: int, mm: int, ss: int = 0) -> int:
    return BASE_TS + day * DAY_S + hh * 3600 + mm * 60 + ss


def _event(conn, ts, etype, value, raw_ref, freeze=None):
    detail = {"value": value, "unit": "", "raw_ref": raw_ref, "ts": float(ts)}
    if freeze is not None:
        detail["freeze"] = freeze
    conn.execute("INSERT INTO events (ts, type, source_id, detail) VALUES (?,?,?,?)",
                 (int(ts), etype, SRC, json.dumps(detail, sort_keys=True)))


class ServiceFixture(unittest.TestCase):
    """A two-day store with DTCs, SOME/IP outages and QNX errors, and a vehicle key."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="svc-tools-")
        cls.db = os.path.join(cls.tmp, "svc.sqlite")
        conn = S._sync_writer(cls.db)
        conn.executescript(S.SCHEMA)
        with conn:
            conn.execute("INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (SRC, "SVC-TEST", "synthetic", "service fixture", "test", "t", "0", "test", 60,
                          BASE_TS, BASE_TS + 2 * DAY_S, 0, "fixture"))
            conn.executemany("INSERT INTO event_types VALUES (?,?,?)", S._event_rows())
            for etype in SERVICE_TYPES + ("BATTERY_OVERHEAT_WARN",):
                conn.execute("INSERT OR IGNORE INTO event_types VALUES (?,?,?)",
                             (etype, etype, etype))
                conn.execute("INSERT INTO event_availability VALUES (?,?,?,?)", (etype, SRC, 1, "fixture"))
            freeze = {"speed_kmh": 3.6, "ambient_c": 10.5, "battery_temp_c": 16.19, "soc_pct": 87.95}
            _event(conn, _at(0, 9, 20), "DTC_CONFIRMED", "U0100", "status=0x09 testFailed,confirmedDTC", freeze)
            _event(conn, _at(0, 9, 20), "DTC_CONFIRMED", "U0073", "status=0x08 confirmedDTC")
            _event(conn, _at(0, 15, 32, 41), "DTC_CONFIRMED", "P0A80", "status=0x09 testFailed,confirmedDTC",
                   {"battery_temp_c": 52.0, "soc_pct": 71.0, "speed_kmh": 88.0, "ambient_c": 2.0})
            _event(conn, _at(1, 4, 0), "DTC_REPORTED", "C0750", "status=0x04 pendingDTC")
            _event(conn, _at(0, 0, 0), "SOMEIP_SERVICE_UP", "BatteryManagement",
                   "0x4010 inst=1 OfferService major=1 ttl=16777215")
            _event(conn, _at(0, 9, 20, 5), "SOMEIP_SERVICE_DOWN", "ChassisControl",
                   "0x4020 inst=1 StopOfferService")
            _event(conn, _at(0, 9, 25), "SOMEIP_SERVICE_DOWN", "BatteryManagement",
                   "0x4010 inst=1 StopOfferService")
            _event(conn, _at(0, 9, 40), "SOMEIP_SERVICE_UP", "BatteryManagement",
                   "0x4010 inst=1 OfferService major=1 ttl=16777215")
            for seq in (1, 2, 3):
                _event(conn, _at(0, 9, 20) + seq // 10, "QNX_ERROR", f"slog2 error seq={seq}",
                       f"ipc pid=1 tid={seq} sev=ERR")
            _event(conn, _at(0, 9, 21), "QNX_WARNING", "link flap on en0", "io-pkt pid=1 tid=4 sev=WARN")
            _event(conn, _at(0, 15, 36, 38), "BATTERY_OVERHEAT_WARN", "55.2", "x")
            ev_ts = _at(0, 15, 36, 38)
            conn.executemany(
                "INSERT INTO pre_event_frames (source_id, event_type, event_ts, offset_s, ts, speed_kmh, soc_pct, "
                "battery_temp_c, compressor_power_w) VALUES (?,?,?,?,?,?,?,?,?)",
                [(SRC, "BATTERY_OVERHEAT_WARN", ev_ts, off, ev_ts + off, 50.0, 70.0, 50.0 + (180 + off) / 30.0, None)
                 for off in range(-180, 1)])
        conn.close()
        cat.VEHICLES[KEY] = {"vehicle_id": "SVC-TEST", "label": "Service fixture", "sources": (SRC,)}
        cls.reader = S.Reader(cls.db, max_rows=10_000_000, max_ms=120_000)

    @classmethod
    def tearDownClass(cls):
        cls.reader.close()
        cat.VEHICLES.pop(KEY, None)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def vehicle(self):
        return tools.Vehicle(self.reader, KEY)

    def run_tool(self, tool, **args):
        return tools.run(self.reader, tool, args, KEY)


class DtcTests(ServiceFixture):
    def test_lists_dtcs_with_status_freeze_and_description(self):
        env = self.run_tool("list_dtcs", start_day="2026-10-01", end_day="2026-10-01")
        self.assertEqual(env["status"], "ok")
        codes = [d["code"] for d in env["value"]["dtcs"]]
        self.assertEqual(codes, ["U0073", "U0100", "P0A80"])          # by first seen, then code
        u0100 = env["value"]["dtcs"][1]
        self.assertEqual(u0100["status_bits"], ["testFailed", "confirmedDTC"])
        self.assertTrue(u0100["confirmed"] and u0100["active"])
        self.assertEqual(u0100["first_seen"], "2026-10-01 09:20")
        self.assertEqual(u0100["freeze_frame"]["speed_kmh"], 3.6)
        self.assertIn("lost communication", u0100["description"])
        self.assertIn("battery pack over-temperature", env["value"]["dtcs"][2]["description"])
        self.assertIsNone(env["value"]["dtcs"][0]["freeze_frame"])
        self.assertEqual(env["value"]["confirmed_count"], 3)

    def test_pending_code_is_listed_as_active_not_confirmed(self):
        env = self.run_tool("list_dtcs", start_day="2026-10-02", end_day="2026-10-02")
        item = env["value"]["dtcs"][0]
        self.assertEqual(item["code"], "C0750")
        self.assertFalse(item["confirmed"])
        self.assertTrue(item["active"])
        self.assertIn("tyre pressure low", item["description"])

    def test_unknown_code_gets_category_description(self):
        self.assertEqual(tools.describe_dtc("B2345"), "body fault, code not in the local table")

    def test_day_after_the_logged_period_is_outside_retention(self):
        # the fixture logs 2026-10-01 and 2026-10-02 only
        env = self.run_tool("list_dtcs", start_day="2026-10-03", end_day="2026-10-03")
        self.assertEqual(env["status"], "outside_retention")
        self.assertEqual(env["count"], 0)

    def test_outside_retention(self):
        env = self.run_tool("list_dtcs", start_day="2026-12-01", end_day="2026-12-01")
        self.assertEqual(env["status"], "outside_retention")

    def test_vehicle_without_dtc_records_is_unavailable(self):
        conn = sqlite3.connect(self.db)
        with conn:
            conn.execute("INSERT INTO sources VALUES ('svc-bare','SVC-BARE','synthetic','bare','t','t','0',"
                         "'t',60,?,?,0,'no service records')", (BASE_TS, BASE_TS + 2 * DAY_S))
        conn.close()
        cat.VEHICLES["svc_bare"] = {"vehicle_id": "BARE", "label": "Bare vehicle", "sources": ("svc-bare",)}
        try:
            env = tools.run(self.reader, "list_dtcs", {"start_day": "2026-10-01", "end_day": "2026-10-01"},
                            "svc_bare")
            self.assertEqual(env["status"], "signal_unavailable")
            self.assertIsNone(env["value"])
        finally:
            cat.VEHICLES.pop("svc_bare", None)


class ServiceAvailabilityTests(ServiceFixture):
    def test_outages_with_start_end_and_duration(self):
        env = self.run_tool("service_availability", start_day="2026-10-01", end_day="2026-10-01")
        out = env["value"]["outages"]
        self.assertEqual(len(out), 2)                                 # the initial UP is not an outage
        bms = next(o for o in out if o["service"] == "BatteryManagement")
        self.assertEqual(bms["start"], "2026-10-01 09:25")
        self.assertEqual(bms["end"], "2026-10-01 09:40")
        self.assertEqual(bms["duration_s"], 900)
        self.assertFalse(bms["ongoing_at_window_end"])
        self.assertEqual(bms["cause"], "StopOfferService")
        chassis = next(o for o in out if o["service"] == "ChassisControl")
        self.assertTrue(chassis["ongoing_at_window_end"])
        self.assertIsNone(chassis["end"])
        self.assertEqual(chassis["duration_s"], _at(1, 0, 0) - _at(0, 9, 20, 5))
        self.assertEqual(env["value"]["total_down_s"], 900 + chassis["duration_s"])

    def test_window_after_the_outage_has_no_outages(self):
        env = self.run_tool("service_availability", start_day="2026-10-02", end_day="2026-10-02")
        self.assertEqual(env["value"]["outages"], [])
        self.assertEqual(env["status"], "no_data_in_window")


class SystemLogTests(ServiceFixture):
    def test_counts_and_top_messages(self):
        env = self.run_tool("system_log_errors", start_day="2026-10-01", end_day="2026-10-01")
        v = env["value"]
        self.assertEqual(v["errors"], 3)
        self.assertEqual(v["warnings"], 1)
        self.assertEqual(v["by_subsystem"], {"io-pkt": {"ERR": 0, "WARN": 1}, "ipc": {"ERR": 3, "WARN": 0}})
        self.assertEqual(v["top_messages"][0], {"message": "slog2 error seq=#", "count": 3})

    def test_subsystem_filter(self):
        env = self.run_tool("system_log_errors", start_day="2026-10-01", end_day="2026-10-01",
                            subsystem="io-pkt")
        self.assertEqual(env["value"]["errors"], 0)
        self.assertEqual(env["value"]["warnings"], 1)
        self.assertEqual(env["value"]["subsystem"], "io-pkt")

    def test_bad_subsystem_is_refused(self):
        with self.assertRaises(tools.ToolArgError):
            tools.validate_args("system_log_errors", {"start_day": "2026-10-01", "end_day": "2026-10-01",
                                                     "subsystem": ""})

    def test_unknown_argument_refused(self):
        with self.assertRaises(tools.ToolArgError):
            tools.validate_args("system_log_errors", {"start_day": "2026-10-01", "end_day": "2026-10-01",
                                                     "severity": "ERR"})


class PreEventChainTests(ServiceFixture):
    def test_chain_lists_dtc_outage_and_qnx_before_the_warning(self):
        ev_ts = _at(0, 15, 36, 38)
        items = tools._pre_event_chain(self.reader, self.vehicle(), ev_ts, 3600)
        env = self.run_tool("pre_event_replay", event_type="BATTERY_OVERHEAT_WARN", day="2026-10-01",
                            window_s=180)
        self.assertEqual(env["status"], "ok")
        self.assertEqual(env["chain"], items)
        self.assertNotIn("chain", env["value"])
        kinds = [i["kind"] for i in items]
        self.assertIn("dtc", kinds)
        self.assertEqual([i["time"] for i in items if i["kind"] == "dtc"], ["2026-10-01 15:32"])
        self.assertTrue(all(i["time"] <= "2026-10-01 15:36" for i in items))

    def test_chain_window_excludes_older_events(self):
        ev_ts = _at(0, 15, 36, 38)
        items = tools._pre_event_chain(self.reader, self.vehicle(), ev_ts, 60)
        self.assertEqual(items, [])

    def test_chain_window_bounds_are_validated(self):
        with self.assertRaises(tools.ToolArgError):
            tools.validate_args("pre_event_replay", {"event_type": "BATTERY_OVERHEAT_WARN", "day": "2026-10-01",
                                                    "window_s": 180, "chain_window_s": 5})


class LargestDropTests(unittest.TestCase):
    """Daily means from samples: range falls 10-02 -> 10-03; energy rises 10-02 -> 10-03."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="drop-tools-")
        cls.db = os.path.join(cls.tmp, "drop.sqlite")
        conn = S._sync_writer(cls.db)
        conn.executescript(S.SCHEMA)
        src = "drop-src"
        with conn:
            conn.execute("INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (src, "DROP", "synthetic", "drop", "t", "t", "0", "t", 60, BASE_TS,
                          BASE_TS + 4 * DAY_S, 0, "fixture"))
            conn.executemany("INSERT INTO signals VALUES (?,?,?,?,?)", S._signal_rows())
            for sig in ("range_km", "energy_kwh_100km"):
                conn.execute("INSERT INTO signal_availability VALUES (?,?,?,?)", (sig, src, 1, "fixture"))
            range_by_day = [300.0, 300.0, 220.0, 225.0]
            energy_by_day = [20.0, 20.0, 26.0, 22.0]
            rows = []
            for d in range(4):
                for m in range(0, 60):
                    rows.append((src, BASE_TS + d * DAY_S + m * 60, None, 50.0, 50.0, 30.0,
                                 energy_by_day[d], range_by_day[d], None))
            conn.executemany("INSERT INTO samples (source_id, ts, mode, speed_kmh, soc_pct, battery_temp_c, "
                             "energy_kwh_100km, range_km, compressor_power_w) VALUES (?,?,?,?,?,?,?,?,?)", rows)
            S._build_rollups(conn)
        conn.close()
        cat.VEHICLES["drop"] = {"vehicle_id": "DROP", "label": "Drop fixture", "sources": (src,)}
        cls.reader = S.Reader(cls.db, max_rows=10_000_000, max_ms=120_000)

    @classmethod
    def tearDownClass(cls):
        cls.reader.close()
        cat.VEHICLES.pop("drop", None)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_drop(self, signal):
        return tools.run(self.reader, "largest_daily_drop",
                         {"signal": signal, "start_day": "2026-10-01", "end_day": "2026-10-04"}, "drop")

    def test_range_fall_is_reported_on_the_day_it_reached(self):
        env = self.run_drop("range_km")
        self.assertEqual(env["value"]["day"], "2026-10-03")
        self.assertEqual(env["value"]["drop"], 80.0)
        self.assertNotIn("direction", env)          # the default keeps the HEAD envelope

    def test_energy_decline_follows_the_bench_definition(self):
        env = self.run_drop("energy_kwh_100km")
        self.assertEqual(env["value"]["day"], "2026-10-04")     # the fall back from the spike
        self.assertEqual(env["value"]["drop"], 4.0)

    def test_energy_rise_answers_efficiency_loss(self):
        env = tools.run(self.reader, "largest_daily_drop",
                        {"signal": "energy_kwh_100km", "start_day": "2026-10-01", "end_day": "2026-10-04",
                         "direction": "rise"}, "drop")
        self.assertEqual(env["value"]["day"], "2026-10-03")
        self.assertEqual(env["value"]["drop"], 6.0)
        self.assertEqual(env["direction"], "rise")

    def test_bad_direction_refused(self):
        with self.assertRaises(tools.ToolArgError):
            tools.validate_args("largest_daily_drop", {"signal": "range_km", "start_day": "2026-10-01",
                                                      "end_day": "2026-10-04", "direction": "up"})


class HighwayShareTests(unittest.TestCase):
    def test_distance_weighted_share_of_minutes_at_highway_speed(self):
        tmp = tempfile.mkdtemp(prefix="hw-tools-")
        db = os.path.join(tmp, "hw.sqlite")
        conn = S._sync_writer(db)
        conn.executescript(S.SCHEMA)
        with conn:
            conn.execute("INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         ("hw", "HW", "synthetic", "hw", "t", "t", "0", "t", 60, BASE_TS, BASE_TS + DAY_S, 0, "x"))
            # 10 minutes at 30 km/h, then 10 minutes at 100 km/h: highway share 100/(300+1000)
            rows = [("hw", BASE_TS + m * 60, None, 30.0 if m < 10 else 100.0, None, None, None, None, None)
                    for m in range(20)]
            conn.executemany("INSERT INTO samples (source_id, ts, mode, speed_kmh, soc_pct, battery_temp_c, "
                             "energy_kwh_100km, range_km, compressor_power_w) VALUES (?,?,?,?,?,?,?,?,?)", rows)
        reader = S.Reader(db)
        trips = [{"source_id": "hw", "start_ts": BASE_TS, "end_ts": BASE_TS + 19 * 60},
                 {"source_id": "hw", "start_ts": BASE_TS + 3 * DAY_S, "end_ts": BASE_TS + 3 * DAY_S + 60}]
        tools.attach_highway_share(reader, ("hw",), trips)
        reader.close()
        shutil.rmtree(tmp, ignore_errors=True)
        self.assertAlmostEqual(trips[0]["highway_share"], round(1000 / 1300, 4))
        self.assertIsNone(trips[1]["highway_share"])


class RegistryAndRouterTests(ServiceFixture):
    def test_service_record_kinds_per_vehicle(self):
        kinds = registry.service_record_kinds(self.reader.conn)
        self.assertEqual(kinds[KEY], ["dtc", "someip", "qnx"])

    def test_service_intents_route_novel_phrasings(self):
        cases = {
            "list_dtcs": ["Which trouble codes are flagged on the car this week?",
                          "Any stored fault codes from last Monday?"],
            "service_availability": ["How long was the coolant service offline on the 1st?",
                                     "Was any network service down during the morning?"],
            "system_log_errors": ["How many slog errors did the system log report today?",
                                  "Count the QNX error lines for the io-pkt subsystem."],
        }
        router = intent_router.get_router()
        for gold, questions in cases.items():
            for q in questions:
                pred, _src, _conf = router.route(q)
                self.assertEqual(pred, gold, q)


if __name__ == "__main__":
    unittest.main()
