"""Unit tests for pure-stdlib CANsec multi-bus CAN integrity & EAVR integration (M6 WP2-WP8).

Note: These unit tests use strictly labeled synthetic CAN fixtures to test parsing,
bus monitors, freshness verification, and EAVR cyber-physical integration. They do
NOT represent empirical AutoHack benchmark scores.
"""
from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

from cansec import (
    ATTACK_STATE_NORMAL,
    ATTACK_STATE_ONGOING,
    ATTACK_STATE_RECOVERY,
    BUS_B_CAN,
    BUS_C_CAN,
    BUS_P_CAN,
    CONTEXT_ACTIVE,
    CONTEXT_BUS_QUIET,
    CONTEXT_CAPTURE_GAP,
    COUNTER_STATUS_AMBIGUOUS,
    COUNTER_STATUS_NONE,
    COUNTER_STATUS_VERIFIED,
    EPISTEMIC_CRYPTO_FAILED,
    EPISTEMIC_CRYPTO_VERIFIED,
    EPISTEMIC_STATISTICAL_SUSPICION,
    EPISTEMIC_UNVERIFIABLE,
    FRESHNESS_CRYPTO_VERIFIED,
    FRESHNESS_FAILED,
    FRESHNESS_STATISTICAL_REPLAY_SUSPECTED,
    FRESHNESS_UNVERIFIABLE,
    VERDICT_BENIGN,
    VERDICT_CRYPTO_FRESHNESS_FAILED,
    VERDICT_SUSPECTED_DOS,
    VERDICT_SUSPECTED_FUZZING,
    VERDICT_SUSPECTED_REPLAY,
    VERDICT_SUSPECTED_SPOOFING,
    VERDICT_SUSPECTED_SUSPENSION,
    VERDICT_SUSPECTED_UDS_SPOOFING,
    BusProfile,
    CANFrame,
    FreshnessVerifier,
    IngestionStats,
    MultiBusCANMonitor,
    PeriodicAbsenceWatchdog,
    SecurityCheckpointAnchor,
    fit_bus_profile,
    sign_frame_mac,
    stream_can_file,
    stream_csv_lines,
    verify_event_chain,
)
from cel import build_evidence_record, verify_claim
from demo.eavr_engine import list_scenes, run_cyber_physical_replay_showcase
from physics import evaluate_physics_consistency
from qsig.dual_axis import HIGH_TRUST_NORMAL, assess_dual_axis


def _synthetic_benign_frames() -> tuple[list[CANFrame], list[CANFrame], list[CANFrame]]:
    # Periodic C-CAN 0x220 every 10ms with rolling low-nibble counter and smooth byte[1]
    c_frames = [
        CANFrame(
            timestamp=i * 0.010,
            bus=BUS_C_CAN,
            can_id=0x220,
            dlc=8,
            data=bytes([i & 0x0F, 0x30 + (i % 6), 0x10, 0x20, 0x30, 0x40, 0x50, 0x60]),
            label="Normal",
        )
        for i in range(120)
    ]
    # Periodic P-CAN 0x310 every 20ms with bounded values
    p_frames = [
        CANFrame(
            timestamp=i * 0.020,
            bus=BUS_P_CAN,
            can_id=0x310,
            dlc=8,
            data=bytes([(i * 2) & 0xFF, 0x50 + (i % 4), 0x00, 0x11, 0x22, 0x33, 0x44, 0x55]),
            label="Normal",
        )
        for i in range(90)
    ]
    # Aperiodic event-driven B-CAN 0x410 + benign UDS TesterPresent (0x3E) on 0x7DF
    b_gaps = [0.05, 0.42, 1.85, 0.12, 2.40, 0.08, 0.95, 1.60, 0.25, 3.10] * 3
    b_frames: list[CANFrame] = []
    t = 0.0
    for idx, dt_step in enumerate(b_gaps):
        t += dt_step
        b_frames.append(
            CANFrame(
                timestamp=t,
                bus=BUS_B_CAN,
                can_id=0x410,
                dlc=8,
                data=bytes([0x01, idx & 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
                label="Normal",
            )
        )
    return c_frames, p_frames, b_frames


class TestCANsecIngestionAndProfile(unittest.TestCase):
    def test_streaming_csv_and_zip_and_malformed_tracking(self) -> None:
        csv_lines = [
            "Timestamp,CAN ID,DLC,DATA[0],DATA[1],DATA[2],DATA[3],DATA[4],DATA[5],DATA[6],DATA[7],Label",
            "0.010,0x220,8,01,30,10,20,30,40,50,60,Normal",
            "0.005,0x220,8,02,31,10,20,30,40,50,60,Normal",  # non-monotonic ts
            "0.020,0xZZZ,8,00,00,00,00,00,00,00,00,Normal",  # invalid hex id
            "0.030,0x220,8,03,32,10,20,,,,,Normal",          # DLC mismatch (4 bytes < 8)
        ]
        stats = IngestionStats()
        frames = list(stream_csv_lines(csv_lines, default_bus=BUS_C_CAN, stats=stats))
        self.assertEqual(len(frames), 3)
        self.assertEqual(stats.valid_frames, 3)
        self.assertEqual(stats.malformed_rows, 1)
        self.assertEqual(stats.invalid_hex_rows, 1)
        self.assertEqual(stats.non_monotonic_timestamps, 1)
        self.assertEqual(stats.dlc_mismatches, 1)

        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "c_can_sample.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("C-CAN/drive_01.csv", "\n".join(csv_lines[:2]) + "\n")
            zframes = list(stream_can_file(zpath, member="C-CAN/drive_01.csv"))
            self.assertEqual(len(zframes), 1)
            self.assertEqual(zframes[0].bus, BUS_C_CAN)
            self.assertEqual(zframes[0].can_id, 0x220)
            self.assertEqual(zframes[0].dlc, 8)

    def test_fit_bus_profile_periodic_aperiodic_counter_and_roundtrip(self) -> None:
        c_frames, _, b_frames = _synthetic_benign_frames()
        c_prof = fit_bus_profile(BUS_C_CAN, c_frames)
        b_prof = fit_bus_profile(BUS_B_CAN, b_frames)

        self.assertTrue(c_prof.id_profiles[0x220].is_periodic)
        self.assertTrue(any(idx == 0 and mode == "low" for idx, mode, _ in c_prof.id_profiles[0x220].counter_nibbles))
        self.assertFalse(b_prof.id_profiles[0x410].is_periodic)

        raw = c_prof.to_dict()
        restored = BusProfile.from_dict(raw)
        self.assertEqual(restored.checksum_sha256, c_prof.checksum_sha256)
        raw["total_frames"] = 999999
        with self.assertRaises(ValueError):
            BusProfile.from_dict(raw)


class TestCANsecMonitorsAndFreshness(unittest.TestCase):
    def setUp(self) -> None:
        c_tr, p_tr, b_tr = _synthetic_benign_frames()
        self.profiles = {
            BUS_C_CAN: fit_bus_profile(BUS_C_CAN, c_tr),
            BUS_P_CAN: fit_bus_profile(BUS_P_CAN, p_tr),
            BUS_B_CAN: fit_bus_profile(BUS_B_CAN, b_tr),
        }
        self.monitor = MultiBusCANMonitor(self.profiles)

    def test_benign_unsigned_is_honestly_unverifiable(self) -> None:
        # Dynamic clean segment across all 3 buses (no repeats, clean periodic + aperiodic traffic)
        window: list[CANFrame] = []
        for i in range(25):
            window.append(
                CANFrame(
                    timestamp=10.0 + i * 0.010,
                    bus=BUS_C_CAN,
                    can_id=0x220,
                    dlc=8,
                    data=bytes([(i + 3) & 0x0F, 0x30 + (i % 5), 0x10, 0x20, 0x30, 0x40, 0x50, 0x60]),
                )
            )
            window.append(
                CANFrame(
                    timestamp=10.0 + i * 0.020,
                    bus=BUS_P_CAN,
                    can_id=0x310,
                    dlc=8,
                    data=bytes([(20 + i) & 0xFF, 0x50 + (i % 3), 0x00, 0x11, 0x22, 0x33, 0x44, 0x55]),
                )
            )
        # Include normal aperiodic B-CAN bursts with strictly monotonic timestamps
        t_b = 10.0
        for idx, dt_step in enumerate([0.04, 0.31, 0.85, 0.09]):
            t_b += dt_step
            window.append(
                CANFrame(
                    timestamp=t_b,
                    bus=BUS_B_CAN,
                    can_id=0x410,
                    dlc=8,
                    data=bytes([0x01, 100 + idx, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
                )
            )
        ev = self.monitor.evaluate_window(window)
        self.assertEqual(ev.verdict, VERDICT_BENIGN)
        self.assertEqual(ev.freshness_status, FRESHNESS_UNVERIFIABLE)
        self.assertEqual(ev.epistemic_level, EPISTEMIC_UNVERIFIABLE)
        self.assertFalse(ev.blocks_telemetry_trust)

    def test_pcan_dos_flood_detected(self) -> None:
        # Flood P-CAN with high-priority 0x000 frames (200 frames in 0.05s = 4000 fps)
        dos_frames = [
            CANFrame(timestamp=20.0 + i * 0.00025, bus=BUS_P_CAN, can_id=0x000, dlc=8, data=b"\x00" * 8)
            for i in range(200)
        ]
        ev = self.monitor.evaluate_window(dos_frames)
        self.assertEqual(ev.verdict, VERDICT_SUSPECTED_DOS)
        self.assertTrue(ev.blocks_telemetry_trust)

    def test_fuzzing_unknown_ids_detected(self) -> None:
        fuzz_frames = [
            CANFrame(timestamp=30.0 + i * 0.01, bus=BUS_C_CAN, can_id=0x220, dlc=8, data=bytes([i & 0x0F, 0x30, 0, 0, 0, 0, 0, 0]))
            for i in range(6)
        ] + [
            CANFrame(timestamp=30.065, bus=BUS_C_CAN, can_id=0x6AA, dlc=8, data=b"\xDE\xAD\xBE\xEF\x00\x00\x00\x00"),
            CANFrame(timestamp=30.075, bus=BUS_C_CAN, can_id=0x6AB, dlc=8, data=b"\xCA\xFE\xBA\xBE\x00\x00\x00\x00"),
        ]
        ev = self.monitor.evaluate_window(fuzz_frames)
        self.assertEqual(ev.verdict, VERDICT_SUSPECTED_FUZZING)
        self.assertTrue(ev.blocks_telemetry_trust)

    def test_spoofing_periodic_collision_and_counter_jump_detected(self) -> None:
        # Legitimate frame then immediate injected spoofing frame with wrong counter & Hamming spike
        spoof_frames = [
            CANFrame(timestamp=40.000, bus=BUS_C_CAN, can_id=0x220, dlc=8, data=bytes([0x01, 0x30, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60])),
            CANFrame(timestamp=40.001, bus=BUS_C_CAN, can_id=0x220, dlc=8, data=bytes([0x09, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00])),
            CANFrame(timestamp=40.010, bus=BUS_C_CAN, can_id=0x220, dlc=8, data=bytes([0x02, 0x31, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60])),
            CANFrame(timestamp=40.011, bus=BUS_C_CAN, can_id=0x220, dlc=8, data=bytes([0x0D, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00])),
        ]
        ev = self.monitor.evaluate_window(spoof_frames)
        self.assertEqual(ev.verdict, VERDICT_SUSPECTED_SPOOFING)
        self.assertTrue(ev.blocks_telemetry_trust)

    def test_unsigned_replay_stays_statistical_suspicion(self) -> None:
        seq = [
            bytes([k & 0x0F, 0x31 + k, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60])
            for k in range(6)
        ]
        frames = [
            CANFrame(timestamp=50.0 + i * 0.010, bus=BUS_C_CAN, can_id=0x220, dlc=8, data=seq[i])
            for i in range(6)
        ] + [
            CANFrame(timestamp=50.062 + i * 0.002, bus=BUS_C_CAN, can_id=0x220, dlc=8, data=seq[i])
            for i in range(6)
        ]
        ev = self.monitor.evaluate_window(frames)
        self.assertEqual(ev.verdict, VERDICT_SUSPECTED_REPLAY)
        self.assertEqual(ev.freshness_status, FRESHNESS_STATISTICAL_REPLAY_SUSPECTED)
        self.assertEqual(ev.epistemic_level, EPISTEMIC_STATISTICAL_SUSPICION)
        self.assertTrue(ev.blocks_telemetry_trust)
        self.assertLessEqual(ev.trust_cap, 0.35)

    def test_bcan_uds_spoofing_detected(self) -> None:
        # 0x7DF Single Frame len=2, SID=0x11 (ECUReset, subfunction 0x01)
        uds_frames = [
            CANFrame(timestamp=60.00, bus=BUS_B_CAN, can_id=0x410, dlc=8, data=b"\x01\x01\x00\x00\x00\x00\x00\x00"),
            CANFrame(timestamp=60.05, bus=BUS_B_CAN, can_id=0x7DF, dlc=8, data=b"\x02\x11\x01\x00\x00\x00\x00\x00"),
        ]
        ev = self.monitor.evaluate_window(uds_frames)
        self.assertEqual(ev.verdict, VERDICT_SUSPECTED_UDS_SPOOFING)
        self.assertTrue(ev.blocks_telemetry_trust)

    def test_cryptographic_mac_and_monotonic_counter_verification(self) -> None:
        key = b"secoc-ecu-shared-test-key"
        mon = MultiBusCANMonitor(self.profiles, secret_key=key)

        good_frames = []
        for i in range(8):
            d = bytes([(i + 1) & 0x0F, 0x31 + (i % 4), 0x10, 0x20, 0x30, 0x40, 0x50, 0x60])
            ctr = 100 + i
            good_frames.append(
                CANFrame(
                    timestamp=70.0 + i * 0.01,
                    bus=BUS_C_CAN,
                    can_id=0x220,
                    dlc=8,
                    data=d,
                    mac_hex=sign_frame_mac(key, BUS_C_CAN, 0x220, 8, d, ctr),
                    freshness_counter=ctr,
                )
            )
        ev_ok = mon.evaluate_window(good_frames)
        self.assertEqual(ev_ok.verdict, VERDICT_BENIGN)
        self.assertEqual(ev_ok.freshness_status, FRESHNESS_CRYPTO_VERIFIED)
        self.assertEqual(ev_ok.epistemic_level, EPISTEMIC_CRYPTO_VERIFIED)
        self.assertFalse(ev_ok.blocks_telemetry_trust)

        # Counter rollback triggers cryptographic freshness failure
        rollback = list(good_frames)
        d0 = good_frames[0].data
        rollback.append(
            CANFrame(
                timestamp=70.08,
                bus=BUS_C_CAN,
                can_id=0x220,
                dlc=8,
                data=d0,
                mac_hex=sign_frame_mac(key, BUS_C_CAN, 0x220, 8, d0, 100),
                freshness_counter=100,
            )
        )
        ev_fail = mon.evaluate_window(rollback)
        self.assertEqual(ev_fail.verdict, VERDICT_CRYPTO_FRESHNESS_FAILED)
        self.assertEqual(ev_fail.freshness_status, FRESHNESS_FAILED)
        self.assertEqual(ev_fail.epistemic_level, EPISTEMIC_CRYPTO_FAILED)
        self.assertTrue(ev_fail.blocks_telemetry_trust)
        self.assertLessEqual(ev_fail.trust_cap, 0.20)


    @staticmethod
    def _signed_window(key: bytes, bus: str, start_ctr: int, n: int = 4, t0: float = 80.0) -> list[CANFrame]:
        out: list[CANFrame] = []
        for i in range(n):
            d = bytes([(i + 1) & 0x0F, 0x31 + (i % 4), 0x10, 0x20, 0x30, 0x40, 0x50, 0x60])
            ctr = start_ctr + i
            out.append(
                CANFrame(
                    timestamp=t0 + i * 0.01,
                    bus=bus,
                    can_id=0x220,
                    dlc=8,
                    data=d,
                    mac_hex=sign_frame_mac(key, bus, 0x220, 8, d, ctr),
                    freshness_counter=ctr,
                )
            )
        return out

    def test_cross_window_replay_of_signed_frames_rejected(self) -> None:
        key = b"secoc-ecu-shared-test-key"
        ver = FreshnessVerifier(secret_key=key)
        win_a = self._signed_window(key, BUS_C_CAN, start_ctr=200)
        self.assertEqual(ver.evaluate(win_a).status, FRESHNESS_CRYPTO_VERIFIED)
        # The same valid signed frames replayed in a later evaluation window must fail.
        replay = ver.evaluate(list(win_a))
        self.assertEqual(replay.status, FRESHNESS_FAILED)
        self.assertEqual(replay.epistemic_level, EPISTEMIC_CRYPTO_FAILED)
        # A genuinely fresh window (higher counters) still verifies on the same instance.
        fresh = ver.evaluate(self._signed_window(key, BUS_C_CAN, start_ctr=300))
        self.assertEqual(fresh.status, FRESHNESS_CRYPTO_VERIFIED)

    def test_cross_bus_replay_of_signed_frames_rejected(self) -> None:
        key = b"secoc-ecu-shared-test-key"
        c_win = self._signed_window(key, BUS_C_CAN, start_ctr=400)
        self.assertEqual(FreshnessVerifier(secret_key=key).evaluate(c_win).status, FRESHNESS_CRYPTO_VERIFIED)
        # Verbatim re-injection of C-CAN signed frames onto P-CAN: bus binding must reject it.
        p_replay = [
            CANFrame(
                timestamp=f.timestamp,
                bus=BUS_P_CAN,
                can_id=f.can_id,
                dlc=f.dlc,
                data=f.data,
                mac_hex=f.mac_hex,
                freshness_counter=f.freshness_counter,
            )
            for f in c_win
        ]
        res = FreshnessVerifier(secret_key=key).evaluate(p_replay)
        self.assertEqual(res.status, FRESHNESS_FAILED)
        self.assertTrue(any("MAC" in c for c in res.cues), res.cues)

    def test_mixed_signed_and_unsigned_stream_fails_closed(self) -> None:
        key = b"secoc-ecu-shared-test-key"
        frames = self._signed_window(key, BUS_C_CAN, start_ctr=500)
        frames.append(CANFrame(timestamp=80.05, bus=BUS_C_CAN, can_id=0x220, dlc=8, data=b"\x00" * 8))
        res = FreshnessVerifier(secret_key=key).evaluate(frames)
        self.assertEqual(res.status, FRESHNESS_FAILED)
        self.assertEqual(res.epistemic_level, EPISTEMIC_CRYPTO_FAILED)
        # A stream with no signed frames at all keeps the honest UNVERIFIABLE result.
        plain = [
            CANFrame(timestamp=90.0 + i * 0.01, bus=BUS_C_CAN, can_id=0x220, dlc=8, data=bytes([i, 0, 0, 0, 0, 0, 0, 0]))
            for i in range(4)
        ]
        self.assertEqual(FreshnessVerifier(secret_key=key).evaluate(plain).status, FRESHNESS_UNVERIFIABLE)

    def test_legacy_unsigned_bus_mixed_with_signed_bus_is_not_failed(self) -> None:
        key = b"secoc-ecu-shared-test-key"
        frames = self._signed_window(key, BUS_C_CAN, start_ctr=600)
        # Legacy unsigned B-CAN traffic (no signed history on that bus or ID) in the same window
        frames.append(CANFrame(timestamp=80.02, bus=BUS_B_CAN, can_id=0x410, dlc=8, data=b"\x01" * 8))
        res = FreshnessVerifier(secret_key=key).evaluate(frames)
        self.assertNotEqual(res.status, FRESHNESS_FAILED)
        self.assertEqual(res.status, FRESHNESS_CRYPTO_VERIFIED)

    def test_unsigned_frame_for_previously_signed_id_later_fails(self) -> None:
        key = b"secoc-ecu-shared-test-key"
        ver = FreshnessVerifier(secret_key=key)
        self.assertEqual(ver.evaluate(self._signed_window(key, BUS_C_CAN, start_ctr=700)).status, FRESHNESS_CRYPTO_VERIFIED)
        # Later window with only an unsigned frame for the same (bus, can_id): must not dodge
        stripped = CANFrame(timestamp=95.0, bus=BUS_C_CAN, can_id=0x220, dlc=8, data=b"\x01" * 8)
        self.assertEqual(ver.evaluate([stripped]).status, FRESHNESS_FAILED)
        # Control: an unsigned-only ID never signed on a bus with no signed history stays UNVERIFIABLE
        other = CANFrame(timestamp=95.1, bus=BUS_B_CAN, can_id=0x410, dlc=8, data=b"\x01" * 8)
        self.assertEqual(ver.evaluate([other]).status, FRESHNESS_UNVERIFIABLE)


class TestCANsecEAVRIntegration(unittest.TestCase):
    def test_existing_scene_catalog_count_preserved(self) -> None:
        self.assertEqual(len(list_scenes()), 5)

    def test_clean_unsigned_does_not_block_normal_telemetry(self) -> None:
        c_tr, p_tr, b_tr = _synthetic_benign_frames()
        mon = MultiBusCANMonitor(
            {
                BUS_C_CAN: fit_bus_profile(BUS_C_CAN, c_tr),
                BUS_P_CAN: fit_bus_profile(BUS_P_CAN, p_tr),
                BUS_B_CAN: fit_bus_profile(BUS_B_CAN, b_tr),
            }
        )
        clean_window = [
            CANFrame(
                timestamp=10.0 + i * 0.01,
                bus=BUS_C_CAN,
                can_id=0x220,
                dlc=8,
                data=bytes([(i + 1) & 0x0F, 0x31 + (i % 4), 0x10, 0x20, 0x30, 0x40, 0x50, 0x60]),
            )
            for i in range(12)
        ]
        sec_ev = mon.evaluate_window(clean_window)
        ts = [1760300000 + i * 10 for i in range(10)]
        series = {
            "battery_temp_c": [(t, 32.4) for t in ts],
            "pack_voltage_v": [(t, 398.2) for t in ts],
            "speed_kmh": [(t, 64.0) for t in ts],
            "pack_current_a": [(t, 28.0) for t in ts],
            "pack_power_kw": [(t, 11.15) for t in ts],
        }
        phys = evaluate_physics_consistency(series)
        da = assess_dual_axis("explain_change", ["battery_temp_c"], series, ts[0], ts[-1], physics_report=phys, security_event=sec_ev)
        self.assertEqual(da.quad_state, HIGH_TRUST_NORMAL)
        self.assertFalse(da.should_abstain)

    def test_cyber_physical_replay_showcase_unsigned_and_signed(self) -> None:
        res = run_cyber_physical_replay_showcase(signed_crypto=False)
        wo = res["without_cansec"]
        wc = res["with_cansec"]

        # Without CANsec, physics-only EAVR certifies coherent replay as HIGH_TRUST_NORMAL
        self.assertEqual(wo["dual_axis"]["quad_state"], HIGH_TRUST_NORMAL)
        self.assertFalse(wo["dual_axis"]["should_abstain"])
        self.assertTrue(wo["cel_verification"]["passed"])

        # With CANsec, VehicleGPT detects statistical replay & abstains with passing CEL
        self.assertTrue(wc["dual_axis"]["should_abstain"])
        self.assertLessEqual(wc["dual_axis"]["measurement_trust"], 0.40)
        self.assertEqual(wc["security_event"]["verdict"], VERDICT_SUSPECTED_REPLAY)
        self.assertEqual(wc["security_event"]["freshness_status"], FRESHNESS_STATISTICAL_REPLAY_SUSPECTED)
        self.assertEqual(wc["cel"]["verification_status"], "abstained")
        self.assertTrue(wc["cel_verification"]["passed"], wc["cel_verification"]["violations"])
        self.assertIn("can_security", wc["cel"]["uncertainty"])

        # Signed SecOC mode detects cryptographic freshness failure cleanly
        res_crypto = run_cyber_physical_replay_showcase(signed_crypto=True)
        wc2 = res_crypto["with_cansec"]
        self.assertEqual(wc2["security_event"]["verdict"], VERDICT_CRYPTO_FRESHNESS_FAILED)
        self.assertEqual(wc2["security_event"]["freshness_status"], FRESHNESS_FAILED)
        self.assertLessEqual(wc2["dual_axis"]["measurement_trust"], 0.20)
        self.assertEqual(wc2["cel"]["verification_status"], "abstained")
        self.assertTrue(wc2["cel_verification"]["passed"], wc2["cel_verification"]["violations"])


class TestCANsecHardeningAndCheckpoints(unittest.TestCase):
    def test_isotp_uds_session_and_flow_control_context_across_all_buses(self) -> None:
        # Benign profile has 0x7E0 / 0x7E8 on P-CAN using 0x10 DiagnosticSessionControl and 0x22
        p_train = [
            CANFrame(0.01, BUS_P_CAN, 0x7E0, 8, bytes.fromhex("02 10 03 00 00 00 00 00")),
            CANFrame(0.02, BUS_P_CAN, 0x7E8, 8, bytes.fromhex("06 50 03 00 32 01 F4 AA")),
            CANFrame(0.06, BUS_P_CAN, 0x7E0, 8, bytes.fromhex("03 22 E0 01 00 00 00 00")),
            CANFrame(0.07, BUS_P_CAN, 0x7E8, 8, bytes.fromhex("10 2D 62 E0 01 DF F7 FE")),
            CANFrame(0.072, BUS_P_CAN, 0x7E0, 8, bytes.fromhex("30 08 02 00 00 00 00 00")),
        ]
        # Benign window: active 0x10 session -> FF -> FC in 2 ms -> benign!
        mon = MultiBusCANMonitor({BUS_P_CAN: fit_bus_profile(BUS_P_CAN, p_train)})
        ev_benign = mon.evaluate_window([
            CANFrame(10.01, BUS_P_CAN, 0x7E0, 8, bytes.fromhex("02 10 03 00 00 00 00 00")),
            CANFrame(10.02, BUS_P_CAN, 0x7E8, 8, bytes.fromhex("06 50 03 00 32 01 F4 AA")),
            CANFrame(10.06, BUS_P_CAN, 0x7E0, 8, bytes.fromhex("03 22 E0 01 00 00 00 00")),
            CANFrame(10.07, BUS_P_CAN, 0x7E8, 8, bytes.fromhex("10 2D 62 E0 01 DF F7 FE")),
            CANFrame(10.073, BUS_P_CAN, 0x7E0, 8, bytes.fromhex("30 08 02 00 00 00 00 00")),
        ])
        self.assertEqual(ev_benign.verdict, VERDICT_BENIGN)

        # Attack window (like AutoHack Spoofing_UDS_P_7E0): sessionless 0x22 + delayed 100ms FlowControl 0x30
        ev_uds_attack = mon.evaluate_window([
            CANFrame(20.00, BUS_P_CAN, 0x7E0, 8, bytes.fromhex("03 22 E0 03 00 00 00 00")),
            CANFrame(20.015, BUS_P_CAN, 0x7E8, 8, bytes.fromhex("10 0C 62 E0 03 1F 00 00")),
            CANFrame(20.115, BUS_P_CAN, 0x7E0, 8, bytes.fromhex("30 08 02 00 00 00 00 00")),
        ])
        self.assertEqual(ev_uds_attack.verdict, VERDICT_SUSPECTED_UDS_SPOOFING)
        self.assertTrue(ev_uds_attack.blocks_telemetry_trust)

    def test_hash_chained_security_events_and_tamper_detection(self) -> None:
        c_tr, p_tr, b_tr = _synthetic_benign_frames()
        mon = MultiBusCANMonitor({
            BUS_C_CAN: fit_bus_profile(BUS_C_CAN, c_tr),
            BUS_P_CAN: fit_bus_profile(BUS_P_CAN, p_tr),
            BUS_B_CAN: fit_bus_profile(BUS_B_CAN, b_tr),
        })
        events = []
        for w in range(3):
            chunk = [
                CANFrame(10.0 + w + i * 0.01, BUS_C_CAN, 0x220, 8, bytes([(i + w) & 0x0F, 0x31 + (i % 4), 16, 32, 48, 64, 80, 96]))
                for i in range(6)
            ]
            events.append(mon.evaluate_window(chunk))

        ok, msg = verify_event_chain(events)
        self.assertTrue(ok, msg)
        self.assertEqual(events[1].prev_event_sha256, events[0].provenance_sha256)
        self.assertEqual(events[2].chain_index, 2)

        with tempfile.TemporaryDirectory() as tmp:
            anchor_path = Path(tmp) / "sec_checkpoints.jsonl"
            anchor = SecurityCheckpointAnchor(anchor_path)
            for ev in events:
                anchor.append(ev)
            self.assertTrue(anchor.verify()[0])

            # Tamper with event #1 and verify tamper detection fires
            lines = anchor_path.read_text(encoding="utf-8").splitlines()
            lines[1] = lines[1].replace('"BENIGN"', '"TAMPERED"')
            anchor_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            ok_tamper, reason = anchor.verify()
            self.assertFalse(ok_tamper)
            self.assertIn("chain_index=1", reason)


class TestPeriodicAbsenceWatchdog(unittest.TestCase):
    def _build_multi_peer_profile(self) -> dict[str, BusProfile]:
        frames: list[CANFrame] = []
        # 5 periodic 20ms peer ECUs (0x101..0x105) over 120 seconds? Keep compact: 150 frames @ 0.02s + 120 frames @ 1.0s
        # Use 120s span so 1Hz ID 0x07F has >=100 frames and 20ms peers have >=100 frames
        for i in range(120):
            t_sec = float(i)
            frames.append(CANFrame(t_sec, BUS_C_CAN, 0x07F, 8, bytes([0x01, i & 0xFF, 0, 0, 0, 0, 0, 0])))
            # Intermittent ID 0x080 with a legitimate 8s sleep gap in training (must NOT be armed)
            if i < 50 or i >= 58:
                frames.append(CANFrame(t_sec + 0.005, BUS_C_CAN, 0x080, 8, bytes([0x02, i & 0xFF, 0, 0, 0, 0, 0, 0])))
        # 5 fast periodic peers (0x101..0x105) at 20ms over 4 seconds (200 frames each)
        for j in range(200):
            t = j * 0.020
            for idx, cid in enumerate((0x101, 0x102, 0x103, 0x104, 0x105)):
                frames.append(
                    CANFrame(t + idx * 0.001, BUS_C_CAN, cid, 8, bytes([j & 0xFF, 0x10 + idx, 0, 0, 0, 0, 0, 0]))
                )
        # Aperiodic event ID 0x410
        t_ap = 0.0
        for k, gap in enumerate([0.05, 0.4, 2.2, 0.1, 3.5, 0.08] * 5):
            t_ap += gap
            frames.append(CANFrame(t_ap, BUS_C_CAN, 0x410, 8, bytes([0xAA, k & 0xFF, 0, 0, 0, 0, 0, 0])))
        frames.sort(key=lambda f: f.timestamp)
        return {BUS_C_CAN: fit_bus_profile(BUS_C_CAN, frames)}

    def _window_frames(self, win_idx: int, *, t_offset: float = 10.0, include_07f: bool, include_101: bool = True, peers: tuple[int, ...] = (0x102, 0x103, 0x104, 0x105), step: float = 0.020, n_steps: int = 12) -> list[CANFrame]:
        out: list[CANFrame] = []
        ids = list(peers) + ([0x101] if include_101 else [])
        base_seq = win_idx * n_steps
        t_start = t_offset + base_seq * step
        for j in range(n_steps):
            seq = base_seq + j
            t = t_start + j * step
            for idx, cid in enumerate(ids):
                out.append(CANFrame(t + idx * 0.001, BUS_C_CAN, cid, 8, bytes([seq & 0xFF, 0x10 + idx, 0, 0, 0, 0, 0, 0])))
        if include_07f:
            out.append(CANFrame(t_start + 0.006, BUS_C_CAN, 0x07F, 8, bytes([0x01, win_idx & 0xFF, 0, 0, 0, 0, 0, 0])))
        out.sort(key=lambda f: f.timestamp)
        return out

    def test_eligibility_learns_periodic_and_excludes_aperiodic_and_intermittent(self) -> None:
        profiles = self._build_multi_peer_profile()
        wd = PeriodicAbsenceWatchdog(profiles)
        specs = wd.specs[BUS_C_CAN]
        self.assertIn(0x07F, specs)
        self.assertIn(0x101, specs)
        self.assertNotIn(0x410, specs)
        self.assertNotIn(0x080, specs)  # excluded due to 8s natural sleep gap in training
        self.assertGreaterEqual(specs[0x07F].timeout_s, 3.0)

    def test_sustained_suspension_detected_transient_ignored_and_recovery_clears(self) -> None:
        profiles = self._build_multi_peer_profile()
        mon = MultiBusCANMonitor(profiles)

        # Warm up 6 windows (0.24s each = 1.44s) with all 5 fast peers active
        for w in range(6):
            ev = mon.evaluate_window(self._window_frames(w, include_07f=(w % 4 == 0), include_101=True))
            self.assertEqual(ev.verdict, VERDICT_BENIGN)

        # Silence 0x101 (timeout ~0.45s): first silent window after timeout is streak=1 -> still BENIGN
        ev_w1 = mon.evaluate_window(self._window_frames(6, include_07f=False, include_101=False))
        ev_w2 = mon.evaluate_window(self._window_frames(7, include_07f=False, include_101=False))
        # By w=8..9, 0x101 has been absent >0.45s for >=2 consecutive windows -> SUSPECTED_SUSPENSION
        ev_w3 = mon.evaluate_window(self._window_frames(8, include_07f=True, include_101=False))
        ev_w4 = mon.evaluate_window(self._window_frames(9, include_07f=False, include_101=False))
        verdicts = [ev_w1.verdict, ev_w2.verdict, ev_w3.verdict, ev_w4.verdict]
        self.assertIn(VERDICT_SUSPECTED_SUSPENSION, verdicts)
        hit_ev = ev_w4 if ev_w4.verdict == VERDICT_SUSPECTED_SUSPENSION else ev_w3
        self.assertEqual(hit_ev.epistemic_level, EPISTEMIC_STATISTICAL_SUSPICION)
        self.assertTrue(hit_ev.blocks_telemetry_trust)
        self.assertAlmostEqual(hit_ev.trust_cap, 0.45)
        self.assertIn("0x101", hit_ev.affected_can_ids)
        self.assertEqual(mon.watchdog.last_context_by_bus[BUS_C_CAN], CONTEXT_ACTIVE)

        # Verify EAVR & CEL integration: abstains honestly and passes CEL verifier
        ts = [1760600000 + i * 10 for i in range(10)]
        series = {
            "battery_temp_c": [(t, 32.0) for t in ts],
            "pack_voltage_v": [(t, 398.0) for t in ts],
            "speed_kmh": [(t, 60.0) for t in ts],
            "pack_current_a": [(t, 25.0) for t in ts],
            "pack_power_kw": [(t, 9.95) for t in ts],
        }
        phys = evaluate_physics_consistency(series)
        da = assess_dual_axis("explain_change", ["battery_temp_c"], series, ts[0], ts[-1], physics_report=phys, security_event=hit_ev)
        self.assertTrue(da.should_abstain)
        self.assertLessEqual(da.measurement_trust, 0.45)
        trust_pct = round(da.measurement_trust * 100.0, 1)
        env = {
            "tool": "watchdog_test",
            "status": "security_untrusted",
            "vehicle_id": "TEST-EV",
            "signal_id": "battery_temp_c",
            "count": 50,
            "value": {"measurement_trust_pct": trust_pct},
            "sources": [{"kind": "synthetic", "name": "Watchdog Unit Test", "licence": "CC BY 4.0", "sha256": hit_ev.provenance_sha256[:16]}],
        }
        rec = build_evidence_record(env, physics_report=phys, security_event=hit_ev)
        ver = verify_claim(rec, f"Abstained due to {hit_ev.verdict}; trust {trust_pct}%.", [{"k": "Trust", "v": f"{trust_pct}%"}], envelope=env)
        self.assertEqual(rec.verification_status, "abstained")
        self.assertTrue(ver.passed, ver.violations)

        # Recovery when 0x101 resumes -> immediately returns BENIGN
        ev_rec = mon.evaluate_window(self._window_frames(10, include_07f=False, include_101=True))
        self.assertEqual(ev_rec.verdict, VERDICT_BENIGN)
        self.assertFalse(ev_rec.blocks_telemetry_trust)

    def test_bus_sleep_and_capture_gap_suppress_false_suspension_alerts(self) -> None:
        profiles = self._build_multi_peer_profile()
        mon = MultiBusCANMonitor(profiles)
        for w in range(6):
            mon.evaluate_window(self._window_frames(w, include_07f=(w % 4 == 0), include_101=True))

        # Bus sleep / ignition-off: only 1 slow wake-up frame arrives over 0.25s while peers are quiet
        sleep_win = [
            CANFrame(12.50, BUS_C_CAN, 0x102, 8, b"\x01\x11\x00\x00\x00\x00\x00\x00"),
            CANFrame(12.70, BUS_C_CAN, 0x102, 8, b"\x02\x11\x00\x00\x00\x00\x00\x00"),
        ]
        ev_sleep = mon.evaluate_window(sleep_win)
        self.assertEqual(ev_sleep.verdict, VERDICT_BENIGN)
        self.assertFalse(ev_sleep.blocks_telemetry_trust)
        self.assertEqual(mon.watchdog.last_context_by_bus[BUS_C_CAN], CONTEXT_BUS_QUIET)
        self.assertTrue(any("quiet/sleep" in s for s in ev_sleep.evidence_summary))

        # Capture boundary gap (+12 seconds jump): resets stale 0x101 state cleanly without false suspension alert
        ev_gap = mon.evaluate_window(self._window_frames(0, t_offset=25.0, include_07f=False, include_101=False))
        self.assertEqual(ev_gap.verdict, VERDICT_BENIGN)
        self.assertFalse(ev_gap.blocks_telemetry_trust)
        self.assertEqual(mon.watchdog._seen_count.get((BUS_C_CAN, 0x101), 0), 0)


    def test_partial_silence_of_armed_ids_is_not_benign(self) -> None:
        profiles = self._build_multi_peer_profile()
        mon = MultiBusCANMonitor(profiles)
        for w in range(6):
            mon.evaluate_window(self._window_frames(w, include_07f=(w % 4 == 0), include_101=True))
        silenced = {0x101, 0x102}  # 2 of 5 armed fast peers (40%) suppressed
        verdicts = []
        for w in range(6, 10):
            frames = [
                f for f in self._window_frames(w, include_07f=False, include_101=True)
                if f.can_id not in silenced
            ]
            verdicts.append(mon.evaluate_window(frames))
        self.assertEqual(verdicts[-1].verdict, VERDICT_SUSPECTED_SUSPENSION)
        self.assertNotEqual(verdicts[-1].verdict, VERDICT_BENIGN)
        self.assertTrue({"0x101", "0x102"} <= set(verdicts[-1].affected_can_ids))

    def test_expected_id_silent_from_session_start_is_detected(self) -> None:
        profiles = self._build_multi_peer_profile()
        wd_plain = PeriodicAbsenceWatchdog(profiles)
        wd_expected = PeriodicAbsenceWatchdog(profiles, expected_ids={BUS_C_CAN: [0x101]})
        plain_verdicts, expected_verdicts = [], []
        for w in range(6):
            win = self._window_frames(w, include_07f=False, include_101=False)
            plain_verdicts.append(wd_plain.evaluate_bus(BUS_C_CAN, win).verdict)
            expected_verdicts.append(wd_expected.evaluate_bus(BUS_C_CAN, win).verdict)
        # Without an expected list the never-seen ID is unarmed (documented gap); with it, detected.
        self.assertNotIn(VERDICT_SUSPECTED_SUSPENSION, plain_verdicts)
        self.assertIn(VERDICT_SUSPECTED_SUSPENSION, expected_verdicts)

class TestM7WP15ForensicRemediations(unittest.TestCase):
    def test_rc1_counter_vs_checksum_ambiguity_handling(self) -> None:
        # Case A: Static payload during calibration -> true counter (byte[4] hi) and checksum (byte[6] hi)
        # are indistinguishable -> both MUST be marked AMBIGUOUS_COUNTER, never verified!
        static_cal = [
            CANFrame(i * 0.01, BUS_C_CAN, 0x340, 8, bytes([0x0F, 0x00, 0x00, 0x0C, (i & 0x0F) << 4, 0x00, (((i + 2) & 0x0F) << 4) | 0x0E, 0x13]))
            for i in range(100)
        ]
        p_static = fit_bus_profile(BUS_C_CAN, static_cal).id_profiles[0x340]
        self.assertEqual(p_static.counter_status, COUNTER_STATUS_AMBIGUOUS)
        self.assertEqual(p_static.counter_nibbles, ())
        self.assertEqual(len(p_static.ambiguous_counter_nibbles), 2)

        # Case B: Calibration is >97% static (like 0x340 Day 1) with 25 payload-varying steps ->
        # byte[6] passes overall 0.97 bar, then var3 check verifies byte[4] and demotes byte[6] to AMBIGUOUS_COUNTER!
        mixed_cal = [
            CANFrame(i * 0.01, BUS_C_CAN, 0x340, 8, bytes([0x0F, 0x00, 0x00, 0x0C, (i & 0x0F) << 4, 0x00, (((i + 2) & 0x0F) << 4) | 0x0E, 0x13]))
            for i in range(1000)
        ]
        for i in range(1000, 1025):
            sig = (i * 7) & 0xFF
            ctr = i & 0x0F
            chk = (ctr + (sig >> 4)) & 0x0F
            mixed_cal.append(CANFrame(i * 0.01, BUS_C_CAN, 0x340, 8, bytes([0x22, sig, (sig ^ 0x55) & 0xFF, 0x0C, ctr << 4, 0x00, (chk << 4) | 0x09, 0x13])))
        prof_mix = fit_bus_profile(BUS_C_CAN, mixed_cal)
        ip_mix = prof_mix.id_profiles[0x340]
        self.assertEqual(ip_mix.counter_status, COUNTER_STATUS_VERIFIED)
        self.assertEqual(ip_mix.counter_nibbles, ((4, "high", 16),))
        self.assertEqual(ip_mix.ambiguous_counter_nibbles, ((6, "high", 16),))

        # Active payload on Day 2 with valid true counter and changing checksum MUST stay BENIGN
        mon = MultiBusCANMonitor({BUS_C_CAN: prof_mix})
        day2_win = []
        for i in range(25):
            sig = (i * 11) & 0xFF
            ctr = i & 0x0F
            chk = (ctr + (sig >> 4)) & 0x0F
            day2_win.append(CANFrame(50.0 + i * 0.01, BUS_C_CAN, 0x340, 8, bytes([0x22, sig, (sig ^ 0x33) & 0xFF, 0x0C, ctr << 4, 0x00, (chk << 4) | 0x07, 0x13])))
        ev = mon.evaluate_window(day2_win)
        self.assertEqual(ev.verdict, VERDICT_BENIGN)
        self.assertFalse(ev.blocks_telemetry_trust)

    def test_rc2_unknown_id_event_burst_vs_fuzzing(self) -> None:
        c_tr, p_tr, b_tr = _synthetic_benign_frames()
        mon = MultiBusCANMonitor({
            BUS_C_CAN: fit_bus_profile(BUS_C_CAN, c_tr),
            BUS_P_CAN: fit_bus_profile(BUS_P_CAN, p_tr),
            BUS_B_CAN: fit_bus_profile(BUS_B_CAN, b_tr),
        })
        # Benign-like single unseen ID 0x224 repeating structured 40ms 3-frame event burst alongside normal traffic
        base_win = [
            CANFrame(10.0 + i * 0.010, BUS_C_CAN, 0x220, 8, bytes([(i + 1) & 0x0F, 0x30 + (i % 5), 0x10, 0x20, 0x30, 0x40, 0x50, 0x60]))
            for i in range(24)
        ]
        burst_0224 = [
            CANFrame(10.04, BUS_C_CAN, 0x224, 8, bytes.fromhex("540600ab50400710")),
            CANFrame(10.08, BUS_C_CAN, 0x224, 8, bytes.fromhex("540600ab50400710")),
            CANFrame(10.12, BUS_C_CAN, 0x224, 8, bytes.fromhex("540600ab50400710")),
        ]
        ev_burst = mon.evaluate_window(sorted(base_win + burst_0224, key=lambda f: f.timestamp))
        self.assertEqual(ev_burst.verdict, VERDICT_BENIGN)
        self.assertFalse(ev_burst.blocks_telemetry_trust)

        # Single unknown ID spraying high-rate / random-entropy fuzzing payloads MUST still trigger SUSPECTED_FUZZING
        fuzz_single = [
            CANFrame(11.0 + i * 0.002, BUS_C_CAN, 0x6F1, 8, bytes([(i * 37 + k * 19) & 0xFF for k in range(8)]))
            for i in range(5)
        ]
        ev_fuzz = mon.evaluate_window(sorted(base_win + fuzz_single, key=lambda f: f.timestamp))
        self.assertEqual(ev_fuzz.verdict, VERDICT_SUSPECTED_FUZZING)
        self.assertTrue(ev_fuzz.blocks_telemetry_trust)

    def test_rc3_persistent_cross_window_uds_session_and_isotp_correlation(self) -> None:
        p_train = [
            CANFrame(0.01, BUS_P_CAN, 0x7E0, 8, bytes.fromhex("02 10 03 00 00 00 00 00")),
            CANFrame(0.02, BUS_P_CAN, 0x7E8, 8, bytes.fromhex("06 50 03 00 32 01 F4 AA")),
            CANFrame(0.06, BUS_P_CAN, 0x7E0, 8, bytes.fromhex("03 22 E0 01 00 00 00 00")),
            CANFrame(0.07, BUS_P_CAN, 0x7E8, 8, bytes.fromhex("10 2D 62 E0 01 DF F7 FE")),
            CANFrame(0.072, BUS_P_CAN, 0x7E0, 8, bytes.fromhex("30 08 02 00 00 00 00 00")),
        ]
        mon = MultiBusCANMonitor({BUS_P_CAN: fit_bus_profile(BUS_P_CAN, p_train)})

        # Window 0: open 0x10 -> 0x50 session and end with ECU FirstFrame (0x10) at 10.248s
        ev0 = mon.evaluate_window([
            CANFrame(10.010, BUS_P_CAN, 0x7E0, 8, bytes.fromhex("02 10 03 00 00 00 00 00")),
            CANFrame(10.020, BUS_P_CAN, 0x7E8, 8, bytes.fromhex("06 50 03 00 32 01 F4 AA")),
            CANFrame(10.248, BUS_P_CAN, 0x7E8, 8, bytes.fromhex("10 2D 62 E0 01 DF F7 FE")),
        ])
        self.assertEqual(ev0.verdict, VERDICT_BENIGN)

        # Window 1: FlowControl arrives 3ms later across 0.25s boundary + two 0x22 polls -> BENIGN!
        ev1 = mon.evaluate_window([
            CANFrame(10.251, BUS_P_CAN, 0x7E0, 8, bytes.fromhex("30 08 02 00 00 00 00 00")),
            CANFrame(10.300, BUS_P_CAN, 0x7E0, 8, bytes.fromhex("03 22 E0 02 00 00 00 00")),
            CANFrame(10.350, BUS_P_CAN, 0x7E0, 8, bytes.fromhex("03 22 E0 03 00 00 00 00")),
        ])
        self.assertEqual(ev1.verdict, VERDICT_BENIGN)

        # Capture gap (+5.0s) resets session -> sessionless 0x22 burst MUST be caught!
        ev_gap_att = mon.evaluate_window([
            CANFrame(16.000, BUS_P_CAN, 0x7E0, 8, bytes.fromhex("03 22 E0 01 00 00 00 00")),
            CANFrame(16.050, BUS_P_CAN, 0x7E0, 8, bytes.fromhex("03 22 E0 02 00 00 00 00")),
        ])
        self.assertEqual(ev_gap_att.verdict, VERDICT_SUSPECTED_UDS_SPOOFING)
        self.assertTrue(ev_gap_att.blocks_telemetry_trust)

    def test_rc4_explicit_attack_recovery_lifecycle_states(self) -> None:
        c_tr, p_tr, b_tr = _synthetic_benign_frames()
        mon = MultiBusCANMonitor({
            BUS_C_CAN: fit_bus_profile(BUS_C_CAN, c_tr),
            BUS_P_CAN: fit_bus_profile(BUS_P_CAN, p_tr),
            BUS_B_CAN: fit_bus_profile(BUS_B_CAN, b_tr),
        })
        clean = lambda t0: [
            CANFrame(t0 + i * 0.01, BUS_C_CAN, 0x220, 8, bytes([(i + 1) & 0x0F, 0x30 + (i % 4), 0x10, 0x20, 0x30, 0x40, 0x50, 0x60]))
            for i in range(10)
        ]
        ev_norm = mon.evaluate_window(clean(10.0))
        self.assertEqual(ev_norm.attack_state, ATTACK_STATE_NORMAL)

        dos = [CANFrame(10.25 + i * 0.00025, BUS_P_CAN, 0x000, 8, b"\x00" * 8) for i in range(120)]
        ev_att = mon.evaluate_window(dos)
        self.assertEqual(ev_att.attack_state, ATTACK_STATE_ONGOING)

        ev_rec1 = mon.evaluate_window(clean(10.50))
        self.assertEqual(ev_rec1.verdict, VERDICT_BENIGN)
        self.assertEqual(ev_rec1.attack_state, ATTACK_STATE_RECOVERY)

        ev_rec2 = mon.evaluate_window(clean(10.75))
        self.assertEqual(ev_rec2.attack_state, ATTACK_STATE_RECOVERY)

        ev_done = mon.evaluate_window(clean(11.00))
        self.assertEqual(ev_done.attack_state, ATTACK_STATE_NORMAL)


if __name__ == "__main__":
    unittest.main()
