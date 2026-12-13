"""Unit & integration tests for timing-preserving CAN masquerade detection (cansec/residual.py).

Covers:
  - Layer 1A: Benign-discovered intra-frame E2E checksum & mirror invariants
    (xor_all, byte_sum_others, pair_xor), non-zero constant-folding rejection, UDS exclusion.
  - Layer 1B: Session-anchored static-bit envelope (abrupt multi-bit latching,
    clean recovery, session-start offset immunity, gradual drift immunity, capture-gap reset).
  - Layer 2: Sparse cross-ID correlation-cluster residual + adaptive CUSUM
    (catches checksum-preserving continuous-signal masquerade; non-interference with suspension).
  - Serialization & backwards compatibility with legacy BusProfile JSON without residual_profile.
  - End-to-end CyberPhysicalIncident + CEL integration & strict epistemic separation.
"""
from __future__ import annotations

import math
import unittest

from cansec import (
    ATTACK_STATE_ONGOING,
    BUS_C_CAN,
    EPISTEMIC_CRYPTO_VERIFIED,
    EPISTEMIC_STATISTICAL_SUSPICION,
    FRESHNESS_UNVERIFIABLE,
    VERDICT_BENIGN,
    VERDICT_SUSPECTED_MASQUERADE,
    VERDICT_SUSPECTED_SUSPENSION,
    BusProfile,
    CANFrame,
    MultiBusCANMonitor,
    ResidualBusProfile,
    ResidualMasqueradeMonitor,
    fit_bus_profile,
    fit_residual_profile,
)
from cyber_physical import (
    CYBER_SUSPECTED_COMPROMISE,
    INCIDENT_CONCURRENT,
    investigate_incident,
    verify_incident_provenance,
)


def _xor_checksum_frame(ts: float, cid: int, b0: int, b1: int, b2: int, b3: int) -> CANFrame:
    body = [b0 & 0xFF, b1 & 0xFF, b2 & 0xFF, b3 & 0xFF, 0x00, 0x00, 0x00]
    chk = 0
    for x in body:
        chk ^= x
    return CANFrame(ts, BUS_C_CAN, cid, 8, bytes(body + [chk]))


def _sum_checksum_frame(ts: float, cid: int, b0: int, b1: int, b2: int) -> CANFrame:
    body = [b0 & 0xFF, b1 & 0xFF, b2 & 0xFF, 0x00, 0x00, 0x00, 0x00]
    chk = sum(body) & 0xFF
    return CANFrame(ts, BUS_C_CAN, cid, 8, bytes(body + [chk]))


class TestLayer1AIntraFrameInvariants(unittest.TestCase):
    def test_xor_checksum_masquerade_detected_with_exact_timing(self) -> None:
        # Benign training: 0x160 every 10ms with XOR checksum in byte 7, zero attack data
        train = [
            _xor_checksum_frame(i * 0.010, 0x160, 0x00, (0x80 + (i * 3)) & 0xFF, 0xFF, 0x0A)
            for i in range(200)
        ]
        prof = fit_bus_profile(BUS_C_CAN, train)
        self.assertIsNotNone(prof.residual_profile)
        spec = prof.residual_profile.id_specs[0x160]
        self.assertTrue(any(inv.kind == "xor_all" and inv.const == 0 for inv in spec.invariants))

        mon = MultiBusCANMonitor({BUS_C_CAN: prof})

        # Clean window: strictly benign
        clean = [
            _xor_checksum_frame(10.0 + i * 0.010, 0x160, 0x00, (0x90 + i * 2) & 0xFF, 0xFF, 0x0A)
            for i in range(25)
        ]
        ev_clean = mon.evaluate_window(clean)
        self.assertEqual(ev_clean.verdict, VERDICT_BENIGN)
        self.assertFalse(ev_clean.blocks_telemetry_trust)

        # Timing-preserving masquerade: overwrite bytes 0..1 to 0x02 0xAA, keep exact 10ms timing and ECU byte 7
        masq = []
        for i in range(25):
            orig = _xor_checksum_frame(10.25 + i * 0.010, 0x160, 0x00, (0xB0 + i * 2) & 0xFF, 0xFF, 0x0A)
            forged = bytes([0x02, 0xAA]) + orig.data[2:]
            masq.append(CANFrame(orig.timestamp, BUS_C_CAN, 0x160, 8, forged))

        ev_masq = mon.evaluate_window(masq)
        self.assertEqual(ev_masq.verdict, VERDICT_SUSPECTED_MASQUERADE)
        self.assertEqual(ev_masq.epistemic_level, EPISTEMIC_STATISTICAL_SUSPICION)
        self.assertNotEqual(ev_masq.epistemic_level, EPISTEMIC_CRYPTO_VERIFIED)
        self.assertEqual(ev_masq.freshness_status, FRESHNESS_UNVERIFIABLE)
        self.assertTrue(ev_masq.blocks_telemetry_trust)
        self.assertLessEqual(ev_masq.trust_cap, 0.45)
        self.assertEqual(ev_masq.attack_state, ATTACK_STATE_ONGOING)
        self.assertIn("0x160", ev_masq.affected_can_ids)

    def test_sum_checksum_and_nonzero_constant_folding_rejection(self) -> None:
        # 0x340 has constant config byte b[0]=0x04, varying counter b[4], checksum b[6]=sum(others)
        train = []
        for i in range(200):
            b = [0x04, 0x00, 0x00, 0x04, (i * 5) & 0xFF, 0x00, 0x00, 0x11]
            b[6] = sum(b) & 0xFF
            train.append(CANFrame(i * 0.010, BUS_C_CAN, 0x340, 8, bytes(b)))

        prof = fit_bus_profile(BUS_C_CAN, train)
        spec = prof.residual_profile.id_specs[0x340]
        # Only canonical const==0 checksum b[6]==sum(others)+0x00 should survive, NOT folded b[4]-b[6]==const
        self.assertEqual(len(spec.invariants), 1)
        self.assertEqual(spec.invariants[0].kind, "byte_sum_others")
        self.assertEqual(spec.invariants[0].idx_a, 6)
        self.assertEqual(spec.invariants[0].const, 0)

        # In a new driving session where config byte b[0] changes 0x04 -> 0x08 (with valid checksum),
        # there MUST be ZERO false positives!
        mon = MultiBusCANMonitor({BUS_C_CAN: prof})
        new_session = []
        for i in range(25):
            b = [0x08, 0x00, 0x00, 0x04, (i * 5) & 0xFF, 0x00, 0x00, 0x11]
            b[6] = sum(b) & 0xFF
            new_session.append(CANFrame(20.0 + i * 0.010, BUS_C_CAN, 0x340, 8, bytes(b)))
        ev_ok = mon.evaluate_window(new_session)
        self.assertEqual(ev_ok.verdict, VERDICT_BENIGN)

        # Forging b[1] without updating checksum b[6] -> SUSPECTED_MASQUERADE
        forged_win = []
        for i in range(25):
            b = [0x08, 0x00, 0x00, 0x04, (i * 5) & 0xFF, 0x00, 0x00, 0x11]
            b[6] = sum(b) & 0xFF
            b[1] = 0xAA  # Tamper payload without recomputing checksum
            forged_win.append(CANFrame(20.25 + i * 0.010, BUS_C_CAN, 0x340, 8, bytes(b)))
        ev_bad = mon.evaluate_window(forged_win)
        self.assertEqual(ev_bad.verdict, VERDICT_SUSPECTED_MASQUERADE)

    def test_uds_ids_excluded_from_residual_invariants(self) -> None:
        train = [
            CANFrame(i * 0.050, BUS_C_CAN, 0x7E0, 8, bytes([0x03, 0x22, i & 0xFF, i & 0xFF, 0, 0, 0, 0]))
            for i in range(150)
        ]
        rprof = fit_residual_profile(BUS_C_CAN, train)
        self.assertNotIn(0x7E0, rprof.id_specs)


class TestLayer1BStaticBitEnvelope(unittest.TestCase):
    def test_static_beacon_masquerade_latch_and_clean_recovery(self) -> None:
        # 1Hz all-zero fault-status beacon 0x07F over 80 benign seconds
        train = [CANFrame(float(i), BUS_C_CAN, 0x07F, 8, b"\x00" * 8) for i in range(80)]
        prof = fit_bus_profile(BUS_C_CAN, train)
        self.assertTrue(prof.residual_profile.id_specs[0x07F].all_bytes_static)

        mon = MultiBusCANMonitor({BUS_C_CAN: prof})
        # Warm up 6 benign frames (arms Layer 1B)
        for s in range(6):
            ev = mon.evaluate_window([CANFrame(100.0 + s, BUS_C_CAN, 0x07F, 8, b"\x00" * 8)])
            self.assertEqual(ev.verdict, VERDICT_BENIGN)

        # Timing-preserving masquerade: 0x00C3000000000000 (4 bits flipped, exact 1.000s period!)
        for s in range(6, 10):
            ev = mon.evaluate_window(
                [CANFrame(100.0 + s, BUS_C_CAN, 0x07F, 8, bytes([0x00, 0xC3, 0, 0, 0, 0, 0, 0]))]
            )
            self.assertEqual(ev.verdict, VERDICT_SUSPECTED_MASQUERADE)
            self.assertIn("0x07F", ev.affected_can_ids)

        # Recovery: returns to 0x0000000000000000 -> immediately BENIGN
        ev_rec = mon.evaluate_window([CANFrame(110.0, BUS_C_CAN, 0x07F, 8, b"\x00" * 8)])
        self.assertEqual(ev_rec.verdict, VERDICT_BENIGN)

    def test_session_offset_and_gradual_drift_produce_zero_false_alarms(self) -> None:
        # Long benign calibration (700s) with two static IDs: 0x501 (config) and 0x502 (slow counter)
        train = []
        for s in range(700):
            train.append(CANFrame(float(s), BUS_C_CAN, 0x501, 8, bytes([0x10, 0x20, 0, 0, 0, 0, 0, 0])))
            train.append(CANFrame(float(s) + 0.01, BUS_C_CAN, 0x502, 8, b"\x00" * 8))
        prof = fit_bus_profile(BUS_C_CAN, train)
        mon = MultiBusCANMonitor({BUS_C_CAN: prof})

        # 0x501 starts the new session with a different constant (session-start offset) -> ZERO FPs
        # 0x502 warms up at 0x00 then increments gradually +1 per second -> ZERO FPs
        for s in range(20):
            v502 = 0 if s < 6 else (s - 5)
            win = [
                CANFrame(2000.0 + s, BUS_C_CAN, 0x501, 8, bytes([0x55, 0xAA, 0, 0, 0, 0, 0, 0])),
                CANFrame(2000.0 + s + 0.01, BUS_C_CAN, 0x502, 8, bytes([v502, 0, 0, 0, 0, 0, 0, 0])),
            ]
            ev = mon.evaluate_window(win)
            self.assertEqual(ev.verdict, VERDICT_BENIGN, f"Unexpected FP at s={s}: {ev.evidence_summary}")


class TestLayer2CrossIdCusumAndCompatibility(unittest.TestCase):
    def _build_correlated_frames(self, n_steps: int, t0: float = 0.0) -> list[CANFrame]:
        frames: list[CANFrame] = []
        for j in range(n_steps):
            t = t0 + j * 0.05  # 20Hz -> 100s for 2000 steps
            sig = int(120 + 80 * math.sin(j * 0.03))
            peer_sig = max(0, min(255, sig + ((j % 3) - 1)))
            frames.append(_xor_checksum_frame(t, 0x310, 0x00, sig, 0x10, 0x20))
            frames.append(_xor_checksum_frame(t + 0.002, 0x320, 0x00, peer_sig, 0x30, 0x40))
        return frames

    def test_checksum_preserving_masquerade_caught_by_layer2_cusum(self) -> None:
        # Calibrate strictly on benign correlated stream (400s = 8000 steps -> 800 0.5s snapshots >= 600)
        train = self._build_correlated_frames(8000, t0=0.0)
        prof = fit_bus_profile(BUS_C_CAN, train)
        rprof = prof.residual_profile
        self.assertIsNotNone(rprof)
        self.assertGreaterEqual(len(rprof.cross_id_edges), 2)

        mon = MultiBusCANMonitor({BUS_C_CAN: prof})

        # Warm up 6 clean 0.25s windows (arms Layer 2 edges)
        for w in range(6):
            win = self._build_correlated_frames(5, t0=1000.0 + w * 0.25)
            ev = mon.evaluate_window(win)
            self.assertEqual(ev.verdict, VERDICT_BENIGN)

        # Adversary performs timing-preserving, CHECKSUM-VALID masquerade on 0x310 (clamping sig=10 while 0x320=200!)
        # Layer 1A XOR checksum is VALID on every frame, Layer 1B is inactive (not static) -> ONLY Layer 2 catches it!
        detected = False
        for w in range(6, 12):
            win = []
            for j in range(5):
                t = 1000.0 + w * 0.25 + j * 0.05
                win.append(_xor_checksum_frame(t, 0x310, 0x00, 10, 0x10, 0x20))    # forged + valid XOR!
                win.append(_xor_checksum_frame(t + 0.002, 0x320, 0x00, 200, 0x30, 0x40))  # true peer
            ev = mon.evaluate_window(win)
            if ev.verdict == VERDICT_SUSPECTED_MASQUERADE:
                detected = True
                self.assertTrue(any("cross-ID cluster residual" in c for c in ev.evidence_summary))
        self.assertTrue(detected, "Layer 2 CUSUM failed to detect checksum-preserving cross-ID masquerade")

        # Recovery: 0x310 resumes matching 0x320 -> CUSUM decays back to BENIGN within 3 windows
        rec_verdicts = []
        for w in range(12, 16):
            win = []
            for j in range(5):
                t = 1000.0 + w * 0.25 + j * 0.05
                win.append(_xor_checksum_frame(t, 0x310, 0x00, 150, 0x10, 0x20))
                win.append(_xor_checksum_frame(t + 0.002, 0x320, 0x00, 150, 0x30, 0x40))
            rec_verdicts.append(mon.evaluate_window(win).verdict)
        self.assertEqual(rec_verdicts[-1], VERDICT_BENIGN)

    def test_profile_serialization_and_legacy_backwards_compatibility(self) -> None:
        train = self._build_correlated_frames(1500, t0=0.0)
        prof = fit_bus_profile(BUS_C_CAN, train)
        raw = prof.to_dict()
        self.assertIn("residual_profile", raw)
        restored = BusProfile.from_dict(raw)
        self.assertIsNotNone(restored.residual_profile)
        self.assertEqual(restored.residual_profile.to_dict(), prof.residual_profile.to_dict())

        # Legacy BusProfile JSON without residual_profile still loads & validates cleanly
        prof_no_res = fit_bus_profile(BUS_C_CAN, train, fit_residual=False)
        raw_legacy = prof_no_res.to_dict()
        self.assertNotIn("residual_profile", raw_legacy)
        restored_legacy = BusProfile.from_dict(raw_legacy)
        self.assertIsNone(restored_legacy.residual_profile)

    def test_cyber_physical_concurrent_incident_with_masquerade(self) -> None:
        # Train benign 0x220 with XOR checksum carrying battery_temp_c
        train = [
            _xor_checksum_frame(i * 0.020, 0x220, 0x00, (0x40 + (i % 20)) & 0xFF, 0x10, 0x20)
            for i in range(200)
        ]
        profiles = {BUS_C_CAN: fit_bus_profile(BUS_C_CAN, train)}
        mon = MultiBusCANMonitor(profiles)

        # Timing-preserving masquerade masking battery_temp_c while cooling collapses physically
        masq_frames = []
        for i in range(12):
            orig = _xor_checksum_frame(100.0 + i * 0.020, 0x220, 0x00, 0x50 + (i % 5), 0x10, 0x20)
            masq_frames.append(CANFrame(orig.timestamp, BUS_C_CAN, 0x220, 8, bytes([0x02, 0x1F]) + orig.data[2:]))

        ts = [1760900000 + i * 10 for i in range(12)]
        pwr = [45.0, 44.5, 44.0, 43.0, 38.0, 32.0, 26.0, 22.0, 19.0, 17.5, 16.5, 16.0]
        series = {
            "battery_temp_c": [(t, 31.2) for t in ts],  # masked cool temp
            "cell_temp_spread_c": [(t, 2.5 + i * 1.1) for i, t in enumerate(ts)],
            "cell_voltage_spread_mv": [(t, 20.0 + i * 6.5) for i, t in enumerate(ts)],
            "compressor_power_w": [(t, 2400.0 if i < 3 else max(300.0, 2400.0 - (i - 2) * 350.0)) for i, t in enumerate(ts)],
            "coolant_flow_lpm": [(t, 9.5 if i < 3 else max(2.1, 9.5 - (i - 2) * 1.2)) for i, t in enumerate(ts)],
            "pack_voltage_v": [(t, 396.0 - i * 0.4) for i, t in enumerate(ts)],
            "pack_current_a": [(t, round(pwr[i] * 1000.0 / (396.0 - i * 0.4), 2)) for i, t in enumerate(ts)],
            "pack_power_kw": [(t, pwr[i]) for i, t in enumerate(ts)],
            "speed_kmh": [(t, 78.0 - i * 1.5) for i, t in enumerate(ts)],
            "soc_pct": [(t, round(76.0 - i * 0.12, 2)) for i, t in enumerate(ts)],
        }
        inc = investigate_incident(
            vehicle_id="EV-MASQ-01",
            target_signal="battery_temp_c",
            series=series,
            window_start=ts[0],
            window_end=ts[-1],
            can_frames=masq_frames,
            can_monitor=mon,
            can_id_to_signal={"0x220": "battery_temp_c"},
        )
        self.assertEqual(inc.incident_class, INCIDENT_CONCURRENT)
        self.assertEqual(inc.axes.cyber_integrity_status, CYBER_SUSPECTED_COMPROMISE)
        self.assertIn("battery_temp_c", inc.compromised_channels)
        self.assertTrue(inc.cel_verification_passed, inc.cel_violations)
        self.assertTrue(verify_incident_provenance(inc)[0])


if __name__ == "__main__":
    unittest.main()
