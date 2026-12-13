"""Unit and deterministic replay tests for M7 WP2 Unified Cyber-Physical Investigation Engine."""
from __future__ import annotations

import unittest

from cansec import (
    BUS_C_CAN,
    CANFrame,
    MultiBusCANMonitor,
    fit_bus_profile,
)
from cyber_physical import (
    CYBER_SUSPECTED_COMPROMISE,
    CYBER_UNVERIFIABLE_CLEAN,
    EDGE_COMPROMISES,
    EDGE_CONTRADICTS,
    EDGE_CORROBORATES_INDEPENDENTLY,
    INCIDENT_CONCURRENT,
    INCIDENT_CYBER_ONLY,
    INCIDENT_INDETERMINATE,
    INCIDENT_NORMAL,
    INCIDENT_PHYSICAL_ONLY,
    investigate_incident,
    verify_incident_provenance,
)


def _train_profile():
    frames = []
    for j in range(180):
        t = j * 0.020
        for idx, cid in enumerate((0x210, 0x211, 0x212, 0x213, 0x214, 0x220)):
            frames.append(CANFrame(t + idx * 0.001, BUS_C_CAN, cid, 8, bytes([j & 0xFF, 0x20 + idx, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60])))
    frames.sort(key=lambda f: f.timestamp)
    return {BUS_C_CAN: fit_bus_profile(BUS_C_CAN, frames)}


def _clean_can_window(win_idx: int = 0, t_base: float = 100.0, include_220: bool = True):
    ids = (0x210, 0x211, 0x212, 0x213, 0x214, 0x220) if include_220 else (0x210, 0x211, 0x212, 0x213, 0x214)
    out = []
    base_seq = win_idx * 12
    for j in range(12):
        seq = base_seq + j
        t = t_base + seq * 0.020
        for idx, cid in enumerate(ids):
            out.append(CANFrame(t + idx * 0.001, BUS_C_CAN, cid, 8, bytes([seq & 0xFF, 0x20 + idx, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60])))
    out.sort(key=lambda f: f.timestamp)
    return out


def _spoofed_can_window(t_base: float = 100.0):
    base = _clean_can_window(0, t_base=t_base, include_220=True)
    # Inject forged 0x220 frames with counter jumps & Hamming spikes (spoofing temperature to look cool)
    base.append(CANFrame(t_base + 0.007, BUS_C_CAN, 0x220, 8, bytes([0xAA, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00])))
    base.append(CANFrame(t_base + 0.027, BUS_C_CAN, 0x220, 8, bytes([0xBB, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00])))
    base.append(CANFrame(t_base + 0.047, BUS_C_CAN, 0x220, 8, bytes([0xCC, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00])))
    base.sort(key=lambda f: f.timestamp)
    return base


def _healthy_series():
    ts = [1760700000 + i * 10 for i in range(12)]
    return {
        "battery_temp_c": [(t, 32.0 + i * 0.05) for i, t in enumerate(ts)],
        "cell_temp_spread_c": [(t, 2.2) for t in ts],
        "cell_voltage_spread_mv": [(t, 18.0) for t in ts],
        "compressor_power_w": [(t, 1800.0) for t in ts],
        "coolant_flow_lpm": [(t, 9.2) for t in ts],
        "pack_voltage_v": [(t, 398.0) for t in ts],
        "pack_current_a": [(t, 45.0) for t in ts],
        "pack_power_kw": [(t, round(398.0 * 45.0 / 1000.0, 2)) for t in ts],
        "speed_kmh": [(t, 72.0) for t in ts],
        "soc_pct": [(t, round(78.0 - i * 0.08, 2)) for i, t in enumerate(ts)],
    }, ts[0], ts[-1]


def _cooling_fault_series(*, mask_battery_temp: bool = False):
    ts = [1760700000 + i * 10 for i in range(12)]
    # Genuine cooling collapse: compressor drops 2400W -> 300W, coolant flow drops 9.5 -> 2.1 L/min,
    # cell temp spread expands 2.5C -> 14.5C, cell voltage spread rises 20mV -> 92mV, power derates 45kW -> 16kW.
    # If mask_battery_temp=True, attacker spoofs battery_temp_c to look benign (~31C)!
    btemp = [(t, 31.2) for t in ts] if mask_battery_temp else [(t, 35.0 + i * 2.4) for i, t in enumerate(ts)]
    pwr = [45.0, 44.5, 44.0, 43.0, 38.0, 32.0, 26.0, 22.0, 19.0, 17.5, 16.5, 16.0]
    return {
        "battery_temp_c": btemp,
        "cell_temp_spread_c": [(t, 2.5 + i * 1.1) for i, t in enumerate(ts)],
        "cell_voltage_spread_mv": [(t, 20.0 + i * 6.5) for i, t in enumerate(ts)],
        "compressor_power_w": [(t, 2400.0 if i < 3 else max(300.0, 2400.0 - (i - 2) * 350.0)) for i, t in enumerate(ts)],
        "coolant_flow_lpm": [(t, 9.5 if i < 3 else max(2.1, 9.5 - (i - 2) * 1.2)) for i, t in enumerate(ts)],
        "pack_voltage_v": [(t, 396.0 - i * 0.4) for i, t in enumerate(ts)],
        "pack_current_a": [(t, round(pwr[i] * 1000.0 / (396.0 - i * 0.4), 2)) for i, t in enumerate(ts)],
        "pack_power_kw": [(t, pwr[i]) for i, t in enumerate(ts)],
        "speed_kmh": [(t, 78.0 - i * 1.5) for i, t in enumerate(ts)],
        "soc_pct": [(t, round(76.0 - i * 0.12, 2)) for i, t in enumerate(ts)],
    }, ts[0], ts[-1]


class TestCyberPhysicalIncidentEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.profiles = _train_profile()

    def test_four_scenarios_a_b_c_d_and_provenance(self) -> None:
        # Scenario A: Normal (no cyber, no physical)
        s_ok, w0, w1 = _healthy_series()
        inc_a = investigate_incident(
            vehicle_id="EV-TEST-01", target_signal="battery_temp_c",
            series=s_ok, window_start=w0, window_end=w1,
            can_frames=_clean_can_window(), can_monitor=MultiBusCANMonitor(self.profiles),
            can_id_to_signal={"0x220": "battery_temp_c"},
        )
        self.assertEqual(inc_a.incident_class, INCIDENT_NORMAL)
        self.assertEqual(inc_a.axes.cyber_integrity_status, CYBER_UNVERIFIABLE_CLEAN)
        self.assertTrue(inc_a.cel_verification_passed, inc_a.cel_violations)
        self.assertTrue(verify_incident_provenance(inc_a)[0])

        # Scenario B: Cyber-Only (spoofed CAN, healthy independent physical channels)
        inc_b = investigate_incident(
            vehicle_id="EV-TEST-01", target_signal="battery_temp_c",
            series=s_ok, window_start=w0, window_end=w1,
            can_frames=_spoofed_can_window(), can_monitor=MultiBusCANMonitor(self.profiles),
            can_id_to_signal={"0x220": "battery_temp_c"},
        )
        self.assertEqual(inc_b.incident_class, INCIDENT_CYBER_ONLY)
        self.assertEqual(inc_b.axes.cyber_integrity_status, CYBER_SUSPECTED_COMPROMISE)
        self.assertIn("battery_temp_c", inc_b.compromised_channels)
        self.assertLess(inc_b.axes.independent_physical_abnormality, 0.30)
        self.assertTrue(inc_b.cel_verification_passed, inc_b.cel_violations)

        # Scenario C: Physical-Only (cooling fault, clean CAN)
        s_fault, w0, w1 = _cooling_fault_series(mask_battery_temp=False)
        inc_c = investigate_incident(
            vehicle_id="EV-TEST-01", target_signal="battery_temp_c",
            series=s_fault, window_start=w0, window_end=w1,
            can_frames=_clean_can_window(), can_monitor=MultiBusCANMonitor(self.profiles),
            can_id_to_signal={"0x220": "battery_temp_c"},
        )
        self.assertEqual(inc_c.incident_class, INCIDENT_PHYSICAL_ONLY)
        self.assertGreaterEqual(inc_c.axes.independent_physical_abnormality, 0.70)
        self.assertTrue(inc_c.cel_verification_passed, inc_c.cel_violations)

        # Scenario D (Flagship): Concurrent cooling fault + spoofed cool battery_temp_c on CAN
        s_conc, w0, w1 = _cooling_fault_series(mask_battery_temp=True)
        inc_d = investigate_incident(
            vehicle_id="EV-TEST-01", target_signal="battery_temp_c",
            series=s_conc, window_start=w0, window_end=w1,
            can_frames=_spoofed_can_window(), can_monitor=MultiBusCANMonitor(self.profiles),
            can_id_to_signal={"0x220": "battery_temp_c"},
        )
        self.assertEqual(inc_d.incident_class, INCIDENT_CONCURRENT)
        self.assertIn("battery_temp_c", inc_d.compromised_channels)
        self.assertIn("cell_voltage_spread_mv", inc_d.trustworthy_channels)
        self.assertGreaterEqual(inc_d.axes.independent_physical_abnormality, 0.70)
        self.assertLess(inc_d.axes.measurement_trust, 0.70)
        self.assertTrue(inc_d.cel_verification_passed, inc_d.cel_violations)
        # Verify explicit evidence graph relations (COMPROMISES + CONTRADICTS + CORROBORATES_INDEPENDENTLY)
        rels = {e.relation for e in inc_d.evidence_graph.edges}
        self.assertIn(EDGE_COMPROMISES, rels)
        self.assertIn(EDGE_CONTRADICTS, rels)
        self.assertIn(EDGE_CORROBORATES_INDEPENDENTLY, rels)
        # Verify tamper detection on provenance
        tampered = inc_d.to_dict()
        tampered["incident_class"] = INCIDENT_NORMAL
        self.assertFalse(verify_incident_provenance(tampered)[0])

    def test_concurrent_with_periodic_message_suppression_and_deterministic_replay(self) -> None:
        s_conc, w0, w1 = _cooling_fault_series(mask_battery_temp=True)

        def _run_once():
            mon = MultiBusCANMonitor(self.profiles)
            for w in range(6):
                mon.evaluate_window(_clean_can_window(w, t_base=200.0, include_220=True))
            for w in range(6, 9):
                mon.evaluate_window(_clean_can_window(w, t_base=200.0, include_220=False))
            sec_ev = mon.evaluate_window(_clean_can_window(9, t_base=200.0, include_220=False))
            return investigate_incident(
                vehicle_id="EV-TEST-02", target_signal="battery_temp_c",
                series=s_conc, window_start=w0, window_end=w1,
                security_event=sec_ev, can_id_to_signal={"0x220": "battery_temp_c"},
            )

        r1 = _run_once()
        r2 = _run_once()
        self.assertEqual(r1.incident_class, INCIDENT_CONCURRENT)
        self.assertTrue(r1.cel_verification_passed, r1.cel_violations)
        # Bit-for-bit deterministic replay
        self.assertEqual(r1.incident_id, r2.incident_id)
        self.assertEqual(r1.provenance_sha256, r2.provenance_sha256)

    def test_missing_prerequisites_yields_indeterminate(self) -> None:
        # Target channel compromised and ZERO independent physical channels available -> INDETERMINATE
        ts = [1760700000 + i * 10 for i in range(10)]
        only_temp = {"battery_temp_c": [(t, 31.0) for t in ts]}
        inc = investigate_incident(
            vehicle_id="EV-TEST-03", target_signal="battery_temp_c",
            series=only_temp, window_start=ts[0], window_end=ts[-1],
            can_frames=_spoofed_can_window(), can_monitor=MultiBusCANMonitor(self.profiles),
            can_id_to_signal={"0x220": "battery_temp_c"},
        )
        self.assertEqual(inc.incident_class, INCIDENT_INDETERMINATE)
        self.assertTrue(inc.cel_verification_passed, inc.cel_violations)
        self.assertGreaterEqual(len(inc.next_best_evidence), 1)


if __name__ == "__main__":
    unittest.main()
