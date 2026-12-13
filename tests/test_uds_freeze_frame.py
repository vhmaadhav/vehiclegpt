"""Unit tests for UDS 0x19 0x04 (ReportDTCSnapshotRecordByDTCNumber) parsing and F5 Technician Copilot."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from demo import server as srv
from demo import service_features as sf
from demo import store as store_mod
from ingest import uds

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "uds_0x19_04_synthetic.json"


class Uds0x1904ParserTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

    def test_synthetic_fixture_is_labelled_and_parses_bit_exact(self) -> None:
        self.assertEqual(self.fixture["provenance"], "synthetic")
        self.assertEqual(len(self.fixture["responses"]), 5)
        for item in self.fixture["responses"]:
            self.assertEqual(item["provenance"], "synthetic")
            parsed = uds.parse_snapshot_response(item["response_hex"])
            self.assertEqual(parsed["service"], "0x19_0x04")
            self.assertEqual(parsed["dtc"], item["dtc"])
            self.assertEqual(parsed["status_byte"], item["status_byte"])
            self.assertEqual(len(parsed["records"]), 1)
            self.assertEqual(parsed["records"][0]["record_number"], item["record_number"])
            for k, expected in item["expected_freeze_frame"].items():
                self.assertIn(k, parsed["freeze_frame"], item["id"])
                self.assertAlmostEqual(float(parsed["freeze_frame"][k]), float(expected), places=2)

    def test_multi_record_snapshot_and_error_handling(self) -> None:
        r1 = uds.encode_snapshot_response("P0A80", 0x09, {"battery_temp_c": 52, "soc_pct": 30}, record_number=1)
        r2 = uds.encode_snapshot_response("P0A80", 0x09, {"cell_voltage_spread_mv": 135}, record_number=2)
        # Concatenate record 2 payload (after 6-byte header) onto r1
        combined = r1 + r2[6:]
        parsed = uds.parse_snapshot_response(combined)
        self.assertEqual(len(parsed["records"]), 2)
        self.assertEqual(parsed["freeze_frame"]["battery_temp_c"], 52)
        self.assertEqual(parsed["freeze_frame"]["cell_voltage_spread_mv"], 135)

        with self.assertRaises(uds.IngestError):
            uds.parse_snapshot_response(bytes([0x7F, 0x19, 0x31]))
        with self.assertRaises(uds.IngestError):
            uds.parse_snapshot_response(bytes([0x59, 0x02, 0xFF]))
        with self.assertRaises(uds.IngestError):
            uds.parse_snapshot_response(r1[:-1])

    def test_udsoncan_crosscheck_when_installed(self) -> None:
        try:
            from udsoncan import DidCodec
            from udsoncan.Response import Response as UdsResponse
            from udsoncan.services import ReadDTCInformation
        except ImportError:
            self.skipTest("udsoncan not installed in this Python interpreter")

        class _RawBytesCodec(DidCodec):
            def __init__(self, n: int):
                super().__init__(packstr=f"{n}s")
                self._n = n

            def encode(self, val):
                return bytes(val)

            def decode(self, payload):
                return payload[:self._n]

            def __len__(self):
                return self._n

        didconfig = {did: _RawBytesCodec(spec[3]) for did, spec in uds.SNAPSHOT_DIDS.items()}
        for item in self.fixture["responses"]:
            raw = bytes.fromhex(item["response_hex"])
            ours = uds.parse_snapshot_response(raw)
            resp = UdsResponse(service=ReadDTCInformation, code=0, data=raw[1:])
            ReadDTCInformation.interpret_response(resp, subfunction=0x04, didconfig=didconfig)
            self.assertEqual(len(resp.service_data.dtcs), 1)
            ref_dtc = resp.service_data.dtcs[0]
            ref_code = uds.decode_dtc(ref_dtc.id.to_bytes(3, "big"))
            self.assertEqual(ours["dtc"], ref_code)
            self.assertEqual(ours["status_byte"], ref_dtc.status.get_byte_as_int())
            our_dids = {d["did"]: d["raw_hex"] for d in ours["records"][0]["dids"]}
            self.assertEqual(len(ref_dtc.snapshots), len(our_dids))
            for sn in ref_dtc.snapshots:
                self.assertEqual(sn.record_number, ours["records"][0]["record_number"])
            ref_dids = {f"0x{sn.did:04X}": sn.raw_data.hex().upper() for sn in ref_dtc.snapshots}
            self.assertEqual(our_dids, ref_dids)


class GuidedFaultFindingFreezeFrameTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

    def test_guided_fault_finding_consumes_parsed_0x19_04_and_redacts_vin(self) -> None:
        raw_vin = "1HGCM82633A004352"
        for item in self.fixture["responses"]:
            res = sf.guided_fault_finding(uds_snapshot=item["response_hex"], vehicle_id=raw_vin)
            self.assertEqual(res["dtc"], item["dtc"])
            self.assertEqual(res["source"], "uds_0x19_0x04_snapshot")
            self.assertFalse(res["confirms_repair"])
            self.assertTrue(res["likely_causes"])
            self.assertEqual(res["likely_causes"][0]["rank"], 1)
            self.assertTrue(res["likely_causes"][0]["evidence"])
            self.assertTrue(res["next_diagnostic_step"])
            self.assertTrue(res["cel_verification"]["passed"], res["cel_verification"])

            exp = res["redacted_export"]
            self.assertTrue(exp["redacted"])
            self.assertFalse(exp["raw_vin_present"])
            self.assertNotIn(raw_vin, json.dumps(exp))
            self.assertTrue(exp["vehicle_pseudonym"].startswith("VEH-"))

        # Verify P0A80 with 54 C + 145 mV spread + 320 rpm ranks thermal/cell causes at top
        p0a80 = sf.guided_fault_finding(uds_snapshot=self.fixture["responses"][0]["response_hex"], vehicle_id=raw_vin)
        self.assertGreaterEqual(len(p0a80["likely_causes"]), 2)
        self.assertIn("54", p0a80["likely_causes"][0]["evidence"])

        # Verify P0AA6 with 180 kOhm ranks HV isolation leakage #1
        p0aa6 = sf.guided_fault_finding(uds_snapshot=self.fixture["responses"][2]["response_hex"], vehicle_id=raw_vin)
        self.assertIn("isolation", p0aa6["likely_causes"][0]["cause"].lower())
        self.assertIn("180", p0aa6["likely_causes"][0]["evidence"])

        # Verify U0100 with 10.65 V ranks 12 V supply brownout #1
        u0100 = sf.guided_fault_finding(uds_snapshot=self.fixture["responses"][3]["response_hex"], vehicle_id=raw_vin)
        self.assertIn("12 v", u0100["likely_causes"][0]["cause"].lower())
        self.assertIn("10.65", u0100["likely_causes"][0]["evidence"])

    def test_http_service_freeze_frame_endpoint_and_rbac(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "ff.sqlite")
            audit_path = str(Path(tmp) / "audit.jsonl")
            store_mod.build_store(db_path)
            httpd = srv.make_server(db_path, None, host="127.0.0.1", port=0,
                                    voice=None, enable_live=False, audit_log_path=audit_path)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            th = threading.Thread(target=httpd.serve_forever, daemon=True)
            th.start()
            try:
                with urllib.request.urlopen(f"{base}/api/health", timeout=5) as r:
                    csrf = json.loads(r.read().decode("utf-8"))["csrf_token"]

                def _post(payload: dict) -> tuple[int, dict]:
                    req = urllib.request.Request(
                        f"{base}/api/service/freeze_frame",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Origin": base, "X-VehicleGPT-CSRF": csrf},
                        method="POST",
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=5) as resp:
                            return resp.status, json.loads(resp.read().decode("utf-8"))
                    except urllib.error.HTTPError as e:
                        return e.code, json.loads(e.read().decode("utf-8"))

                # Driver role denied 403
                c_den, _ = _post({"raw_hex": self.fixture["responses"][0]["response_hex"], "role": "driver"})
                self.assertEqual(c_den, 403)

                # Service engineer receives full parsed snapshot + ranked causes + redacted export
                c_ok, body = _post({"raw_hex": self.fixture["responses"][0]["response_hex"], "role": "engineer"})
                self.assertEqual(c_ok, 200, body)
                self.assertEqual(body["dtc"], "P0A80")
                self.assertTrue(body["redacted_export"]["redacted"])
                self.assertTrue(body["cel_verification"]["passed"])

                # Invalid hex returns 400
                c_bad, _ = _post({"raw_hex": "ZZZZ", "role": "engineer"})
                self.assertEqual(c_bad, 400)
            finally:
                httpd.shutdown()
                httpd.server_close()
                th.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
