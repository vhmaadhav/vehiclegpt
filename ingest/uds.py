"""UDS (ISO 14229-1) diagnostic responses over ISO-TP, with DTC decoding.

Services handled (ECU side, responses only):
- 0x19 0x02 reportDTCByStatusMask  -> response 0x59 0x02 (availabilityMask, [DTC, status]*)
- 0x19 0x04 reportDTCSnapshotRecordByDTCNumber -> 0x59 0x04 (DTC, status, record no,
  identifier count, [DID, data]*)
- 0x7F negative response (service id, NRC) -> event UDS_NEGATIVE_RESPONSE

DTC encoding (ISO 14229-1 Annex D / SAE J2012): byte0 bits 7-6 select P/C/B/U; bits 5-4 are
the second character (0-3); bits 3-0 are the third character (hex); byte1 gives the last two
hex characters; byte2 is the failure type and is not printed.

Status byte bits (ISO 14229-1 Annex D.2): 0 testFailed, 1 testFailedThisOperationCycle,
2 pendingDTC, 3 confirmedDTC, 4 testNotCompletedSinceLastClear, 5 testFailedSinceLastClear,
6 testNotCompletedThisOperationCycle, 7 warningIndicatorRequested.

Project-local freeze-frame identifiers (not standard OEM DIDs; documented in the adapter):
- 0xD101 pack temperature, 1 byte, raw = degC + 40
- 0xD102 state of charge, 1 byte, raw = percent
- 0xD103 vehicle speed, 1 byte, raw = km/h (0..255)
- 0xD104 ambient air temperature, 1 byte, raw = degC + 40
- 0xD105 traction pack voltage, 2 bytes big-endian, 0.1 V/bit
- 0xD106 max cell voltage spread, 2 bytes big-endian, 1 mV/bit
- 0xD107 coolant pump speed, 2 bytes big-endian, 1 rpm/bit
- 0xD108 HV isolation resistance, 2 bytes big-endian, 1 kOhm/bit
- 0xF405 OBD coolant temperature, 1 byte, raw = degC + 40
- 0xF40D OBD vehicle speed, 1 byte, km/h
- 0xF442 control module 12 V supply, 2 bytes big-endian, 0.001 V/bit
"""
from __future__ import annotations

import re
from typing import Any

from .base import Adapter, IngestError, Normalised
from .isotp import IsoTpError, IsoTpReassembler, segment
from .socketcan import pack_frame, unpack_frame

RESPONSE_ID = 0x7E8          # ECU -> tester, 11-bit physical addressing (tester 0x7E0)
DTC_LETTERS = {0: "P", 1: "C", 2: "B", 3: "U"}
STATUS_BITS = (
    "testFailed", "testFailedThisOperationCycle", "pendingDTC", "confirmedDTC",
    "testNotCompletedSinceLastClear", "testFailedSinceLastClear",
    "testNotCompletedThisOperationCycle", "warningIndicatorRequested",
)
DID_PACK_TEMP = 0xD101
DID_SOC = 0xD102
DID_SPEED = 0xD103
DID_AMBIENT = 0xD104
DID_PACK_VOLTAGE = 0xD105
DID_CELL_SPREAD_MV = 0xD106
DID_COOLANT_PUMP_RPM = 0xD107
DID_HV_ISOLATION_KOHM = 0xD108
DID_OBD_COOLANT_TEMP = 0xF405
DID_OBD_SPEED = 0xF40D
DID_CTRL_VOLTAGE_V = 0xF442
_DTC_RE = re.compile(r"^([PCBU])([0-3])([0-9A-F])([0-9A-F]{2})$")


def decode_dtc(b3: bytes) -> str:
    """Three DTC bytes to the printed code, e.g. b'\\x01\\x13\\x00' -> 'P0113'."""
    if len(b3) != 3:
        raise IngestError("a DTC is three bytes")
    letter = DTC_LETTERS[b3[0] >> 6]
    second = (b3[0] >> 4) & 0x3
    third = b3[0] & 0xF
    return f"{letter}{second}{third:X}{b3[1]:02X}"


def encode_dtc(code: str) -> bytes:
    m = _DTC_RE.match(code)
    if not m:
        raise IngestError(f"not a DTC code: {code!r}")
    letter = "PCBU".index(m[1])
    byte0 = (letter << 6) | (int(m[2]) << 4) | int(m[3], 16)
    return bytes([byte0, int(m[4], 16), 0x00])


def decode_status(status: int) -> list[str]:
    return [name for bit, name in enumerate(STATUS_BITS) if status & (1 << bit)]


# freeze-frame identifier -> (vss_name, unit, offset, scale) for 1-byte legacy helper
FREEZE_SIGNALS = {
    DID_PACK_TEMP: ("Vehicle.Powertrain.TractionBattery.Temperature", "degC", -40, 1),
    DID_SOC: ("Vehicle.Powertrain.TractionBattery.StateOfCharge.Current", "%", 0, 1),
    DID_SPEED: ("Vehicle.Speed", "km/h", 0, 1),
    DID_AMBIENT: ("Vehicle.Exterior.AirTemperature", "°C", -40, 1),
}

# Full UDS 0x19 0x04 snapshot DID registry:
# did -> (vss_name, signal_key, unit, n_bytes, offset, scale)
SNAPSHOT_DIDS: dict[int, tuple[str, str, str, int, float, float]] = {
    DID_PACK_TEMP: ("Vehicle.Powertrain.TractionBattery.Temperature", "battery_temp_c", "degC", 1, -40.0, 1.0),
    DID_SOC: ("Vehicle.Powertrain.TractionBattery.StateOfCharge.Current", "soc_pct", "%", 1, 0.0, 1.0),
    DID_SPEED: ("Vehicle.Speed", "speed_kmh", "km/h", 1, 0.0, 1.0),
    DID_AMBIENT: ("Vehicle.Exterior.AirTemperature", "ambient_c", "°C", 1, -40.0, 1.0),
    DID_PACK_VOLTAGE: ("Vehicle.Powertrain.TractionBattery.CurrentVoltage", "pack_voltage_v", "V", 2, 0.0, 0.1),
    DID_CELL_SPREAD_MV: ("Vehicle.Powertrain.TractionBattery.CellVoltageSpread", "cell_voltage_spread_mv", "mV", 2, 0.0, 1.0),
    DID_COOLANT_PUMP_RPM: ("Vehicle.Powertrain.TractionBattery.CoolantPumpSpeed", "coolant_pump_rpm", "rpm", 2, 0.0, 1.0),
    DID_HV_ISOLATION_KOHM: ("Vehicle.Powertrain.TractionBattery.IsolationResistance", "hv_isolation_kohm", "kOhm", 2, 0.0, 1.0),
    DID_OBD_COOLANT_TEMP: ("Vehicle.Powertrain.CombustionEngine.ECT", "coolant_temp_c", "°C", 1, -40.0, 1.0),
    DID_OBD_SPEED: ("Vehicle.Speed", "speed_kmh", "km/h", 1, 0.0, 1.0),
    DID_CTRL_VOLTAGE_V: ("Vehicle.LowVoltageBattery.CurrentVoltage", "supply_12v_v", "V", 2, 0.0, 0.001),
}
FREEZE_DID_BY_NAME = {
    "temp_c": DID_PACK_TEMP,
    "battery_temp_c": DID_PACK_TEMP,
    "soc_pct": DID_SOC,
    "speed_kmh": DID_SPEED,
    "ambient_c": DID_AMBIENT,
    "pack_voltage_v": DID_PACK_VOLTAGE,
    "cell_voltage_spread_mv": DID_CELL_SPREAD_MV,
    "coolant_pump_rpm": DID_COOLANT_PUMP_RPM,
    "hv_isolation_kohm": DID_HV_ISOLATION_KOHM,
    "coolant_temp_c": DID_OBD_COOLANT_TEMP,
    "supply_12v_v": DID_CTRL_VOLTAGE_V,
}


def encode_snapshot_request(dtc_code: str, record_number: int = 0xFF) -> bytes:
    """Build an ISO 14229-1 UDS 0x19 0x04 (ReportDTCSnapshotRecordByDTCNumber) tester request payload."""
    return bytes([0x19, 0x04]) + encode_dtc(dtc_code) + bytes([record_number & 0xFF])


def encode_snapshot_response(
    dtc_code: str,
    status: int,
    freeze: dict[str, float | int],
    *,
    record_number: int = 1,
    dtc_failure_type: int = 0x00,
) -> bytes:
    """Build an ISO 14229-1 UDS 0x59 0x04 positive response payload for one snapshot record."""
    dtc_b = bytearray(encode_dtc(dtc_code))
    dtc_b[2] = dtc_failure_type & 0xFF
    ids = bytearray()
    for key, value in freeze.items():
        did = FREEZE_DID_BY_NAME.get(key)
        if did is None:
            raise IngestError(f"unknown freeze-frame field {key!r}")
        _, _, _, n_bytes, offset, scale = SNAPSHOT_DIDS[did]
        raw = int(round((float(value) - offset) / scale))
        max_raw = (1 << (8 * n_bytes)) - 1
        if not 0 <= raw <= max_raw:
            raise IngestError(f"{key}={value} out of {n_bytes}-byte range [0..{max_raw}]")
        ids += did.to_bytes(2, "big") + raw.to_bytes(n_bytes, "big")
    return bytes([0x59, 0x04]) + bytes(dtc_b) + bytes([status & 0xFF, record_number & 0xFF, len(freeze)]) + bytes(ids)


def parse_snapshot_response(payload: bytes | str) -> dict[str, Any]:
    """Parse an ISO 14229-1 UDS 0x59 0x04 (ReportDTCSnapshotRecordByDTCNumber) response.

    Supports single or multiple snapshot records in one response payload and both 1-byte
    and 2-byte snapshot DIDs. Returns structured DTC + status + decoded freeze-frame values.
    """
    if isinstance(payload, str):
        cleaned = re.sub(r"[\s:_-]+", "", payload.strip())
        try:
            msg = bytes.fromhex(cleaned)
        except ValueError as exc:
            raise IngestError(f"invalid hex payload: {exc}") from exc
    else:
        msg = bytes(payload)

    if len(msg) < 6:
        raise IngestError("short 0x59 0x04 snapshot response")
    if msg[0] == 0x7F:
        nrc = msg[2] if len(msg) >= 3 else 0
        raise IngestError(f"UDS negative response for service 0x{msg[1]:02X}: NRC=0x{nrc:02X}")
    if msg[0] != 0x59 or msg[1] != 0x04:
        raise IngestError(f"expected UDS 0x59 0x04 response, got 0x{msg[0]:02X} 0x{msg[1]:02X}")

    dtc_bytes = msg[2:5]
    code = decode_dtc(dtc_bytes)
    status = msg[5]
    status_bits = decode_status(status)

    records: list[dict[str, Any]] = []
    merged_freeze: dict[str, Any] = {}
    pos = 6
    if pos == len(msg):
        return {
            "service": "0x19_0x04",
            "dtc": code,
            "dtc_bytes_hex": dtc_bytes.hex().upper(),
            "failure_type_byte": dtc_bytes[2],
            "status_byte": status,
            "status_bits": status_bits,
            "records": [],
            "freeze_frame": {},
        }

    while pos < len(msg):
        if pos + 2 > len(msg):
            raise IngestError("truncated snapshot record header")
        record_no = msg[pos]
        n_ids = msg[pos + 1]
        pos += 2
        dids_out: list[dict[str, Any]] = []
        rec_ff: dict[str, Any] = {}
        for _ in range(n_ids):
            if pos + 2 > len(msg):
                raise IngestError("truncated snapshot DID header")
            did = int.from_bytes(msg[pos:pos + 2], "big")
            pos += 2
            spec = SNAPSHOT_DIDS.get(did)
            if spec is None:
                raise IngestError(f"unknown freeze-frame identifier {did:#06x}")
            vss_name, sig_key, unit, n_bytes, offset, scale = spec
            if pos + n_bytes > len(msg):
                raise IngestError(f"truncated snapshot data for DID {did:#06x}")
            raw_bytes = msg[pos:pos + n_bytes]
            pos += n_bytes
            raw_int = int.from_bytes(raw_bytes, "big")
            val = round(raw_int * scale + offset, 3)
            if scale >= 1.0 and float(val).is_integer():
                val = int(val)
            dids_out.append({
                "did": f"0x{did:04X}",
                "vss_name": vss_name,
                "signal_key": sig_key,
                "value": val,
                "unit": unit,
                "raw_hex": raw_bytes.hex().upper(),
            })
            rec_ff[sig_key] = val
            merged_freeze[sig_key] = val
        records.append({
            "record_number": record_no,
            "identifier_count": n_ids,
            "dids": dids_out,
            "freeze_frame": rec_ff,
        })

    return {
        "service": "0x19_0x04",
        "dtc": code,
        "dtc_bytes_hex": dtc_bytes.hex().upper(),
        "failure_type_byte": dtc_bytes[2],
        "status_byte": status,
        "status_bits": status_bits,
        "records": records,
        "freeze_frame": merged_freeze,
    }


def build_dtc_report(dtcs: list[dict]) -> list[bytes]:
    """ECU response messages (not framed) for a list of {code, status, freeze?} dicts."""
    msgs = []
    body = b"".join(encode_dtc(d["code"]) + bytes([d["status"] & 0xFF]) for d in dtcs)
    msgs.append(bytes([0x59, 0x02, 0xFF]) + body)
    for record_no, d in enumerate(dtcs):
        freeze = d.get("freeze") or {}
        if not freeze:
            continue
        msgs.append(encode_snapshot_response(d["code"], d["status"], freeze, record_number=record_no))
    return msgs


class UdsAdapter(Adapter):
    """Decodes ECU responses from CAN frames (ISO-TP on 0x7E8). Encodes them for the replayer."""

    protocol = "uds"

    def __init__(self, response_id: int = RESPONSE_ID):
        self.response_id = response_id
        self._rx = IsoTpReassembler(dl=8)

    def encode(self, record: dict) -> list[bytes]:
        dtcs = record["payload"].get("dtcs", [])
        out = []
        for msg in build_dtc_report(dtcs):
            for frame in segment(msg, dl=8):
                out.append(pack_frame(self.response_id, frame))
        return out

    def decode(self, raw: bytes, ts: float | None = None) -> list[Normalised]:
        if ts is None:
            raise IngestError("UDS decode needs the frame timestamp")
        frame = unpack_frame(raw)
        if frame.can_id != self.response_id:
            return []
        try:
            msg = self._rx.feed(frame.data)
        except IsoTpError as exc:
            raise IngestError(str(exc)) from exc
        if msg is None:
            return []
        return self._parse(msg, ts)

    def _parse(self, msg: bytes, ts: float) -> list[Normalised]:
        sid = msg[0]
        if sid == 0x7F:
            return [Normalised(ts, self.protocol, "UDS_NEGATIVE_RESPONSE", f"0x{msg[1]:02X}",
                               "", f"NRC=0x{msg[2]:02X}")]
        if sid != 0x59 or len(msg) < 2:
            raise IngestError(f"unsupported service response {sid:#x}")
        sub = msg[1]
        out: list[Normalised] = []
        if sub == 0x02:
            body = msg[3:]
            if len(body) % 4:
                raise IngestError("DTC list is not a multiple of four bytes")
            for i in range(0, len(body), 4):
                code = decode_dtc(body[i:i + 3])
                status = body[i + 3]
                flags = decode_status(status)
                name = "DTC_CONFIRMED" if status & 0x08 else "DTC_REPORTED"
                out.append(Normalised(ts, self.protocol, name, code, "",
                                      f"status=0x{status:02X} " + ",".join(flags)))
            return out
        if sub == 0x04:
            parsed = parse_snapshot_response(msg)
            if not parsed["records"]:
                raise IngestError("short snapshot response")
            for rec in parsed["records"]:
                rec_no = rec["record_number"]
                out.append(Normalised(
                    ts, self.protocol, "DTC_SNAPSHOT", parsed["dtc"], "",
                    f"record={rec_no} status=0x{parsed['status_byte']:02X}",
                ))
                for d in rec["dids"]:
                    out.append(Normalised(
                        ts, self.protocol, d["vss_name"], d["value"], d["unit"],
                        f"{parsed['dtc']} record={rec_no} DID={d['did']}",
                    ))
            return out
        raise IngestError(f"unsupported 0x19 sub-function {sub:#x} in response")

    def encode_request(self, status_mask: int = 0xFF) -> bytes:
        """Tester request 0x19 0x02 mask, as one classic CAN frame on 0x7E0."""
        return pack_frame(0x7E0, bytes([0x02, 0x19, 0x02, status_mask]))
