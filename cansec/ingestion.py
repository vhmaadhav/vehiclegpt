"""Streaming CAN frame ingestion & normalization (WP2).

Supports plain CSV files and `.zip` archive CSV members with constant memory
footprint (pure Python stdlib, zero external dependencies).
"""
from __future__ import annotations

import csv
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

from .types import BUS_B_CAN, BUS_C_CAN, BUS_P_CAN, BUS_UNKNOWN, CANFrame


@dataclass
class IngestionStats:
    """Audit counters recorded during streaming CAN ingestion."""

    total_rows: int = 0
    valid_frames: int = 0
    malformed_rows: int = 0
    non_monotonic_timestamps: int = 0
    dlc_mismatches: int = 0
    invalid_hex_rows: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "total_rows": self.total_rows,
            "valid_frames": self.valid_frames,
            "malformed_rows": self.malformed_rows,
            "non_monotonic_timestamps": self.non_monotonic_timestamps,
            "dlc_mismatches": self.dlc_mismatches,
            "invalid_hex_rows": self.invalid_hex_rows,
        }


def normalize_bus_name(raw: str | None) -> str:
    """Normalize bus labels/filenames into canonical C-CAN / P-CAN / B-CAN / UNKNOWN."""
    if not raw:
        return BUS_UNKNOWN
    tok = raw.strip().upper().replace("_", "-")
    if "C-CAN" in tok or "CCAN" in tok or tok in ("C", "CHASSIS", "CONTROL"):
        return BUS_C_CAN
    if "P-CAN" in tok or "PCAN" in tok or tok in ("P", "POWERTRAIN", "PT"):
        return BUS_P_CAN
    if "B-CAN" in tok or "BCAN" in tok or tok in ("B", "BODY"):
        return BUS_B_CAN
    return BUS_UNKNOWN


def parse_can_id(raw: str) -> int:
    """Parse hex arbitration ID string (e.g., '0x366', '366', '0366') into int."""
    s = raw.strip()
    if not s:
        raise ValueError("empty CAN ID")
    if s.lower().startswith("0x"):
        val = int(s, 16)
    else:
        val = int(s, 16)
    if val < 0 or val > 0x1FFFFFFF:
        raise ValueError(f"CAN ID out of 29-bit range: {raw!r}")
    return val


def _clean_hex_byte(tok: str) -> int:
    s = tok.strip()
    if s.lower().startswith("0x"):
        s = s[2:]
    if not s or len(s) > 2:
        raise ValueError(f"invalid byte hex {tok!r}")
    return int(s, 16)


def parse_payload_bytes(tokens: list[str], dlc: int) -> tuple[bytes, bool]:
    """Parse payload tokens (byte columns or hex string) returning (bytes, dlc_matched)."""
    if dlc < 0 or dlc > 64:
        raise ValueError(f"invalid DLC {dlc}")
    if len(tokens) == 1:
        raw = tokens[0].strip()
        if not raw:
            return b"", (dlc == 0)
        parts = raw.replace("-", " ").replace(":", " ").split()
        if len(parts) > 1:
            byte_vals = [_clean_hex_byte(p) for p in parts if p]
        else:
            s = raw[2:] if raw.lower().startswith("0x") else raw
            if len(s) % 2 != 0:
                raise ValueError(f"odd-length hex payload {raw!r}")
            byte_vals = [int(s[i : i + 2], 16) for i in range(0, len(s), 2)]
    else:
        non_empty = [t.strip() for t in tokens if t is not None and t.strip() != ""]
        byte_vals = [_clean_hex_byte(t) for t in non_empty]

    dlc_matched = len(byte_vals) >= dlc and (dlc <= 8 or len(byte_vals) == dlc)
    return bytes(byte_vals[:dlc]) if len(byte_vals) >= dlc else bytes(byte_vals), dlc_matched


def _detect_columns(header: list[str]) -> dict[str, Any] | None:
    norm = [h.strip().lower().replace("_", " ") for h in header]
    if not norm:
        return None
    # Distinguish actual header from data row
    has_text_hdr = any(
        k in col
        for col in norm
        for k in ("timestamp", "time", "can id", "arbitration", "dlc", "data", "label", "flag", "bus")
    )
    if not has_text_hdr:
        return None

    idx: dict[str, Any] = {
        "ts": None,
        "id": None,
        "dlc": None,
        "data_cols": [],
        "payload_col": None,
        "bus": None,
        "label": None,
        "mac": None,
        "counter": None,
    }
    for i, col in enumerate(norm):
        c_compact = col.replace(" ", "")
        if idx["ts"] is None and ("timestamp" in col or col == "time" or col == "ts"):
            idx["ts"] = i
        elif idx["id"] is None and (
            "canid" in c_compact or "arbitration" in col or col in ("id", "arbid")
        ):
            idx["id"] = i
        elif idx["dlc"] is None and col in ("dlc", "length", "len", "data length"):
            idx["dlc"] = i
        elif idx["bus"] is None and col in ("bus", "channel", "can bus", "bus name", "interface"):
            idx["bus"] = i
        elif idx["label"] is None and col in ("label", "flag", "class", "attack", "attack type", "category"):
            idx["label"] = i
        elif idx["mac"] is None and col in ("mac", "mac hex", "hmac", "tag"):
            idx["mac"] = i
        elif idx["counter"] is None and col in ("freshness counter", "freshness", "counter", "fv"):
            idx["counter"] = i
        elif c_compact.startswith("data[") or (c_compact.startswith("data") and len(c_compact) <= 6 and c_compact[4:].isdigit()) or (
            c_compact.startswith("d") and len(c_compact) == 2 and c_compact[1].isdigit()
        ):
            idx["data_cols"].append(i)
        elif col in ("data", "payload", "data hex", "bytes"):
            idx["payload_col"] = i

    if idx["ts"] is None or idx["id"] is None:
        return None
    return idx


def _parse_row(
    row: list[str],
    col_map: dict[str, Any] | None,
    default_bus: str,
    stats: IngestionStats,
) -> CANFrame | None:
    if not row or all(not c.strip() for c in row):
        return None
    stats.total_rows += 1
    try:
        if col_map is not None:
            ts = float(row[col_map["ts"]].strip())
            can_id = parse_can_id(row[col_map["id"]])
            bus = normalize_bus_name(row[col_map["bus"]]) if col_map["bus"] is not None else default_bus
            if bus == BUS_UNKNOWN:
                bus = default_bus
            label = (
                row[col_map["label"]].strip()
                if col_map["label"] is not None and col_map["label"] < len(row) and row[col_map["label"]].strip()
                else None
            )
            mac_hex = (
                row[col_map["mac"]].strip()
                if col_map["mac"] is not None and col_map["mac"] < len(row) and row[col_map["mac"]].strip()
                else None
            )
            counter = None
            if col_map["counter"] is not None and col_map["counter"] < len(row) and row[col_map["counter"]].strip():
                counter = int(row[col_map["counter"]].strip())

            if col_map["data_cols"]:
                data_tokens = [row[i] for i in col_map["data_cols"] if i < len(row)]
            elif col_map["payload_col"] is not None and col_map["payload_col"] < len(row):
                data_tokens = [row[col_map["payload_col"]]]
            else:
                # Fallback: bytes sit between dlc and label/end
                start_i = (col_map["dlc"] + 1) if col_map["dlc"] is not None else (col_map["id"] + 1)
                end_i = col_map["label"] if col_map["label"] is not None else len(row)
                data_tokens = row[start_i:end_i]

            if col_map["dlc"] is not None:
                dlc = int(row[col_map["dlc"]].strip())
            else:
                dlc = len([t for t in data_tokens if t.strip()])
            data, dlc_ok = parse_payload_bytes(data_tokens, dlc)
        else:
            # Headerless HCRL / generic fallback: ts, id, dlc, b0..bN[, label]
            if len(row) < 4:
                stats.malformed_rows += 1
                return None
            ts = float(row[0].strip())
            can_id = parse_can_id(row[1])
            dlc = int(row[2].strip())
            # Heuristic: if trailing column is R/T or non-byte text, treat as label
            end_i = len(row)
            label = None
            last_tok = row[-1].strip()
            if end_i > 3 + max(dlc, 1) and (last_tok in ("R", "T", "0", "1") or not all(c in "0123456789abcdefABCDEFxX" for c in last_tok) or len(last_tok) > 2):
                label = last_tok
                end_i -= 1
            data, dlc_ok = parse_payload_bytes(row[3:end_i], dlc)
            bus = default_bus
            mac_hex = None
            counter = None
    except ValueError as exc:
        msg = str(exc).lower()
        if "byte" in msg or "hex" in msg or "can id" in msg or "base 16" in msg:
            stats.invalid_hex_rows += 1
        stats.malformed_rows += 1
        return None
    except IndexError:
        stats.malformed_rows += 1
        return None

    if not dlc_ok:
        stats.dlc_mismatches += 1
    stats.valid_frames += 1
    return CANFrame(
        timestamp=ts,
        bus=bus,
        can_id=can_id,
        dlc=dlc,
        data=data,
        label=label,
        mac_hex=mac_hex,
        freshness_counter=counter,
    )


def stream_csv_lines(
    lines: Iterable[str],
    *,
    default_bus: str = BUS_UNKNOWN,
    stats: IngestionStats | None = None,
) -> Iterator[CANFrame]:
    """Stream normalized CANFrame records from an iterable of CSV text lines."""
    st = stats if stats is not None else IngestionStats()
    reader = csv.reader(lines)
    col_map: dict[str, Any] | None = None
    header_checked = False
    last_ts_by_bus: dict[str, float] = {}

    for row in reader:
        if not row or all(not c.strip() for c in row):
            continue
        if not header_checked:
            header_checked = True
            detected = _detect_columns(row)
            if detected is not None:
                col_map = detected
                continue
        frame = _parse_row(row, col_map, default_bus, st)
        if frame is None:
            continue
        prev = last_ts_by_bus.get(frame.bus)
        if prev is not None and frame.timestamp < prev - 1e-9:
            st.non_monotonic_timestamps += 1
        last_ts_by_bus[frame.bus] = frame.timestamp
        yield frame


def stream_candump_lines(
    lines: Iterable[str],
    *,
    default_bus: str = BUS_UNKNOWN,
    stats: IngestionStats | None = None,
) -> Iterator[CANFrame]:
    """Stream SocketCAN candump lines `(ts) iface ID#HEX [label]` (e.g., CAN-MIRGU)."""
    st = stats if stats is not None else IngestionStats()
    last_ts_by_bus: dict[str, float] = {}
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        st.total_rows += 1
        try:
            parts = line.split()
            if len(parts) < 3 or not parts[0].startswith("(") or "#" not in parts[2]:
                st.malformed_rows += 1
                continue
            ts = float(parts[0].strip("()"))
            bus = normalize_bus_name(parts[1])
            if bus == BUS_UNKNOWN:
                bus = default_bus if default_bus != BUS_UNKNOWN else parts[1].strip()
            id_hex, payload_hex = parts[2].split("#", 1)
            can_id = parse_can_id(id_hex)
            payload_hex = payload_hex.strip()
            if len(payload_hex) % 2 != 0:
                st.invalid_hex_rows += 1
                st.malformed_rows += 1
                continue
            data = bytes.fromhex(payload_hex) if payload_hex else b""
            dlc = len(data)
            label = parts[3].strip() if len(parts) >= 4 else None
        except ValueError as exc:
            msg = str(exc).lower()
            if "byte" in msg or "hex" in msg or "can id" in msg or "base 16" in msg or "fromhex" in msg:
                st.invalid_hex_rows += 1
            st.malformed_rows += 1
            continue
        st.valid_frames += 1
        prev = last_ts_by_bus.get(bus)
        if prev is not None and ts < prev - 1e-9:
            st.non_monotonic_timestamps += 1
        last_ts_by_bus[bus] = ts
        yield CANFrame(timestamp=ts, bus=bus, can_id=can_id, dlc=dlc, data=data, label=label)


def stream_can_file(
    path: str | Path,
    *,
    default_bus: str | None = None,
    member: str | None = None,
    stats: IngestionStats | None = None,
) -> Iterator[CANFrame]:
    """Stream CANFrame objects directly from a `.csv` file or a `.csv` member inside a `.zip`."""
    p = Path(path)
    bus_hint = normalize_bus_name(default_bus or member or p.name)
    if p.suffix.lower() == ".zip":
        if not member:
            raise ValueError("member must be specified when streaming from a .zip archive")
        with zipfile.ZipFile(p, "r") as zf:
            with zf.open(member, "r") as raw_fh:
                txt_fh = io.TextIOWrapper(raw_fh, encoding="utf-8", errors="replace", newline="")
                yield from stream_csv_lines(txt_fh, default_bus=bus_hint, stats=stats)
    else:
        with p.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            yield from stream_csv_lines(fh, default_bus=bus_hint, stats=stats)
