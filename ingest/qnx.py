"""QNX slog2info-style text lines to events (warnings and errors per subsystem).

Line format used here (simplified; real `slog2info` output varies by QNX version and flags, so
verify against the target's output before relying on the parser):

    2026-10-01 00:00:12.345 bufset=io-pkt sev=WARN pid=1234 tid=3 link flap on en0

Mapping: sev WARN or WARNING -> QNX_WARNING; ERR, ERROR, CRIT or CRITICAL -> QNX_ERROR.
Other severities (INFO, DEBUG, NOTICE) are counted in `dropped_severity` and not emitted.
The subsystem is the buffer set; it is kept in raw_ref so events can be filtered per subsystem.
Timestamps are UTC, matching the store clock.
"""
from __future__ import annotations

import calendar
import re
import time

from .base import Adapter, IngestError, Normalised

_LINE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2})\.(\d{3}) bufset=(\S+) sev=(\w+) "
    r"pid=(\d+) tid=(\d+) (.*)$")
# QNX 8.0 slog2info 5-column docs spec:
#   Mon DD HH:MM:SS.mmm  bufset.pid  tid  sev  code  message
# Example: "Oct 12 14:22:05.123  io-sock.1234  3  2  100  link flap on en0"
_QNX8_5COL = re.compile(
    r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2})\s+"
    r"(\d{2}):(\d{2}):(\d{2})\.(\d{3})\s+(\S+?)\.(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(.*)$"
)
_MON_MAP = {"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
            "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12}
# QNX slog2 severity levels (sys/slog2.h): 0=SHUTDOWN, 1=CRITICAL, 2=ERROR, 3=WARNING, 4=NOTICE, 5=INFO, 6-7=DEBUG
_QNX8_SEV_NUM = {0: "CRITICAL", 1: "CRITICAL", 2: "ERROR", 3: "WARNING", 4: "NOTICE", 5: "INFO", 6: "DEBUG", 7: "DEBUG"}
SEVERITY_EVENT = {"WARN": "QNX_WARNING", "WARNING": "QNX_WARNING",
                  "ERR": "QNX_ERROR", "ERROR": "QNX_ERROR",
                  "CRIT": "QNX_ERROR", "CRITICAL": "QNX_ERROR"}


def format_line(ts: float, bufset: str, sev: str, pid: int, tid: int, message: str) -> str:
    whole = int(ts)
    ms = int(round((ts - whole) * 1000)) % 1000
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(whole))
    return f"{stamp}.{ms:03d} bufset={bufset} sev={sev} pid={pid} tid={tid} {message}"


class QnxAdapter(Adapter):
    protocol = "qnx"

    def __init__(self):
        self.dropped_severity = 0

    def encode(self, record: dict) -> list[bytes]:
        p = record["payload"]
        line = format_line(record["ts"], p["bufset"], p["sev"], int(p.get("pid", 0)),
                           int(p.get("tid", 0)), p["message"])
        return [(line + "\n").encode("utf-8")]

    def decode(self, raw: bytes, ts: float | None = None) -> list[Normalised]:
        try:
            text = raw.decode("utf-8").rstrip("\n")
        except UnicodeDecodeError as exc:
            raise IngestError("QNX line is not UTF-8") from exc
        m = _LINE.match(text)
        if m:
            y, mo, d, hh, mi, ss, ms, bufset, sev, pid, tid, message = m.groups()
            stamp = calendar.timegm((int(y), int(mo), int(d), int(hh), int(mi), int(ss)))
            stamp += int(ms) / 1000.0
            code = ""
        else:
            m5 = _QNX8_5COL.match(text)
            if not m5:
                raise IngestError("line does not match the slog2info format")
            mon_s, d, hh, mi, ss, ms, bufset, pid, tid, sev_n, code, message = m5.groups()
            yr = time.gmtime(ts).tm_year if ts is not None else 2026
            stamp = calendar.timegm((yr, _MON_MAP[mon_s], int(d), int(hh), int(mi), int(ss)))
            stamp += int(ms) / 1000.0
            sev = _QNX8_SEV_NUM.get(int(sev_n), "INFO")
        name = SEVERITY_EVENT.get(sev.upper())
        if name is None:
            self.dropped_severity += 1
            return []
        ref = f"{bufset} pid={pid} tid={tid} sev={sev}" + (f" code={code}" if code else "")
        return [Normalised(stamp, self.protocol, name, message, "", ref)]
