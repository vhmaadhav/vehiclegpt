"""Socket-family probe, run inside a unit's sandbox. Appends one JSON line per run.

Expected inside vehiclegpt-ai.service: AF_UNIX opens; AF_INET, AF_CAN (raw) and AF_PACKET fail
with EAFNOSUPPORT (RestrictAddressFamilies). Inside vehiclegpt-ingest.service: AF_CAN opens.
"""
from __future__ import annotations

import argparse
import datetime as dt
import errno
import json
import os
import socket
import sys

CAN_RAW = 1
AF_PACKET = 17


def _try(name: str, family: int, kind: int, proto: int = 0) -> dict:
    try:
        s = socket.socket(family, kind, proto)
    except OSError as exc:
        return {"result": "DENIED", "errno": errno.errorcode.get(exc.errno, str(exc.errno)),
                "strerror": os.strerror(exc.errno or 0)}
    s.close()
    return {"result": "OPENED", "errno": None, "strerror": None}


def _status_fields() -> dict:
    keep = ("NoNewPrivs", "Seccomp", "CapBnd", "CapEff")
    out = {}
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                k, _, v = line.partition(":")
                if k in keep:
                    out[k] = v.strip()
    except OSError:
        pass
    return out


def probe() -> dict:
    return {
        "time_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"),
        "pid": os.getpid(),
        "AF_UNIX": _try("AF_UNIX", socket.AF_UNIX, socket.SOCK_STREAM),
        "AF_INET": _try("AF_INET", socket.AF_INET, socket.SOCK_STREAM),
        "AF_CAN_RAW": _try("AF_CAN_RAW", socket.AF_CAN, socket.SOCK_RAW, CAN_RAW),
        "AF_PACKET": _try("AF_PACKET", AF_PACKET, socket.SOCK_RAW),
        "status": _status_fields(),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="JSON-lines file, appended to")
    args = ap.parse_args(argv)
    rec = probe()
    with open(args.out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
    print(json.dumps(rec, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
