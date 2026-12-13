"""Fault injection on the Pi under the user systemd manager (no sudo).

Starts vehiclegpt-ingest (replay, sole CAN unit) and vehiclegpt-ai, then injects three faults into
the AI unit while ingest keeps running:
  A  OOM   : SIGUSR1 makes the AI allocate 2.5 GiB inside its unit (MemoryMax=2G)
  B  kill  : SIGKILL to the AI main process
  C  hang  : SIGSTOP to the AI main process, held up to 60 s; the WatchdogSec path must recover it
Each fault records: the ingest PID and row count before/after (ingest kept running), the AI
restart and recovery time, the systemd result and journal lines, and the AI socket probe.
The ingest report (replay counters, dropped_total) is read at the end.

Run on the Pi from ~/vehiclegpt-iso:  python3 -m safety.isolation.fault_inject
"""
from __future__ import annotations

import datetime as dt
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time

HOME = os.path.expanduser("~")
ROOT = os.path.join(HOME, "vehiclegpt-iso")
DATA = os.path.join(ROOT, "data")
STORE = os.path.join(DATA, "store.sqlite")
PROBE = os.path.join(DATA, "ai_socket_probe.jsonl")
REPORT = os.path.join(DATA, "ingest_report.json")
PROOF = os.path.join(DATA, "isolation_proof.txt")
AI, INGEST = "vehiclegpt-ai.service", "vehiclegpt-ingest.service"
HOLD_S = 60.0
lines: list[str] = []


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def log(text: str) -> None:
    line = f"{now()} {text}"
    print(line, flush=True)
    lines.append(line)


def systemctl(*args: str) -> str:
    out = subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, timeout=60)
    return out.stdout.strip()


def show(unit: str, prop: str) -> str:
    return systemctl("show", unit, "-p", prop, "--value")


def main_pid(unit: str) -> int:
    try:
        return int(show(unit, "MainPID") or 0)
    except ValueError:
        return 0


def store_rows() -> int:
    try:
        conn = sqlite3.connect(f"file:{STORE}?mode=ro", uri=True, timeout=2)
        try:
            return conn.execute("SELECT count(*) FROM ingest_signals").fetchone()[0]
        finally:
            conn.close()
    except sqlite3.Error:
        return -1


def journal_since(unit: str, since: str) -> list[str]:
    out = subprocess.run(["journalctl", "--user", "-u", unit, "--since", since, "-o", "short-iso", "--no-pager"],
                         capture_output=True, text=True, timeout=60)
    keep = ("OOM", "oom", "killed", "Killed", "watchdog", "Watchdog", "Failed", "Scheduled restart",
            "Started", "Main process", "Consumed", "dumped", "signal")
    return [ln for ln in out.stdout.splitlines() if any(k in ln for k in keep)]


def wait_until(cond, timeout: float, step: float = 0.5) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(step)
    return cond()


def last_probe() -> str:
    try:
        with open(PROBE, encoding="utf-8") as fh:
            rec = json.loads(fh.readlines()[-1])
    except (OSError, IndexError, ValueError):
        return "no probe record"
    return " ".join(f"{k}={rec[k]['result']}" for k in ("AF_UNIX", "AF_INET", "AF_CAN_RAW", "AF_PACKET"))


def fault(name: str, inject, expect_pid_change: bool = True, hold: float | None = None) -> dict:
    pid0 = main_pid(AI)
    rows0 = store_rows()
    ingest_pid0 = main_pid(INGEST)
    t0 = time.monotonic()
    since = now()
    log(f"FAULT {name}: AI pid {pid0}, ingest pid {ingest_pid0}, store rows {rows0}; injecting")
    inject(pid0)
    pid_new = pid0
    recovered = False
    if expect_pid_change:
        recovered = wait_until(lambda: main_pid(AI) not in (0, pid0) and show(AI, "ActiveState") == "active",
                               hold if hold else 60)
        if not recovered and hold:
            log(f"FAULT {name}: no watchdog recovery within {hold:.0f} s; sending SIGCONT")
            subprocess.run(["kill", "-CONT", str(pid0)], check=False)
            recovered = wait_until(lambda: main_pid(AI) not in (0, pid0) and show(AI, "ActiveState") == "active", 60)
        pid_new = main_pid(AI)
    else:
        recovered = wait_until(lambda: show(AI, "ActiveState") == "active", 60)
    rec_s = time.monotonic() - t0
    time.sleep(3)
    rows1 = store_rows()
    result = {
        "fault": name, "since_utc": since, "ai_pid_before": pid0, "ai_pid_after": pid_new,
        "ai_recovered": recovered, "ai_recovery_s": round(rec_s, 2),
        "ai_restarts_total": show(AI, "NRestarts"), "ingest_pid_before": ingest_pid0,
        "ingest_pid_after": main_pid(INGEST), "store_rows_before": rows0, "store_rows_after": rows1,
        "ai_probe_after_restart": last_probe(),
        "journal": journal_since(AI, since),
    }
    log(f"FAULT {name}: AI recovered={recovered} in {rec_s:.1f} s (new pid {pid_new}); "
        f"ingest pid {ingest_pid0}->{result['ingest_pid_after']}; store rows {rows0}->{rows1}")
    return result


def main() -> int:
    os.makedirs(DATA, exist_ok=True)
    log("START units")
    systemctl("start", INGEST)
    systemctl("start", AI)
    ok = wait_until(lambda: show(AI, "ActiveState") == "active" and os.path.exists(PROBE), 60)
    log(f"AI active={ok} pid={main_pid(AI)} ingest pid={main_pid(INGEST)} ingest state={show(INGEST, 'ActiveState')}")
    if not ok:
        log("BLOCKED: AI unit did not start")
        return 2
    results = []
    time.sleep(20)
    log(f"baseline: store rows {store_rows()} ingest {show(INGEST, 'ActiveState')}")
    results.append(fault("A-oom", lambda pid: systemctl("kill", "-s", "SIGUSR1", AI), expect_pid_change=True))
    time.sleep(15)
    results.append(fault("B-kill9", lambda pid: os.kill(pid, signal.SIGKILL), expect_pid_change=True))
    time.sleep(15)
    results.append(fault("C-sigstop-hang", lambda pid: os.kill(pid, signal.SIGSTOP),
                         expect_pid_change=True, hold=HOLD_S))
    log("waiting for the ingest replay to finish its 300 s window")
    wait_until(lambda: show(INGEST, "ActiveState") in ("inactive", "failed"), 400, step=2)
    ingest_result = show(INGEST, "Result")
    ingest_restarts = show(INGEST, "NRestarts")
    try:
        with open(REPORT, encoding="utf-8") as fh:
            rep = json.load(fh)
    except (OSError, ValueError) as exc:
        rep = {"error": str(exc)}
    summary = {"ingest_result": ingest_result, "ingest_nrestarts": ingest_restarts,
               "ingest_report": {k: rep.get(k) for k in ("stop", "wall_s", "frames_or_units_sent",
                                                          "frames_or_units_received", "dropped_total",
                                                          "normalised_total", "transport_can", "per_protocol",
                                                          "decode_errors", "store_write")}}
    log(f"ingest: result={ingest_result} NRestarts={ingest_restarts} dropped_total={rep.get('dropped_total')} "
        f"sent={rep.get('frames_or_units_sent')} received={rep.get('frames_or_units_received')}")
    with open(PROOF, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n")
        fh.write("JSON\n" + json.dumps({"faults": results, "summary": summary}, indent=2, sort_keys=True) + "\n")
    log(f"wrote {PROOF}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
