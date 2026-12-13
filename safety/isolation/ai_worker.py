"""AI process supervisor for vehiclegpt-ai.service (stand-in or real llama-server over AF_UNIX).

It reads the store read-only (one-way data path: ingest writes, the AI only reads), sends systemd
READY and WATCHDOG pings, and on SIGUSR1 makes a test allocation of --oom-gib GiB, touching every
page, so that the unit's MemoryMax is what stops it. When --llama-bin and --model are given, it
launches real llama-server bound strictly to a Unix domain socket (--unix-sock) with zero IP/CAN
sockets and verifies live inference before signalling READY=1.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import time

_oom_request = False
_stop_request = False


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, sock_path: str, timeout: float = 15.0):
        super().__init__("localhost", timeout=timeout)
        self._sock_path = sock_path

    def connect(self) -> None:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect(self._sock_path)
        self.sock = s


def _unix_request(sock_path: str, method: str, path: str, body: dict | None = None,
                  timeout: float = 30.0) -> tuple[int, str]:
    conn = _UnixHTTPConnection(sock_path, timeout=timeout)
    try:
        payload = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()


def _start_llama(llama_bin: str, model: str, sock_path: str, threads: int, ctx: int) -> subprocess.Popen:
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    cmd = [
        llama_bin, "-m", model, "--host", sock_path,
        "-c", str(ctx), "-ngl", "0", "-t", str(threads), "-np", "1", "--no-webui",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            err = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", errors="replace")
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}: {err[-400:]}")
        if os.path.exists(sock_path):
            try:
                st, raw = _unix_request(sock_path, "GET", "/health", timeout=2.0)
                if st == 200 and '"ok"' in raw:
                    break
            except OSError:
                pass
        time.sleep(0.25)
    else:
        proc.terminate()
        raise RuntimeError("llama-server did not become healthy on AF_UNIX within 60s")
    st, raw = _unix_request(sock_path, "POST", "/completion",
                            {"prompt": "Vehicle status:", "n_predict": 6, "temperature": 0.0},
                            timeout=30.0)
    if st != 200:
        proc.terminate()
        raise RuntimeError(f"llama-server AF_UNIX completion failed HTTP {st}: {raw[:200]}")
    tok = json.loads(raw).get("content", "").strip().replace("\n", " ")
    print(f"ai-worker: llama-server ready pid={proc.pid} sock={sock_path} sample={tok!r}", flush=True)
    return proc


def notify(msg: str) -> None:
    addr = os.environ.get("NOTIFY_SOCKET")
    if not addr:
        return
    if addr.startswith("@"):
        addr = "\0" + addr[1:]
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
        s.connect(addr)
        s.sendall(msg.encode())


def _on_usr1(signum, frame):
    global _oom_request
    _oom_request = True


def _on_term(signum, frame):
    global _stop_request
    _stop_request = True


def oom_allocate(gib: float) -> None:
    """Allocate and touch gib GiB in 1 MiB blocks. Under MemoryMax the kernel kills this process."""
    blocks = []
    target = int(gib * 1024)
    print(f"oom-test: allocating {gib} GiB", flush=True)
    for i in range(target):
        b = bytearray(1 << 20)
        b[0] = 1
        blocks.append(b)
        if i % 256 == 255:
            print(f"oom-test: {(i + 1) // 1024} GiB touched", flush=True)
            notify("STATUS=oom-test allocating")
    print("oom-test: finished without being killed", flush=True)


def store_rows(path: str) -> int:
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=1)
        try:
            return conn.execute("SELECT count(*) FROM ingest_signals").fetchone()[0]
        finally:
            conn.close()
    except sqlite3.Error:
        return -1


def main(argv=None) -> int:
    global _oom_request
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--oom-gib", type=float, default=2.5)
    ap.add_argument("--llama-bin", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--unix-sock", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=1024)
    args = ap.parse_args(argv)
    signal.signal(signal.SIGUSR1, _on_usr1)
    signal.signal(signal.SIGTERM, _on_term)
    print(f"ai-worker: pid {os.getpid()} starting", flush=True)
    llama_proc = None
    sock_path = args.unix_sock or os.path.join(os.path.dirname(os.path.abspath(args.store)), "llama.sock")
    try:
        if args.llama_bin and args.model:
            llama_proc = _start_llama(args.llama_bin, args.model, sock_path, args.threads, args.ctx)
        notify("READY=1")
        last_wd = 0.0
        while not _stop_request:
            if _oom_request:
                _oom_request = False
                oom_allocate(args.oom_gib)
            if llama_proc is not None and llama_proc.poll() is not None:
                print(f"ai-worker: llama-server exited unexpectedly rc={llama_proc.returncode}", flush=True)
                return 1
            now = time.monotonic()
            if now - last_wd >= 2.0:
                if llama_proc is not None:
                    st, _ = _unix_request(sock_path, "GET", "/health", timeout=2.0)
                    if st != 200:
                        print(f"ai-worker: llama-server health failed HTTP {st}", flush=True)
                        return 1
                notify("WATCHDOG=1")
                rows = store_rows(args.store)
                mode = f"llama_pid={llama_proc.pid}" if llama_proc else "standin"
                print(f"ai-worker: heartbeat {mode} store_signal_rows={rows}", flush=True)
                last_wd = now
            time.sleep(0.5)
    finally:
        if llama_proc is not None and llama_proc.poll() is None:
            llama_proc.terminate()
            try:
                llama_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                llama_proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
