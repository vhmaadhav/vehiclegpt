"""Pi 5 bench plumbing: llama-server command lines, a server context, greedy completions, results.

Command lines are built by pure functions, so `--dry-run` and the golden tests see the exact argv.
"""

import http.client
import json
import shlex
import subprocess
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TypeAlias

Json: TypeAlias = "dict[str, Json] | list[Json] | str | int | float | bool | None"
HOST = "127.0.0.1"
# The canonical Pi cap: 2 GiB, no swap, cores 2-3. The whole experiment runs inside it, as under
# the old run_*_pi5.sh scripts, so llama-server and the telemetry sampler share one cgroup.
CAP = shlex.split(
    "systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p AllowedCPUs=2-3"
)
COMPLETION = {"n_predict": 24, "temperature": 0.0, "top_k": 1, "cache_prompt": True, "n_probs": 0}
loads: Callable[[str], Json] = json.loads  # what json.loads returns, which typeshed calls Any


def flags(fa: str, *, ctx: int = 512, batch: bool = True, kv_q8: bool = False) -> list[str]:
    """Tuning flags in the order the old scripts passed them."""
    out = f"-c {ctx} -lm dio -fa {fa} --poll 100 --cache-reuse 32".split()
    return out + shlex.split("-b 64 -ub 64") * batch + shlex.split("-ctk q8_0 -ctv q8_0") * kv_q8


def server_cmd(binary: str, model: str, port: int, extra: Sequence[str]) -> list[str]:
    """llama-server argv, as bench/eval_latency_ab_pi5 built it (2 threads, 1 slot, CPU only)."""
    head = f"--host {HOST} --port {port} -ngl 0 -t 2 --jinja -np 1".split()
    return [binary, "-m", model, *head, *extra]


def bench_cmd(bench: str, model: str) -> list[str]:
    """llama-bench pp256/tg16, fa off and on, 3 repeats, inside the cap."""
    return [*CAP, bench, "-m", model, *shlex.split("-t 2 -p 256 -n 16 -fa 0,1 -r 3 -o json")]


def _healthy(port: int) -> bool:
    conn = http.client.HTTPConnection(HOST, port, timeout=1)
    try:
        conn.request("GET", "/health")
        status = conn.getresponse().status
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()
    return status == 200


def _wait_healthy(proc: subprocess.Popen[bytes], port: int, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while not _healthy(port):
        if proc.poll() is not None:
            msg = f"llama-server exited rc={proc.returncode}"
            raise RuntimeError(msg)
        if time.monotonic() > deadline:
            msg = "llama-server health timeout"
            raise RuntimeError(msg)
        time.sleep(0.25)


@contextmanager
def serve(cmd: Sequence[str], port: int, timeout_s: float = 60.0) -> Generator[None, None, None]:
    """Run llama-server for the block. RuntimeError if it exits or never gets healthy."""
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        _wait_healthy(proc, port, timeout_s)
        yield
    finally:
        proc.terminate()
        try:
            _ = proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def complete(port: int, prompt: str) -> tuple[str, float]:
    """Greedy /completion stopped at end of turn or newline: (first output line, wall ms)."""
    body = json.dumps({"prompt": prompt, **COMPLETION, "stop": ["<|im_end|>", "\n"]})
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(HOST, port, timeout=60.0)
    try:
        conn.request("POST", "/completion", body, {"Content-Type": "application/json"})
        data = loads(conn.getresponse().read().decode("utf-8"))
    finally:
        conn.close()
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    text = str(data.get("content") or "").strip() if isinstance(data, dict) else ""
    return (text.splitlines()[0].strip() if text else ""), wall_ms


def pct(vals: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile, rounded to 0.01 (0.0 for no values)."""
    s = sorted(vals)
    if not s:
        return 0.0
    pos = p * (len(s) - 1)
    lo = int(pos)
    hi = min(len(s) - 1, lo + 1)
    return round(s[lo] + (pos - lo) * (s[hi] - s[lo]), 2)


def write_result(out: Path, payload: Mapping[str, object], manifest: Mapping[str, object]) -> None:
    """Write the result JSON and its run manifest (`<stem>.run-manifest.json`) next to it."""
    out.parent.mkdir(parents=True, exist_ok=True)
    _ = out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    side = out.with_name(out.stem + ".run-manifest.json")
    _ = side.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
