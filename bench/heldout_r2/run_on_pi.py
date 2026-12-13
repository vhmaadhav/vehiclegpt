"""Run the held-out R2 questions through the full product path (Pi 5 or any host).

Not run on the laptop for this freeze: it is written and unit-tested on fake answers only.

Product path per question (demo/pipeline.Pipeline.ask), the same arm-G configuration that
bench/eval_stress.py uses: trained router + VSS retriever, model when the llama-server is healthy,
rules otherwise. CAN items go through cyber_physical.product.VehicleGPTProductService: replay the
session, then ask the incident question.

Per question the record holds: answer, route (model | rules | abstain | cyber_physical), status,
envelope, latency_ms, and device state (CPU clock, temperature, throttled flags) before and after.
vcgencmd calls are wrapped, so a host without them still runs and records null.
The file also writes <out>.meta.json: product commit, dirty product files, SHA-256 of the
prompt and routing files, timestamps and the launcher used.

Pi launcher (as in bench/pi_run_day1b.sh; wrap in the thermal guard and the 2 GiB cgroup):
  python3 ~/rakshak-pi/thermal_run.py --name r2-heldout --run-dir ~/vehiclegpt/results/thermal -- \
    systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 \
    sh -c "taskset -c 2,3 python3 bench/heldout_r2/run_on_pi.py --db <store> --model <gguf> \
           --binary <llama-server> --out <dir>/r2_heldout.jsonl"
The gate refuses to start at >= 75 C or throttled != 0x0.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PROMPT_FILES = ("demo/llm.py", "bench/compact.py", "bench/router.py", "demo/intent_router.py",
                "demo/pipeline.py", "demo/signal_retriever.py")
DIRTY_SCOPE = ("demo", "bench", "cyber_physical", "cansec", "cel", "qsig", "physics")
GATE_TEMP_C = 75.0
OK_STATUSES = ("ok", "partial_coverage")


def sha256_file(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def _vcgencmd(args: list[str]) -> str | None:
    try:
        out = subprocess.run(["vcgencmd", *args], capture_output=True, text=True, timeout=5, check=True)
        return out.stdout.strip()
    except Exception:  # not a Pi, or the tool is missing
        return None


def read_device_state() -> dict:
    """CPU clock (Hz), temperature (C) and throttled flags. Each field is None when unreadable."""
    state = {"clock_arm_hz": None, "temp_c": None, "throttled": None, "t_wall": time.time()}
    try:
        clk = _vcgencmd(["measure_clock", "arm"])
        if clk and "=" in clk:
            state["clock_arm_hz"] = int(clk.split("=", 1)[1])
    except Exception:
        pass
    try:
        t = _vcgencmd(["measure_temp"])
        if t and "=" in t:
            state["temp_c"] = float(t.split("=", 1)[1].rstrip("'C").rstrip("C"))
    except Exception:
        pass
    try:
        th = _vcgencmd(["get_throttled"])
        if th and "=" in th:
            state["throttled"] = th.split("=", 1)[1].strip()
    except Exception:
        pass
    return state


def gate_ok(state: dict) -> tuple[bool, str]:
    temp = state.get("temp_c")
    thr = state.get("throttled")
    if temp is not None and temp >= GATE_TEMP_C:
        return False, f"temperature {temp} C >= {GATE_TEMP_C} C"
    if thr not in (None, "0x0"):
        return False, f"throttled {thr}"
    return True, "ok"


def product_meta(repo: str = REPO) -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True,
                                  timeout=10, check=True).stdout
        except Exception:
            return None
    head = git("rev-parse", "HEAD")
    status = git("status", "--porcelain") or ""
    dirty = sorted({line[3:] for line in status.splitlines()
                    if line[3:].split("/")[0] in DIRTY_SCOPE and not line[3:].startswith("bench/heldout_r2")})
    return {
        "product_commit": head.strip() if head else None,
        "product_dirty_files": dirty,
        "prompt_file_sha256": {p: sha256_file(os.path.join(repo, p)) for p in PROMPT_FILES},
    }


def commit_matches(expected: str, actual: str | None) -> bool:
    """True when the actual full commit SHA starts with the expected (possibly abbreviated) SHA."""
    return bool(expected) and bool(actual) and actual.startswith(expected)


def route_of(result: dict) -> str:
    status = result.get("status")
    path = result.get("path") or {}
    if status not in OK_STATUSES:
        return "abstain"
    return path.get("kind") or "none"


def run_questions(pipe, questions: list[dict], *, can_service=None, sample=read_device_state,
                  log=None) -> list[dict]:
    """Core loop, separated from I/O so that unit tests can drive it with fakes."""
    records = []
    for q in questions:
        before = sample()
        rec = {"id": q["id"], "category": q["category"], "latency_class": q["latency_class"],
               "question": q["question"], "error": None, "answer": None, "route": None,
               "status": None, "envelope": None, "latency_ms": None, "can_class": None,
               "device_before": before}
        t0 = time.perf_counter()
        try:
            if q["category"] == "cyber_physical_can":
                if can_service is None:
                    raise RuntimeError("no CAN service configured")
                replay = can_service.replay_session(q["replay_session"])
                incidents = replay.get("incidents") or []
                if not incidents:
                    rec.update(route="cyber_physical", status="ok", can_class="NORMAL",
                               answer="No incident was raised for this replay.")
                else:
                    op_id = incidents[0]["op_incident_id"]
                    res = can_service.ask_about_incident(op_id, q["question"])
                    value = res.get("value") or {}
                    rec.update(route="cyber_physical", status=res.get("status"),
                               can_class=value.get("incident_class") or incidents[0].get("incident_class"),
                               answer=res.get("answer") or res.get("spoken") or json.dumps(value, sort_keys=True)[:500],
                               envelope=res)
                rec["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            else:
                ref = q.get("reference_time")
                ref_dt = dt.datetime.fromisoformat(ref.replace("Z", "+00:00")) if ref else None
                res = pipe.ask(q["question"], vehicle=q.get("vehicle", "synthetic"), reference_time=ref_dt)
                rec.update(route=route_of(res), status=res.get("status"), answer=res.get("spoken"),
                           envelope=res.get("envelope"), path=res.get("path"),
                           latency_ms=res.get("timings", {}).get("total_ms", round((time.perf_counter() - t0) * 1000.0, 1)))
        except Exception as exc:  # one bad item must not stop the run
            rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
        rec["device_after"] = sample()
        records.append(rec)
        if log:
            log(f"{q['id']} route={rec['route']} status={rec['status']} "
                f"latency_ms={rec['latency_ms']} temp={rec['device_after'].get('temp_c')}")
    return records


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=os.path.join(HERE, "data", "questions.jsonl"))
    ap.add_argument("--db", default=os.path.join(HERE, "data", "private", "heldout_store.sqlite"))
    ap.add_argument("--model", default=None, help="GGUF path for the llama-server")
    ap.add_argument("--binary", default=None, help="llama-server binary")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--expect-commit", default=None,
                    help="refuse to run unless the product HEAD starts with this commit")
    args = ap.parse_args(argv)

    if args.expect_commit is not None:
        head = product_meta()["product_commit"]
        if not commit_matches(args.expect_commit, head):
            print(f"REFUSED: product HEAD is {head}, expected {args.expect_commit}", file=sys.stderr)
            return 5

    state = read_device_state()
    ok, why = gate_ok(state)
    if not ok and not args.no_gate:
        print(f"GATE FAILED: {why}", file=sys.stderr)
        return 4

    questions = [json.loads(line) for line in open(args.questions, encoding="utf-8") if line.strip()]
    if args.limit:
        questions = questions[: args.limit]

    sys.path.insert(0, REPO)
    from demo import smoke_live, store  # noqa: E402
    from demo.llm import LlamaClient  # noqa: E402
    from demo.pipeline import Pipeline  # noqa: E402
    from cyber_physical.product import VehicleGPTProductService  # noqa: E402

    proc, llm = None, None
    if args.binary and args.model:
        proc, base = smoke_live.start_server(args.binary, args.model, args.port, args.threads, 2048)
        llm = LlamaClient(base, timeout=120)
    can_dir = tempfile.mkdtemp(prefix="r2_can_")
    try:
        pipe = Pipeline(args.db or store.DEFAULT_DB, llm=llm, use_trained_router=True, use_vss_retriever=True)
        can = VehicleGPTProductService(os.path.join(can_dir, "incidents.sqlite"), llm=llm)
        started = time.time()
        records = run_questions(pipe, questions, can_service=can,
                                log=lambda m: print(m, flush=True))
    finally:
        if proc is not None:
            proc.terminate()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    meta = product_meta()
    meta.update({"questions_sha256": sha256_file(args.questions), "db_path": args.db,
                 "db_sha256": sha256_file(args.db), "model": args.model, "threads": args.threads,
                 "started_utc": dt.datetime.fromtimestamp(started, dt.timezone.utc).isoformat(),
                 "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                 "n_questions": len(records), "launcher": "systemd-run scope MemoryMax=2G, taskset 2,3",
                 "gate_state_before": state})
    with open(args.out + ".meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps({"records": len(records), "errors": sum(1 for r in records if r["error"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
