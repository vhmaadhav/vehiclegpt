"""Run the four decoding arms for one model against a local llama-server.

Arms
  A  free generation of JSON, validate, one retry on failure
  B  one flat union JSON schema (llama.cpp json_schema constrained decoding), validate
  C  rule router picks the tool family, per-tool flat schema, constrained decoding, validate
  R  rules-only baseline: router + regex extraction, no LLM at all
  E  scaffold: prefilled chat prompt + fixed JSON prefix; model fills enum values via /completion
     with a grammar; falls back to C (logged) when a regex finds no usable slot
  D  compact: code fills dates/minutes by regex; model fills only enum fields under a GBNF
     grammar; falls back to C (logged) when a regex finds no usable slot
  F  as E, but signal_before_event is one /completion call (event and signal in one grammar)

Each query record stores validity, tool choice, argument match, answer match, latency,
retries, and generation speed. Peak RSS (server process) and peak GPU memory are sampled
during the run.

Usage example (GPU quality run):
  python3 bench/run_eval.py --model models/MiniCPM5-1B-Q4_K_M.gguf \
      --binary bin/upstream/llama-server --label MiniCPM5-1B-Q4_K_M --config gpu \
      --ngl 99 --threads 8 --arms A,B,C,R --out results/raw/x.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compact  # noqa: E402
import router  # noqa: E402
from vehicle_tools import (  # noqa: E402
    EVENT_TYPES,
    SIGNALS,
    TOOL_ARGS,
    TOOLS,
    ToolError,
    run_tool,
)

DATE_PATTERN = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"
DATE_SCHEMA = {"type": "string", "pattern": DATE_PATTERN}
SIGNAL_SCHEMA = {"type": "string", "enum": SIGNALS}
EVENT_SCHEMA = {"type": "string", "enum": EVENT_TYPES}

TOOL_DOCS = """Tools available (answer with exactly one tool call):
- signal_daily_mean(signal, start_day, end_day): daily average of a signal between two dates.
- largest_daily_drop(signal, start_day, end_day): the day with the largest day-over-day decline of a signal.
- find_events(event_type, start_day, end_day): timestamps of events of one type between two dates.
- signal_before_event(event_type, day, minutes_before, signal): mean of a signal in the N minutes before the first event of that type on a given day.
- compare_modes(signal, start_day, end_day): mean of a signal for city versus highway driving.
Signals (use these exact names):
- speed_kmh: vehicle speed in km/h
- soc_pct: traction battery state of charge in percent
- battery_temp_c: traction battery pack temperature in degrees Celsius
- energy_kwh_100km: energy consumption in kWh per 100 km
- range_km: estimated remaining driving range in km
Event types (use these exact names):
- ADAS_DISENGAGE: the driver took back control from an ADAS feature
- BATTERY_OVERHEAT_WARN: the battery pack overheating warning
Dates are ISO YYYY-MM-DD and the data covers 2026-10-01 to 2026-10-21.
Reply with a single JSON object only: {"tool": "<name>", "arguments": {...}}."""

SYSTEM_PROMPT = "You are a vehicle information assistant. Translate the user's question into one tool call.\n\n" + TOOL_DOCS


def arm_f_messages(question, family):
    """Chat messages for arms E and F, shared with demo/llm.py: the tool docs, the family, then the raw question."""
    return [{"role": "system", "content": SYSTEM_PROMPT + f"\nThe question is about: {family}."},
            {"role": "user", "content": question}]


def union_schema():
    return {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "enum": TOOLS},
            "arguments": {
                "type": "object",
                "properties": {
                    "signal": SIGNAL_SCHEMA,
                    "event_type": EVENT_SCHEMA,
                    "start_day": DATE_SCHEMA,
                    "end_day": DATE_SCHEMA,
                    "day": DATE_SCHEMA,
                    "minutes_before": {"type": "integer", "minimum": 1, "maximum": 240},
                },
                "additionalProperties": False,
            },
        },
        "required": ["tool", "arguments"],
        "additionalProperties": False,
    }


def family_schema(tool: str):
    prop_types = {
        "signal": SIGNAL_SCHEMA,
        "event_type": EVENT_SCHEMA,
        "start_day": DATE_SCHEMA,
        "end_day": DATE_SCHEMA,
        "day": DATE_SCHEMA,
        "minutes_before": {"type": "integer", "minimum": 1, "maximum": 240},
    }
    spec = TOOL_ARGS[tool]
    keys = spec["required"] + spec["optional"]
    return {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "enum": [tool]},
            "arguments": {
                "type": "object",
                "properties": {k: prop_types[k] for k in keys},
                "required": spec["required"],
                "additionalProperties": False,
            },
        },
        "required": ["tool", "arguments"],
        "additionalProperties": False,
    }


# ---------- validation -------------------------------------------------------

def validate(obj, tool_hint=None):
    """Return (ok, reason). Checks shape, tool name, argument names and value domains."""
    if not isinstance(obj, dict):
        return False, "not an object"
    tool = obj.get("tool")
    args = obj.get("arguments")
    if tool not in TOOLS:
        return False, f"unknown tool {tool!r}"
    if tool_hint is not None and tool != tool_hint:
        return False, f"tool {tool} != routed {tool_hint}"
    if not isinstance(args, dict):
        return False, "arguments not an object"
    spec = TOOL_ARGS[tool]
    missing = [k for k in spec["required"] if k not in args]
    extra = [k for k in args if k not in set(spec["required"]) | set(spec["optional"])]
    if missing or extra:
        return False, f"missing={missing} extra={extra}"
    for key, val in args.items():
        if key in ("start_day", "end_day", "day"):
            if not isinstance(val, str) or not re.match(DATE_PATTERN, val):
                return False, f"bad date {key}={val!r}"
        elif key == "signal" and val not in SIGNALS:
            return False, f"bad signal {val!r}"
        elif key == "event_type" and val not in EVENT_TYPES:
            return False, f"bad event {val!r}"
        elif key == "minutes_before":
            if not isinstance(val, int) or isinstance(val, bool) or not 1 <= val <= 240:
                return False, f"bad minutes {val!r}"
    return True, "ok"


# ---------- LLM client -------------------------------------------------------

class LLM:
    def __init__(self, base_url: str, model_alias: str):
        self.base = base_url.rstrip("/")
        self.alias = model_alias
        self.last_timings = {}  # server "timings" of the most recent request
        self.bos_text = None  # set when the chat template already emits BOS (arm E)

    def chat(self, messages, schema=None, max_tokens=160, timeout=300, grammar=None):
        body = {
            "model": self.alias,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"schema": schema}}
        if grammar is not None:
            body["grammar"] = grammar
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        dt_s = time.perf_counter() - t0
        msg = payload["choices"][0]["message"]
        content = msg.get("content") or ""
        timings = payload.get("timings", {})
        self.last_timings = timings
        return content, dt_s, timings


    def apply_template(self, messages, timeout=60):
        """POST /apply-template with the same template kwargs as chat(): the prompt string, no inference."""
        body = {"messages": messages, "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(
            self.base + "/apply-template",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return payload["prompt"], time.perf_counter() - t0

    def complete(self, prompt, grammar, n_predict=24, timeout=300):
        """POST /completion with prompt caching on and a grammar over the next value."""
        body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0,
                "cache_prompt": True, "grammar": grammar}
        req = urllib.request.Request(
            self.base + "/completion",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        dt_s = time.perf_counter() - t0
        timings = payload.get("timings", {})
        self.last_timings = timings
        return payload.get("content") or "", dt_s, timings


def parse_json(text: str):
    """Parse the first JSON object in the reply.

    Free-form generations often add prose before the call. Taking the first complete object
    is the usual practice; the constrained arms never produce prose, so this only affects arm A.
    """
    text = text.strip()
    start = text.find("{")
    if start < 0:
        return None, "no JSON object in reply"
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
        return obj, None
    except json.JSONDecodeError as exc:
        return None, f"json error: {exc.msg}"


# ---------- arms -------------------------------------------------------------

def arm_free(llm, question):
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}]
    total_s, retries, tps = 0.0, 0, None
    content, dt_s, timings = llm.chat(messages, max_tokens=320)
    total_s += dt_s
    tps = timings.get("predicted_per_second", tps)
    obj, err = parse_json(content)
    ok, reason = (False, err) if obj is None else validate(obj)
    if not ok:
        retries = 1
        messages += [{"role": "assistant", "content": content},
                     {"role": "user", "content": f"Invalid: {reason}. Reply with the JSON object only."}]
        content, dt_s, timings = llm.chat(messages, max_tokens=320)
        total_s += dt_s
        tps = timings.get("predicted_per_second", tps)
        obj, err = parse_json(content)
        ok, reason = (False, err) if obj is None else validate(obj)
    return obj if ok else None, total_s, retries, tps, None if ok else reason


def arm_union(llm, question):
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}]
    content, dt_s, timings = llm.chat(messages, schema=union_schema())
    obj, err = parse_json(content)
    ok, reason = (False, err) if obj is None else validate(obj)
    return obj if ok else None, dt_s, 0, timings.get("predicted_per_second"), None if ok else reason


def arm_routed(llm, question):
    family = router.route(question)
    messages = arm_f_messages(question, family)
    content, dt_s, timings = llm.chat(messages, schema=family_schema(family))
    obj, err = parse_json(content)
    ok, reason = (False, err) if obj is None else validate(obj, tool_hint=family)
    return obj if ok else None, dt_s, 0, timings.get("predicted_per_second"), None if ok else reason


def arm_rules(question):
    family = router.route(question)
    args = router.extract(question, family)
    if args is None:
        return None, 0.0, 0, None, "rules could not fill required slots"
    obj = {"tool": family, "arguments": args}
    ok, reason = validate(obj, tool_hint=family)
    return (obj if ok else None), 0.0, 0, None, None if ok else reason


def arm_compact(llm, question):
    """Arm D. Returns (pred, latency_s, retries, tps, error, fallback_reason)."""
    family = router.route(question)
    slots, reason = compact.extract_slots(question, family)
    if slots is None:
        pred, latency, retries, tps, error = arm_routed(llm, question)
        return pred, latency, retries, tps, error, reason
    messages = [{"role": "system", "content": compact.COMPACT_SYSTEM_PROMPT},
                {"role": "user", "content": compact.user_message(question, family)}]
    content, dt_s, timings = llm.chat(messages, max_tokens=24,
                                      grammar=compact.grammar_for(family))
    tps = timings.get("predicted_per_second")
    values = compact.parse_model_fields(content, family)
    if values is None:
        return None, dt_s, 0, tps, f"unparseable reply {content!r}", None
    obj = compact.assemble(family, slots, values)
    ok, why = validate(obj, tool_hint=family)
    return (obj if ok else None), dt_s, 0, tps, None if ok else why, None


def arm_scaffold(llm, question):
    """Arm E. Returns (pred, latency_s, error, fallback_reason). Sets llm.last_timings to the
    sum over this question's /completion calls (prompt_n, predicted_n, prompt_ms, predicted_ms)."""
    family = router.route(question)
    slots, reason = compact.extract_slots(question, family)
    if slots is None:
        pred, latency, retries, tps, error = arm_routed(llm, question)
        return pred, latency, error, reason
    messages = arm_f_messages(question, family)
    prompt, latency = llm.apply_template(messages)
    if llm.bos_text and prompt.startswith(llm.bos_text):
        prompt = prompt[len(llm.bos_text):]  # /completion adds BOS itself for string prompts
    heads, grammars, tail = compact.scaffold(family, slots)
    totals = {"prompt_n": 0, "prompt_ms": 0.0, "predicted_n": 0, "predicted_ms": 0.0, "calls": 0}
    text, body = prompt, ""
    for head, grammar in zip(heads, grammars):
        text += head
        body += head
        out, dt_s, t = llm.complete(text, grammar)
        latency += dt_s
        totals["calls"] += 1
        for k in ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms"):
            totals[k] += t.get(k) or 0
        if not re.fullmatch(r' "[^"]+"', out):
            llm.last_timings = totals
            return None, latency, f"bad scaffold value {out!r}", None
        text += out
        body += out
    body += tail
    llm.last_timings = totals
    try:
        obj = json.loads(body)
    except json.JSONDecodeError as exc:
        return None, latency, f"json error: {exc.msg}", None
    ok, why = validate(obj, tool_hint=family)
    return (obj if ok else None), latency, None if ok else why, None


def arm_scaffold_f(llm, question):
    """Arm F: arm E, except signal_before_event is one /completion call (see compact.scaffold_f).
    Returns (pred, latency_s, error, fallback_reason). Sets llm.last_timings like arm E."""
    family = router.route(question)
    slots, reason = compact.extract_slots(question, family)
    if slots is None:
        pred, latency, retries, tps, error = arm_routed(llm, question)
        return pred, latency, error, reason
    messages = arm_f_messages(question, family)
    prompt, latency = llm.apply_template(messages)
    if llm.bos_text and prompt.startswith(llm.bos_text):
        prompt = prompt[len(llm.bos_text):]  # /completion adds BOS itself for string prompts
    heads, grammars, tail = compact.scaffold_f(family, slots)
    pair = family == "signal_before_event"
    n_predict = 40 if pair else 24  # the pair value is ~25 tokens, the grammar stops it earlier
    pattern = compact.F_PAIR_PATTERN if pair else r' "[^"]+"'
    totals = {"prompt_n": 0, "prompt_ms": 0.0, "predicted_n": 0, "predicted_ms": 0.0, "calls": 0}
    text, body = prompt, ""
    for head, grammar in zip(heads, grammars):
        text += head
        body += head
        out, dt_s, t = llm.complete(text, grammar, n_predict=n_predict)
        latency += dt_s
        totals["calls"] += 1
        for k in ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms"):
            totals[k] += t.get(k) or 0
        if not re.fullmatch(pattern, out):
            llm.last_timings = totals
            return None, latency, f"bad scaffold value {out!r}", None
        text += out
        body += out
    body += tail
    llm.last_timings = totals
    try:
        obj = json.loads(body)
    except json.JSONDecodeError as exc:
        return None, latency, f"json error: {exc.msg}", None
    ok, why = validate(obj, tool_hint=family)
    return (obj if ok else None), latency, None if ok else why, None


ARMS = {"A": "free", "B": "union", "C": "routed", "R": "rules", "D": "compact", "E": "scaffold",
        "F": "scaffold_f"}


def canon(value):
    return json.loads(json.dumps(value, sort_keys=True))


def score(conn, query, pred):
    gold = query["gold"]
    rec = {"valid": pred is not None, "tool_ok": False, "args_ok": False, "answer_ok": False}
    if pred is None:
        return rec
    rec["tool_ok"] = pred["tool"] == gold["tool"]
    rec["args_ok"] = canon(pred["arguments"]) == canon(gold["arguments"])
    try:
        result = run_tool(conn, pred["tool"], pred["arguments"])
        rec["answer_ok"] = canon(result) == canon(query["gold_result"])
    except (ToolError, sqlite3.Error, TypeError):
        rec["answer_ok"] = False
    return rec


# ---------- server & sampling ------------------------------------------------

class Sampler(threading.Thread):
    def __init__(self, pid: int, gpu: bool):
        super().__init__(daemon=True)
        self.pid, self.gpu = pid, gpu
        self.peak_rss_mb = 0.0
        self.peak_gpu_mib = 0.0
        self.stop_flag = threading.Event()

    def run(self):
        while not self.stop_flag.is_set():
            try:
                with open(f"/proc/{self.pid}/status") as fh:
                    for line in fh:
                        if line.startswith("VmRSS:"):
                            self.peak_rss_mb = max(self.peak_rss_mb, int(line.split()[1]) / 1024)
            except OSError:
                pass
            if self.gpu:
                try:
                    out = subprocess.run(
                        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=5).stdout.strip()
                    self.peak_gpu_mib = max(self.peak_gpu_mib, float(out.splitlines()[0]))
                except (subprocess.SubprocessError, ValueError, IndexError, FileNotFoundError):
                    pass
            self.stop_flag.wait(1.0)


def ld_library_path(binary: str) -> str:
    """Directories needed by llama-server: its own folder plus sibling CUDA runtime folders.

    The release tarballs ship libcudart/libcublas in a separate `cudart-*` folder that is
    not on the default loader path, so without this the CUDA backend silently fails to load.
    """
    real = os.path.dirname(os.path.realpath(binary))
    parent = os.path.dirname(real)
    bin_root = os.path.dirname(parent)
    dirs = [real] + sorted(glob.glob(os.path.join(parent, "cudart-*"))) + \
        sorted(glob.glob(os.path.join(bin_root, "*", "cudart-*")))
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    return ":".join([d for d in dirs if os.path.isdir(d)] + ([existing] if existing else []))


def start_server(binary, model, port, ngl, threads, ctx, log_path, batch_threads=None,
                 no_mmap=False):
    cmd = [binary, "-m", model, "--host", "127.0.0.1", "--port", str(port),
           "-c", str(ctx), "-ngl", str(ngl), "-t", str(threads), "--jinja", "-np", "1"]
    if batch_threads is not None:
        cmd += ["-tb", str(batch_threads)]
    if no_mmap:
        cmd += ["--load-mode", "none"]
    log = open(log_path, "w")
    env = dict(os.environ, LD_LIBRARY_PATH=ld_library_path(binary))
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 600
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"llama-server exited early (code {proc.returncode}); see {log_path}")
        try:
            with urllib.request.urlopen(base + "/health", timeout=3) as resp:
                if resp.status == 200:
                    return proc, base
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(1)
    proc.kill()
    raise SystemExit("llama-server did not become healthy within 600 s")


def stop_server(proc):
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()


# ---------- driver -----------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--config", required=True, help="gpu or cpu2 (for the record)")
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--batch-threads", type=int, default=None,
                    help="Prompt-processing threads; omit to retain runtime default")
    ap.add_argument("--no-mmap", action="store_true",
                    help="Copy weights into process memory for cgroup accounting")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--arms", default="A,B,C,R")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--db", default="data/vehicle.sqlite")
    ap.add_argument("--queries", default="data/queries.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--logdir", default="results/logs")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    os.makedirs(args.logdir, exist_ok=True)
    conn = sqlite3.connect(args.db)
    with open(args.queries, encoding="utf-8") as fh:
        queries = [json.loads(line) for line in fh]
    if args.limit:
        queries = queries[: args.limit]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    gpu = args.ngl > 0

    needs_llm = any(a in ("A", "B", "C", "D", "E", "F") for a in arms)
    proc = sampler = None
    llm = None
    load_s = None
    if needs_llm:
        log_path = os.path.join(args.logdir, f"{args.label}__{args.config}.server.log")
        t0 = time.perf_counter()
        proc, base = start_server(args.binary, args.model, args.port, args.ngl,
                                  args.threads, args.ctx, log_path, args.batch_threads,
                                  args.no_mmap)
        load_s = round(time.perf_counter() - t0, 1)
        sampler = Sampler(proc.pid, gpu)
        sampler.start()
        llm = LLM(base, args.label)
        llm.bos_text = os.environ.get("BOS_TEXT") or None

    # Keep completed records if the server fails partway through an evaluation.
    # Only a successful full run receives the final _summary marker.
    output = open(args.out, "w", encoding="utf-8")
    try:
        for arm in arms:
            for q in queries:
                t_arm = time.perf_counter()
                pred, latency, retries, tps, error = None, 0.0, 0, None, None
                fallback = None
                if arm == "A":
                    pred, latency, retries, tps, error = arm_free(llm, q["question"])
                elif arm == "B":
                    pred, latency, retries, tps, error = arm_union(llm, q["question"])
                elif arm == "C":
                    pred, latency, retries, tps, error = arm_routed(llm, q["question"])
                elif arm == "D":
                    pred, latency, retries, tps, error, fallback = arm_compact(llm, q["question"])
                elif arm == "E":
                    pred, latency, error, fallback = arm_scaffold(llm, q["question"])
                    retries = 0
                    tps = None
                elif arm == "F":
                    pred, latency, error, fallback = arm_scaffold_f(llm, q["question"])
                    retries = 0
                    tps = None
                elif arm == "R":
                    pred, latency, retries, tps, error = arm_rules(q["question"])
                else:
                    raise SystemExit(f"unknown arm {arm}")
                wall = time.perf_counter() - t_arm
                srv = llm.last_timings if llm is not None and arm != "R" else {}
                rec = {
                    "label": args.label, "config": args.config, "arm": arm,
                    "id": q["id"], "family": q["family"], "question": q["question"],
                    "pred": pred, "gold": q["gold"]["arguments"],
                    "latency_s": round(latency if arm in ("A", "B", "C", "D", "E", "F") else wall, 4),
                    "wall_s": round(wall, 4),
                    "retries": retries, "decode_tps": tps, "error": error,
                    "fallback": fallback,
                    "timings": {k: srv.get(k) for k in
                                ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms")},
                }
                rec.update(score(conn, q, pred))
                output.write(json.dumps(rec, ensure_ascii=False) + "\n")
                output.flush()
                print(json.dumps({k: rec[k] for k in ("label", "arm", "id", "valid",
                                                      "answer_ok", "latency_s")}), flush=True)
    finally:
        if sampler is not None:
            sampler.stop_flag.set()
            sampler.join(timeout=5)
        if proc is not None:
            stop_server(proc)
        output.close()

    summary = {"label": args.label, "config": args.config, "gpu": gpu, "threads": args.threads,
               "ngl": args.ngl, "load_s": load_s,
               "peak_rss_mb": round(sampler.peak_rss_mb, 1) if sampler else None,
               "peak_gpu_mib": round(sampler.peak_gpu_mib, 1) if sampler and gpu else None,
               "n_queries": len(queries), "arms": arms}
    with open(args.out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"_summary": summary}) + "\n")
    print(json.dumps({"_summary": summary}), flush=True)


if __name__ == "__main__":
    main()
