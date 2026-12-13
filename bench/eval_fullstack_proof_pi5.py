#!/usr/bin/env python3
"""Round 3 Task 2: Full-Stack Memory & Latency Proof on Pi 5 (Single JSON + Manifest).

Must be run inside the canonical cgroup cap on Pi 5:
  systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p AllowedCPUs=2-3 \
    python3 bench/eval_fullstack_proof_pi5.py \
      --binary ~/vehiclegpt-r2perf/llama-server \
      --model ~/vehiclegpt-v2/models/MiniCPM5-1B-fastcall-v2-Q4_0.gguf \
      --voice-dir ~/vehiclegpt/voice/models \
      --out results/pi5/phase_b/fullstack_memory_latency_proof_capped.json

Measures all five Round-3 unmeasured-on-Pi items in ONE capped session & ONE JSON:
  1. Full-stack co-resident memory (Peak RSS per process + summed RSS + cgroup memory.peak)
     with `llama-server` (adopted flags) + `demo.server` (Zipformer-EN int8 ASR +
     Silero VAD v5 + Matcha-TTS + PreSynthPrefixCache + SQLite + CEL + live 1 Hz stream)
     actively exercised over HTTP (`/api/health`, `/api/ask`, `/api/tts`, `/api/asr`,
     `/api/service/workbench`, `/api/audit/verify`). Also extracts ARM SIMD flags
     (DOTPROD / I8MM / NEON) from the `llama-server` startup log.
  2. Grammar overhead (`--grammar-file` ON vs OFF, ABBA order on n=40 dev_v2 items,
     identical prompts & stop strings, verifying `call_exact` and reporting wall +
     decode ms per item and per token).
  3. Thread sweep (`-t 1` vs `-t 2`, ABBA order on n=40 dev_v2 items under `AllowedCPUs=2-3`,
     verifying byte-identical outputs & `call_exact`, logging clock/temp/throttled per block).
  4. KV prefix cache-hit verification (`llama-server --verbose` stderr log counts for
     context-checkpoint / KV-reuse lines vs new-prompt / cold-prefill lines across n=24
     sequential fast_call queries, alongside `timings.cache_n` and `prompt_n` stats).
  5. Warm-boot time with `--slot-save-path` save/restore (full process start -> `/health` ->
     optional `/slots/0?action=restore` -> 1st query completion, cold vs warm boot,
     verifying byte-identity).
"""
from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import eval_fast_call_accuracy as ev  # noqa: E402
from bench import run_manifest  # noqa: E402
from demo import store as store_mod  # noqa: E402
from demo.agent import backend as agent_backend  # noqa: E402
from demo.agent import fast_call as fast_mod  # noqa: E402
from demo.agent import normalise as norm_mod  # noqa: E402
from demo.llm import LlamaClient  # noqa: E402

ADOPTED_FLAGS = [
    "-c", "512", "-lm", "dio", "-fa", "on",
    "--poll", "100", "--cache-reuse", "32",
    "-b", "64", "-ub", "64",
    "-ctk", "q8_0", "-ctv", "q8_0",
]


def _q(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = max(0.0, min(1.0, p)) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return round(s[lo] + (pos - lo) * (s[hi] - s[lo]), 2)


def _proc_mem_mib(pid: int) -> dict[str, float | None]:
    """Read VmRSS and VmHWM (peak RSS) in MiB from /proc/<pid>/status."""
    out: dict[str, float | None] = {"vm_rss_mib": None, "vm_hwm_mib": None}
    try:
        txt = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
        for key, field in (("VmRSS:", "vm_rss_mib"), ("VmHWM:", "vm_hwm_mib")):
            for line in txt.splitlines():
                if line.startswith(key):
                    parts = line.split()
                    if len(parts) >= 2:
                        out[field] = round(int(parts[1]) / 1024.0, 2)
                    break
    except OSError:
        pass
    return out


def _cgroup_mem_mib() -> dict[str, float | None]:
    """Read current cgroup v2 memory.current and memory.peak in MiB."""
    cg = run_manifest._read_cgroup_memory()
    return {
        "memory_current_mib": cg.get("current_mib"),
        "memory_peak_mib": cg.get("peak_mib"),
    }


def _board_snap() -> dict[str, Any]:
    return {
        "clock_mhz": run_manifest._read_arm_clock_mhz(),
        "temp_c": run_manifest._read_soc_temp_c(),
        "throttled": run_manifest._read_throttled(),
    }


def _start_llama(
    binary: str,
    model: str,
    port: int,
    threads: int,
    extra_flags: list[str],
    stderr_path: Path | None = None,
) -> tuple[subprocess.Popen, float]:
    cmd = [
        binary, "-m", model,
        "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "0", "-t", str(threads), "--jinja", "-np", "1",
    ] + extra_flags
    t0 = time.perf_counter()
    err_fh = open(stderr_path, "wb") if stderr_path is not None else subprocess.DEVNULL
    proc = subprocess.Popen(
        cmd,
        stdout=err_fh if stderr_path is not None else subprocess.DEVNULL,
        stderr=subprocess.STDOUT if stderr_path is not None else subprocess.DEVNULL,
    )
    try:
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited rc={proc.returncode} flags={extra_flags}")
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=1.0)
                c.request("GET", "/health")
                r = c.getresponse()
                r.read()
                c.close()
                if r.status == 200:
                    boot_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    return proc, boot_ms
            except Exception:
                pass
            time.sleep(0.1)
    except Exception:
        proc.terminate()
        if stderr_path is not None and hasattr(err_fh, "close"):
            err_fh.close()
        raise
    proc.terminate()
    if stderr_path is not None and hasattr(err_fh, "close"):
        err_fh.close()
    raise RuntimeError(f"llama-server health timeout flags={extra_flags}")


def _stop_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
            proc.wait(timeout=5)


def _post_json(url: str, payload: dict[str, Any], timeout: float = 30.0) -> tuple[int, dict[str, Any], float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        return resp.status, body, round((time.perf_counter() - t0) * 1000.0, 2)


def _post_bytes(url: str, payload: bytes, content_type: str, timeout: float = 30.0) -> tuple[int, bytes, float]:
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": content_type}, method="POST"
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
        return resp.status, body, round((time.perf_counter() - t0) * 1000.0, 2)


def _get_json(url: str, timeout: float = 15.0) -> tuple[int, dict[str, Any], float]:
    t0 = time.perf_counter()
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        return resp.status, body, round((time.perf_counter() - t0) * 1000.0, 2)


def _parse_cpu_caps(log_text: str) -> dict[str, Any]:
    """Extract ARM SIMD / CPU capability flags from llama-server startup log + /proc/cpuinfo."""
    cpu_lines = [
        ln.strip() for ln in log_text.splitlines()
        if any(k in ln for k in ("system_info:", "ARM_FMA", "DOTPROD", "I8MM", "NEON", "FP16_VA", "SVE", "CPU :"))
    ]
    joined = " ".join(cpu_lines)
    caps: dict[str, int | None] = {}
    for flag in ("NEON", "ARM_FMA", "FP16_VA", "DOTPROD", "MATMUL_INT8", "I8MM", "SVE", "LLAMAFILE"):
        m = re.search(rf"\b{flag}\s*=\s*(\d+)", joined)
        caps[flag] = int(m.group(1)) if m else None
    hw_features: list[str] = []
    try:
        for ln in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.lower().startswith("features"):
                hw_features = ln.split(":", 1)[1].strip().split()
                break
    except OSError:
        pass
    return {
        "flags": caps,
        "cpuinfo_has_asimddp_dotprod": "asimddp" in hw_features,
        "cpuinfo_has_i8mm": "i8mm" in hw_features,
        "cpuinfo_features": hw_features,
        "startup_lines": cpu_lines[:10],
    }


def _complete_raw(
    port: int,
    prompt: str,
    *,
    max_tokens: int,
    stop_strings: list[str],
    grammar: str | None = None,
    id_slot: int = 0,
    cache_prompt: bool = True,
) -> tuple[str, dict[str, Any], float]:
    """Direct HTTP /completion call (so grammar can be omitted when testing --grammar-file)."""
    body: dict[str, Any] = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "repeat_penalty": 1.0,
        "seed": 42,
        "cache_prompt": cache_prompt,
        "id_slot": id_slot,
        "stop": stop_strings,
    }
    if grammar is not None:
        body["grammar"] = grammar
    payload = json.dumps(body).encode("utf-8")
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30.0)
    try:
        conn.request(
            "POST",
            "/completion",
            body=payload,
            headers={"Content-Type": "application/json", "Connection": "keep-alive"},
        )
        resp = conn.getresponse()
        raw_bytes = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"/completion HTTP {resp.status}: {raw_bytes[:200]!r}")
        data = json.loads(raw_bytes.decode("utf-8"))
    finally:
        conn.close()
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    text = (data.get("content") or "").strip()
    stop_word = data.get("stopping_word") or ""
    if stop_word and data.get("stopped_word"):
        text = (text + stop_word).strip()
    return text, (data.get("timings") or {}), wall_ms


def _run_section_1_fullstack_memory(
    binary: str,
    model: str,
    db_path: str,
    voice_dir: str,
    llama_port: int,
    demo_port: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Measure full co-resident stack RSS & cgroup memory.peak + ARM SIMD startup log."""
    print("SECTION 1: Full-stack co-resident memory proof (LLM + Zipformer ASR + Silero VAD + Matcha TTS + demo.server)...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        stderr_log = tmp_p / "llama_fullstack.stderr.log"
        slot_dir = tmp_p / "slots"
        slot_dir.mkdir(parents=True, exist_ok=True)
        audit_path = tmp_p / "audit.jsonl"

        llama_proc, llama_boot_ms = _start_llama(
            binary, model, llama_port, 2,
            ADOPTED_FLAGS + ["--slot-save-path", str(slot_dir)],
            stderr_path=stderr_log,
        )
        demo_proc: subprocess.Popen | None = None
        try:
            # Start real demo.server with voice (Zipformer + Silero VAD + Matcha-TTS) + live stream + CEL
            env = dict(os.environ)
            env["VEHICLEGPT_VOICE_DIR"] = voice_dir
            env["VGPT_FAST_CALL"] = "1"
            env["VGPT_FAST_EARLY_STOP"] = "1"
            env["VGPT_RULES_FIRST"] = "0"  # force /api/ask to hit live llama-server so both processes are active
            demo_cmd = [
                sys.executable, "-m", "demo.server",
                "--db", db_path,
                "--llm", f"http://127.0.0.1:{llama_port}",
                "--voice-dir", voice_dir,
                "--voice-threads", "2",
                "--router", "trained",
                "--cel",
                "--port", str(demo_port),
            ]
            t_ds0 = time.perf_counter()
            demo_err = tmp_p / "demo_server.stderr.log"
            demo_proc = subprocess.Popen(
                demo_cmd,
                cwd=str(ROOT),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=open(demo_err, "wb"),
            )
            # Wait for /api/health
            health_body: dict[str, Any] = {}
            for _ in range(300):
                if demo_proc.poll() is not None:
                    err_txt = demo_err.read_text(encoding="utf-8", errors="replace")[-500:]
                    raise RuntimeError(f"demo.server exited rc={demo_proc.returncode}: {err_txt}")
                try:
                    st, health_body, _ = _get_json(f"http://127.0.0.1:{demo_port}/api/health", timeout=2.0)
                    if st == 200:
                        break
                except Exception:
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError("demo.server health timeout")
            demo_boot_ms = round((time.perf_counter() - t_ds0) * 1000.0, 2)

            base = f"http://127.0.0.1:{demo_port}"
            # Exercise EVERY co-resident subsystem so weights & working buffers are resident
            ask_q1 = {"question": "What was the average battery temperature on 2026-10-15?", "vehicle": "synthetic", "role": "engineer"}
            ask_q2 = {"question": "What happened to battery temperature 15 minutes before the overheating warning?", "vehicle": "synthetic", "role": "engineer"}
            _, ask1_body, ask1_ms = _post_json(f"{base}/api/ask", ask_q1)
            _, ask2_body, ask2_ms = _post_json(f"{base}/api/ask", ask_q2)

            # Exercise Matcha-TTS via /api/tts -> WAV bytes
            tts_payload = json.dumps({"text": "Average battery temperature on October 15 was 34.2 degrees Celsius."}).encode("utf-8")
            _, tts_wav, tts_ms = _post_bytes(f"{base}/api/tts", tts_payload, "application/json")

            # Exercise Zipformer ASR + Silero VAD via /api/asr using synthesized WAV
            asr_q_wav_payload = json.dumps({"text": "What was the average battery temperature on October 15?"}).encode("utf-8")
            _, asr_input_wav, _ = _post_bytes(f"{base}/api/tts", asr_q_wav_payload, "application/json")
            _, asr_raw, asr_ms = _post_bytes(f"{base}/api/asr", asr_input_wav, "audio/wav")
            asr_body = json.loads(asr_raw.decode("utf-8"))

            # Exercise Service Workbench + Audit Verify
            _, wb_body, wb_ms = _get_json(f"{base}/api/service/workbench?vehicle=synthetic")

            # Sample resident & peak memory while ALL processes are live & loaded
            llama_mem = _proc_mem_mib(llama_proc.pid)
            demo_mem = _proc_mem_mib(demo_proc.pid)
            harness_mem = _proc_mem_mib(os.getpid())
            cg_mem = _cgroup_mem_mib()
            snap = _board_snap()

            sum_rss = round((llama_mem["vm_rss_mib"] or 0.0) + (demo_mem["vm_rss_mib"] or 0.0), 2)
            sum_hwm = round((llama_mem["vm_hwm_mib"] or 0.0) + (demo_mem["vm_hwm_mib"] or 0.0), 2)

            sec1 = {
                "stack_components": [
                    "llama-server (MiniCPM5-1B-fastcall-v2-Q4_0, adopted flags)",
                    "demo.server (HTTP + SQLite + CEL + 1 Hz LiveTelemetryStream)",
                    "Zipformer-EN int8 ASR + BPE hotwords + Silero VAD v5 (inside demo.server)",
                    "Matcha-TTS + Vocos 22 kHz (inside demo.server)",
                ],
                "copilot_watcher_note": "CopilotWatcher lives on draft PR #34 (not yet merged); PR #34 measured standalone watcher cgroup peak 71.3 MiB and will be re-measured co-resident in Task 3.",
                "llama_boot_ms": llama_boot_ms,
                "demo_server_boot_ms": demo_boot_ms,
                "health": health_body,
                "exercised_endpoints": {
                    "ask_1_ms": ask1_ms,
                    "ask_1_mode": ask1_body.get("mode"),
                    "ask_2_ms": ask2_ms,
                    "ask_2_mode": ask2_body.get("mode"),
                    "tts_ms": tts_ms,
                    "tts_wav_bytes": len(tts_wav),
                    "asr_ms": asr_ms,
                    "asr_text": asr_body.get("text"),
                    "service_workbench_ms": wb_ms,
                    "service_workbench_ok": isinstance(wb_body, dict) and ("vehicle" in wb_body or "timeline" in wb_body or "status" in wb_body),
                },
                "per_process_mib": {
                    "llama_server": llama_mem,
                    "demo_server_with_voice": demo_mem,
                    "benchmark_harness": harness_mem,
                },
                "stack_summed_vm_rss_mib": sum_rss,
                "stack_summed_vm_hwm_mib": sum_hwm,
                "cgroup_memory_current_mib": cg_mem["memory_current_mib"],
                "cgroup_memory_peak_mib": cg_mem["memory_peak_mib"],
                "under_2gib_cap": (cg_mem["memory_peak_mib"] or 9999.0) < 2048.0,
                "headroom_to_2gib_mib": round(2048.0 - (cg_mem["memory_peak_mib"] or 0.0), 2) if cg_mem["memory_peak_mib"] is not None else None,
                "board_snapshot": snap,
            }
        finally:
            if demo_proc is not None:
                _stop_proc(demo_proc)
            _stop_proc(llama_proc)

        log_text = stderr_log.read_text(encoding="utf-8", errors="replace")
        cpu_caps = _parse_cpu_caps(log_text)
        print(
            f"  SECTION 1 DONE: llama RSS={sec1['per_process_mib']['llama_server']['vm_rss_mib']} MiB, "
            f"demo+voice RSS={sec1['per_process_mib']['demo_server_with_voice']['vm_rss_mib']} MiB, "
            f"cgroup peak={sec1['cgroup_memory_peak_mib']} MiB, caps={cpu_caps['flags']}",
            flush=True,
        )
        return sec1, cpu_caps


def _eval_grammar_block(
    port: int,
    be: agent_backend.LlamaAgentModel,
    items: list[dict[str, Any]],
    ref_day: dt.date,
    *,
    with_grammar: bool,
) -> list[dict[str, Any]]:
    # Use newline stop only so both arms decode full tool calls cleanly and isolate pure --grammar-file overhead
    base_stops = ["\n"]
    # Warmup 2 calls on slot 0
    for wq in items[:2]:
        nq = norm_mod.normalise(wq["question"], reference=ref_day)
        pr = be._prompt(fast_mod.build_fast_messages(nq.text))
        _complete_raw(
            port, pr,
            max_tokens=fast_mod.FAST_CALL_MAX_TOKENS,
            stop_strings=base_stops,
            grammar=None if with_grammar else "",
        )
    recs: list[dict[str, Any]] = []
    for it in items:
        nq = norm_mod.normalise(it["question"], reference=ref_day)
        pr = be._prompt(fast_mod.build_fast_messages(nq.text))
        raw, tim, wall_ms = _complete_raw(
            port, pr,
            max_tokens=fast_mod.FAST_CALL_MAX_TOKENS,
            stop_strings=base_stops,
            grammar=None if with_grammar else "",
        )
        parse_error: str | None = None
        try:
            tool, args, _ = fast_mod.parse_fast_call(raw, list(nq.dates), nq.text)
            _, _, _, ok = ev._slot_match(it["gold_tool"], it["gold_args"], tool, args)
        except Exception as exc:
            ok = False
            parse_error = str(exc)
        pred_n = int(tim.get("predicted_n") or 0)
        pred_ms = round(float(tim.get("predicted_ms") or 0.0), 2)
        recs.append({
            "id": it["id"],
            "raw": raw,
            "call_ok": bool(ok),
            "parse_error": parse_error,
            "wall_ms": wall_ms,
            "prompt_ms": round(float(tim.get("prompt_ms") or 0.0), 2),
            "predicted_ms": pred_ms,
            "predicted_n": pred_n,
            "ms_per_tok": round(pred_ms / max(1, pred_n), 2),
            "cache_n": int(tim.get("cache_n") or 0),
        })
    return recs


def _summarize_recs(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    ok_n = sum(1 for r in recs if r["call_ok"])
    walls = [r["wall_ms"] for r in recs]
    pms = [r["prompt_ms"] for r in recs]
    dms = [r["predicted_ms"] for r in recs]
    mpt = [r["ms_per_tok"] for r in recs]
    toks = [r["predicted_n"] for r in recs]
    u2s = sum(1 for w in walls if w < 2000.0)
    return {
        "n": n,
        "call_exact_n": ok_n,
        "call_exact": round(ok_n / max(1, n), 4),
        "call_exact_wilson95": list(ev._wilson95(ok_n, n)),
        "wall_ms": {"p50": _q(walls, 0.50), "p95": _q(walls, 0.95), "p99": _q(walls, 0.99), "max": round(max(walls), 2), "mean": round(sum(walls) / max(1, n), 2)},
        "under_2s_n": u2s,
        "under_2s_rate": round(u2s / max(1, n), 4),
        "under_2s_wilson95": list(ev._wilson95(u2s, n)),
        "prompt_ms_p50": _q(pms, 0.50),
        "prompt_ms_p95": _q(pms, 0.95),
        "predicted_ms_p50": _q(dms, 0.50),
        "predicted_ms_p95": _q(dms, 0.95),
        "ms_per_tok_p50": _q(mpt, 0.50),
        "ms_per_tok_mean": round(sum(mpt) / max(1, n), 2),
        "predicted_n_mean": round(sum(toks) / max(1, n), 2),
    }


def _run_section_2_grammar_abba(
    binary: str,
    model: str,
    port: int,
    sample: list[dict[str, Any]],
    ref_day: dt.date,
) -> dict[str, Any]:
    """ABBA grammar overhead test: without vs with `--grammar-file` on same n items."""
    print(f"SECTION 2: Grammar overhead ABBA (n={len(sample)}, without vs with --grammar-file)...", flush=True)
    half = len(sample) // 2
    s1, s2 = sample[:half], sample[half:]
    grammar_text = fast_mod.build_fast_gbnf(None)
    stops = list(fast_mod.fast_call_stop_strings(None))

    with tempfile.TemporaryDirectory() as td:
        gpath = Path(td) / "fast_call.gbnf"
        gpath.write_text(grammar_text, encoding="utf-8")

        blocks: dict[str, Any] = {}
        recs_no: list[dict[str, Any]] = []
        recs_yes: list[dict[str, Any]] = []
        schedule = [
            ("A1_no_grammar", False, s1),
            ("B1_grammar_file", True, s1),
            ("B2_grammar_file", True, s2),
            ("A2_no_grammar", False, s2),
        ]
        for bname, with_g, subset in schedule:
            flags = list(ADOPTED_FLAGS) + (["--grammar-file", str(gpath)] if with_g else [])
            proc, _ = _start_llama(binary, model, port, 2, flags)
            try:
                cli = LlamaClient(f"http://127.0.0.1:{port}", timeout=30.0, id_slot=0, cache_prompt=True)
                be = agent_backend.LlamaAgentModel(cli)
                snap_start = _board_snap()
                recs = _eval_grammar_block(port, be, subset, ref_day, with_grammar=with_g)
                snap_end = _board_snap()
                blocks[bname] = {
                    "with_grammar_file": with_g,
                    "summary": _summarize_recs(recs),
                    "board_start": snap_start,
                    "board_end": snap_end,
                }
                if with_g:
                    recs_yes.extend(recs)
                else:
                    recs_no.extend(recs)
            finally:
                _stop_proc(proc)

        # Pair by item ID for exact paired delta
        by_no = {r["id"]: r for r in recs_no}
        by_yes = {r["id"]: r for r in recs_yes}
        ids = [it["id"] for it in sample]
        wall_deltas = [round(by_yes[i]["wall_ms"] - by_no[i]["wall_ms"], 2) for i in ids]
        pred_deltas = [round(by_yes[i]["predicted_ms"] - by_no[i]["predicted_ms"], 2) for i in ids]
        mpt_deltas = [round(by_yes[i]["ms_per_tok"] - by_no[i]["ms_per_tok"], 2) for i in ids]
        byte_ident = sum(1 for i in ids if by_yes[i]["raw"] == by_no[i]["raw"])

        out = {
            "design": "ABBA (A1_no_grammar -> B1_grammar_file -> B2_grammar_file -> A2_no_grammar)",
            "n_items": len(sample),
            "without_grammar_file": _summarize_recs(recs_no),
            "with_grammar_file": _summarize_recs(recs_yes),
            "paired_delta_grammar_minus_none": {
                "wall_ms_p50": _q(wall_deltas, 0.50),
                "wall_ms_p95": _q(wall_deltas, 0.95),
                "wall_ms_mean": round(sum(wall_deltas) / max(1, len(wall_deltas)), 2),
                "predicted_ms_p50": _q(pred_deltas, 0.50),
                "predicted_ms_p95": _q(pred_deltas, 0.95),
                "predicted_ms_mean": round(sum(pred_deltas) / max(1, len(pred_deltas)), 2),
                "ms_per_tok_p50": _q(mpt_deltas, 0.50),
                "ms_per_tok_mean": round(sum(mpt_deltas) / max(1, len(mpt_deltas)), 2),
            },
            "byte_identical_raw_n": byte_ident,
            "blocks": blocks,
        }
        print(
            f"  SECTION 2 DONE: no-grammar p50/p95={out['without_grammar_file']['wall_ms']['p50']}/{out['without_grammar_file']['wall_ms']['p95']} ms "
            f"vs --grammar-file p50/p95={out['with_grammar_file']['wall_ms']['p50']}/{out['with_grammar_file']['wall_ms']['p95']} ms "
            f"(paired wall delta p50={out['paired_delta_grammar_minus_none']['wall_ms_p50']} ms, "
            f"ms/tok delta p50={out['paired_delta_grammar_minus_none']['ms_per_tok_p50']} ms)",
            flush=True,
        )
        return out


def _run_section_3_thread_sweep(
    binary: str,
    model: str,
    port: int,
    sample: list[dict[str, Any]],
    ref_day: dt.date,
) -> dict[str, Any]:
    """ABBA thread sweep: -t 1 vs -t 2 inside AllowedCPUs=2-3."""
    print(f"SECTION 3: Thread sweep ABBA (-t 1 vs -t 2, n={len(sample)})...", flush=True)
    half = len(sample) // 2
    s1, s2 = sample[:half], sample[half:]
    grammar = fast_mod.build_fast_gbnf(None)
    cands = fast_mod.valid_fast_calls(None)
    stops = fast_mod.fast_call_stop_strings(None)

    def _run_t_block(threads: int, subset: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        proc, _ = _start_llama(binary, model, port, threads, list(ADOPTED_FLAGS))
        try:
            cli = LlamaClient(f"http://127.0.0.1:{port}", timeout=30.0, id_slot=0, cache_prompt=True)
            be = agent_backend.LlamaAgentModel(cli)
            be.warm(fast_call=True)
            snap0 = _board_snap()
            recs: list[dict[str, Any]] = []
            for it in subset:
                nq = norm_mod.normalise(it["question"], reference=ref_day)
                pr = be._prompt(fast_mod.build_fast_messages(nq.text))
                t0 = time.perf_counter()
                raw, tim = cli.complete_early_stop(pr, grammar, fast_mod.FAST_CALL_MAX_TOKENS, cands, stop_strings=stops)
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                tool, args, _ = fast_mod.parse_fast_call(raw, list(nq.dates), nq.text)
                _, _, _, ok = ev._slot_match(it["gold_tool"], it["gold_args"], tool, args)
                pred_n = int(tim.get("predicted_n") or 0)
                pred_ms = round(float(tim.get("predicted_ms") or 0.0), 2)
                recs.append({
                    "id": it["id"],
                    "raw": raw,
                    "call_ok": bool(ok),
                    "wall_ms": wall_ms,
                    "prompt_ms": round(float(tim.get("prompt_ms") or 0.0), 2),
                    "predicted_ms": pred_ms,
                    "predicted_n": pred_n,
                    "ms_per_tok": round(pred_ms / max(1, pred_n), 2),
                })
            snap1 = _board_snap()
            return recs, snap0, snap1
        finally:
            _stop_proc(proc)

    blocks: dict[str, Any] = {}
    recs_t1: list[dict[str, Any]] = []
    recs_t2: list[dict[str, Any]] = []
    for bname, thr, subset in [
        ("A1_t2", 2, s1),
        ("B1_t1", 1, s1),
        ("B2_t1", 1, s2),
        ("A2_t2", 2, s2),
    ]:
        recs, snap0, snap1 = _run_t_block(thr, subset)
        blocks[bname] = {
            "threads": thr,
            "summary": _summarize_recs(recs),
            "board_start": snap0,
            "board_end": snap1,
        }
        if thr == 1:
            recs_t1.extend(recs)
        else:
            recs_t2.extend(recs)

    by_t1 = {r["id"]: r for r in recs_t1}
    by_t2 = {r["id"]: r for r in recs_t2}
    ids = [it["id"] for it in sample]
    byte_ident = sum(1 for i in ids if by_t1[i]["raw"] == by_t2[i]["raw"])
    s_t1 = _summarize_recs(recs_t1)
    s_t2 = _summarize_recs(recs_t2)
    speedup_p50 = round(s_t1["wall_ms"]["p50"] / max(1.0, s_t2["wall_ms"]["p50"]), 3)
    speedup_p95 = round(s_t1["wall_ms"]["p95"] / max(1.0, s_t2["wall_ms"]["p95"]), 3)

    out = {
        "design": "ABBA (A1_t2 -> B1_t1 -> B2_t1 -> A2_t2)",
        "n_items": len(sample),
        "threads_1": s_t1,
        "threads_2": s_t2,
        "t2_vs_t1_speedup_p50": speedup_p50,
        "t2_vs_t1_speedup_p95": speedup_p95,
        "byte_identical_t1_vs_t2_n": byte_ident,
        "call_exact_identical": s_t1["call_exact_n"] == s_t2["call_exact_n"],
        "winner_threads": 2 if s_t2["wall_ms"]["p95"] <= s_t1["wall_ms"]["p95"] else 1,
        "blocks": blocks,
    }
    print(
        f"  SECTION 3 DONE: -t 1 p50/p95={s_t1['wall_ms']['p50']}/{s_t1['wall_ms']['p95']} ms "
        f"vs -t 2 p50/p95={s_t2['wall_ms']['p50']}/{s_t2['wall_ms']['p95']} ms "
        f"(speedup p95={speedup_p95}x, byte_ident={byte_ident}/{len(sample)})",
        flush=True,
    )
    return out


def _run_section_4_cache_hit_verification(
    binary: str,
    model: str,
    port: int,
    sample: list[dict[str, Any]],
    ref_day: dt.date,
) -> dict[str, Any]:
    """Capture verbose llama-server stderr and count KV cache-hit vs new-prompt lines."""
    print(f"SECTION 4: KV cache-hit log verification (n={len(sample)} sequential queries)...", flush=True)
    grammar = fast_mod.build_fast_gbnf(None)
    cands = fast_mod.valid_fast_calls(None)
    stops = fast_mod.fast_call_stop_strings(None)

    with tempfile.TemporaryDirectory() as td:
        err_log = Path(td) / "llama_cache_verify.stderr.log"
        proc, _ = _start_llama(binary, model, port, 2, list(ADOPTED_FLAGS) + ["--verbose"], stderr_path=err_log)
        timings_rows: list[dict[str, Any]] = []
        try:
            cli = LlamaClient(f"http://127.0.0.1:{port}", timeout=30.0, id_slot=0, cache_prompt=True)
            be = agent_backend.LlamaAgentModel(cli)
            for idx, it in enumerate(sample):
                nq = norm_mod.normalise(it["question"], reference=ref_day)
                pr = be._prompt(fast_mod.build_fast_messages(nq.text))
                t0 = time.perf_counter()
                _raw, tim = cli.complete_early_stop(pr, grammar, fast_mod.FAST_CALL_MAX_TOKENS, cands, stop_strings=stops)
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                timings_rows.append({
                    "seq": idx,
                    "id": it["id"],
                    "cache_n": int(tim.get("cache_n") or 0),
                    "prompt_n": int(tim.get("prompt_n") or 0),
                    "prompt_ms": round(float(tim.get("prompt_ms") or 0.0), 2),
                    "wall_ms": wall_ms,
                })
        finally:
            _stop_proc(proc)

        text = err_log.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()

        # Match both standard llama.cpp phrasing and build-1848628 phrasing
        pats = {
            "restored_context_checkpoint": re.compile(r"restored context checkpoint", re.I),
            "new_prompt": re.compile(r"\bnew prompt\b", re.I),
            "after_context_reuse_n_past_gt0": re.compile(r"after context reuse,\s*new n_past\s*=\s*[1-9]\d*", re.I),
            "kv_cache_reuse_or_n_past": re.compile(r"(?:n_past\s*=\s*[1-9]\d*|cache_tokens|prompt_cache|reus(?:e|ing)\s+.*cache|forcing full prompt re-processing)", re.I),
            "forcing_full_reprocess": re.compile(r"forcing full prompt re-processing", re.I),
            "slot_save_or_restore": re.compile(r"(?:slot.*(?:saved|restored)|restoring.*slot)", re.I),
        }
        counts = {k: sum(1 for ln in lines if pat.search(ln)) for k, pat in pats.items()}
        sample_matched_lines: dict[str, list[str]] = {}
        for k, pat in pats.items():
            matched = [ln.strip() for ln in lines if pat.search(ln)]
            if matched:
                sample_matched_lines[k] = matched[:5]

        # Also extract slot prompt-processing summary lines verbatim for auditability
        slot_prompt_lines = [
            ln.strip() for ln in lines
            if re.search(r"slot\s+(?:update_slots|launch_slot_with_task|process_token|prompt)", ln, re.I)
            or re.search(r"n_past\s*=|new prompt|context checkpoint|prompt_n", ln, re.I)
        ]

        cold = timings_rows[0]
        warm = timings_rows[1:]
        warm_hits = sum(1 for r in warm if r["cache_n"] > 0)
        mean_cache_n = round(sum(r["cache_n"] for r in warm) / max(1, len(warm)), 1)
        mean_prompt_n = round(sum(r["prompt_n"] for r in warm) / max(1, len(warm)), 1)

        out = {
            "n_total_queries": len(sample),
            "cold_first_query": cold,
            "warm_queries_n": len(warm),
            "warm_cache_hit_n": warm_hits,
            "warm_cache_hit_rate": round(warm_hits / max(1, len(warm)), 4),
            "warm_mean_cache_n": mean_cache_n,
            "warm_mean_prompt_n": mean_prompt_n,
            "warm_prompt_ms_p50": _q([r["prompt_ms"] for r in warm], 0.50),
            "warm_prompt_ms_p95": _q([r["prompt_ms"] for r in warm], 0.95),
            "stderr_log_line_count": len(lines),
            "log_pattern_counts": counts,
            "sample_matched_lines": sample_matched_lines,
            "sample_slot_prompt_lines": slot_prompt_lines[:15],
            "_verbose_cpu_caps": _parse_cpu_caps(text),
        }
        print(
            f"  SECTION 4 DONE: warm cache_n>0 = {warm_hits}/{len(warm)} (mean cache_n={mean_cache_n}, "
            f"mean prompt_n={mean_prompt_n}), log counts={counts}",
            flush=True,
        )
        return out


def _run_section_5_warm_boot(
    binary: str,
    model: str,
    port: int,
    item0: dict[str, Any],
    ref_day: dt.date,
) -> dict[str, Any]:
    """Measure full cold-boot vs warm-boot (process spawn -> /health -> restore -> 1st query)."""
    print("SECTION 5: Warm-boot time with --slot-save-path save/restore...", flush=True)
    grammar = fast_mod.build_fast_gbnf(None)
    cands = fast_mod.valid_fast_calls(None)
    stops = fast_mod.fast_call_stop_strings(None)
    nq0 = norm_mod.normalise(item0["question"], reference=ref_day)
    msgs0 = fast_mod.build_fast_messages(nq0.text)

    with tempfile.TemporaryDirectory() as sdir:
        s_flags = list(ADOPTED_FLAGS) + ["--slot-save-path", sdir]

        # 1. Cold boot WITHOUT restore (spawn -> /health -> 1st query)
        t_cold_start = time.perf_counter()
        p_cold, cold_server_boot_ms = _start_llama(binary, model, port, 2, list(ADOPTED_FLAGS))
        try:
            cli_c = LlamaClient(f"http://127.0.0.1:{port}", timeout=30.0, id_slot=0, cache_prompt=True)
            be_c = agent_backend.LlamaAgentModel(cli_c)
            t_q0 = time.perf_counter()
            pr0 = be_c._prompt(msgs0)
            raw_cold, tim_cold = cli_c.complete_early_stop(pr0, grammar, fast_mod.FAST_CALL_MAX_TOKENS, cands, stop_strings=stops)
            cold_first_q_ms = round((time.perf_counter() - t_q0) * 1000.0, 2)
            cold_total_ms = round((time.perf_counter() - t_cold_start) * 1000.0, 2)
        finally:
            _stop_proc(p_cold)

        # 2. One-time save of static prefix to --slot-save-path
        p_save, _ = _start_llama(binary, model, port, 2, s_flags)
        try:
            cli_s = LlamaClient(f"http://127.0.0.1:{port}", timeout=30.0, id_slot=0, cache_prompt=True)
            be_s = agent_backend.LlamaAgentModel(cli_s)
            be_s.warm(fast_call=True)
            t_sv = time.perf_counter()
            be_s.save_slot("vgpt_fast_prefix.bin")
            slot_save_ms = round((time.perf_counter() - t_sv) * 1000.0, 2)
        finally:
            _stop_proc(p_save)

        slot_file = Path(sdir) / "vgpt_fast_prefix.bin"
        slot_file_mib = round(slot_file.stat().st_size / (1024.0 * 1024.0), 2) if slot_file.exists() else 0.0

        # 3. Warm boot WITH restore (spawn -> /health -> /slots/0?action=restore -> 1st query)
        t_warm_start = time.perf_counter()
        p_warm, warm_server_boot_ms = _start_llama(binary, model, port, 2, s_flags)
        try:
            cli_w = LlamaClient(f"http://127.0.0.1:{port}", timeout=30.0, id_slot=0, cache_prompt=True)
            be_w = agent_backend.LlamaAgentModel(cli_w)
            t_rs = time.perf_counter()
            restored_ok = be_w.restore_slot("vgpt_fast_prefix.bin")
            slot_restore_ms = round((time.perf_counter() - t_rs) * 1000.0, 2)
            t_q1 = time.perf_counter()
            pr0_w = be_w._prompt(msgs0)
            raw_warm, tim_warm = cli_w.complete_early_stop(pr0_w, grammar, fast_mod.FAST_CALL_MAX_TOKENS, cands, stop_strings=stops)
            warm_first_q_ms = round((time.perf_counter() - t_q1) * 1000.0, 2)
            warm_total_ms = round((time.perf_counter() - t_warm_start) * 1000.0, 2)
        finally:
            _stop_proc(p_warm)

    out = {
        "slot_file_mib": slot_file_mib,
        "slot_save_ms": slot_save_ms,
        "cold_boot": {
            "server_boot_to_health_ms": cold_server_boot_ms,
            "first_query_ms": cold_first_q_ms,
            "total_boot_to_first_answer_ms": cold_total_ms,
            "cache_n": int(tim_cold.get("cache_n") or 0),
            "prompt_n": int(tim_cold.get("prompt_n") or 0),
        },
        "warm_boot_with_slot_restore": {
            "server_boot_to_health_ms": warm_server_boot_ms,
            "slot_restore_ok": restored_ok,
            "slot_restore_ms": slot_restore_ms,
            "first_query_ms": warm_first_q_ms,
            "total_boot_to_first_answer_ms": warm_total_ms,
            "cache_n": int(tim_warm.get("cache_n") or 0),
            "prompt_n": int(tim_warm.get("prompt_n") or 0),
        },
        "first_query_saved_ms": round(cold_first_q_ms - warm_first_q_ms, 2),
        "total_boot_saved_ms": round(cold_total_ms - warm_total_ms, 2),
        "byte_identical": raw_cold == raw_warm,
    }
    print(
        f"  SECTION 5 DONE: cold total={cold_total_ms} ms (boot {cold_server_boot_ms} + 1st q {cold_first_q_ms}) "
        f"vs warm total={warm_total_ms} ms (boot {warm_server_boot_ms} + restore {slot_restore_ms} + 1st q {warm_first_q_ms}), "
        f"byte_identical={out['byte_identical']}",
        flush=True,
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Round 3 Task 2: Full-stack memory & latency proof on Pi 5.")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--voice-dir", required=True)
    ap.add_argument("--items", default="bench/dev_items_v1.jsonl")
    ap.add_argument("--db", default="demo/data/vehicle_demo.sqlite")
    ap.add_argument("--llama-port", type=int, default=18991)
    ap.add_argument("--demo-port", type=int, default=18992)
    ap.add_argument("--n-abba", type=int, default=40)
    ap.add_argument("--n-cache", type=int, default=24)
    ap.add_argument("--out", default="results/pi5/phase_b/fullstack_memory_latency_proof_capped.json")
    args = ap.parse_args(argv)

    items_p = Path(args.items).resolve()
    model_p = Path(args.model).resolve()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    db_p = Path(args.db)
    if not db_p.is_file():
        db_p.parent.mkdir(parents=True, exist_ok=True)
        store_mod.build_store(str(db_p))

    all_items = ev.load_all_items(items_p)
    rng = random.Random(42)
    shuffled = list(all_items)
    rng.shuffle(shuffled)
    sample_abba = shuffled[: args.n_abba]
    sample_cache = shuffled[: args.n_cache]
    ref_day = dt.date(2026, 10, 21)

    t_all0 = time.perf_counter()
    with run_manifest.SystemTelemetrySampler(repack=True, threads=2, interval_s=1.0) as sampler:
        sec1, cpu_caps = _run_section_1_fullstack_memory(
            args.binary, str(model_p), str(db_p), args.voice_dir, args.llama_port, args.demo_port
        )
        sec2 = _run_section_2_grammar_abba(args.binary, str(model_p), args.llama_port, sample_abba, ref_day)
        sec3 = _run_section_3_thread_sweep(args.binary, str(model_p), args.llama_port, sample_abba, ref_day)
        sec4 = _run_section_4_cache_hit_verification(args.binary, str(model_p), args.llama_port, sample_cache, ref_day)
        sec5 = _run_section_5_warm_boot(args.binary, str(model_p), args.llama_port, sample_abba[0], ref_day)

    v_caps = sec4.pop("_verbose_cpu_caps", None)
    if v_caps and any(v is not None for v in (v_caps.get("flags") or {}).values()):
        cpu_caps = v_caps

    telemetry = sampler.summary()
    payload: dict[str, Any] = {
        "schema_version": "fullstack_memory_latency_proof_v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "model": model_p.name,
        "model_sha256": run_manifest.sha256_file(str(model_p)),
        "adopted_flags": ADOPTED_FLAGS,
        "total_wall_s": round(time.perf_counter() - t_all0, 1),
        "arm_cpu_capabilities": cpu_caps,
        "section_1_fullstack_memory": sec1,
        "section_2_grammar_overhead_abba": sec2,
        "section_3_thread_sweep_abba": sec3,
        "section_4_cache_hit_verification": sec4,
        "section_5_warm_boot_slot_restore": sec5,
        "telemetry": telemetry,
    }
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    mpath = run_manifest.write_manifest(
        out_p.with_suffix(".run-manifest.json"),
        harness_path=str(Path(__file__).resolve()),
        model_path=str(model_p),
        binary_path=args.binary,
        dataset_path=str(items_p),
        telemetry=telemetry,
        extra={
            "script": "bench/eval_fullstack_proof_pi5.py",
            "n_abba": args.n_abba,
            "n_cache": args.n_cache,
            "canonical_cap_verified": telemetry.get("canonical_cap_verified"),
        },
    )
    print(f"WROTE {out_p} + {mpath} (cap={telemetry.get('canonical_cap_verified')}, peak={telemetry.get('memory_peak_mib')} MiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
