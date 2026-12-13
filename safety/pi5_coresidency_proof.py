"""Proof 6 (Item #12): Full Co-Residency & Offline Acceptance Test.

Runs ALL VehicleGPT subsystems simultaneously inside one process tree (designed to run
under `systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 taskset -c 2,3`):
  1. Local llama-server (MiniCPM5-1B Q4_K_M or Q8_0, loopback 127.0.0.1 only)
  2. VehicleGPT HTTP server (demo/server.py, loopback 127.0.0.1 only, strict CSP)
  3. SQLite WAL store + Q-SIG integrity gating + CEL deterministic claim verifier
  4. Live 1 Hz telemetry stream + thermal fault injection (/api/live, /api/fault)
  5. Offline Moonshine Tiny INT8 ASR + Matcha-TTS + Vocos (/api/asr, /api/tts)
  6. Offline HTML engineering report (/api/report)

Measures cold vs warm `/api/ask` latency, live HTTP voice round-trip latency,
process/cgroup memory, and verifies zero external assets or non-loopback binds.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from demo import server, smoke_live, store, voice as voicelib  # noqa: E402


def _http_get(base: str, path: str, timeout: float = 30.0) -> tuple[int, dict, bytes]:
    with urllib.request.urlopen(base + path, timeout=timeout) as resp:
        return resp.status, dict(resp.headers), resp.read()


def _http_post(base: str, path: str, raw: bytes, ctype: str = "application/json",
               timeout: float = 120.0) -> tuple[int, dict, bytes]:
    req = urllib.request.Request(base + path, data=raw, headers={"Content-Type": ctype}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, dict(resp.headers), resp.read()


def _read_cgroup_memory() -> dict:
    try:
        rel = ""
        with open("/proc/self/cgroup", encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split(":")
                if len(parts) == 3:
                    rel = parts[2]
                    break
        cg_dir = "/sys/fs/cgroup" + rel
        peak = int(open(os.path.join(cg_dir, "memory.peak")).read().strip())
        cur = int(open(os.path.join(cg_dir, "memory.current")).read().strip())
        mem_max = None
        mem_swap_max = None
        for fname, attr in (("memory.max", "max"), ("memory.swap.max", "swap")):
            p = os.path.join(cg_dir, fname)
            if os.path.exists(p):
                raw = open(p, encoding="utf-8").read().strip()
                val = int(raw) if raw.isdigit() else raw
                if attr == "max":
                    mem_max = val
                else:
                    mem_swap_max = val
        events = {}
        with open(os.path.join(cg_dir, "memory.events"), encoding="utf-8") as ef:
            for line in ef:
                k, v = line.strip().split()
                events[k] = int(v)
        stat = {}
        stat_p = os.path.join(cg_dir, "memory.stat")
        if os.path.exists(stat_p):
            with open(stat_p, encoding="utf-8") as sf:
                for line in sf:
                    parts = line.strip().split()
                    if len(parts) == 2 and parts[0] in ("anon", "file", "kernel"):
                        stat[f"{parts[0]}_mib"] = round(int(parts[1]) / (1024 * 1024), 1)
        return {
            "cgroup_dir": cg_dir,
            "memory_max_bytes": mem_max,
            "memory_swap_max_bytes": mem_swap_max,
            "peak_bytes": peak,
            "peak_mib": round(peak / (1024 * 1024), 1),
            "current_mib": round(cur / (1024 * 1024), 1),
            "stat": stat,
            "events": events,
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--db", default=store.DEFAULT_DB)
    ap.add_argument("--voice-dir", default=voicelib.DEFAULT_VOICE_DIR)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--voice-threads", type=int, default=2)
    ap.add_argument("--llm-port", type=int, default=8085)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--load-mode", default=None, help="llama-server -lm mode (e.g. dio, none, mmap)")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--eavr", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    t_boot = time.perf_counter()
    proc, llm_base = smoke_live.start_server(
        args.binary, args.model, args.llm_port, args.threads, args.ctx,
        load_mode=args.load_mode, batch_size=args.batch_size,
    )
    llm_boot_s = round(time.perf_counter() - t_boot, 2)

    t_voice = time.perf_counter()
    v_eng = voicelib.VoiceEngine(voice_dir=args.voice_dir, num_threads=args.voice_threads)
    voice_boot_s = round(time.perf_counter() - t_voice, 2)
    v_status = v_eng.status()

    httpd = server.make_server(
        args.db,
        llm_base,
        host="127.0.0.1",
        port=0,
        model_name=os.path.basename(args.model),
        use_trained_router=True,
        use_vss_retriever=True,
        voice=v_eng,
        enable_live=True,
        enable_qsig=True,
        enable_cel=True,
        enable_eavr=args.eavr,
    )
    port = httpd.server_address[1]
    base = f"http://127.0.0.1:{port}"
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    try:
        # 1. Self-contained UI & strict CSP check
        st_page, hdr_page, body_page = _http_get(base, "/")
        html = body_page.decode("utf-8")
        assert st_page == 200
        assert "default-src 'none'" in hdr_page.get("Content-Security-Policy", "")
        assert re.search(r'(src|href)\s*=\s*"(https?:)?//', html) is None

        # 2. Health check: ALL subsystems active simultaneously
        st_h, _, body_h = _http_get(base, "/api/health")
        health = json.loads(body_h)
        assert st_h == 200 and health["model"] is True and health["live"] is True
        assert health["voice"]["asr"] is True and health["voice"]["tts"] is True, f"voice down: {health['voice']}"

        # 3. Cold vs Warm live LLM + SQLite + Q-SIG + CEL queries
        ask_specs = [
            ("cold_llm_battery_level", "synthetic",
             "What was the daily average battery level between 2026-10-03 and 2026-10-07?", None, "ok", "soc_pct"),
            ("warm_llm_compare_modes", "synthetic",
             "Compare battery level between city and highway driving from 2026-10-08 to 2026-10-13.", None, "ok", "soc_pct"),
            ("warm_llm_subday_2h", "ev_diag",
             "Average speed in the last 2 hours.", "2026-10-15T14:30:00+00:00", "ok", "speed_kmh"),
            ("warm_explain_change", "ev_diag",
             "Why did my range drop between 2026-10-01 and 2026-10-28?", None, "ok", "range_km"),
            ("warm_mache_refusal", "mach_e",
             "Show the energy consumption from 2026-10-01 to 2026-10-02.", None, "signal_unavailable", None),
        ]
        ask_results = []
        for label, veh, q, ref_iso, exp_st, exp_sig in ask_specs:
            payload = {"question": q, "vehicle": veh}
            if ref_iso:
                payload["reference_time"] = ref_iso
            t0 = time.perf_counter()
            st_a, _, body_a = _http_post(base, "/api/ask", json.dumps(payload).encode())
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            data = json.loads(body_a)
            assert st_a == 200, f"{label}: HTTP {st_a}"
            assert data["status"] == exp_st, f"{label}: expected {exp_st}, got {data['status']}"
            if exp_sig:
                assert data["args"].get("signal") == exp_sig, f"{label}: expected {exp_sig}, got {data['args']}"
            assert data["cel_verification"]["passed"] is True, f"{label}: CEL failed: {data['cel_verification']}"
            if "qsig" in data:
                assert data["qsig"]["decision"] == "sufficient", f"{label}: Q-SIG failed: {data['qsig']}"
            ask_results.append({
                "label": label,
                "status": data["status"],
                "path": data["path"]["kind"],
                "wall_ms": wall_ms,
                "model_ms": data["timings"]["model_ms"],
                "query_ms": data["timings"]["query_ms"],
                "cel_passed": data["cel_verification"]["passed"],
                "qsig_score": data.get("qsig", {}).get("overall_reliability"),
            })

        # 4. Full End-to-End Voice Round-Trip over HTTP while llama-server is loaded!
        voice_cmd = "What was the daily average battery level between 2026-10-03 and 2026-10-07?"
        t_v0 = time.perf_counter()
        st_tts_in, _, cmd_wav = _http_post(base, "/api/tts", json.dumps({"text": voice_cmd}).encode())
        assert st_tts_in == 200 and len(cmd_wav) > 1000
        # Transcribe spoken command via /api/asr
        t_asr0 = time.perf_counter()
        st_asr, _, body_asr = _http_post(base, "/api/asr", cmd_wav, ctype="audio/wav")
        asr_wall_ms = round((time.perf_counter() - t_asr0) * 1000.0, 1)
        asr_res = json.loads(body_asr)
        assert st_asr == 200 and asr_res["text"]
        # Ask live LLM + SQLite + Q-SIG + CEL via /api/ask
        t_ask0 = time.perf_counter()
        st_vask, _, body_vask = _http_post(
            base, "/api/ask", json.dumps({"question": asr_res["text"], "vehicle": "synthetic"}).encode()
        )
        vask_wall_ms = round((time.perf_counter() - t_ask0) * 1000.0, 1)
        vask_res = json.loads(body_vask)
        assert st_vask == 200 and vask_res["cel_verification"]["passed"] is True
        # Speak verified rendered answer via /api/tts
        t_tts0 = time.perf_counter()
        st_tts_out, hdr_tts_out, ans_wav = _http_post(
            base, "/api/tts", json.dumps({"text": vask_res["spoken"]}).encode()
        )
        tts_wall_ms = round((time.perf_counter() - t_tts0) * 1000.0, 1)
        assert st_tts_out == 200 and len(ans_wav) > 1000
        voice_e2e_ms = round((time.perf_counter() - t_asr0) * 1000.0, 1)

        # 5. Live telemetry strip + thermal fault injection + offline report
        st_live, _, body_live = _http_get(base, "/api/live")
        assert st_live == 200 and json.loads(body_live)["enabled"] is True
        st_flt, _, body_flt = _http_post(base, "/api/fault", json.dumps({"action": "overheat_ramp"}).encode())
        assert st_flt == 200 and json.loads(body_flt)["mode"] == "overheat_ramp"
        st_rst, _, body_rst = _http_post(base, "/api/fault", json.dumps({"action": "reset"}).encode())
        assert st_rst == 200 and json.loads(body_rst)["mode"] == "normal"
        st_rep, hdr_rep, body_rep = _http_get(base, "/api/report?vehicle=ev_diag")
        rep_html = body_rep.decode("utf-8")
        assert st_rep == 200 and "Causal Range Attribution" in rep_html
        assert re.search(r'(src|href)\s*=\s*"(https?:)?//', rep_html) is None

        # 5b. Full EAVR 5-scene investigation + interactive step-2 entropy reduction (when --eavr)
        eavr_checks = None
        if args.eavr:
            assert health.get("eavr") is True
            st_sc, _, body_sc = _http_get(base, "/api/eavr/scenes")
            scenes = json.loads(body_sc)["scenes"]
            assert st_sc == 200 and len(scenes) == 5
            scene_rows = []
            for sc in scenes:
                st_d, _, body_d = _http_post(
                    base, "/api/eavr/diagnose", json.dumps({"scene_id": sc["scene_id"]}).encode(),
                )
                assert st_d == 200
                d = json.loads(body_d)
                assert d["cel_verification"]["passed"] is True, f"EAVR CEL failed on {sc['scene_id']}"
                scene_rows.append({
                    "scene_id": sc["scene_id"],
                    "provenance": sc["provenance_badge"],
                    "quad_state": d["dual_axis"]["quad_state"],
                    "top_hypothesis": d["diagnosis"]["top_hypothesis"],
                    "entropy_bits": d["next_best_evidence"]["current_entropy_bits"],
                    "cel_passed": d["cel_verification"]["passed"],
                    "wall_ms": d["wall_ms"],
                })
            # Interactive reveal on Scene 3: verify Shannon entropy collapse & cooling_system_abnormality #1
            st_r2, _, body_r2 = _http_post(
                base,
                "/api/eavr/diagnose",
                json.dumps({
                    "scene_id": "thermal_hvac_multihyp",
                    "reveal_signals": ["cell_voltage_spread_mv", "compressor_power_w", "ambient_temp_c", "pack_current_a"],
                }).encode(),
            )
            assert st_r2 == 200
            r2 = json.loads(body_r2)
            assert r2["cel_verification"]["passed"] is True
            assert r2["diagnosis"]["top_hypothesis"] == "cooling_system_abnormality"
            eavr_checks = {
                "scenes_verified": len(scene_rows),
                "all_cel_passed": all(r["cel_passed"] for r in scene_rows) and r2["cel_verification"]["passed"],
                "scene_results": scene_rows,
                "scene3_step2_reveal": {
                    "top_hypothesis": r2["diagnosis"]["top_hypothesis"],
                    "top_confidence": r2["diagnosis"]["top_confidence"],
                    "entropy_bits": r2["next_best_evidence"]["current_entropy_bits"],
                    "cel_passed": r2["cel_verification"]["passed"],
                },
            }

        # 6. Collect memory telemetry while everything is still live
        cg_mem = _read_cgroup_memory()
        py_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)

        summary = {
            "result": "PASS",
            "model": os.path.basename(args.model),
            "ctx": args.ctx,
            "load_mode": args.load_mode,
            "batch_size": args.batch_size,
            "eavr_enabled": args.eavr,
            "threads": args.threads,
            "voice_threads": args.voice_threads,
            "llm_boot_s": llm_boot_s,
            "voice_boot_s": voice_boot_s,
            "voice_engines": v_status["engines"],
            "loopback_only": httpd.server_address[0] == "127.0.0.1",
            "ask_checks": ask_results,
            "eavr_checks": eavr_checks,
            "voice_roundtrip": {
                "command": voice_cmd,
                "asr_text": asr_res["text"],
                "asr_wall_ms": asr_wall_ms,
                "ask_wall_ms": vask_wall_ms,
                "ask_status": vask_res["status"],
                "ask_signal": vask_res["args"].get("signal"),
                "cel_passed": vask_res["cel_verification"]["passed"],
                "tts_wall_ms": tts_wall_ms,
                "tts_ttfa_ms": float(hdr_tts_out.get("X-TTS-TTFA-Ms", 0.0)),
                "e2e_asr_ask_tts_ms": voice_e2e_ms,
                "ans_wav_bytes": len(ans_wav),
            },
            "python_peak_rss_mb": py_rss_mb,
            "cgroup_memory": cg_mem,
        }
        if args.out:
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2, ensure_ascii=False)
        print(json.dumps(summary, indent=2))
        print("RESULT PASS: full co-resident stack verified (LLM + SQLite + Q-SIG + CEL + Voice + Live + Report)")
        return 0
    finally:
        httpd.shutdown()
        httpd.server_close()
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
