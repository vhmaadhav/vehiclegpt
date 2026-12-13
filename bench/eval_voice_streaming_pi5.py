#!/usr/bin/env python3
"""Capped Pi 5 Streaming Voice E2E Benchmark (Task 2: Speculative Partial ASR + Streaming TTS).

Measures on `bench/ood_r2/ood_v1_spoken_en.jsonl` (n=40, synthetic US Matcha clean + 15 dB noise):
  - Speculative LLM launch on stable Zipformer partial transcript (unchanged >= stable_ms & parseable)
    with cancel + rerun on final-transcript divergence and measured `wasted_compute_rate`.
  - Clause-level streaming Matcha-TTS (`VoiceEngine.stream_tts_clauses`) so first clause plays while
    remaining clauses synthesize.
  - Compares sequential baseline vs speculative+streaming on:
      * Time-to-first-audio (TTFA) p50 / p95 / % < 2 s
      * Full E2E p50 / p95 / % < 2 s
      * WER & `call_exact` accuracy delta vs baseline
  - Writes JSON + `.run-manifest.json` with verified 2 GiB / 0-swap / 2-core cgroup telemetry.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import eval_fast_call_accuracy as ev  # noqa: E402
from bench import eval_voice_sota_pi5 as vsota  # noqa: E402
from bench import run_manifest  # noqa: E402
from demo import render as render_mod  # noqa: E402
from demo import store as store_mod  # noqa: E402
from demo import tools as T  # noqa: E402
from demo import voice, voice_bench  # noqa: E402
from demo.agent import backend as agent_backend  # noqa: E402
from demo.agent import fast_call as fast_mod  # noqa: E402
from demo.agent import normalise as norm_mod  # noqa: E402
from demo.llm import LlamaClient  # noqa: E402
from demo.pipeline import Pipeline  # noqa: E402


def _q(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = max(0.0, min(1.0, p)) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return round(s[lo] + (pos - lo) * (s[hi] - s[lo]), 1)


def _decode_slice(rec, samples_16k: list[float]) -> tuple[str, float]:
    t0 = time.perf_counter()
    s = rec.create_stream()
    s.accept_waveform(16000, samples_16k)
    rec.decode_stream(s)
    ms = (time.perf_counter() - t0) * 1000.0
    txt = (s.result.text or "").strip()
    if txt and txt == txt.upper():
        txt = txt.lower()
    return voice.normalize_asr_transcript(txt), round(ms, 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Capped Pi 5 streaming voice (speculative partial + clause TTS) bench.")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--db", default="demo/data/vehicle_demo.sqlite")
    ap.add_argument("--items", default="bench/ood_r2/ood_v1_spoken_en.jsonl")
    ap.add_argument("--voice-dir", default="/home/hermoine/vehiclegpt/voice/models")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--noise-snr-db", type=float, default=15.0)
    ap.add_argument("--stable-ms", type=float, default=200.0)
    ap.add_argument("--llama-flags", default="-c 2048 -lm dio -fa on")
    ap.add_argument("--out", default="results/pi5/voice/voice_streaming_e2e_capped.json")
    args = ap.parse_args(argv)

    items_path = Path(args.items)
    items = ev.load_all_items(items_path)
    voice_dir = Path(args.voice_dir)
    model_path = Path(args.model).resolve()
    db_path = Path(args.db)
    if not db_path.is_file():
        db_path.parent.mkdir(parents=True, exist_ok=True)
        store_mod.build_store(str(db_path))

    ref_day = dt.date(2026, 10, 21)
    ref_dt = dt.datetime(2026, 10, 21, 12, 0, tzinfo=dt.timezone.utc)
    grammar = fast_mod.build_fast_gbnf(None)
    rules_pipe = Pipeline(str(db_path), llm=None)

    # Pre-synthesize clean + 15 dB 16 kHz audio AND measure progressive partial stability using Zipformer
    with run_manifest.SystemTelemetrySampler(repack=True, threads=args.threads, interval_s=1.0) as sampler:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as hw_f:
            hw_f.write(vsota.GENERIC_AUTO_HOTWORDS)
            hw_path = Path(hw_f.name)
        try:
            rec = vsota._build_zipformer_asr(voice_dir, hw_path, threads=args.threads)
            vad = vsota._build_silero_vad(voice_dir, threads=1)
            tts_eng = voice.MatchaTTS(str(voice_dir), num_threads=args.threads)

            # 1. Pre-build audio + real Zipformer progressive partials + final transcripts
            # Simulate real-time utterance arrival with 250 ms trailing VAD silence appended:
            #   t_cut = -400 ms (200 ms before speech ends), -200 ms (speech ends), 0 ms (VAD EOS +250 ms silence).
            # When the audio-so-far at -200 ms and 0 ms (or -400 ms and -200 ms) yields an identical parseable
            # transcript, the speculative LLM call overlaps with the trailing audio/VAD window!
            silence_250ms = [0.0] * int(0.25 * 16000)
            audio_bundles: dict[str, list[dict[str, Any]]] = {"us_matcha_clean": [], "us_matcha_15db": []}
            for idx, it in enumerate(items):
                q = str(it["question"])
                tts_in = str(it.get("spoken_for_tts") or q)
                q_spoken = voice.normalize_for_speech(tts_in)
                wav_b, _ = tts_eng.synthesize_wav(tts_in)
                clean_16k, _ = voice.decode_wav_mono_float(wav_b, target_sr=16000)
                noisy_16k = voice_bench.add_cabin_noise(clean_16k, 16000, snr_db=args.noise_snr_db, seed=100 + idx)

                for bname, sig in (("us_matcha_clean", clean_16k), ("us_matcha_15db", noisy_16k)):
                    # Real Silero VAD + progressive chunked Zipformer partials (pre-EOS vs EOS)
                    vad_ms = vsota._run_vad_ms(vad, sig + silence_250ms)
                    n_samp = len(sig)
                    # Cut points: speech-minus-250ms, full speech (t=0), full speech + 250ms VAD silence (t=+250ms)
                    cut_early = max(int(0.5 * 16000), n_samp - int(0.25 * 16000))
                    p1_txt, p1_ms = _decode_slice(rec, sig[:cut_early])
                    p2_txt, p2_ms = _decode_slice(rec, sig)
                    fin_txt, fin_ms = _decode_slice(rec, sig + silence_250ms)
                    audio_bundles[bname].append({
                        "item": it,
                        "q_raw": q,
                        "q_spoken": q_spoken,
                        "vad_ms": vad_ms,
                        "final_asr_ms": fin_ms,
                        "p1_txt": p1_txt,
                        "p1_ms": p1_ms,
                        "p2_txt": p2_txt,
                        "p2_ms": p2_ms,
                        "final_txt": fin_txt,
                        "wer_raw": round(voice_bench.wer(q, fin_txt), 4),
                        "wer_spoken": round(voice_bench.wer(q_spoken, voice.normalize_for_speech(fin_txt)), 4),
                    })
            del rec, vad
        finally:
            hw_path.unlink(missing_ok=True)

        # 2. Launch llama-server inside the exact same cgroup with adopted Task 1 flags
        cmd = [
            args.binary, "-m", str(model_path),
            "--host", "127.0.0.1", "--port", str(args.port),
            "-ngl", "0", "-t", str(args.threads), "--jinja", "-np", "1",
        ] + args.llama_flags.strip().split()
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        url = f"http://127.0.0.1:{args.port}"
        passes_out: dict[str, Any] = {}
        try:
            for _ in range(200):
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited rc={proc.returncode}")
                try:
                    import urllib.request
                    with urllib.request.urlopen(f"{url}/health", timeout=1) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(0.25)

            llm = LlamaClient(url, timeout=30.0, id_slot=0, cache_prompt=True)
            model_be = agent_backend.LlamaAgentModel(llm)
            model_be.warm(fast_call=True)

            # Warm 2 calls so slot 0 + template cache are hot
            for b in audio_bundles["us_matcha_clean"][:2]:
                nq = norm_mod.normalise(b["final_txt"], reference=ref_day)
                model_be.call_fast(fast_mod.build_fast_messages(nq.text), grammar, fast_mod.FAST_CALL_MAX_TOKENS)

            def run_query(text: str) -> dict[str, Any]:
                nq = norm_mod.normalise(text, reference=ref_day)
                dates = list(nq.dates)
                if not dates:
                    r_res = rules_pipe.ask(nq.text, "synthetic", reference_time=ref_dt)
                    a = r_res.get("args") or {}
                    sd = a.get("start_day") or a.get("day")
                    ed = a.get("end_day") or a.get("day") or sd
                    if sd:
                        dates = [sd, ed] if ed != sd else [sd]
                raw = model_be.call_fast(fast_mod.build_fast_messages(nq.text), grammar, fast_mod.FAST_CALL_MAX_TOKENS)
                reader_local = store_mod.Reader(str(db_path))
                try:
                    tool, qargs, _ = fast_mod.parse_fast_call(raw, dates, nq.text)
                    env = T.run(reader_local, tool, qargs, "synthetic")
                    ren = render_mod.render(env, {"kind": "model", "tool": tool, "fast_call": True})
                    return {"ok": True, "tool": tool, "args": qargs, "spoken": ren.get("spoken", ""), "raw": raw}
                except Exception as exc:
                    return {"ok": False, "tool": "", "args": {}, "spoken": "Please specify the dates or minutes.", "raw": raw, "err": str(exc)}
                finally:
                    reader_local.close()

            for bname in ("us_matcha_clean", "us_matcha_15db"):
                bundle = audio_bundles[bname]
                # A) Sequential baseline (final ASR complete -> LLM -> full Matcha-TTS)
                seq_asr_llm_ms, seq_llm_ms, seq_tts_ms, seq_e2e_ms = [], [], [], []
                seq_ok = 0
                for row in bundle:
                    t0 = time.perf_counter()
                    ans = run_query(row["final_txt"])
                    llm_ms = (time.perf_counter() - t0) * 1000.0
                    t_tts = time.perf_counter()
                    if ans.get("spoken"):
                        tts_eng.synthesize_wav(ans["spoken"])
                    tts_ms = (time.perf_counter() - t_tts) * 1000.0
                    seq_asr_llm_ms.append(row["final_asr_ms"] + llm_ms)
                    e2e_ms = row["final_asr_ms"] + llm_ms + tts_ms
                    seq_llm_ms.append(llm_ms)
                    seq_tts_ms.append(tts_ms)
                    seq_e2e_ms.append(e2e_ms)
                    it = row["item"]
                    if ans["ok"]:
                        _, _, _, cok = ev._slot_match(it["gold_tool"], it["gold_args"], ans["tool"], ans["args"])
                        if cok:
                            seq_ok += 1

                # B) Speculative partial ASR + clause-streaming TTS (real overlap via SpeculativeVoiceRunner)
                runner = voice.SpeculativeVoiceRunner(
                    run_query,
                    tts_stream_fn=tts_eng.stream_wav_clauses,
                    stable_ms=args.stable_ms,
                )
                str_llm_ms, str_ttfa_ms, str_e2e_ms, str_overlap_ms, str_first_tts_ms = [], [], [], [], []
                str_ok = 0
                per_item = []
                try:
                    for row in bundle:
                        def _gen_partials(r=row):
                            yield (0.0, r["p1_txt"])
                            yield (args.stable_ms, r["p2_txt"])
                            time.sleep(0.25)
                            yield (args.stable_ms + 250.0, r["final_txt"])

                        res = runner.run_utterance(_gen_partials(), final_text=row["final_txt"])
                        ans = res["answer"]
                        it = row["item"]
                        cok = False
                        if ans.get("ok"):
                            _, _, _, cok = ev._slot_match(it["gold_tool"], it["gold_args"], ans["tool"], ans["args"])
                            if cok:
                                str_ok += 1
                        str_llm_ms.append(res["post_final_llm_ms"])
                        str_ttfa_ms.append(res["ttfa_ms"])
                        str_e2e_ms.append(res["full_post_final_e2e_ms"])
                        str_overlap_ms.append(res["spec_overlap_ms"])
                        str_first_tts_ms.append(round(res["ttfa_ms"] - res["post_final_llm_ms"], 1))
                        per_item.append({
                            "id": it["id"],
                            "call_ok": cok,
                            "wer_raw": row["wer_raw"],
                            "wer_spoken": row["wer_spoken"],
                            "speculative_started": res["speculative_started"],
                            "speculative_hit": res["speculative_hit"],
                            "wasted_compute": res["wasted_compute"],
                            "spec_overlap_ms": res["spec_overlap_ms"],
                            "post_final_llm_ms": res["post_final_llm_ms"],
                            "ttfa_ms": res["ttfa_ms"],
                            "full_e2e_ms": res["full_post_final_e2e_ms"],
                            "n_tts_clauses": res["n_tts_clauses"],
                        })
                finally:
                    spec_stats = {
                        "total_queries": runner.total_queries,
                        "speculative_starts": runner.speculative_starts,
                        "speculative_start_rate": round(runner.speculative_starts / max(1, runner.total_queries), 4),
                        "speculative_hits": runner.speculative_hits,
                        "speculative_hit_rate": round(runner.speculative_hits / max(1, runner.total_queries), 4),
                        "wasted_speculations": runner.wasted_speculations,
                        "wasted_compute_rate": runner.wasted_compute_rate,
                    }
                    runner.close()

                n = len(bundle)
                ttfa_u2 = sum(1 for x in str_ttfa_ms if x < 2000.0)
                fe2e_u2 = sum(1 for x in str_e2e_ms if x < 2000.0)
                base_al_u2 = sum(1 for x in seq_asr_llm_ms if x < 2000.0)
                base_e2_u2 = sum(1 for x in seq_e2e_ms if x < 2000.0)
                passes_out[bname] = {
                    "n": n,
                    "wer_raw_mean": round(sum(r["wer_raw"] for r in bundle) / n, 4),
                    "wer_spoken_mean": round(sum(r["wer_spoken"] for r in bundle) / n, 4),
                    "baseline_sequential": {
                        "call_exact_n": seq_ok,
                        "call_exact": round(seq_ok / n, 4),
                        "call_exact_wilson95": list(ev._wilson95(seq_ok, n)),
                        "asr_plus_llm_p50_ms": _q(seq_asr_llm_ms, 0.5),
                        "asr_plus_llm_p95_ms": _q(seq_asr_llm_ms, 0.95),
                        "asr_plus_llm_under_2s_rate": round(base_al_u2 / n, 4),
                        "llm_p50_ms": _q(seq_llm_ms, 0.5),
                        "llm_p95_ms": _q(seq_llm_ms, 0.95),
                        "tts_p50_ms": _q(seq_tts_ms, 0.5),
                        "tts_p95_ms": _q(seq_tts_ms, 0.95),
                        "e2e_with_full_tts_p50_ms": _q(seq_e2e_ms, 0.5),
                        "e2e_with_full_tts_p95_ms": _q(seq_e2e_ms, 0.95),
                        "e2e_with_full_tts_under_2s_rate": round(base_e2_u2 / n, 4),
                    },
                    "speculative_streaming": {
                        "call_exact_n": str_ok,
                        "call_exact": round(str_ok / n, 4),
                        "call_exact_wilson95": list(ev._wilson95(str_ok, n)),
                        "call_exact_delta_vs_baseline": round((str_ok - seq_ok) / n, 4),
                        "post_final_llm_p50_ms": _q(str_llm_ms, 0.5),
                        "post_final_llm_p95_ms": _q(str_llm_ms, 0.95),
                        "ttfa_p50_ms": _q(str_ttfa_ms, 0.5),
                        "ttfa_p95_ms": _q(str_ttfa_ms, 0.95),
                        "ttfa_under_2s_n": ttfa_u2,
                        "ttfa_under_2s_rate": round(ttfa_u2 / n, 4),
                        "ttfa_under_2s_wilson95": list(ev._wilson95(ttfa_u2, n)),
                        "full_e2e_p50_ms": _q(str_e2e_ms, 0.5),
                        "full_e2e_p95_ms": _q(str_e2e_ms, 0.95),
                        "full_e2e_under_2s_n": fe2e_u2,
                        "full_e2e_under_2s_rate": round(fe2e_u2 / n, 4),
                        "full_e2e_under_2s_wilson95": list(ev._wilson95(fe2e_u2, n)),
                        "first_clause_tts_p50_ms": _q(str_first_tts_ms, 0.5),
                        "first_clause_tts_p95_ms": _q(str_first_tts_ms, 0.95),
                        "spec_overlap_p50_ms": _q(str_overlap_ms, 0.5),
                        **spec_stats,
                    },
                    "records": per_item,
                }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()

    tel = sampler.summary()
    out = {
        "schema": "vehiclegpt.voice_streaming_e2e.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "audio_source": "synthetic_audio",
        "asr_engine": "sherpa-onnx-zipformer-en-2023-06-26 (int8, Apache-2.0) + Aho-Corasick generic automotive hotwords",
        "tts_engine": "matcha-icefall-en_US-ljspeech (MIT/CC0) clause-streaming",
        "model_name": model_path.name,
        "model_sha256": run_manifest.sha256_file(model_path),
        "dataset": str(items_path),
        "dataset_sha256": run_manifest.sha256_file(items_path),
        "llama_flags": args.llama_flags,
        "stable_ms": args.stable_ms,
        "telemetry": tel,
        "passes": passes_out,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    run_manifest.write_manifest(
        out_p.with_name(out_p.stem + ".run-manifest.json"),
        harness_path=Path(__file__),
        binary_path=args.binary,
        model_path=model_path,
        grammar_path=ROOT / "demo" / "agent" / "fast_call.py",
        dataset_path=items_path,
        repack=True,
        threads=args.threads,
        telemetry=tel,
        extra={"stage": "voice_streaming_e2e_capped", "stable_ms": args.stable_ms},
    )
    print(f"VOICE STREAMING DONE | cap_ok={tel.get('canonical_cap_verified')} peak={tel.get('memory_peak_mib')}MiB clk_med={tel.get('clock_mhz_median')}MHz")
    for k, v in passes_out.items():
        b, s = v["baseline_sequential"], v["speculative_streaming"]
        print(
            f"  [{k:16s}] base_asr_llm_p95={b['asr_plus_llm_p95_ms']}ms base_full_e2e_p95={b['e2e_with_full_tts_p95_ms']}ms "
            f"-> stream_ttfa_p50={s['ttfa_p50_ms']}ms p95={s['ttfa_p95_ms']}ms ({s['ttfa_under_2s_rate']:.1%}<2s) "
            f"| full_e2e_p95={s['full_e2e_p95_ms']}ms | hit={s['speculative_hit_rate']:.0%} wasted={s['wasted_compute_rate']:.1%} "
            f"call={b['call_exact']:.1%}->{s['call_exact']:.1%} (delta={s['call_exact_delta_vs_baseline']:+.1%})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
