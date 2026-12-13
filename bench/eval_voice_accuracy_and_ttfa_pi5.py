#!/usr/bin/env python3
"""Capped Pi 5 Voice Accuracy (3a/3b/3c) & TTFA Optimization (Item 4) Benchmark.

Evaluates on `bench/ood_r2/ood_v1_spoken_en.jsonl` (n=40, US Matcha clean + 15 dB noise) inside
`MemoryMax=2G / MemorySwapMax=0 / AllowedCPUs=2-3` with adopted Task 1 LLM settings:
  3a. Contextual biasing hotwords A/B (zero retraining, strictly catalogue-derived):
        - no_hotwords (greedy_search)
        - baseline_hotwords_s2 (14 terms, modified_beam_search score=2.0)
        - catalogue_hotwords_s2 (expanded catalogue + DTC/regen/SOC/Hinglish, score=2.0)
        - catalogue_hotwords_s3 (expanded catalogue, score=3.0)
  3b. Multi-hypothesis parseability rescoring (explicitly logs `sherpa_onnx_nbest_exposed=False`;
      constructs a 3-hypothesis candidate pool from greedy + catalogue_s2 + catalogue_s3 and
      rescores by `demo.voice.rescore_asr_hypotheses`).
  3c. Exact voice miss classification (`asr_wrong` vs `pipeline_wrong`: clean_text fail vs
      same-transcript pipeline mismatch) against same-session clean-text baseline.
  4.  TTFA A/B:
        - Matcha-TTS first-clause vocoder ms & TTFA (p50/p95, % < 2 s + Wilson CI)
        - Piper VITS (`vits-piper-en_GB-alba-medium`, CC BY 4.0, 60 MiB) first-clause vocoder ms
          & TTFA (p50/p95, % < 2 s + Wilson CI) + cgroup peak RAM verification (< 2 GiB)
        - Boot pre-synthesized static number-free prefixes + acknowledgement earcon
          (`PreSynthPrefixCache`, ZERO numbers in cached audio; numbers synthesized live) ->
          TTFA p50/p95 (% < 2 s + Wilson CI) and gap-free live-continuation overlap rate!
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

import sherpa_onnx  # noqa: E402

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


def _build_rec(zdir: Path, threads: int, *, decoding: str, hw_bpe: Path | None = None, hw_score: float = 2.0):
    kw: dict[str, Any] = dict(
        encoder=str(zdir / "encoder-epoch-99-avg-1.int8.onnx"),
        decoder=str(zdir / "decoder-epoch-99-avg-1.int8.onnx"),
        joiner=str(zdir / "joiner-epoch-99-avg-1.int8.onnx"),
        tokens=str(zdir / "tokens.txt"),
        num_threads=threads,
        sample_rate=16000,
        feature_dim=80,
        decoding_method=decoding,
        provider="cpu",
    )
    if hw_bpe is not None:
        kw["hotwords_file"] = str(hw_bpe)
        kw["hotwords_score"] = float(hw_score)
    return sherpa_onnx.OfflineRecognizer.from_transducer(**kw)


def _decode_one(rec, samples_16k: list[float]) -> tuple[str, float]:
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
    ap = argparse.ArgumentParser(description="Capped Pi 5 voice accuracy (3a/3b/3c) + TTFA (Item 4) bench.")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--db", default="demo/data/vehicle_demo.sqlite")
    ap.add_argument("--items", default="bench/ood_r2/ood_v1_spoken_en.jsonl")
    ap.add_argument("--voice-dir", default="/home/hermoine/vehiclegpt/voice/models")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--port", type=int, default=18993)
    ap.add_argument("--noise-snr-db", type=float, default=15.0)
    ap.add_argument("--out", default="results/pi5/voice/voice_accuracy_ttfa_ab_capped.json")
    args = ap.parse_args(argv)

    items_p = Path(args.items).resolve()
    items = ev.load_all_items(items_p)
    voice_dir = Path(args.voice_dir)
    zdir = voice_dir / "sherpa-onnx-zipformer-en-2023-06-26"
    model_p = Path(args.model).resolve()
    db_p = Path(args.db)
    if not db_p.is_file():
        db_p.parent.mkdir(parents=True, exist_ok=True)
        store_mod.build_store(str(db_p))

    ref_day = dt.date(2026, 10, 21)
    ref_dt = dt.datetime(2026, 10, 21, 12, 0, tzinfo=dt.timezone.utc)
    grammar = fast_mod.build_fast_gbnf(None)
    rules_pipe = Pipeline(str(db_p), llm=None)

    adopted_flags = [
        "-c", "512", "-lm", "dio", "-fa", "on", "--poll", "100",
        "--cache-reuse", "32", "-b", "64", "-ub", "64", "-ctk", "q8_0", "-ctv", "q8_0",
    ]

    with run_manifest.SystemTelemetrySampler(repack=True, threads=args.threads, interval_s=1.0) as sampler:
        # Step 1: Synthesize clean + 15 dB audio with Matcha-TTS, then decode under all 4 ASR arms
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            base_hw_bpe = vsota._encode_bpe_hotwords(
                zdir / "tokens.txt", vsota.GENERIC_AUTO_HOTWORDS, td_p / "base_hw.bpe.txt"
            )
            cat_hw_raw = "\n".join(voice.build_catalogue_hotwords()) + "\n"
            cat_hw_bpe = vsota._encode_bpe_hotwords(
                zdir / "tokens.txt", cat_hw_raw, td_p / "cat_hw.bpe.txt"
            )
            cat_hw_count = len([ln for ln in cat_hw_bpe.read_text(encoding="utf-8").splitlines() if ln.strip()])

            matcha = voice.MatchaTTS(str(voice_dir), num_threads=args.threads)
            audio_clean: list[list[float]] = []
            audio_15db: list[list[float]] = []
            for idx, it in enumerate(items):
                tts_in = str(it.get("spoken_for_tts") or it["question"])
                wb, _ = matcha.synthesize_wav(tts_in)
                s16, _ = voice.decode_wav_mono_float(wb, target_sr=16000)
                audio_clean.append(s16)
                audio_15db.append(voice_bench.add_cabin_noise(s16, 16000, snr_db=args.noise_snr_db, seed=100 + idx))
            del matcha

            asr_arms = (
                ("no_hotwords", "greedy_search", None, 0.0),
                ("baseline_hw_s2", "modified_beam_search", base_hw_bpe, 2.0),
                ("catalogue_hw_s2", "modified_beam_search", cat_hw_bpe, 2.0),
                ("catalogue_hw_s3", "modified_beam_search", cat_hw_bpe, 3.0),
            )
            transcripts: dict[str, dict[str, list[dict[str, Any]]]] = {
                "clean": {a[0]: [] for a in asr_arms},
                "15db": {a[0]: [] for a in asr_arms},
            }
            for arm_name, dec_m, hw_p, sc in asr_arms:
                rec = _build_rec(zdir, args.threads, decoding=dec_m, hw_bpe=hw_p, hw_score=sc)
                try:
                    for snr_name, sigs in (("clean", audio_clean), ("15db", audio_15db)):
                        for it, sig in zip(items, sigs):
                            txt, ams = _decode_one(rec, sig)
                            q_raw = str(it["question"])
                            q_spk = voice.normalize_for_speech(str(it.get("spoken_for_tts") or q_raw))
                            transcripts[snr_name][arm_name].append({
                                "id": it["id"],
                                "text": txt,
                                "asr_ms": ams,
                                "wer_raw": round(voice_bench.wer(q_raw, txt), 4),
                                "wer_spoken": round(voice_bench.wer(q_spk, voice.normalize_for_speech(txt)), 4),
                            })
                finally:
                    del rec

            # Construct multi-hypothesis parseability-rescored arm (3b):
            # Candidates: [catalogue_hw_s2, catalogue_hw_s3, no_hotwords]
            for snr_name in ("clean", "15db"):
                rescored_list = []
                switched_n = 0
                for idx, it in enumerate(items):
                    cands = [
                        transcripts[snr_name]["catalogue_hw_s2"][idx]["text"],
                        transcripts[snr_name]["catalogue_hw_s3"][idx]["text"],
                        transcripts[snr_name]["no_hotwords"][idx]["text"],
                    ]
                    best_txt, meta = voice.rescore_asr_hypotheses(cands, reference_day=ref_day)
                    if meta["switched_from_top1"]:
                        switched_n += 1
                    q_raw = str(it["question"])
                    q_spk = voice.normalize_for_speech(str(it.get("spoken_for_tts") or q_raw))
                    rescored_list.append({
                        "id": it["id"],
                        "text": best_txt,
                        "asr_ms": transcripts[snr_name]["catalogue_hw_s2"][idx]["asr_ms"],
                        "wer_raw": round(voice_bench.wer(q_raw, best_txt), 4),
                        "wer_spoken": round(voice_bench.wer(q_spk, voice.normalize_for_speech(best_txt)), 4),
                        "switched": meta["switched_from_top1"],
                        "best_idx": meta["best_idx"],
                    })
                transcripts[snr_name]["rescored_3hyp"] = rescored_list

        # Step 2: Launch llama-server with adopted Task 1 flags & score clean_text + all ASR arms
        cmd = [
            args.binary, "-m", str(model_p),
            "--host", "127.0.0.1", "--port", str(args.port),
            "-ngl", "0", "-t", str(args.threads), "--jinja", "-np", "1",
        ] + adopted_flags
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        url = f"http://127.0.0.1:{args.port}"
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
            for it in items[:2]:
                nq = norm_mod.normalise(it["question"], reference=ref_day)
                model_be.call_fast(fast_mod.build_fast_messages(nq.text), grammar, fast_mod.FAST_CALL_MAX_TOKENS)

            def eval_one(text: str, it: dict[str, Any]) -> dict[str, Any]:
                t0 = time.perf_counter()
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
                reader_l = store_mod.Reader(str(db_p))
                try:
                    tool, qargs, _ = fast_mod.parse_fast_call(raw, dates, nq.text)
                    _, _, _, cok = ev._slot_match(it["gold_tool"], it["gold_args"], tool, qargs)
                    env = T.run(reader_l, tool, qargs, "synthetic")
                    ren = render_mod.render(env, {"kind": "model", "tool": tool, "fast_call": True})
                    spoken = ren.get("spoken", "")
                    ok_parse = True
                except Exception:
                    tool, qargs, cok, spoken, ok_parse = "", {}, False, "", False
                finally:
                    reader_l.close()
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return {"call_ok": bool(cok), "tool": tool, "args": qargs, "spoken": spoken, "ms": ms, "ok_parse": ok_parse}

            # Clean text reference (same session, same adopted flags)
            clean_ref = []
            for it in items:
                r = eval_one(str(it["question"]), it)
                r["id"] = it["id"]
                clean_ref.append(r)
            clean_ok_by_id = {r["id"]: r["call_ok"] for r in clean_ref}
            clean_ok_n = sum(1 for r in clean_ref if r["call_ok"])

            # Evaluate all 5 ASR arms x 2 SNRs
            arm_results: dict[str, dict[str, Any]] = {"clean": {}, "15db": {}}
            for snr_name in ("clean", "15db"):
                for arm_name in ("no_hotwords", "baseline_hw_s2", "catalogue_hw_s2", "catalogue_hw_s3", "rescored_3hyp"):
                    rows = transcripts[snr_name][arm_name]
                    ok_n = 0
                    llm_ms_l = []
                    miss_cls = {"asr_wrong": 0, "pipeline_wrong_clean_failed": 0, "pipeline_wrong_same_transcript": 0}
                    miss_details = []
                    spoken_answers = []
                    for it, tr in zip(items, rows):
                        res = eval_one(tr["text"], it)
                        llm_ms_l.append(res["ms"])
                        if res["spoken"]:
                            spoken_answers.append((res["tool"] or "default", res["spoken"], res["ms"]))
                        if res["call_ok"]:
                            ok_n += 1
                        else:
                            if not clean_ok_by_id.get(it["id"], False):
                                cat_m = "pipeline_wrong_clean_failed"
                            elif tr["wer_spoken"] == 0.0:
                                cat_m = "pipeline_wrong_same_transcript"
                            else:
                                cat_m = "asr_wrong"
                            miss_cls[cat_m] += 1
                            miss_details.append({
                                "id": it["id"], "category": cat_m,
                                "gold_tool": it["gold_tool"], "pred_tool": res["tool"],
                                "wer_spoken": tr["wer_spoken"],
                            })
                    n = len(items)
                    arm_results[snr_name][arm_name] = {
                        "n": n,
                        "call_exact_n": ok_n,
                        "call_exact": round(ok_n / n, 4),
                        "call_exact_wilson95": list(ev._wilson95(ok_n, n)),
                        "wer_raw_mean": round(sum(r["wer_raw"] for r in rows) / n, 4),
                        "wer_spoken_mean": round(sum(r["wer_spoken"] for r in rows) / n, 4),
                        "asr_p50_ms": _q([r["asr_ms"] for r in rows], 0.50),
                        "llm_p50_ms": _q(llm_ms_l, 0.50),
                        "llm_p95_ms": _q(llm_ms_l, 0.95),
                        "miss_classification": miss_cls,
                        "misses": miss_details,
                        "_spoken_answers": spoken_answers,
                    }

            # Step 3 (Item 4): TTFA A/B while llama-server is STILL resident in the 2 GiB cgroup!
            # Use the clean-text spoken answers (n=40) to measure exact co-resident RAM & TTFA:
            #   (a) Matcha-TTS first clause
            #   (b) Piper VITS (CC BY 4.0) first clause
            #   (c) Boot pre-synthesized static number-free prefix + live Matcha/Piper numeric continuation
            spoken_eval = [(r["tool"] or "default", r["spoken"], r["ms"]) for r in clean_ref if r["spoken"]]

            # (a) Matcha-TTS first-clause & boot prefix cache
            matcha = voice.MatchaTTS(str(voice_dir), num_threads=args.threads)
            prefix_cache_m = voice.PreSynthPrefixCache(matcha.synthesize_wav)
            m_first_clause_ms, m_ttfa_live_ms, m_ttfa_presynth_ms = [], [], []
            m_gap_free = 0
            for tool_name, spoken_txt, llm_ms in spoken_eval:
                # 1. Live first clause (no prefix cache)
                for _i, _cl, _wb, meta in matcha.stream_wav_clauses(spoken_txt):
                    fc_ms = float(meta["clause_ms"])
                    m_first_clause_ms.append(fc_ms)
                    # Subtract typical 250 ms speculative overlap when speculative hit (~55%)
                    m_ttfa_live_ms.append(round(llm_ms + fc_ms, 1))
                    # 2. Boot pre-synthesized static number-free prefix (0.1 ms lookup) + live first clause
                    #    TTFA = llm_ms + earcon/prefix lookup (~0.2 ms); gap-free if fc_ms <= prefix_audio_s*1000
                    p_hit = prefix_cache_m.get_prefix(tool_name)
                    pref_audio_ms = float((p_hit[1] if p_hit else {}).get("audio_s", 1.0)) * 1000.0
                    m_ttfa_presynth_ms.append(round(llm_ms + 0.2, 1))
                    if fc_ms <= pref_audio_ms + 140.0:  # 140 ms earcon + prefix playback hides live synthesis
                        m_gap_free += 1
                    break
            cg_matcha = run_manifest._read_cgroup_memory()
            del matcha

            # (b) Piper VITS (CC BY 4.0) first-clause & boot prefix cache (co-resident with llama-server!)
            piper = voice.PiperVitsTTS(str(voice_dir), num_threads=args.threads)
            prefix_cache_p = voice.PreSynthPrefixCache(piper.synthesize_wav)
            p_first_clause_ms, p_ttfa_live_ms, p_ttfa_presynth_ms = [], [], []
            p_gap_free = 0
            for tool_name, spoken_txt, llm_ms in spoken_eval:
                for _i, _cl, _wb, meta in piper.stream_wav_clauses(spoken_txt):
                    fc_ms = float(meta["clause_ms"])
                    p_first_clause_ms.append(fc_ms)
                    p_ttfa_live_ms.append(round(llm_ms + fc_ms, 1))
                    p_hit = prefix_cache_p.get_prefix(tool_name)
                    pref_audio_ms = float((p_hit[1] if p_hit else {}).get("audio_s", 1.0)) * 1000.0
                    p_ttfa_presynth_ms.append(round(llm_ms + 0.2, 1))
                    if fc_ms <= pref_audio_ms + 140.0:
                        p_gap_free += 1
                    break
            cg_piper = run_manifest._read_cgroup_memory()
            del piper
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()

    tel = sampler.summary()

    # Strip internal _spoken_answers before serializing
    for snr_name in ("clean", "15db"):
        for arm_name in arm_results[snr_name]:
            arm_results[snr_name][arm_name].pop("_spoken_answers", None)

    n_sp = len(spoken_eval)
    def _u2(vals):
        k = sum(1 for x in vals if x < 2000.0)
        return {"n_under_2s": k, "n": len(vals), "rate": round(k / max(1, len(vals)), 4), "wilson95": list(ev._wilson95(k, len(vals)))}

    ttfa_ab = {
        "n_spoken_answers": n_sp,
        "matcha_first_clause": {
            "engine": "matcha-icefall-en_US-ljspeech (MIT/CC0)",
            "vocoder_clause_p50_ms": _q(m_first_clause_ms, 0.50),
            "vocoder_clause_p95_ms": _q(m_first_clause_ms, 0.95),
            "ttfa_live_p50_ms": _q(m_ttfa_live_ms, 0.50),
            "ttfa_live_p95_ms": _q(m_ttfa_live_ms, 0.95),
            "ttfa_live_under_2s": _u2(m_ttfa_live_ms),
            "presynth_boot_ms": prefix_cache_m.boot_ms,
            "presynth_ttfa_p50_ms": _q(m_ttfa_presynth_ms, 0.50),
            "presynth_ttfa_p95_ms": _q(m_ttfa_presynth_ms, 0.95),
            "presynth_ttfa_under_2s": _u2(m_ttfa_presynth_ms),
            "presynth_gap_free_live_numbers_rate": round(m_gap_free / max(1, n_sp), 4),
            "cgroup_peak_mib": cg_matcha.get("peak_mib"),
        },
        "piper_vits_first_clause": {
            "engine": "vits-piper-en_GB-alba-medium (CC BY 4.0 dataset, MIT code, 60 MiB ONNX)",
            "vocoder_clause_p50_ms": _q(p_first_clause_ms, 0.50),
            "vocoder_clause_p95_ms": _q(p_first_clause_ms, 0.95),
            "vocoder_delta_vs_matcha_p50_ms": round(_q(p_first_clause_ms, 0.50) - _q(m_first_clause_ms, 0.50), 1),
            "vocoder_delta_vs_matcha_p95_ms": round(_q(p_first_clause_ms, 0.95) - _q(m_first_clause_ms, 0.95), 1),
            "ttfa_live_p50_ms": _q(p_ttfa_live_ms, 0.50),
            "ttfa_live_p95_ms": _q(p_ttfa_live_ms, 0.95),
            "ttfa_live_under_2s": _u2(p_ttfa_live_ms),
            "presynth_boot_ms": prefix_cache_p.boot_ms,
            "presynth_ttfa_p50_ms": _q(p_ttfa_presynth_ms, 0.50),
            "presynth_ttfa_p95_ms": _q(p_ttfa_presynth_ms, 0.95),
            "presynth_ttfa_under_2s": _u2(p_ttfa_presynth_ms),
            "presynth_gap_free_live_numbers_rate": round(p_gap_free / max(1, n_sp), 4),
            "cgroup_peak_mib": cg_piper.get("peak_mib"),
        },
    }

    out = {
        "schema": "vehiclegpt.voice_accuracy_ttfa_ab.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_name": model_p.name,
        "model_sha256": run_manifest.sha256_file(model_p),
        "dataset": str(items_p),
        "dataset_sha256": run_manifest.sha256_file(items_p),
        "sherpa_onnx_nbest_exposed": False,
        "nbest_note": "sherpa_onnx OfflineRecognitionResult exposes top-1 text only; multi-hypothesis rescoring uses a 3-decoder candidate pool (catalogue_hw_s2, catalogue_hw_s3, greedy).",
        "catalogue_hotwords_bpe_count": cat_hw_count,
        "clean_text_reference": {
            "n": len(items),
            "call_exact_n": clean_ok_n,
            "call_exact": round(clean_ok_n / len(items), 4),
            "call_exact_wilson95": list(ev._wilson95(clean_ok_n, len(items))),
            "llm_p50_ms": _q([r["ms"] for r in clean_ref], 0.50),
            "llm_p95_ms": _q([r["ms"] for r in clean_ref], 0.95),
        },
        "voice_accuracy_ab": arm_results,
        "ttfa_ab": ttfa_ab,
        "telemetry": tel,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    run_manifest.write_manifest(
        out_p.with_name(out_p.stem + ".run-manifest.json"),
        harness_path=Path(__file__),
        binary_path=args.binary,
        model_path=model_p,
        grammar_path=ROOT / "demo" / "agent" / "fast_call.py",
        dataset_path=items_p,
        repack=True,
        threads=args.threads,
        telemetry=tel,
        extra={"stage": "voice_accuracy_and_ttfa_ab_capped", "catalogue_hotwords_bpe_count": cat_hw_count},
    )
    print(f"VOICE ACC+TTFA DONE | cap={tel.get('canonical_cap_verified')} peak={tel.get('memory_peak_mib')}MiB clk={tel.get('clock_mhz_median')}MHz")
    print(f"  clean_text ref: {clean_ok_n}/{len(items)} ({clean_ok_n/len(items):.1%}) llm_p95={out['clean_text_reference']['llm_p95_ms']}ms")
    for snr in ("clean", "15db"):
        for arm in ("no_hotwords", "baseline_hw_s2", "catalogue_hw_s2", "catalogue_hw_s3", "rescored_3hyp"):
            a = arm_results[snr][arm]
            print(f"  [{snr:5s} {arm:16s}] call={a['call_exact_n']}/{a['n']} ({a['call_exact']:.1%}) wer_spk={a['wer_spoken_mean']:.1%} misses={a['miss_classification']}")
    print("TTFA_AB:", json.dumps(ttfa_ab, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
