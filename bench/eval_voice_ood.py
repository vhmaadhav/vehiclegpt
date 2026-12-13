#!/usr/bin/env python3
"""Stage 3: Offline synthetic TTS -> ASR round-trip eval on frozen ood_v1 (excluding asr_noise).

Evaluates the FROZEN ship model (UNAIDED, fast_call=True, grammar ON) on three paired passes
over the exact same 50 items (all ood_v1 slices except `asr_noise`):
  1. `clean_text`                      — clean reference text baseline
  2. `asr_clean_synthetic_audio`       — Matcha-TTS -> 16 kHz PCM16 -> Moonshine Tiny int8 ASR
  3. `asr_noisy_15db_synthetic_audio`  — Matcha-TTS -> 16 kHz + 15 dB cabin noise -> Moonshine Tiny int8 ASR

Reports per-slice & overall WER (raw & spoken-form), CER, slot/date retention,
call_exact / tool_exact with 95% Wilson CIs, error breakdowns, and ASR + LLM latency.
All audio results are explicitly labelled "synthetic_audio".
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import eval_fast_call_accuracy as ev  # noqa: E402
from bench import run_manifest  # noqa: E402
from demo import smoke_live, store, voice, voice_bench  # noqa: E402
from demo.llm import LlamaClient  # noqa: E402

OOD_V1_PATH = ROOT / "bench" / "ood_r2" / "ood_v1.jsonl"
DEFAULT_EXCLUDE = ("asr_noise",)


def cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate via Levenshtein distance on lowercased stripped text."""
    ref = " ".join((reference or "").lower().split())
    hyp = " ".join((hypothesis or "").lower().split())
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        prev = dp[0]
        dp[0] = i
        for j, hc in enumerate(hyp, 1):
            cur = dp[j]
            cost = 0 if rc == hc else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[-1] / float(len(ref))


def _summarize_voice_pass(
    pass_result: dict[str, Any],
    clean_records: list[dict[str, Any]],
    asr_meta: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Augment a run_pass result with WER/CER, slot retention, and E2E voice latency."""
    recs = pass_result["records"]
    n = len(recs)
    clean_by_idx = {i: r for i, r in enumerate(clean_records)}

    by_slice_extra: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "n": 0,
            "wer_raw": [],
            "wer_spoken": [],
            "cer_raw": [],
            "asr_ms": [],
            "e2e_ms": [],
            "dates_ok": 0,
            "clean_dates_ok": 0,
            "dates_retained_given_clean": 0,
            "slot_all_ok": 0,
            "clean_slot_all_ok": 0,
            "slot_retained_given_clean": 0,
            "clean_call_ok": 0,
            "call_retained_given_clean": 0,
        }
    )

    all_wer_raw: list[float] = []
    all_wer_spoken: list[float] = []
    all_cer_raw: list[float] = []
    all_asr_ms: list[float] = []
    all_e2e_ms: list[float] = []
    tot_dates_ok = 0
    tot_clean_dates_ok = 0
    tot_dates_ret = 0
    tot_slot_all_ok = 0
    tot_clean_slot_all_ok = 0
    tot_slot_ret = 0
    tot_clean_call_ok = 0
    tot_call_ret = 0

    for i, rec in enumerate(recs):
        sl = str(rec.get("vtype") or rec.get("slice") or "all")
        b = by_slice_extra[sl]
        b["n"] += 1
        c = clean_by_idx[i]

        d_ok = (not rec["refused"]) and (not rec["date_err"])
        c_d_ok = (not c["refused"]) and (not c["date_err"])
        s_all_ok = bool(rec["slot_ok"]) and d_ok
        c_s_all_ok = bool(c["slot_ok"]) and c_d_ok
        c_call_ok = bool(c["call_ok"])

        if d_ok:
            b["dates_ok"] += 1
            tot_dates_ok += 1
        if c_d_ok:
            b["clean_dates_ok"] += 1
            tot_clean_dates_ok += 1
            if d_ok:
                b["dates_retained_given_clean"] += 1
                tot_dates_ret += 1
        if s_all_ok:
            b["slot_all_ok"] += 1
            tot_slot_all_ok += 1
        if c_s_all_ok:
            b["clean_slot_all_ok"] += 1
            tot_clean_slot_all_ok += 1
            if s_all_ok:
                b["slot_retained_given_clean"] += 1
                tot_slot_ret += 1
        if c_call_ok:
            b["clean_call_ok"] += 1
            tot_clean_call_ok += 1
            if rec["call_ok"]:
                b["call_retained_given_clean"] += 1
                tot_call_ret += 1

        if asr_meta is not None:
            am = asr_meta[i]
            llm_ms = float(rec.get("ms") if "ms" in rec else rec.get("latency_ms", 0.0))
            if "tts_input" in am:
                rec["tts_input"] = am["tts_input"]
            rec["asr_transcript"] = am["transcript"]
            rec["wer_raw"] = am["wer_raw"]
            rec["wer_spoken"] = am["wer_spoken"]
            rec["cer_raw"] = am["cer_raw"]
            rec["asr_ms"] = am["asr_ms"]
            rec["e2e_voice_ms"] = round(am["asr_ms"] + llm_ms, 1)
            b["wer_raw"].append(am["wer_raw"])
            b["wer_spoken"].append(am["wer_spoken"])
            b["cer_raw"].append(am["cer_raw"])
            b["asr_ms"].append(am["asr_ms"])
            b["e2e_ms"].append(rec["e2e_voice_ms"])
            all_wer_raw.append(am["wer_raw"])
            all_wer_spoken.append(am["wer_spoken"])
            all_cer_raw.append(am["cer_raw"])
            all_asr_ms.append(am["asr_ms"])
            all_e2e_ms.append(rec["e2e_voice_ms"])

    pass_result["date_retention_rate"] = round(tot_dates_ok / max(1, n), 4)
    pass_result["date_retention_given_clean_ok"] = round(tot_dates_ret / max(1, tot_clean_dates_ok), 4)
    pass_result["slot_retention_rate"] = round(tot_slot_all_ok / max(1, n), 4)
    pass_result["slot_retention_given_clean_ok"] = round(tot_slot_ret / max(1, tot_clean_slot_all_ok), 4)
    pass_result["call_retention_given_clean_ok"] = round(tot_call_ret / max(1, tot_clean_call_ok), 4)
    if asr_meta is not None:
        pass_result["wer_raw_mean"] = round(statistics.mean(all_wer_raw), 4)
        pass_result["wer_spoken_mean"] = round(statistics.mean(all_wer_spoken), 4)
        pass_result["cer_raw_mean"] = round(statistics.mean(all_cer_raw), 4)
        pass_result["asr_p50_ms"] = ev._quantile(all_asr_ms, 0.50)
        pass_result["asr_p95_ms"] = ev._quantile(all_asr_ms, 0.95)
        pass_result["e2e_voice_p50_ms"] = ev._quantile(all_e2e_ms, 0.50)
        pass_result["e2e_voice_p95_ms"] = ev._quantile(all_e2e_ms, 0.95)
        pass_result["e2e_under_2s_rate"] = round(sum(1 for x in all_e2e_ms if x <= 2000.0) / max(1, n), 4)

    for sl, sm in pass_result["by_slice"].items():
        b = by_slice_extra[sl]
        sm["date_retention_rate"] = round(b["dates_ok"] / max(1, b["n"]), 4)
        sm["date_retention_given_clean_ok"] = round(b["dates_retained_given_clean"] / max(1, b["clean_dates_ok"]), 4)
        sm["slot_retention_rate"] = round(b["slot_all_ok"] / max(1, b["n"]), 4)
        sm["slot_retention_given_clean_ok"] = round(b["slot_retained_given_clean"] / max(1, b["clean_slot_all_ok"]), 4)
        sm["call_retention_given_clean_ok"] = round(b["call_retained_given_clean"] / max(1, b["clean_call_ok"]), 4)
        if asr_meta is not None:
            sm["wer_raw_mean"] = round(statistics.mean(b["wer_raw"]), 4)
            sm["wer_spoken_mean"] = round(statistics.mean(b["wer_spoken"]), 4)
            sm["cer_raw_mean"] = round(statistics.mean(b["cer_raw"]), 4)
            sm["asr_p50_ms"] = ev._quantile(b["asr_ms"], 0.50)
            sm["e2e_voice_p50_ms"] = ev._quantile(b["e2e_ms"], 0.50)

    return pass_result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 3: Offline synthetic TTS -> ASR eval on frozen ood_v1.")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--db", default=store.DEFAULT_DB)
    ap.add_argument("--items", default=str(OOD_V1_PATH))
    ap.add_argument("--exclude-slices", nargs="*", default=list(DEFAULT_EXCLUDE))
    ap.add_argument("--spoken-field", default=None, help="Optional JSON field with pre-rendered spoken text for TTS (e.g. spoken_for_tts)")
    ap.add_argument("--tts-speed", type=float, default=1.0, help="Matcha-TTS speaking speed (e.g. 1.0 or 1.15)")
    ap.add_argument("--n-probs", type=int, default=0, help="Request top-k logprobs from llama-server (A2/A3)")
    ap.add_argument("--clarify-margin", type=float, default=0.0, help="Frozen dev margin threshold for clarify gate (A2/A3)")
    ap.add_argument("--voice-dir", default=voice.DEFAULT_VOICE_DIR)
    ap.add_argument("--voice-threads", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--load-mode", default="dio", choices=["default", "dio", "mmap"])
    ap.add_argument("--flash-attn", default="on", choices=["on", "off", "auto"])
    ap.add_argument("--noise-snr-db", type=float, default=15.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    items_path = Path(args.items)
    all_items = ev.load_all_items(items_path)
    exclude = set(args.exclude_slices)
    items = [it for it in all_items if str(it.get("slice") or it.get("vtype") or "") not in exclude]
    if not items:
        raise SystemExit("No items left after slice exclusion")

    ds_sha = hashlib.sha256(items_path.read_bytes()).hexdigest()
    model_sha = hashlib.sha256(Path(args.model).read_bytes()).hexdigest()

    # 1. Offline synthetic TTS -> ASR pass (clean + 15 dB cabin noise)
    eng = voice.VoiceEngine(voice_dir=args.voice_dir, num_threads=args.voice_threads)
    st = eng.status()
    if not (st.get("asr") and st.get("tts")):
        raise SystemExit(f"VoiceEngine incomplete: {st}")

    clean_asr_items: list[dict[str, Any]] = []
    noisy_asr_items: list[dict[str, Any]] = []
    clean_asr_meta: list[dict[str, Any]] = []
    noisy_asr_meta: list[dict[str, Any]] = []
    tts_ms_all: list[float] = []

    print(f"Synthesizing & transcribing {len(items)} items (synthetic_audio: Matcha-TTS -> Moonshine Tiny int8, spoken_field={args.spoken_field})...", flush=True)
    for idx, it in enumerate(items):
        q = str(it["question"])
        tts_in = str(it.get(args.spoken_field) or q) if args.spoken_field else q
        q_spoken = voice.normalize_for_speech(tts_in)
        wav_bytes, tts_meta = eng.synthesize_wav(tts_in, speed=args.tts_speed)
        tts_ms_all.append(float(tts_meta.get("total_ms") or 0.0))

        samples_16k, sr16 = voice.decode_wav_mono_float(wav_bytes, target_sr=16000)
        clean_wav = voice.encode_wav_pcm16(samples_16k, sr16)
        noisy_samples = voice_bench.add_cabin_noise(samples_16k, sr16, snr_db=args.noise_snr_db, seed=100 + idx)
        noisy_wav = voice.encode_wav_pcm16(noisy_samples, sr16)

        asr_c = eng.transcribe_wav(clean_wav)
        asr_n = eng.transcribe_wav(noisy_wav)

        txt_c = str(asr_c.get("text") or "")
        txt_n = str(asr_n.get("text") or "")

        clean_asr_meta.append({
            "tts_input": tts_in,
            "transcript": txt_c,
            "wer_raw": round(voice_bench.wer(q, txt_c), 4),
            "wer_spoken": round(voice_bench.wer(q_spoken, voice.normalize_for_speech(txt_c)), 4),
            "cer_raw": round(cer(q, txt_c), 4),
            "asr_ms": round(float(asr_c.get("asr_ms") or 0.0), 1),
            "asr_rtf": round(float(asr_c.get("rtf") or 0.0), 3),
        })
        noisy_asr_meta.append({
            "tts_input": tts_in,
            "transcript": txt_n,
            "wer_raw": round(voice_bench.wer(q, txt_n), 4),
            "wer_spoken": round(voice_bench.wer(q_spoken, voice.normalize_for_speech(txt_n)), 4),
            "cer_raw": round(cer(q, txt_n), 4),
            "asr_ms": round(float(asr_n.get("asr_ms") or 0.0), 1),
            "asr_rtf": round(float(asr_n.get("rtf") or 0.0), 3),
        })

        it_c = dict(it)
        it_c["question"] = txt_c
        clean_asr_items.append(it_c)

        it_n = dict(it)
        it_n["question"] = txt_n
        noisy_asr_items.append(it_n)

    # Free voice engine before starting llama-server so RAM stays clean under 2 GiB
    del eng

    # 2. Evaluate FROZEN ship model (UNAIDED, fast_call=True) on clean text + clean ASR + noisy ASR
    model_path = Path(args.model)
    ref_dt = dt.datetime(2026, 10, 21, 12, 0, tzinfo=dt.timezone.utc)
    proc, llm_base = smoke_live.start_server(
        args.binary, str(model_path), args.port, args.threads, args.ctx,
        load_mode=args.load_mode, flash_attn=args.flash_attn,
    )
    try:
        import os as _os
        if args.n_probs > 0:
            _os.environ["VGPT_N_PROBS"] = str(args.n_probs)
        if args.clarify_margin > 0:
            _os.environ["VGPT_CLARIFY_MARGIN"] = str(args.clarify_margin)
        llm = LlamaClient(llm_base, id_slot=0)

        p_clean_text = ev.run_pass(items, args.db, llm, fast_call=True, unaided=True, ref_dt=ref_dt)
        p_clean_text["pass_name"] = "clean_text"
        p_clean_text = _summarize_voice_pass(p_clean_text, p_clean_text["records"], None)

        p_asr_clean = ev.run_pass(clean_asr_items, args.db, llm, fast_call=True, unaided=True, ref_dt=ref_dt)
        p_asr_clean["pass_name"] = "asr_clean_synthetic_audio"
        p_asr_clean = _summarize_voice_pass(p_asr_clean, p_clean_text["records"], clean_asr_meta)

        p_asr_noisy = ev.run_pass(noisy_asr_items, args.db, llm, fast_call=True, unaided=True, ref_dt=ref_dt)
        p_asr_noisy["pass_name"] = "asr_noisy_15db_synthetic_audio"
        p_asr_noisy = _summarize_voice_pass(p_asr_noisy, p_clean_text["records"], noisy_asr_meta)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()

    out_data = {
        "schema": "vehiclegpt.voice_ood_eval.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "audio_source": "synthetic_audio",
        "audio_pipeline": "offline Matcha-TTS (matcha-icefall-en_US-ljspeech) -> 16 kHz PCM16 -> Moonshine Tiny int8 ASR (sherpa-onnx)",
        "noise_snr_db": args.noise_snr_db,
        "voice_engines": st.get("engines"),
        "tts_total_p50_ms": ev._quantile(tts_ms_all, 0.50),
        "tts_total_p95_ms": ev._quantile(tts_ms_all, 0.95),
        "model_name": model_path.name,
        "model_sha256": model_sha,
        "ship_mode": "unaided (VGPT_CALL_GUARD=off, VGPT_CALL_CONSTRAINT=free, fast_call=True, grammar=ON)",
        "dataset": str(items_path.resolve().relative_to(ROOT)) if items_path.resolve().is_relative_to(ROOT) else str(items_path),
        "dataset_sha256": ds_sha,
        "excluded_slices": sorted(exclude),
        "included_slices": sorted({str(it.get("slice") or it.get("vtype") or "") for it in items}),
        "n_items": len(items),
        "passes": [p_clean_text, p_asr_clean, p_asr_noisy],
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    grammar_path = ROOT / "demo" / "agent" / "fast_call.py"
    manifest_p = out_p.with_name(out_p.stem + ".run-manifest.json")
    run_manifest.write_manifest(
        manifest_p,
        harness_path=Path(__file__),
        binary_path=args.binary,
        model_path=model_path,
        grammar_path=grammar_path,
        dataset_path=items_path,
        extra={
            "audio_source": "synthetic_audio",
            "voice_engines": st.get("engines"),
            "excluded_slices": sorted(exclude),
            "n_items": len(items),
            "noise_snr_db": args.noise_snr_db,
            "ship_mode": "unaided",
            "threads": args.threads,
            "ctx": args.ctx,
            "load_mode": args.load_mode,
            "flash_attn": args.flash_attn,
        },
    )

    for p in out_data["passes"]:
        wer_s = f" wer_raw={p['wer_raw_mean']:.1%} wer_spk={p['wer_spoken_mean']:.1%} cer={p['cer_raw_mean']:.1%} asr_p50={p['asr_p50_ms']}ms e2e_p50={p['e2e_voice_p50_ms']}ms" if "wer_raw_mean" in p else ""
        print(
            f"[{p['pass_name']}] call={p['call_exact']:.1%} CI={p['call_exact_wilson95']} "
            f"tool={p['tool_exact']:.1%} slot_ret={p['slot_retention_rate']:.1%} "
            f"(given_clean={p['slot_retention_given_clean_ok']:.1%}) "
            f"date_ret={p['date_retention_rate']:.1%} llm_p50={p['latency_p50_ms']}ms{wer_s}"
        )
    print(f"Wrote {out_p} and {manifest_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
