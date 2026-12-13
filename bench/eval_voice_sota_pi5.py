#!/usr/bin/env python3
"""SOTA Offline Voice Eval on Pi 5 (inside 2 GiB / 0-swap / 2-core cgroup):
  - ASR : sherpa-onnx Zipformer-EN int8 (70 MB, Apache-2.0) + Aho-Corasick automotive hotwords
  - VAD : Silero VAD v5 (644 KB, MIT) per-stage latency logged
  - TTS : Two genuinely distinct offline English speakers:
          (1) US English — Matcha-TTS (matcha-icefall-en_US-ljspeech, MIT/CC0)
          (2) UK English — Piper VITS (vits-piper-en_GB-alba-medium, MIT/CC0)
  - SLM : Frozen ship model (MiniCPM5-1B-fastcall-Q4_0.gguf, UNAIDED, fast_call=True, grammar ON)

Evaluates `bench/ood_r2/ood_v1_spoken_en.jsonl` (n=40 English slices, excluding asr_noise & hinglish),
clean + 15 dB cabin noise for BOTH speakers, reporting WER/CER, silent_wrong, slot retention,
per-stage VAD/ASR/LLM/E2E latency, and verified 2 GiB / 0-swap cgroup telemetry.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import statistics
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
from bench import eval_voice_ood as vo  # noqa: E402
from bench import run_manifest  # noqa: E402
from demo import smoke_live, store, voice, voice_bench  # noqa: E402
from demo.llm import LlamaClient  # noqa: E402

# Generic automotive domain glossary for Aho-Corasick contextual biasing (NEVER mined from ood_v1)
GENERIC_AUTO_HOTWORDS = """B M S :2.5
D T C :2.5
Q N X :2.5
A D A S :2.0
S O C :2.5
E C U :2.0
C A N :1.8
V I N :2.0
BATTERY :1.5
TEMPERATURE :1.5
OVERHEATING :2.0
DISENGAGEMENT :2.0
TAKEOVER :2.0
CONSUMPTION :1.5
KILOWATT :1.5
HIGHWAY :1.2
ANOMALIES :1.8
WARNING :1.5
FAULT :1.5
CHARGE :1.2
RANGE :1.2
SPEED :1.2
"""


def _encode_bpe_hotwords(tokens_path: Path, raw_hotwords: str, out_path: Path) -> Path:
    vocab: set[str] = set()
    for line in tokens_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if parts:
            vocab.add(parts[0])
    encoded_lines: list[str] = []
    for raw in raw_hotwords.strip().splitlines():
        raw = raw.strip()
        if not raw:
            continue
        if ":" in raw:
            word_part, boost = raw.rsplit(":", 1)
            word_part = word_part.strip().upper()
            boost = boost.strip()
        else:
            word_part, boost = raw.upper(), "1.5"
        pieces: list[str] = []
        ok = True
        for w in word_part.split():
            s = "\u2581" + w
            i = 0
            while i < len(s):
                matched = None
                for j in range(len(s), i, -1):
                    cand = s[i:j]
                    if cand in vocab:
                        matched = cand
                        break
                if matched is None:
                    ok = False
                    break
                pieces.append(matched)
                i += len(matched)
            if not ok:
                break
        if ok and pieces:
            encoded_lines.append(f"{' '.join(pieces)} :{boost}")
    out_path.write_text("\n".join(encoded_lines) + "\n", encoding="utf-8")
    return out_path


def _build_zipformer_asr(voice_dir: Path, hotwords_path: Path, threads: int = 2) -> sherpa_onnx.OfflineRecognizer:
    zdir = voice_dir / "sherpa-onnx-zipformer-en-2023-06-26"
    bpe_hw = _encode_bpe_hotwords(zdir / "tokens.txt", hotwords_path.read_text(encoding="utf-8"), hotwords_path.with_suffix(".bpe.txt"))
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(zdir / "encoder-epoch-99-avg-1.int8.onnx"),
        decoder=str(zdir / "decoder-epoch-99-avg-1.int8.onnx"),
        joiner=str(zdir / "joiner-epoch-99-avg-1.int8.onnx"),
        tokens=str(zdir / "tokens.txt"),
        num_threads=threads,
        sample_rate=16000,
        feature_dim=80,
        decoding_method="modified_beam_search",
        hotwords_file=str(bpe_hw),
        hotwords_score=2.0,
        provider="cpu",
    )


def _build_silero_vad(voice_dir: Path, threads: int = 1) -> sherpa_onnx.VoiceActivityDetector:
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(voice_dir / "silero_vad.onnx")
    cfg.silero_vad.threshold = 0.4
    cfg.silero_vad.min_silence_duration = 0.25
    cfg.silero_vad.min_speech_duration = 0.1
    cfg.sample_rate = 16000
    cfg.num_threads = threads
    cfg.provider = "cpu"
    return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)


def _build_piper_uk_tts(voice_dir: Path, threads: int = 2) -> sherpa_onnx.OfflineTts:
    pdir = voice_dir / "vits-piper-en_GB-alba-medium"
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(pdir / "en_GB-alba-medium.onnx"),
                tokens=str(pdir / "tokens.txt"),
                lexicon=str(voice_dir / "lexicon-en-us.txt"),
                data_dir=str(pdir / "espeak-ng-data"),
            ),
            num_threads=threads,
            provider="cpu",
        )
    )
    return sherpa_onnx.OfflineTts(cfg)


def _run_vad_ms(vad: sherpa_onnx.VoiceActivityDetector, samples_16k: list[float]) -> float:
    t0 = time.perf_counter()
    vad.reset()
    win = 512
    for i in range(0, len(samples_16k), win):
        chunk = samples_16k[i:i + win]
        if len(chunk) < win:
            chunk = chunk + [0.0] * (win - len(chunk))
        vad.accept_waveform(chunk)
    vad.flush()
    while not vad.empty():
        vad.pop()
    return round((time.perf_counter() - t0) * 1000.0, 2)


def _transcribe_zipformer(rec: sherpa_onnx.OfflineRecognizer, samples_16k: list[float]) -> tuple[str, float, float]:
    dur_s = max(0.01, len(samples_16k) / 16000.0)
    t0 = time.perf_counter()
    s = rec.create_stream()
    s.accept_waveform(16000, samples_16k)
    rec.decode_stream(s)
    elapsed_s = time.perf_counter() - t0
    txt = (s.result.text or "").strip()
    if txt and txt == txt.upper():
        txt = txt.lower()
    txt = voice.normalize_asr_transcript(txt)
    return txt, round(elapsed_s * 1000.0, 1), round(elapsed_s / dur_s, 3)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SOTA Zipformer+Hotwords+SileroVAD 2-speaker voice eval on Pi 5.")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--db", default=store.DEFAULT_DB)
    ap.add_argument("--items", default="bench/ood_r2/ood_v1_spoken_en.jsonl")
    ap.add_argument("--voice-dir", default="/home/hermoine/vehiclegpt/voice/models")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--load-mode", default="dio")
    ap.add_argument("--flash-attn", default="on")
    ap.add_argument("--noise-snr-db", type=float, default=15.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    items_path = Path(args.items)
    items = ev.load_all_items(items_path)
    voice_dir = Path(args.voice_dir)
    model_path = Path(args.model)

    with run_manifest.SystemTelemetrySampler(repack=True, threads=args.threads) as sampler:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as hw_f:
            hw_f.write(GENERIC_AUTO_HOTWORDS)
            hw_path = Path(hw_f.name)
        try:
            rec = _build_zipformer_asr(voice_dir, hw_path, threads=args.threads)
            vad = _build_silero_vad(voice_dir, threads=1)
            us_eng = voice.VoiceEngine(voice_dir=str(voice_dir), num_threads=args.threads)
            uk_tts = _build_piper_uk_tts(voice_dir, threads=args.threads)

            # Synthesize + VAD + Zipformer-Hotwords ASR for BOTH distinct speakers (clean + 15 dB)
            bundles: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {
                "us_matcha_clean": ([], []),
                "us_matcha_15db": ([], []),
                "uk_piper_clean": ([], []),
                "uk_piper_15db": ([], []),
            }
            vad_ms_all: list[float] = []

            print(f"Synthesizing & transcribing {len(items)} items x 2 distinct speakers (US Matcha + UK Piper Alba) -> Silero VAD -> Zipformer-EN int8 + hotwords...", flush=True)
            for idx, it in enumerate(items):
                q = str(it["question"])
                tts_in = str(it.get("spoken_for_tts") or q)
                q_spoken = voice.normalize_for_speech(tts_in)

                # Speaker 1: US Matcha-TTS
                us_wav, _ = us_eng.synthesize_wav(tts_in)
                us_16k, _ = voice.decode_wav_mono_float(us_wav, target_sr=16000)
                us_16k_noisy = voice_bench.add_cabin_noise(us_16k, 16000, snr_db=args.noise_snr_db, seed=100 + idx)

                # Speaker 2: UK Piper VITS Alba
                uk_aud = uk_tts.generate(tts_in, sid=0, speed=1.0)
                uk_16k = voice._resample_linear(list(uk_aud.samples), int(uk_aud.sample_rate), 16000)
                uk_16k_noisy = voice_bench.add_cabin_noise(uk_16k, 16000, snr_db=args.noise_snr_db, seed=200 + idx)

                for bname, sig in (
                    ("us_matcha_clean", us_16k),
                    ("us_matcha_15db", us_16k_noisy),
                    ("uk_piper_clean", uk_16k),
                    ("uk_piper_15db", uk_16k_noisy),
                ):
                    vms = _run_vad_ms(vad, sig)
                    vad_ms_all.append(vms)
                    txt, ams, rtf = _transcribe_zipformer(rec, sig)
                    meta = {
                        "tts_input": tts_in,
                        "transcript": txt,
                        "wer_raw": round(voice_bench.wer(q, txt), 4),
                        "wer_spoken": round(voice_bench.wer(q_spoken, voice.normalize_for_speech(txt)), 4),
                        "cer_raw": round(vo.cer(q, txt), 4),
                        "vad_ms": vms,
                        "asr_ms": round(ams + vms, 1),
                        "asr_only_ms": ams,
                        "asr_rtf": rtf,
                    }
                    it_copy = dict(it)
                    it_copy["question"] = txt
                    bundles[bname][0].append(it_copy)
                    bundles[bname][1].append(meta)

            del rec, vad, us_eng, uk_tts
        finally:
            hw_path.unlink(missing_ok=True)

        # Evaluate FROZEN ship model (UNAIDED) on clean_text + all 4 speaker/noise bundles
        ref_dt = dt.datetime(2026, 10, 21, 12, 0, tzinfo=dt.timezone.utc)
        proc, llm_base = smoke_live.start_server(
            args.binary, str(model_path), args.port, args.threads, args.ctx,
            load_mode=args.load_mode, flash_attn=args.flash_attn,
        )
        try:
            llm = LlamaClient(llm_base, id_slot=0)
            p_clean = ev.run_pass(items, args.db, llm, fast_call=True, unaided=True, ref_dt=ref_dt)
            p_clean["pass_name"] = "clean_text"
            p_clean = vo._summarize_voice_pass(p_clean, p_clean["records"], None)

            passes = [p_clean]
            for bname in ("us_matcha_clean", "us_matcha_15db", "uk_piper_clean", "uk_piper_15db"):
                bitems, bmeta = bundles[bname]
                pr = ev.run_pass(bitems, args.db, llm, fast_call=True, unaided=True, ref_dt=ref_dt)
                pr["pass_name"] = f"{bname}_synthetic_audio"
                pr = vo._summarize_voice_pass(pr, p_clean["records"], bmeta)
                passes.append(pr)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()

    tel = sampler.summary()
    out = {
        "schema": "vehiclegpt.voice_sota_2speaker.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "audio_source": "synthetic_audio",
        "asr_engine": "sherpa-onnx-zipformer-en-2023-06-26 (int8, Apache-2.0) + Aho-Corasick generic automotive hotwords",
        "vad_engine": "silero_vad.onnx (MIT)",
        "vad_p50_ms": ev._quantile(vad_ms_all, 0.50),
        "vad_p95_ms": ev._quantile(vad_ms_all, 0.95),
        "tts_speakers": {
            "us": "matcha-icefall-en_US-ljspeech (MIT/CC0)",
            "uk": "vits-piper-en_GB-alba-medium (MIT/CC0)",
        },
        "model_name": model_path.name,
        "model_sha256": run_manifest.sha256_file(model_path),
        "dataset": str(items_path.resolve().relative_to(ROOT)) if items_path.resolve().is_relative_to(ROOT) else str(items_path),
        "dataset_sha256": run_manifest.sha256_file(items_path),
        "n_items": len(items),
        "telemetry": tel,
        "passes": passes,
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
        extra={"stage": "SOTA_voice_2speaker", "audio_source": "synthetic_audio", "asr": "zipformer-en-int8+hotwords", "vad": "silero_vad"},
    )
    print(f"SOTA VOICE DONE | cap_ok={tel['canonical_cap_verified']} peak={tel['memory_peak_mib']}MiB vad_p50={out['vad_p50_ms']}ms")
    for p in passes:
        ws = f" wer_raw={p['wer_raw_mean']:.1%} wer_spk={p['wer_spoken_mean']:.1%} asr_p50={p['asr_p50_ms']}ms e2e_p50={p['e2e_voice_p50_ms']}ms e2e_p95={p['e2e_voice_p95_ms']}ms" if "wer_raw_mean" in p else ""
        print(f"  [{p['pass_name']:32s}] call={p['call_exact']:.1%} CI={[round(x*100,1) for x in p['call_exact_wilson95']]} sw={p['silent_wrong_count']}/{p['n']} ({p['silent_wrong_rate']:.1%}){ws}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
