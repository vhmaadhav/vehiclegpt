"""Benchmark offline Moonshine Tiny ASR + Matcha-TTS on 30 vehicle commands (clean + 15 dB cabin noise).

Usage:
  /path/to/voice/.venv/bin/python -m demo.voice_bench
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import resource
import statistics
import subprocess
import time

from . import voice
from .pipeline import Pipeline
from .store import DEFAULT_DB

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results", "voice")

# 30 realistic voice commands spanning all 9 tool families + relative dates
VOICE_COMMANDS: list[tuple[str, str]] = [
    ("What was the daily average battery temperature between 2026-10-03 and 2026-10-07?", "synthetic"),
    ("Show the daily average speed between 2026-10-01 and 2026-10-05.", "synthetic"),
    ("What was the daily average state of charge yesterday?", "ev_diag"),
    ("Show the daily average range last week.", "ev_diag"),
    ("Give me the daily average battery temperature in the last 5 days.", "ev_diag"),
    ("When did range show the largest drop between 2026-10-01 and 2026-10-08?", "synthetic"),
    ("Which day had the biggest state of charge decline between 2026-10-10 and 2026-10-20?", "ev_diag"),
    ("When did battery temperature show the largest drop last week?", "ev_diag"),
    ("Show all battery overheating warnings between 2026-10-01 and 2026-10-10.", "synthetic"),
    ("List every driver takeover that happened between 2026-10-05 and 2026-10-15.", "ev_diag"),
    ("Show all ADAS disengagements last week.", "ev_diag"),
    ("Show all cruise state changes between 2026-10-01 and 2026-10-02.", "mach_e"),
    ("What was the average state of charge in the 15 minutes before the first ADAS takeover on 2026-10-05?", "synthetic"),
    ("What was the mean speed in the 20 minutes before the first overheating warning on 2026-10-06?", "ev_diag"),
    ("Give the average battery temperature in the 10 minutes before the first driver takeover on 2026-10-11.", "ev_diag"),
    ("Compare energy consumption between city and highway driving from 2026-10-03 to 2026-10-07.", "synthetic"),
    ("How does battery temperature differ between city and highway trips from 2026-10-01 to 2026-10-14?", "ev_diag"),
    ("Compare speed between city and highway driving last week.", "ev_diag"),
    ("Why did my range drop between 2026-10-01 and 2026-10-28?", "ev_diag"),
    ("Explain why driving range fell from 2026-10-05 to 2026-10-25.", "ev_diag"),
    ("What caused the energy consumption increase between 2026-10-01 and 2026-10-28?", "ev_diag"),
    ("Why did my range drop?", "ev_diag"),
    ("What happened in the 180 seconds before the battery overheating warning on 2026-10-06?", "ev_diag"),
    ("Replay the 120 seconds before the overheating alert on 2026-10-14.", "ev_diag"),
    ("What happened right before the battery overheating warning on 2026-10-23?", "ev_diag"),
    ("Show detected anomalies from 2026-10-01 to 2026-10-28.", "ev_diag"),
    ("List any thermal faults or efficiency drift between 2026-10-10 and 2026-10-28.", "ev_diag"),
    ("Summarize highway and urban trips from 2026-10-01 to 2026-10-28.", "ev_diag"),
    ("Summarize highway and urban trips last week.", "ev_diag"),
    ("Show the energy consumption from 2026-10-01 to 2026-10-02.", "mach_e"),
]


def _norm_words(text: str) -> list[str]:
    s = text.lower()
    # Normalize spoken ISO dates or hyphens cleanly
    s = re.sub(r"[-.,?!:;'\"]", " ", s)
    return [w for w in s.split() if w]


def wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate via Levenshtein distance on normalized word tokens."""
    ref = _norm_words(reference)
    hyp = _norm_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, 1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(hyp, 1):
            cur = dp[j]
            cost = 0 if rw == hw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[-1] / float(len(ref))


def add_cabin_noise(samples: list[float], sr: int, snr_db: float = 15.0, seed: int = 42) -> list[float]:
    """Mix deterministic low-frequency vehicle hum + road white noise at ``snr_db``."""
    rng = random.Random(seed)
    sig_power = sum(x * x for x in samples) / max(1, len(samples))
    if sig_power <= 1e-12:
        return samples[:]
    noise_raw = []
    for i in range(len(samples)):
        t = i / float(sr)
        hum = 0.55 * math.sin(2.0 * math.pi * 85.0 * t) + 0.35 * math.sin(2.0 * math.pi * 170.0 * t)
        white = rng.gauss(0.0, 0.5)
        noise_raw.append(hum + white)
    raw_power = sum(n * n for n in noise_raw) / max(1, len(noise_raw))
    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scale = math.sqrt(target_noise_power / max(raw_power, 1e-12))
    return [max(-1.0, min(1.0, x + scale * n)) for x, n in zip(samples, noise_raw)]


def _check_temp() -> float | None:
    try:
        out = subprocess.check_output(["sensors"], text=True, timeout=2)
        m = re.search(r"Tctl:\s*\+?([\d.]+)", out)
        return float(m.group(1)) if m else None
    except Exception:
        return None


def _p95(vals: list[float]) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, int(0.95 * len(s)))]


def _canon(x):
    return json.loads(json.dumps(x, sort_keys=True))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark offline Moonshine ASR + Matcha-TTS on 30 vehicle commands.")
    ap.add_argument("--voice-dir", default=voice.DEFAULT_VOICE_DIR)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--out-json", default="laptop_voice_bench.json")
    ap.add_argument("--out-md", default="SUMMARY.md")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args(argv)

    tctl = _check_temp()
    if tctl is not None and tctl >= 85.0:
        raise SystemExit(f"Aborting: CPU Tctl is {tctl} C (>= 85 C)")

    eng = voice.VoiceEngine(voice_dir=args.voice_dir, num_threads=args.threads)
    st = eng.status()
    if not (st["asr"] and st["tts"]):
        raise SystemExit(f"VoiceEngine incomplete: {st}")

    pipe = Pipeline(DEFAULT_DB, use_trained_router=True, use_vss_retriever=True)
    rows = []
    for idx, (cmd, veh) in enumerate(VOICE_COMMANDS, 1):
        # 1. Generate spoken command audio (clean + 15 dB cabin noise) for ASR test
        cmd_wav, _ = eng.synthesize_wav(cmd)
        samples_16k, sr16 = voice.decode_wav_mono_float(cmd_wav, target_sr=16000)
        clean_16k_wav = voice.encode_wav_pcm16(samples_16k, sr16)
        noisy_16k = add_cabin_noise(samples_16k, sr16, snr_db=15.0, seed=100 + idx)
        noisy_16k_wav = voice.encode_wav_pcm16(noisy_16k, sr16)

        asr_clean = eng.transcribe_wav(clean_16k_wav)
        asr_noisy = eng.transcribe_wav(noisy_16k_wav)

        gold_res = pipe.ask(cmd, veh)
        clean_res = pipe.ask(asr_clean["text"], veh)
        noisy_res = pipe.ask(asr_noisy["text"], veh)
        clean_intent_ok = clean_res["family"] == gold_res["family"]
        noisy_intent_ok = noisy_res["family"] == gold_res["family"]
        clean_e2e_ok = (
            clean_res["family"] == gold_res["family"]
            and clean_res["status"] == gold_res["status"]
            and _canon(clean_res["args"]) == _canon(gold_res["args"])
            and _canon(clean_res["envelope"]["value"]) == _canon(gold_res["envelope"]["value"])
        )
        noisy_e2e_ok = (
            noisy_res["family"] == gold_res["family"]
            and noisy_res["status"] == gold_res["status"]
            and _canon(noisy_res["args"]) == _canon(gold_res["args"])
            and _canon(noisy_res["envelope"]["value"]) == _canon(gold_res["envelope"]["value"])
        )

        cmd_spoken = voice.normalize_for_speech(cmd)
        asr_clean_spoken = voice.normalize_for_speech(asr_clean["text"])
        asr_noisy_spoken = voice.normalize_for_speech(asr_noisy["text"])

        # 2. Measure Matcha-TTS on the verified rendered spoken response
        _ans_wav, tts_meta = eng.synthesize_wav(gold_res["spoken"])

        rows.append({
            "idx": idx,
            "vehicle": veh,
            "family": gold_res["family"],
            "command": cmd,
            "asr_clean": asr_clean["text"],
            "asr_clean_wer": round(wer(cmd, asr_clean["text"]), 4),
            "asr_clean_spoken_wer": round(wer(cmd_spoken, asr_clean_spoken), 4),
            "asr_clean_ms": asr_clean["asr_ms"],
            "asr_clean_rtf": asr_clean["rtf"],
            "clean_intent_ok": clean_intent_ok,
            "clean_e2e_ok": clean_e2e_ok,
            "asr_noisy": asr_noisy["text"],
            "asr_noisy_wer": round(wer(cmd, asr_noisy["text"]), 4),
            "asr_noisy_spoken_wer": round(wer(cmd_spoken, asr_noisy_spoken), 4),
            "asr_noisy_ms": asr_noisy["asr_ms"],
            "asr_noisy_rtf": asr_noisy["rtf"],
            "noisy_intent_ok": noisy_intent_ok,
            "noisy_e2e_ok": noisy_e2e_ok,
            "spoken_answer": gold_res["spoken"],
            "tts_ttfa_ms": tts_meta["ttfa_ms"],
            "tts_total_ms": tts_meta["total_ms"],
            "tts_audio_s": tts_meta["audio_s"],
            "tts_rtf": tts_meta["rtf"],
        })

    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    summary = {
        "n_commands": len(rows),
        "threads": args.threads,
        "engines": st["engines"],
        "peak_rss_mb": peak_rss_mb,
        "asr_clean_wer_raw": round(statistics.mean(r["asr_clean_wer"] for r in rows), 4),
        "asr_clean_wer_spoken": round(statistics.mean(r["asr_clean_spoken_wer"] for r in rows), 4),
        "asr_clean_ms_p50": round(statistics.median(r["asr_clean_ms"] for r in rows), 1),
        "asr_clean_ms_p95": round(_p95([r["asr_clean_ms"] for r in rows]), 1),
        "asr_clean_rtf_mean": round(statistics.mean(r["asr_clean_rtf"] for r in rows), 3),
        "clean_intent_match": f"{sum(r['clean_intent_ok'] for r in rows)}/{len(rows)}",
        "clean_e2e_match": f"{sum(r['clean_e2e_ok'] for r in rows)}/{len(rows)}",
        "asr_noisy_wer_raw": round(statistics.mean(r["asr_noisy_wer"] for r in rows), 4),
        "asr_noisy_wer_spoken": round(statistics.mean(r["asr_noisy_spoken_wer"] for r in rows), 4),
        "asr_noisy_ms_p50": round(statistics.median(r["asr_noisy_ms"] for r in rows), 1),
        "asr_noisy_ms_p95": round(_p95([r["asr_noisy_ms"] for r in rows]), 1),
        "noisy_intent_match": f"{sum(r['noisy_intent_ok'] for r in rows)}/{len(rows)}",
        "noisy_e2e_match": f"{sum(r['noisy_e2e_ok'] for r in rows)}/{len(rows)}",
        "tts_ttfa_ms_p50": round(statistics.median(r["tts_ttfa_ms"] for r in rows), 1),
        "tts_ttfa_ms_p95": round(_p95([r["tts_ttfa_ms"] for r in rows]), 1),
        "tts_total_ms_p50": round(statistics.median(r["tts_total_ms"] for r in rows), 1),
        "tts_rtf_mean": round(statistics.mean(r["tts_rtf"] for r in rows), 3),
        "cpu_tctl_post_c": _check_temp(),
    }

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, args.out_json), "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "rows": rows}, fh, indent=2, ensure_ascii=False)

    md = [
        f"# Offline Voice Benchmark ({args.threads} threads, CPU)",
        "",
        f"- **Engines:** ASR `{st['engines']['asr']}`, TTS `{st['engines']['tts']}`",
        f"- **Commands:** {summary['n_commands']} across all 9 tool families",
        f"- **Peak RSS:** {summary['peak_rss_mb']} MB",
        f"- **ASR (clean):** spoken-form WER {summary['asr_clean_wer_spoken']*100:.1f}% (raw ISO string WER {summary['asr_clean_wer_raw']*100:.1f}%), p50 {summary['asr_clean_ms_p50']} ms, p95 {summary['asr_clean_ms_p95']} ms, RTF {summary['asr_clean_rtf_mean']}, intent match {summary['clean_intent_match']}, E2E answer match {summary['clean_e2e_match']}",
        f"- **ASR (15 dB cabin noise):** spoken-form WER {summary['asr_noisy_wer_spoken']*100:.1f}% (raw ISO string WER {summary['asr_noisy_wer_raw']*100:.1f}%), p50 {summary['asr_noisy_ms_p50']} ms, p95 {summary['asr_noisy_ms_p95']} ms, intent match {summary['noisy_intent_match']}, E2E answer match {summary['noisy_e2e_match']}",
        f"- **Matcha-TTS (verified spoken text):** TTFA p50 {summary['tts_ttfa_ms_p50']} ms, p95 {summary['tts_ttfa_ms_p95']} ms, total p50 {summary['tts_total_ms_p50']} ms, RTF {summary['tts_rtf_mean']}",
        "",
    ]
    with open(os.path.join(args.out_dir, args.out_md), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
