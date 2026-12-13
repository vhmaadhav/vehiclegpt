#!/usr/bin/env python3
"""Human-voice evaluation harness (issue #3): real recorded utterances through the voice path.

For each row of a manifest JSONL (real spoken WAVs, 16 kHz mono, recorded under the protocol in
docs/r2/VOICE_HUMAN_EVAL_PROTOCOL.md) this runs:
  ASR (VoiceEngine: Zipformer + hotwords, or the injected engine) -> Pipeline.ask with input_mode="voice"
  and the ASR fields (asr_confidence, asr_parseable) -> TTS first clause (MatchaTTS, or the injected engine).

Per row it records the per-stage wall times (asr_ms, pipeline_ms, router_ms, llm_call_ms, tts_first_audio_ms),
cumulative_to_first_audio_ms (ASR + pipeline + TTS first clause), the layer that answered, the transcript WER
against the reference, and the exact match of the answer's CALL (or ABSTAIN/CLARIFY line) against gold_call.
The summary gives median and p95 cumulative first-audio overall and for routine queries, the share under the
budget with a Wilson 95% CI, exact match, silent-wrong answers, clarify/abstain rates, and breakdowns per accent
and noise condition.

Engines are injectable (``run_eval``). ``--dry-run`` uses stub ASR/TTS/pipeline engines that need no models and
no audio content; its output is labelled ``dry_run: true``, its timings are NOT measurements, and it is written
to a scratch folder (never results/pi5/voice/).

Live Pi 5 run: see docs/r2/VOICE_HUMAN_EVAL_PROTOCOL.md for the capped command. Not run yet: no recordings exist.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import run_manifest  # noqa: E402

DEFAULT_MANIFEST = ROOT / "data" / "voice_human" / "manifest.jsonl"
RESULTS_DIR = ROOT / "results" / "pi5" / "voice"
PROTOCOL_DOC = "docs/r2/VOICE_HUMAN_EVAL_PROTOCOL.md"
SCHEMA = "vehiclegpt.voice_human_eval.v1"
BUDGET_S = 2.0
PROTOCOL_N = (20, 30)
REQUIRED_FIELDS = ("wav", "utterance_id", "speaker_id", "accent", "noise_condition",
                   "reference_transcript", "gold_call", "category")
CATEGORIES = ("routine", "nhtsa", "oos")
Z95 = 1.959963984540054


# ----- pure helpers ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def wer(reference: str, hypothesis: str) -> float | None:
    """Word error rate on lower-cased alphanumeric tokens (Levenshtein over words). None for an empty reference."""
    ref, hyp = norm_words(reference), norm_words(hypothesis)
    if not ref:
        return None
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return round(prev[-1] / len(ref), 4)


def parse_call(text: str | None) -> tuple[str, dict] | None:
    """(tool, args) of a ``CALL {json}`` line, else None."""
    t = (text or "").strip()
    if not t.startswith("CALL "):
        return None
    try:
        obj = json.loads(t[5:])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("tool"), str):
        return None
    args = obj.get("args")
    return obj["tool"], (args if isinstance(args, dict) else {})


def exact_match(gold: str, actual: str | None) -> bool:
    """Same comparison as the existing voice harnesses (``eval_fast_call_accuracy._slot_match``): a CALL matches
    when the tool is equal and every gold argument is equal in the actual call (extra arguments are allowed);
    an ABSTAIN/CLARIFY line matches when it is equal after whitespace normalisation."""
    g = parse_call(gold)
    if g is None:
        return " ".join((gold or "").split()) == " ".join((actual or "").split()) and bool((actual or "").strip())
    a = parse_call(actual)
    if a is None or a[0] != g[0]:
        return False
    return all(a[1].get(k) == v for k, v in g[1].items())


def quantile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    pos = max(0.0, min(1.0, q)) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return round(s[lo] + (pos - lo) * (s[hi] - s[lo]), 1)


def wilson95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (Z95 * Z95) / n
    center = (p + (Z95 * Z95) / (2.0 * n)) / denom
    half = (Z95 * math.sqrt((p * (1.0 - p) + (Z95 * Z95) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def rate(k: int, n: int) -> dict[str, Any]:
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "wilson95": wilson95(k, n)}


# ----- manifest -------------------------------------------------------------------------------
def load_manifest(path: Path, *, need_audio: bool) -> list[dict[str, Any]]:
    """Read the manifest JSONL. ``wav`` is resolved against the manifest folder. Raises ValueError on a bad row.
    ``need_audio`` (live runs) also requires the WAV to exist, ``consent: true`` on every row, and a matching
    ``wav_sha256`` where the row declares one."""
    rows: list[dict[str, Any]] = []
    base = path.parent
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [k for k in REQUIRED_FIELDS if not str(row.get(k) or "").strip()]
            if missing:
                raise ValueError(f"{path}:{lineno}: missing {missing}")
            if row["category"] not in CATEGORIES:
                raise ValueError(f"{path}:{lineno}: category must be one of {CATEGORIES}")
            wav = Path(row["wav"])
            wav = wav if wav.is_absolute() else (base / wav)
            if need_audio and not wav.is_file():
                raise ValueError(f"{path}:{lineno}: audio not found: {wav}")
            if need_audio and row.get("consent") is not True:
                raise ValueError(f"{path}:{lineno}: consent must be true for a live run (see the protocol)")
            if need_audio and row.get("wav_sha256") and sha256_file(wav) != row["wav_sha256"]:
                raise ValueError(f"{path}:{lineno}: wav_sha256 does not match {wav.name}")
            rows.append({**row, "wav_path": str(wav)})
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


# ----- engines (injectable) -------------------------------------------------------------------
class ASREngine:
    """Anything with ``transcribe_wav(bytes) -> dict`` (text, asr_ms, asr_confidence, asr_confidence_source,
    asr_parseable). ``voice.VoiceEngine`` is one."""
    def transcribe_wav(self, wav_bytes: bytes) -> dict: ...  # pragma: no cover


class TTSEngine:
    """Anything with ``stream_tts_clauses(text) -> iterable of (idx, clause, wav, meta)``. ``voice.VoiceEngine``
    is one."""
    def stream_tts_clauses(self, text: str): ...  # pragma: no cover


def _first_clause_ms(tts: Any, text: str) -> float:
    """Wall time from asking for speech to the first synthesized clause (the first audio the car plays)."""
    t0 = time.perf_counter()
    gen = iter(tts.stream_tts_clauses(text or " "))
    next(gen, None)
    return round((time.perf_counter() - t0) * 1000.0, 1)


def _call_or_line(out: dict) -> str:
    return str(out.get("model_call") or "")


def run_row(row: dict[str, Any], wav_bytes: bytes, *, asr: Any, pipeline: Any, tts: Any,
            vehicle: str) -> dict[str, Any]:
    """One utterance through ASR, the pipeline (voice input) and the TTS first clause."""
    rec: dict[str, Any] = {
        "utterance_id": row["utterance_id"], "speaker_id": row["speaker_id"], "accent": row["accent"],
        "noise_condition": row["noise_condition"], "category": row["category"],
        "reference_transcript": row["reference_transcript"], "gold_call": row["gold_call"],
        "wav_sha256": row.get("wav_sha256"), "error": None,
    }
    t0 = time.perf_counter()
    try:
        a = asr.transcribe_wav(wav_bytes)
    except Exception as exc:  # noqa: BLE001 - a row that fails is recorded, not dropped
        rec.update(error=f"asr: {type(exc).__name__}: {exc}", asr_wall_ms=None, cumulative_to_first_audio_ms=None,
                   mode="error", layer="", exact_match=False, silent_wrong=False)
        return rec
    asr_wall = round((time.perf_counter() - t0) * 1000.0, 1)
    transcript = str(a.get("text") or "")
    conf = a.get("asr_confidence")
    parseable = a.get("asr_parseable")
    rec.update(transcript=transcript, wer=wer(row["reference_transcript"], transcript),
               asr_engine_ms=a.get("asr_ms"), asr_wall_ms=asr_wall, asr_confidence=conf,
               asr_confidence_source=a.get("asr_confidence_source"), asr_parseable=parseable)

    t1 = time.perf_counter()
    try:
        out = pipeline.ask(transcript, vehicle, session_id=f"human-eval-{row['utterance_id']}",
                           input_mode="voice", asr_confidence=conf, asr_parseable=parseable)
    except Exception as exc:  # noqa: BLE001
        rec.update(error=f"pipeline: {type(exc).__name__}: {exc}", pipeline_wall_ms=None,
                   cumulative_to_first_audio_ms=None, mode="error", layer="", exact_match=False,
                   silent_wrong=False)
        return rec
    pipeline_wall = round((time.perf_counter() - t1) * 1000.0, 1)
    mtim = out.get("model_timings") or {}
    timings = out.get("timings") or {}
    actual = _call_or_line(out)
    mode = str(out.get("mode") or "")
    layer = str(out.get("layer") or "")
    match = exact_match(row["gold_call"], actual) if actual else False
    spoken = str(out.get("spoken") or out.get("answer") or "")
    try:
        tts_ms: float | None = _first_clause_ms(tts, spoken)
    except Exception as exc:  # noqa: BLE001 - recorded per row; the run continues
        tts_ms = None
        rec["error"] = f"tts: {type(exc).__name__}: {exc}"
    cumulative = round(asr_wall + pipeline_wall + tts_ms, 1) if tts_ms is not None else None
    rec.update(
        mode=mode, layer=layer, model_call=actual, safety_status=out.get("safety_status"),
        pipeline_wall_ms=pipeline_wall, pipeline_total_ms=timings.get("total_ms"),
        router_ms=timings.get("router_ms"), llm_call_ms=mtim.get("call_ms", 0.0) if layer == "L0_L2_llm" else 0.0,
        tts_first_audio_ms=tts_ms, cumulative_to_first_audio_ms=cumulative,
        spoken_chars=len(spoken), exact_match=match,
        silent_wrong=bool(mode == "model" and not match),
    )
    return rec


def summarize(rows: list[dict[str, Any]], budget_s: float = BUDGET_S) -> dict[str, Any]:
    budget_ms = budget_s * 1000.0

    def block(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        cum = [r["cumulative_to_first_audio_ms"] for r in sub if r.get("cumulative_to_first_audio_ms") is not None]
        under = sum(1 for v in cum if v < budget_ms)
        # a row without a timing (error) does not count as under the budget
        em = sum(1 for r in sub if r.get("exact_match"))
        sw = sum(1 for r in sub if r.get("silent_wrong"))
        clar = sum(1 for r in sub if r.get("mode") == "clarify")
        abst = sum(1 for r in sub if r.get("mode") == "abstain")
        refu = sum(1 for r in sub if r.get("mode") == "refused")
        wers = [r["wer"] for r in sub if r.get("wer") is not None]
        layers: dict[str, int] = {}
        for r in sub:
            layers[r.get("layer") or "none"] = layers.get(r.get("layer") or "none", 0) + 1
        return {
            "n": n,
            "cumulative_to_first_audio_ms": {"median": quantile(cum, 0.5), "p95": quantile(cum, 0.95),
                                             "n_timed": len(cum)},
            "under_budget": rate(under, n),
            "exact_match": rate(em, n),
            "silent_wrong": rate(sw, n),
            "clarify_rate": rate(clar, n),
            "abstain_rate": rate(abst, n),
            "refused_rate": rate(refu, n),
            "wer_mean": round(statistics.fmean(wers), 4) if wers else None,
            "layers": layers,
        }

    def by(key: str) -> dict[str, Any]:
        groups: dict[str, list] = {}
        for r in rows:
            groups.setdefault(str(r.get(key)), []).append(r)
        return {k: block(v) for k, v in sorted(groups.items())}

    routine = [r for r in rows if r.get("category") == "routine"]
    return {
        "budget_s": budget_s,
        "overall": block(rows),
        "routine_only": block(routine),
        "by_category": by("category"),
        "by_accent": by("accent"),
        "by_noise_condition": by("noise_condition"),
    }


def run_eval(rows: list[dict[str, Any]], *, asr: Any, pipeline: Any, tts: Any, vehicle: str = "synthetic",
             budget_s: float = BUDGET_S) -> dict[str, Any]:
    """Run every row. ``rows`` come from ``load_manifest``; audio is read here (``wav_path``)."""
    records = []
    for row in rows:
        wav_bytes = Path(row["wav_path"]).read_bytes()
        row = {**row, "wav_sha256": row.get("wav_sha256") or sha256_file(Path(row["wav_path"]))}
        records.append(run_row(row, wav_bytes, asr=asr, pipeline=pipeline, tts=tts, vehicle=vehicle))
    return {"rows": records, "summary": summarize(records, budget_s)}


# ----- dry-run stubs (no models, no audio content) --------------------------------------------
class StubASR:
    """Returns the row's reference transcript (set by ``_run_dry`` before each row) with a stub confidence.
    Timings are constants, not measurements."""
    def __init__(self, confidence: float | None = 0.9):
        self.confidence = confidence
        self.reference = ""

    def transcribe_wav(self, wav_bytes: bytes) -> dict:
        return {"text": self.reference, "asr_ms": 0.0,
                "asr_confidence": self.confidence,
                "asr_confidence_source": "dry_run_stub" if self.confidence is not None else None,
                "asr_parseable": True}


class StubTTS:
    def stream_tts_clauses(self, text: str):
        yield 0, text, b"", {"stub": True}


class StubPipeline:
    """Answers with each row's gold line (keyed by reference transcript) so the plumbing (layers, exact match,
    summary) is exercised. Not a model: a routine CALL is labelled as the L3 layer, anything else as clarify."""
    def __init__(self, routine_layer: str = "L3_fast_path"):
        self.routine_layer = routine_layer
        self.calls = 0
        self.golds: dict[str, str] = {}

    def ask(self, question, vehicle, *, session_id=None, input_mode="text", asr_confidence=None,
            asr_parseable=None, **_kw):
        self.calls += 1
        gold = self.golds.get(question, "")
        if parse_call(gold) is not None:
            return {"mode": "model", "layer": self.routine_layer, "model_call": gold, "spoken": "Stub answer.",
                    "timings": {"total_ms": 0.0, "router_ms": 0.0}, "model_timings": {"call_ms": 0.0},
                    "safety_status": {"kind": "grounded", "reason": None}}
        return {"mode": "clarify", "layer": "L0_L2_llm", "model_call": gold, "spoken": gold,
                "timings": {"total_ms": 0.0}, "model_timings": {},
                "safety_status": {"kind": "clarify", "reason": "stub"}}


def _run_dry(rows: list[dict[str, Any]], vehicle: str) -> dict[str, Any]:
    """Dry run: every row goes through the same ``run_eval`` path with the stub engines."""
    asr, pipe, tts = StubASR(), StubPipeline(), StubTTS()
    records: list[dict[str, Any]] = []
    for row in rows:
        asr.reference = row["reference_transcript"]
        pipe.golds[row["reference_transcript"]] = row["gold_call"]
        records.extend(run_eval([row], asr=asr, pipeline=pipe, tts=tts, vehicle=vehicle)["rows"])
    return {"rows": records, "summary": summarize(records)}


# ----- live engines ---------------------------------------------------------------------------
def build_live_engines(args: argparse.Namespace):
    from demo import voice  # imports sherpa lazily; the VoiceEngine reports what is missing
    from demo.llm import LlamaClient
    from demo.pipeline import Pipeline, SHIPPED_MODEL

    engine = voice.VoiceEngine(args.voice_dir or voice.DEFAULT_VOICE_DIR, num_threads=args.threads)
    status = engine.status()
    if not (status["asr"] and status["tts"]):
        raise SystemExit(f"VoiceEngine incomplete: {status}")
    pipeline = Pipeline(args.db, llm=LlamaClient(args.llm_url), model_name=args.model or SHIPPED_MODEL)
    pipeline.warm_agent()
    return engine, pipeline, engine, status  # ASR, pipeline, TTS (the same VoiceEngine), its status


# ----- CLI ------------------------------------------------------------------------------------
def _default_out_dir(dry_run: bool) -> Path:
    if dry_run:
        return Path(tempfile.gettempdir()) / "vgpt_voice_human_dryrun"
    return RESULTS_DIR


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1].strip())
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="manifest JSONL (one row per utterance)")
    ap.add_argument("--dry-run", action="store_true", help="stub engines, no models, output labelled dry_run")
    ap.add_argument("--out-dir", default=None,
                    help="output folder (default results/pi5/voice; dry runs default to a scratch folder)")
    ap.add_argument("--db", default=str(ROOT / "demo" / "data" / "vehicle_demo.sqlite"))
    ap.add_argument("--llm-url", default="http://127.0.0.1:8081")
    ap.add_argument("--model", default=None, help="GGUF name the pipeline reports (default: shipped model)")
    ap.add_argument("--gguf", default=None, help="GGUF path, for the run manifest")
    ap.add_argument("--llama-server", default=None, help="llama-server binary, for the run manifest")
    ap.add_argument("--voice-dir", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--vehicle", default="synthetic")
    ap.add_argument("--asr-threshold", type=float, default=None,
                    help="sets VGPT_ASR_THRESHOLD for this run (unset: the gate is off)")
    ap.add_argument("--budget-s", type=float, default=BUDGET_S)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    manifest = Path(args.manifest)
    out_dir = Path(args.out_dir) if args.out_dir else _default_out_dir(args.dry_run)
    if args.dry_run and out_dir.resolve().is_relative_to(RESULTS_DIR.resolve()):
        ap.error("a dry run never writes to results/pi5/voice; use a scratch --out-dir")
    if args.asr_threshold is not None:
        os.environ["VGPT_ASR_THRESHOLD"] = str(args.asr_threshold)

    rows = load_manifest(manifest, need_audio=not args.dry_run)
    if args.limit:
        rows = rows[: args.limit]
    n_ok = PROTOCOL_N[0] <= len(rows) <= PROTOCOL_N[1]

    if args.dry_run:
        res = _run_dry(rows, args.vehicle)
        engines_label = {"asr": "stub", "tts": "stub", "pipeline": "stub"}
    else:
        asr, pipeline, tts, status = build_live_engines(args)
        res = run_eval(rows, asr=asr, pipeline=pipeline, tts=tts, vehicle=args.vehicle, budget_s=args.budget_s)
        engines_label = {"asr": status["engines"]["asr"], "tts": status["engines"]["tts"],
                         "pipeline": f"Pipeline(llm={args.llm_url}, model={args.model or 'shipped'})"}

    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"human_eval_{ts}{'_dryrun' if args.dry_run else ''}.json"
    doc: dict[str, Any] = {
        "schema": SCHEMA,
        "dry_run": bool(args.dry_run),
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "protocol": PROTOCOL_DOC,
        "measurement": ("NONE: stub engines; the timings are harness plumbing, not measurements"
                        if args.dry_run else "live engines on the device named in the run manifest"),
        "manifest": {"path": str(manifest), "sha256": sha256_file(manifest), "n_rows": len(rows),
                     "n_within_protocol_20_30": n_ok},
        "config": {"vehicle": args.vehicle, "budget_s": args.budget_s, "threads": args.threads,
                   "asr_threshold": os.environ.get("VGPT_ASR_THRESHOLD"), "engines": engines_label},
        "summary": res["summary"],
        "rows": res["rows"],
    }
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest_path = out_path.with_suffix("").with_name(out_path.stem + ".run-manifest.json")
    run_manifest.write_manifest(
        manifest_path, harness_path=__file__, dataset_path=manifest,
        binary_path=args.llama_server, model_path=args.gguf, threads=args.threads,
        extra={"schema": SCHEMA, "dry_run": bool(args.dry_run), "result": str(out_path)},
    )
    s = res["summary"]["overall"]
    tag = " [stub engines: timings are not measurements]" if args.dry_run else ""
    print(f"wrote {out_path} (dry_run={bool(args.dry_run)}, n={s['n']}, "
          f"median cumulative={s['cumulative_to_first_audio_ms']['median']} ms){tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
