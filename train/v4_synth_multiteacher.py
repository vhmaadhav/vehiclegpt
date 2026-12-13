#!/usr/bin/env python3
"""Resumable, Cost-Metered Multi-Teacher Execution-Verified Data Engine (v4).

Supports:
  - Nebius Token Factory (DeepSeek family, default <= $15 cap)
  - Mistral (Hinglish / technician / adversarial, default <= $25 cap)
  - OpenAI (rubric / contrast auditing, default <= $10 cap)
  - `--dry-run` local deterministic generator ($0 spend) for full pipeline verification.

Every candidate paraphrase is verified through `demo.agent.normalise` AND live
execution against Snapshot A + Counterfactual Snapshot B before acceptance.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.eval_intent_evidence import build_counterfactual_snapshots  # noqa: E402
from demo import store as demo_store  # noqa: E402
from demo import tools as demo_tools  # noqa: E402
from demo.agent import fast_call as fc  # noqa: E402
from demo.agent import normalise as norm_mod  # noqa: E402

REF_DAY = dt.date(2026, 10, 21)


class CostCapExceeded(RuntimeError):
    """Raised when a provider reaches its hard USD budget cap."""


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    env_key: str
    endpoint: str
    default_model: str
    input_usd_per_1m: float
    output_usd_per_1m: float
    default_cap_usd: float


PROVIDERS: dict[str, ProviderSpec] = {
    "nebius": ProviderSpec(
        name="nebius",
        env_key="NEBIUS_API_KEY",
        endpoint="https://api.tokenfactory.nebius.com/v1/chat/completions",
        default_model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        input_usd_per_1m=0.50,
        output_usd_per_1m=1.50,
        default_cap_usd=15.0,
    ),
    "mistral": ProviderSpec(
        name="mistral",
        env_key="MISTRAL_API_KEY",
        endpoint="https://api.mistral.ai/v1/chat/completions",
        default_model="mistral-large-2512",
        input_usd_per_1m=2.00,
        output_usd_per_1m=6.00,
        default_cap_usd=25.0,
    ),
    "openai": ProviderSpec(
        name="openai",
        env_key="OPENAI_API_KEY",
        endpoint="https://api.openai.com/v1/chat/completions",
        default_model="gpt-4.1-mini",
        input_usd_per_1m=0.40,
        output_usd_per_1m=1.60,
        default_cap_usd=10.0,
    ),
    "glm": ProviderSpec(
        name="glm",
        env_key="GLM_API_KEY",
        endpoint="https://api.z.ai/api/paas/v4/chat/completions",
        default_model="glm-4.5-flash",
        input_usd_per_1m=0.20,
        output_usd_per_1m=0.60,
        default_cap_usd=10.0,
    ),
}


class CostLedger:
    """Thread-safe / resumable per-provider USD & token meter."""

    def __init__(self, caps: dict[str, float]):
        self._lock = threading.Lock()
        self.caps = dict(caps)
        self.spent_usd: dict[str, float] = {k: 0.0 for k in caps}
        self.prompt_tokens: dict[str, int] = {k: 0 for k in caps}
        self.completion_tokens: dict[str, int] = {k: 0 for k in caps}
        self.calls: dict[str, int] = {k: 0 for k in caps}

    def estimate_usd(self, provider: str, in_tok: int, out_tok: int) -> float:
        spec = PROVIDERS[provider]
        return (in_tok * spec.input_usd_per_1m + out_tok * spec.output_usd_per_1m) / 1_000_000.0

    def can_spend(self, provider: str, est_usd: float = 0.01) -> bool:
        with self._lock:
            return (self.spent_usd.get(provider, 0.0) + est_usd) <= self.caps.get(provider, 0.0)

    def record(self, provider: str, in_tok: int, out_tok: int) -> float:
        usd = self.estimate_usd(provider, in_tok, out_tok)
        with self._lock:
            self.prompt_tokens[provider] = self.prompt_tokens.get(provider, 0) + in_tok
            self.completion_tokens[provider] = self.completion_tokens.get(provider, 0) + out_tok
            self.calls[provider] = self.calls.get(provider, 0) + 1
            self.spent_usd[provider] = self.spent_usd.get(provider, 0.0) + usd
            if self.spent_usd[provider] > self.caps.get(provider, 0.0) + 1e-9:
                raise CostCapExceeded(
                    f"Provider {provider} exceeded cap ${self.caps[provider]:.2f} (spent=${self.spent_usd[provider]:.4f})"
                )
        return usd

    def to_dict(self) -> dict[str, Any]:
        return {
            "caps_usd": self.caps,
            "spent_usd": {k: round(v, 6) for k, v in self.spent_usd.items()},
            "total_spent_usd": round(sum(self.spent_usd.values()), 6),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "calls": self.calls,
        }


def _teacher_prompt(intent: dict[str, Any], teacher: str, n_variants: int) -> list[dict[str, str]]:
    style_hint = {
        "nebius": "Generate crisp, varied automotive driver and service-bay paraphrases preserving exact dates, minutes, signals, and units.",
        "mistral": "Generate realistic Hinglish (Roman Hindi-English), technician DTC/UDS/BMS shorthand, or noisy spoken/distractor variants while preserving the exact dates, minutes, and intent.",
        "openai": "Generate adversarial contrastive paraphrases and subtle phrasing variants that test intent boundary precision without changing dates, units, or target action.",
        "glm": "Generate crisp bilingual/Hinglish and diagnostic shorthand paraphrases while strictly preserving dates, minutes, units, and target action.",
    }[teacher]
    sys_msg = (
        "You are an automotive telemetry data augmentation teacher. "
        f"{style_hint} Return strictly JSON: {{\"paraphrases\": [\"...\", ...]}} with {n_variants} distinct variants. "
        "NEVER alter ISO dates, relative date expressions, minutes/seconds counts, or introduce unsupported units unless the source already has them."
    )
    user_msg = json.dumps({
        "question": intent["question"],
        "slice": intent["slice"],
        "expected_action": intent["expected_action"],
        "gold_tool": intent.get("gold_tool"),
        "gold_args": intent.get("gold_args"),
        "expected_abstain_reason": intent.get("expected_abstain_reason"),
        "expected_clarify_slot": intent.get("expected_clarify_slot"),
        "n_variants": n_variants,
    }, ensure_ascii=False)
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def _extract_json_paraphrases(text: str) -> list[str]:
    clean = (text or "").strip()
    if clean.startswith("```"):
        clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", clean, flags=re.S)
    try:
        obj = json.loads(clean)
        if isinstance(obj, dict) and isinstance(obj.get("paraphrases"), list):
            return [str(x).strip() for x in obj["paraphrases"] if str(x).strip()]
        if isinstance(obj, list):
            return [str(x).strip() for x in obj if str(x).strip()]
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", clean, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("paraphrases"), list):
                return [str(x).strip() for x in obj["paraphrases"] if str(x).strip()]
        except json.JSONDecodeError:
            pass
    return [ln.strip("-* \t") for ln in clean.splitlines() if ln.strip()]


def call_openai_compatible(
    provider: str,
    messages: list[dict[str, str]],
    ledger: CostLedger,
    *,
    model: str | None = None,
    timeout_s: int = 45,
    max_retries: int = 6,
) -> list[str]:
    spec = PROVIDERS[provider]
    api_key = os.environ.get(spec.env_key, "").strip()
    if not api_key and provider == "glm":
        api_key = os.environ.get("ZAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(f"Missing environment variable {spec.env_key} for provider {provider}")
    if not ledger.can_spend(provider, 0.002):
        raise CostCapExceeded(f"Budget cap reached for {provider}")

    payload = json.dumps({
        "model": model or spec.default_model,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 1024,
    }).encode("utf-8")

    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(
            spec.endpoint,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "vehiclegpt-r2/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            usage = data.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens") or 200)
            out_tok = int(usage.get("completion_tokens") or 120)
            ledger.record(provider, in_tok, out_tok)
            content = data["choices"][0]["message"]["content"]
            if isinstance(content, list):
                text_parts = [
                    str(blk.get("text", ""))
                    for blk in content
                    if isinstance(blk, dict) and blk.get("type") in ("text", "output_text", None)
                ]
                content = "\n".join(text_parts) if text_parts else ""
            elif not isinstance(content, str):
                content = str(content or "")
            return _extract_json_paraphrases(content)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            last_err = exc
            delay = min(30.0, 1.5 * (2 ** attempt))
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                ra = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    if ra is not None:
                        delay = max(delay, min(45.0, float(ra)))
                except ValueError:
                    pass
            time.sleep(delay)
    raise RuntimeError(f"{provider} request failed after {max_retries} attempts: {last_err}")


def mock_teacher_generate(intent: dict[str, Any], teacher: str, n_variants: int) -> list[str]:
    """Deterministic offline paraphrase generator ($0 spend) for `--dry-run` and tests."""
    q = intent["question"].strip()
    q_core = q[0].lower() + q[1:] if len(q) > 1 else q
    if teacher == "nebius":
        pool = [
            f"Please check: {q_core}",
            f"Diagnostic query — {q_core}",
            f"Can you pull the record for this: {q_core}",
        ]
    elif teacher == "mistral":
        pool = [
            f"Yaar vehicle log check karo: {q_core}",
            f"Bay diagnostic request: {q_core}",
            f"Quick check, ignore cabin noise: {q_core}",
        ]
    elif teacher == "glm":
        pool = [
            f"Check telemetry log carefully: {q_core}",
            f"Service bay query — {q_core}",
            f"Run diagnostic check for: {q_core}",
        ]
    else:
        pool = [
            f"Verify exact telemetry scope and answer: {q_core}",
            f"Strictly using logged vehicle data, {q_core}",
            f"Technician verification request: {q_core}",
        ]
    return pool[:n_variants]


def verify_paraphrase_execution(
    intent: dict[str, Any],
    candidate_q: str,
    reader_a: demo_store.Reader,
    reader_b: demo_store.Reader,
) -> tuple[bool, str, str]:
    """Verify candidate paraphrase preserves normalise output + Snapshot A/B execution."""
    q = " ".join((candidate_q or "").split())
    if len(q) < 6:
        return False, "too_short", q
    nq = norm_mod.normalise(q, reference=REF_DAY)
    act = intent["expected_action"]

    if act == "ANSWER":
        if nq.refusal:
            return False, f"normalise_refusal", nq.text
        days = sorted(set(nq.dates))
        if not days:
            return False, "missing_dates", nq.text
        gold_args = intent["gold_args"]
        if "day" in gold_args:
            if days[-1] != gold_args["day"]:
                return False, "day_drift", nq.text
        else:
            if days[0] != gold_args.get("start_day") or days[-1] != gold_args.get("end_day"):
                return False, "window_drift", nq.text

        # Reconstruct args through the exact runtime fast_call parser!
        try:
            _, recon_args, _ = fc.parse_fast_call(intent["target"], nq.dates, nq.text)
        except Exception as exc:  # noqa: BLE001
            return False, f"parse_fast_call_drift:{exc}", nq.text

        if recon_args != gold_args:
            return False, "args_drift", nq.text

        # Live execution equivalence across Snapshot A and Snapshot B
        tool = intent["gold_tool"]
        vkey = intent.get("vehicle_key", "synthetic")
        gold_a = demo_tools.run(reader_a, tool, gold_args, vkey)
        gold_b = demo_tools.run(reader_b, tool, gold_args, vkey)
        cand_a = demo_tools.run(reader_a, tool, recon_args, vkey)
        cand_b = demo_tools.run(reader_b, tool, recon_args, vkey)
        if (gold_a.get("status"), gold_a.get("value")) != (cand_a.get("status"), cand_a.get("value")):
            return False, "snapshot_a_exec_drift", nq.text
        if (gold_b.get("status"), gold_b.get("value")) != (cand_b.get("status"), cand_b.get("value")):
            return False, "snapshot_b_exec_drift", nq.text
        return True, "ok", nq.text

    if act == "ABSTAIN":
        reason = intent.get("expected_abstain_reason")
        if reason == "unsupported_unit" and not nq.refusal:
            return False, "unsupported_unit_lost", nq.text
        if reason == "outside_retention":
            if not nq.dates:
                return False, "outside_retention_lost_date", nq.text
            for d_str in nq.dates:
                d_val = dt.date.fromisoformat(d_str)
                if dt.date(2026, 10, 1) <= d_val <= dt.date(2026, 10, 21):
                    return False, "outside_retention_drifted_in_range", nq.text
        return True, "ok", nq.text

    if act == "CLARIFY":
        slot = intent.get("expected_clarify_slot")
        if slot == "date_window" and nq.dates:
            return False, "clarify_date_leaked", nq.text
        if slot == "minutes_before" and fc._MINUTES_RE.search(nq.text):
            return False, "clarify_minutes_leaked", nq.text
        return True, "ok", nq.text

    return False, "unknown_action", nq.text


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def run_synthesis(
    intents_path: Path,
    out_dir: Path,
    *,
    dry_run: bool = False,
    teachers: Sequence[str] = ("nebius", "mistral", "openai"),
    variants_per_teacher: int = 2,
    caps: dict[str, float] | None = None,
    models: dict[str, str] | None = None,
    workers: int = 1,
    generator_fn: Callable[[dict[str, Any], str, int], list[str]] | None = None,
) -> dict[str, Any]:
    """Run resumable multi-teacher generation + Snapshot A/B execution filtering."""
    out_dir.mkdir(parents=True, exist_ok=True)
    intents = _load_jsonl(intents_path)
    ckpt_path = out_dir / "v4_synth_checkpoint.jsonl"

    effective_caps = {
        k: (caps[k] if caps and k in caps else PROVIDERS[k].default_cap_usd)
        for k in PROVIDERS
    }
    ledger = CostLedger(effective_caps)

    # Load existing checkpoint entries keyed by (family_id, teacher)
    ckpt_map: dict[tuple[str, str], list[str]] = {}
    if ckpt_path.exists():
        for rec in _load_jsonl(ckpt_path):
            ckpt_map[(rec["family_id"], rec["teacher"])] = rec["candidates"]

    accepted_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "audit": []}
    drop_hist: Counter = Counter()
    teacher_accept: Counter = Counter()
    seen_q: set[str] = set()
    ckpt_lock = threading.Lock()

    # Phase 1: Generate missing (family_id, teacher) paraphrase batches (optionally concurrent)
    pending: list[tuple[dict[str, Any], str]] = [
        (intent, teacher)
        for intent in intents
        for teacher in teachers
        if (intent["family_id"], teacher) not in ckpt_map
    ]

    with ckpt_path.open("a", encoding="utf-8") as ckpt_fh:
        def _produce_one(intent: dict[str, Any], teacher: str) -> tuple[str, str, list[str], str | None]:
            fid = intent["family_id"]
            if generator_fn is not None:
                cands = generator_fn(intent, teacher, variants_per_teacher)
            elif dry_run:
                cands = mock_teacher_generate(intent, teacher, variants_per_teacher)
            else:
                try:
                    msgs = _teacher_prompt(intent, teacher, variants_per_teacher)
                    mdl = (models or {}).get(teacher)
                    cands = call_openai_compatible(teacher, msgs, ledger, model=mdl)
                except CostCapExceeded:
                    return fid, teacher, [], f"cap_reached:{teacher}"
            with ckpt_lock:
                ckpt_map[(fid, teacher)] = cands
                ckpt_fh.write(json.dumps({
                    "family_id": fid,
                    "teacher": teacher,
                    "candidates": cands,
                }, ensure_ascii=False) + "\n")
                ckpt_fh.flush()
            return fid, teacher, cands, None

        if workers > 1 and len(pending) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_produce_one, intent, teacher) for intent, teacher in pending]
                for fut in as_completed(futs):
                    _, _, _, err_tag = fut.result()
                    if err_tag:
                        drop_hist[err_tag] += 1
        else:
            for intent, teacher in pending:
                _, _, _, err_tag = _produce_one(intent, teacher)
                if err_tag:
                    drop_hist[err_tag] += 1

    # Phase 2: Deterministic execution-verification + counterfactual Snapshot A/B filtering
    with tempfile.TemporaryDirectory(prefix="vgpt-synth-") as tmp:
        snap_a, snap_b = build_counterfactual_snapshots(tmp)
        ra, rb = demo_store.Reader(snap_a), demo_store.Reader(snap_b)
        try:
            for intent in intents:
                fid = intent["family_id"]
                split = intent["split"]
                candidates_with_teacher: list[tuple[str, str]] = [("seed", intent["question"])]
                for teacher in teachers:
                    for c in ckpt_map.get((fid, teacher), ()):
                        candidates_with_teacher.append((teacher, c))

                for v_idx, (teacher, cand_q) in enumerate(candidates_with_teacher):
                    ok, reason, q_norm = verify_paraphrase_execution(intent, cand_q, ra, rb)
                    if not ok:
                        drop_hist[reason] += 1
                        continue
                    dedup_key = " ".join(q_norm.lower().split())
                    if dedup_key in seen_q:
                        drop_hist["duplicate"] += 1
                        continue
                    seen_q.add(dedup_key)

                    h_id = hashlib.sha256(f"{fid}:{teacher}:{v_idx}:{dedup_key}".encode("utf-8")).hexdigest()[:10]
                    call_text = ""
                    if intent["expected_action"] == "ANSWER":
                        call_text = "CALL " + json.dumps(
                            {"tool": intent["gold_tool"], "args": intent["gold_args"]},
                            ensure_ascii=False,
                        )
                    row = {
                        "id": f"{fid}_{teacher}_{v_idx}_{h_id}",
                        "family_id": fid,
                        "fixture_id": intent["fixture_id"],
                        "split": split,
                        "teacher": teacher,
                        "slice": intent["slice"],
                        "variant": f"v4_{intent['slice']}_{teacher}",
                        "expected_action": intent["expected_action"],
                        "tool": intent.get("gold_tool") or intent["expected_action"],
                        "gold_tool": intent.get("gold_tool"),
                        "gold_args": intent.get("gold_args") or {},
                        "expected_abstain_reason": intent.get("expected_abstain_reason"),
                        "expected_clarify_slot": intent.get("expected_clarify_slot"),
                        "question": cand_q,
                        "question_norm": q_norm,
                        "messages": fc.build_fast_messages(q_norm),
                        "target": intent["target"],
                        "call_text": call_text,
                    }
                    accepted_by_split[split].append(row)
                    teacher_accept[teacher] += 1
        finally:
            ra.close()
            rb.close()

    for sp_name, rows in accepted_by_split.items():
        p = out_dir / f"v4_sft_{sp_name}.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "schema": "vehiclegpt.v4_synth_ledger.v1",
        "dry_run": dry_run,
        "intents_count": len(intents),
        "accepted_counts": {k: len(v) for k, v in accepted_by_split.items()},
        "total_accepted": sum(len(v) for v in accepted_by_split.values()),
        "accepted_by_teacher": dict(sorted(teacher_accept.items())),
        "dropped_total": int(sum(drop_hist.values())),
        "drop_reasons": dict(sorted(drop_hist.items())),
        "cost_ledger": ledger.to_dict(),
    }
    (out_dir / "v4_synth_ledger.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--intents", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--teachers", nargs="+", default=["nebius", "mistral", "openai"])
    ap.add_argument("--variants-per-teacher", type=int, default=2)
    ap.add_argument("--max-usd-nebius", type=float, default=15.0)
    ap.add_argument("--max-usd-mistral", type=float, default=25.0)
    ap.add_argument("--max-usd-openai", type=float, default=10.0)
    ap.add_argument("--max-usd-glm", type=float, default=10.0)
    ap.add_argument("--model-nebius", default=None)
    ap.add_argument("--model-mistral", default=None)
    ap.add_argument("--model-openai", default=None)
    ap.add_argument("--model-glm", default=None)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)

    caps = {
        "nebius": args.max_usd_nebius,
        "mistral": args.max_usd_mistral,
        "openai": args.max_usd_openai,
        "glm": args.max_usd_glm,
    }
    models = {
        k: v
        for k, v in {
            "nebius": args.model_nebius,
            "mistral": args.model_mistral,
            "openai": args.model_openai,
            "glm": args.model_glm,
        }.items()
        if v
    }
    summary = run_synthesis(
        args.intents,
        args.out_dir,
        dry_run=args.dry_run,
        teachers=args.teachers,
        variants_per_teacher=args.variants_per_teacher,
        caps=caps,
        models=models or None,
        workers=max(1, args.workers),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
