#!/usr/bin/env python3
"""Colab BF16 LoRA SFT + Matched SFT Continuation Control + GGUF Export for Qwen3-0.6B v4.

Matches the Master Plan recipe:
  - Model: Qwen/Qwen3-0.6B (thinking disabled: enable_thinking=False)
  - BF16 LoRA: rank=16, alpha=32, dropout=0.05 on all 7 linear projections
  - Optimizer: AdamW lr=2e-4, cosine schedule with 3% warmup, effective batch=32, max_len=512, 1-2 epochs
  - Loss strictly on assistant target tokens (prompt tokens masked with -100)
  - `--mode sft_continuation`: matched-budget SFT continuation control for fair RLVR comparison
  - `--export-gguf`: merges LoRA -> BF16/F16 HF -> pinned llama.cpp GGUF (Q4_0, Q4_K_M, Q8_0) + SHA-256
  - `--dry-run`: validates data schema, masking math, step budget, and cost cap without GPU/torch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LLAMA_CPP_PIN = "184862801a8747ca9fc0a84501419581aa9d37aa"
DEFAULT_MODEL_ID = "Qwen/Qwen3-0.6B"
LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class SFTConfig:
    model_id: str = DEFAULT_MODEL_ID
    mode: str = "sft"  # sft | sft_continuation
    epochs: int = 2
    effective_batch: int = 32
    micro_batch: int = 8
    lr: float = 2e-4
    warmup_ratio: float = 0.03
    max_len: int = 512
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    seed: int = 42
    max_steps: int | None = None
    gpu_hourly_usd: float = 1.25
    max_cost_usd: float = 60.0
    enable_thinking: bool = False
    quants: tuple[str, ...] = ("Q4_0", "Q4_K_M", "Q8_0")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def build_assistant_only_example(prompt_ids: list[int], target_ids: list[int], max_len: int) -> tuple[list[int], list[int]] | None:
    """Construct `(input_ids, labels)` with `-100` on every prompt token."""
    ids = prompt_ids + target_ids
    if len(ids) > max_len or not target_ids:
        return None
    labels = ([-100] * len(prompt_ids)) + list(target_ids)
    return ids, labels


def compute_schedule_plan(n_examples: int, cfg: SFTConfig) -> dict[str, Any]:
    grad_accum = max(1, cfg.effective_batch // cfg.micro_batch)
    steps_per_epoch = max(1, math.ceil(n_examples / cfg.effective_batch))
    planned_steps = steps_per_epoch * cfg.epochs
    if cfg.max_steps is not None:
        planned_steps = min(planned_steps, cfg.max_steps)
    warmup_steps = max(1, int(round(cfg.warmup_ratio * planned_steps)))
    # Conservative throughput estimate on Colab L4/A10G for 0.6B BF16 (~4.5 s / eff-batch-32 step)
    est_hours = (planned_steps * 4.5) / 3600.0
    est_cost_usd = round(est_hours * cfg.gpu_hourly_usd, 4)
    return {
        "n_examples": n_examples,
        "effective_batch": cfg.effective_batch,
        "micro_batch": cfg.micro_batch,
        "grad_accum": grad_accum,
        "steps_per_epoch": steps_per_epoch,
        "planned_steps": planned_steps,
        "warmup_steps": warmup_steps,
        "estimated_cost_usd": est_cost_usd,
        "within_cap": est_cost_usd <= cfg.max_cost_usd,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_dry_run(train_path: Path, dev_path: Path | None, out_dir: Path, cfg: SFTConfig) -> dict[str, Any]:
    """Validate dataset schema, assistant-only label masking, schedule math, and cost cap on CPU."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_rows = load_jsonl(train_path)
    dev_rows = load_jsonl(dev_path) if (dev_path and dev_path.exists()) else []

    bad_rows = 0
    mask_verified = 0
    for r in train_rows:
        msgs = r.get("messages")
        tgt = (r.get("target") or "").strip()
        if not isinstance(msgs, list) or len(msgs) < 2 or not tgt:
            bad_rows += 1
            continue
        # Proxy token-id masking check
        p_ids = [100 + i for i in range(max(4, len(json.dumps(msgs)) // 4))]
        t_ids = [200 + i for i in range(max(1, len(tgt.split()) + 1))]
        ex = build_assistant_only_example(p_ids, t_ids, cfg.max_len)
        if ex is None:
            bad_rows += 1
            continue
        ids, labels = ex
        assert all(lb == -100 for lb in labels[: len(p_ids)])
        assert labels[len(p_ids) :] == t_ids
        assert len(ids) == len(labels)
        mask_verified += 1

    plan = compute_schedule_plan(mask_verified, cfg)
    manifest = {
        "schema": "vehiclegpt.v4_sft_manifest.v1",
        "dry_run": True,
        "config": asdict(cfg),
        "train_rows": len(train_rows),
        "dev_rows": len(dev_rows),
        "mask_verified_rows": mask_verified,
        "bad_rows": bad_rows,
        "schedule": plan,
        "lora_target_modules": list(LORA_TARGET_MODULES),
        "llama_cpp_pin": LLAMA_CPP_PIN,
    }
    (out_dir / "sft_dryrun_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _render_chat(tok: Any, messages: list[dict[str, str]], enable_thinking: bool) -> str:
    try:
        return tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def export_merged_gguf(
    model_id: str,
    adapter_dir: Path,
    gguf_out_dir: Path,
    *,
    quants: Sequence[str] = ("Q4_0", "Q4_K_M", "Q8_0"),
    llama_cpp_dir: Path = Path("/content/llama.cpp"),
    pin: str = LLAMA_CPP_PIN,
) -> dict[str, Any]:
    """Merge LoRA adapter into BF16 HF weights and convert/quantize with pinned llama.cpp."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gguf_out_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = gguf_out_dir / "merged_hf"
    merged_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(model_id)
    base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tok.save_pretrained(str(merged_dir))

    if not llama_cpp_dir.exists():
        subprocess.run(
            ["git", "clone", "-q", "https://github.com/ggml-org/llama.cpp", str(llama_cpp_dir)],
            check=True,
        )
        subprocess.run(["git", "-C", str(llama_cpp_dir), "checkout", "-q", pin], check=True)

    f16_path = gguf_out_dir / "qwen3_0.6b_v4-f16.gguf"
    subprocess.run(
        [
            sys.executable,
            str(llama_cpp_dir / "convert_hf_to_gguf.py"),
            str(merged_dir),
            "--outtype",
            "f16",
            "--outfile",
            str(f16_path),
        ],
        check=True,
    )
    qbin = llama_cpp_dir / "build" / "bin" / "llama-quantize"
    if not qbin.exists():
        subprocess.run(
            ["cmake", "-S", str(llama_cpp_dir), "-B", str(llama_cpp_dir / "build"), "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF"],
            check=True,
        )
        subprocess.run(
            ["cmake", "--build", str(llama_cpp_dir / "build"), "--target", "llama-quantize", "-j4"],
            check=True,
        )

    hashes: dict[str, dict[str, Any]] = {"f16": {"file": f16_path.name, "sha256": _sha256_file(f16_path), "bytes": f16_path.stat().st_size}}
    for q in quants:
        q_path = gguf_out_dir / f"qwen3_0.6b_v4-{q}.gguf"
        subprocess.run([str(qbin), str(f16_path), str(q_path), q], check=True)
        hashes[q] = {"file": q_path.name, "sha256": _sha256_file(q_path), "bytes": q_path.stat().st_size}

    (gguf_out_dir / "SHA256SUMS").write_text(
        "\n".join(f"{v['sha256']}  {v['file']}" for v in hashes.values()) + "\n",
        encoding="utf-8",
    )
    manifest = {"schema": "vehiclegpt.v4_gguf_export.v1", "llama_cpp_pin": pin, "artifacts": hashes}
    (gguf_out_dir / "gguf_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_gpu_training(
    train_path: Path,
    dev_path: Path | None,
    out_dir: Path,
    cfg: SFTConfig,
    *,
    init_adapter: Path | None = None,
    do_export_gguf: bool = False,
) -> dict[str, Any]:
    """Full BF16 LoRA SFT / matched continuation control on CUDA GPU."""
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(train_path)
    dev_rows = load_jsonl(dev_path) if (dev_path and dev_path.exists()) else []

    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_suffix = "<|im_end|>" if (im_end is not None and im_end != tok.unk_token_id) else (tok.eos_token or "")

    encoded: list[tuple[list[int], list[int]]] = []
    dropped_long = 0
    for r in train_rows:
        p_ids = tok(_render_chat(tok, r["messages"], cfg.enable_thinking), add_special_tokens=False)["input_ids"]
        t_ids = tok(r["target"].strip() + eos_suffix, add_special_tokens=False)["input_ids"]
        ex = build_assistant_only_example(p_ids, t_ids, cfg.max_len)
        if ex is None:
            dropped_long += 1
        else:
            encoded.append(ex)

    plan = compute_schedule_plan(len(encoded), cfg)
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, torch_dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    if cfg.mode == "sft_continuation":
        if init_adapter is None:
            raise ValueError("--init-adapter is required for --mode sft_continuation")
        model = PeftModel.from_pretrained(model, str(init_adapter), is_trainable=True)
    else:
        lcfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(LORA_TARGET_MODULES),
        )
        model = get_peft_model(model, lcfg)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    total_steps = plan["planned_steps"]
    warm = plan["warmup_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm))),
    )

    def _collate(batch: list[tuple[list[int], list[int]]]):
        L = max(len(x[0]) for x in batch)
        ids = torch.full((len(batch), L), tok.pad_token_id, dtype=torch.long, device="cuda")
        lab = torch.full((len(batch), L), -100, dtype=torch.long, device="cuda")
        att = torch.zeros((len(batch), L), dtype=torch.long, device="cuda")
        for i, (x, y) in enumerate(batch):
            ids[i, : len(x)] = torch.tensor(x, dtype=torch.long, device="cuda")
            lab[i, : len(y)] = torch.tensor(y, dtype=torch.long, device="cuda")
            att[i, : len(x)] = 1
        return ids, lab, att

    grad_accum = plan["grad_accum"]
    t_start = time.time()
    opt_step = 0
    cost_halted = False
    log_path = out_dir / "train_log.jsonl"
    with log_path.open("w", encoding="utf-8") as log_fh:
        for ep in range(1, cfg.epochs + 1):
            random.shuffle(encoded)
            model.train()
            opt.zero_grad(set_to_none=True)
            accum_loss = 0.0
            micro_count = 0
            for i in range(0, len(encoded), cfg.micro_batch):
                ids, lab, att = _collate(encoded[i : i + cfg.micro_batch])
                out = model(input_ids=ids, attention_mask=att)
                shift_logits = out.logits[:, :-1, :].contiguous()
                shift_labels = lab[:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                ) / grad_accum
                loss.backward()
                accum_loss += float(loss.item())
                micro_count += 1
                if micro_count % grad_accum == 0 or (i + cfg.micro_batch) >= len(encoded):
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    opt_step += 1
                    elapsed_h = (time.time() - t_start) / 3600.0
                    spent_usd = elapsed_h * cfg.gpu_hourly_usd
                    log_fh.write(json.dumps({
                        "epoch": ep,
                        "step": opt_step,
                        "loss": round(accum_loss, 5),
                        "lr": round(sched.get_last_lr()[0], 8),
                        "spent_usd": round(spent_usd, 4),
                    }) + "\n")
                    log_fh.flush()
                    accum_loss = 0.0
                    if spent_usd >= cfg.max_cost_usd or (cfg.max_steps and opt_step >= cfg.max_steps):
                        cost_halted = spent_usd >= cfg.max_cost_usd
                        break
            ep_dir = out_dir / f"adapter_ep{ep}"
            model.save_pretrained(str(ep_dir))
            if cost_halted or (cfg.max_steps and opt_step >= cfg.max_steps):
                break

    final_adapter = out_dir / f"adapter_ep{ep}"
    summary = {
        "schema": "vehiclegpt.v4_sft_run.v1",
        "mode": cfg.mode,
        "model_id": cfg.model_id,
        "examples": len(encoded),
        "dropped_long": dropped_long,
        "steps_completed": opt_step,
        "cost_halted": cost_halted,
        "elapsed_s": round(time.time() - t_start, 2),
        "final_adapter": str(final_adapter),
    }
    if do_export_gguf:
        summary["gguf_export"] = export_merged_gguf(
            cfg.model_id, final_adapter, out_dir / "gguf", quants=cfg.quants
        )
    (out_dir / "sft_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--dev", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--mode", default="sft", choices=["sft", "sft_continuation"])
    ap.add_argument("--init-adapter", type=Path)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--effective-batch", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--max-cost-usd", type=float, default=60.0)
    ap.add_argument("--gpu-hourly-usd", type=float, default=1.25)
    ap.add_argument("--export-gguf", action="store_true")
    ap.add_argument("--quants", nargs="+", default=["Q4_0", "Q4_K_M", "Q8_0"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    cfg = SFTConfig(
        model_id=args.model_id,
        mode=args.mode,
        epochs=args.epochs,
        effective_batch=args.effective_batch,
        micro_batch=args.micro_batch,
        lr=args.lr,
        max_len=args.max_len,
        seed=args.seed,
        max_steps=args.max_steps,
        gpu_hourly_usd=args.gpu_hourly_usd,
        max_cost_usd=args.max_cost_usd,
        quants=tuple(args.quants),
    )
    if args.dry_run:
        res = run_dry_run(args.train, args.dev, args.out_dir, cfg)
    else:
        res = run_gpu_training(
            args.train,
            args.dev,
            args.out_dir,
            cfg,
            init_adapter=args.init_adapter,
            do_export_gguf=args.export_gguf,
        )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
