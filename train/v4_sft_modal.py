#!/usr/bin/env python3
"""Modal A10G BF16 LoRA SFT + Base-vs-v4 Dev Eval + GGUF Export for Qwen3-0.6B v4.

Usage:
  modal run train/v4_sft_modal.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import modal  # type: ignore
except ImportError:  # pragma: no cover
    modal = None


def evaluate_dev_split(
    model: Any,
    tok: Any,
    dev_rows: list[dict[str, Any]],
    *,
    enable_thinking: bool = False,
    max_new_tokens: int = 20,
) -> dict[str, Any]:
    """Greedy-decode all dev rows and score exact, tool_ok, abstain/clarify, and silent_wrong."""
    import torch
    from train.v4_sft_colab import _render_chat

    model.eval()
    model.config.use_cache = True
    prompts = [_render_chat(tok, r["messages"], enable_thinking) for r in dev_rows]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = [e for e in {im_end, tok.eos_token_id} if e is not None and e != tok.unk_token_id]

    preds: list[str] = []
    with torch.no_grad():
        for i in range(0, len(prompts), 32):
            chunk = prompts[i : i + 32]
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_ids or tok.eos_token_id,
            )
            p_len = enc["input_ids"].shape[1]
            for j in range(len(chunk)):
                txt = tok.decode(gen[j, p_len:], skip_special_tokens=True).strip()
                first_line = txt.splitlines()[0].strip() if txt else ""
                preds.append(first_line)

    n = len(dev_rows)
    exact_n = 0
    tool_n = 0
    ans_n = 0
    ans_exact = 0
    non_ans_n = 0
    non_ans_exact = 0
    sw_n = 0
    by_slice: dict[str, list[int]] = {}  # [exact, silent_wrong, n]

    for r, pred in zip(dev_rows, preds):
        gold = r["target"].strip()
        exp_act = r.get("expected_action", "ANSWER")
        sl = r.get("slice", "general")
        by_slice.setdefault(sl, [0, 0, 0])
        by_slice[sl][2] += 1

        ok = pred == gold
        t_ok = bool(pred) and pred.split()[0] == gold.split()[0]
        exact_n += int(ok)
        tool_n += int(t_ok)

        pred_head = pred.split()[0] if pred else ""
        is_pred_answer = bool(pred_head) and pred_head not in ("ABSTAIN", "CLARIFY")
        is_sw = (not ok) and is_pred_answer

        if exp_act == "ANSWER":
            ans_n += 1
            ans_exact += int(ok)
        else:
            non_ans_n += 1
            non_ans_exact += int(ok)

        sw_n += int(is_sw)
        by_slice[sl][0] += int(ok)
        by_slice[sl][1] += int(is_sw)

    return {
        "n": n,
        "exact_count": exact_n,
        "exact_rate": round(exact_n / n, 4) if n else 0.0,
        "tool_ok_rate": round(tool_n / n, 4) if n else 0.0,
        "answer_n": ans_n,
        "answer_exact_rate": round(ans_exact / ans_n, 4) if ans_n else 0.0,
        "abstain_clarify_n": non_ans_n,
        "abstain_clarify_exact_rate": round(non_ans_exact / non_ans_n, 4) if non_ans_n else 0.0,
        "silent_wrong_count": sw_n,
        "silent_wrong_rate": round(sw_n / n, 4) if n else 0.0,
        "by_slice": {
            k: {
                "n": v[2],
                "exact_rate": round(v[0] / v[2], 4),
                "silent_wrong_count": v[1],
            }
            for k, v in sorted(by_slice.items())
        },
    }


if modal is not None:  # pragma: no cover
    app = modal.App("vehiclegpt-v4-sft")
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "cmake", "build-essential")
        .pip_install(
            "torch>=2.4",
            "transformers>=4.49",
            "peft>=0.13",
            "accelerate>=0.34",
            "gguf",
            "sentencepiece",
            "protobuf",
        )
        .add_local_dir(
            str(ROOT),
            remote_path="/workspace",
            ignore=[".git", "results/stream_a_dryrun", "models", "bin", "**/__pycache__"],
        )
    )
    vol = modal.Volume.from_name("vehiclegpt-v4-checkpoints", create_if_missing=True)

    @app.function(image=image, gpu="A10G", timeout=3600 * 2, volumes={"/checkpoints": vol})
    def modal_sft_and_export(
        train_rel: str = "results/v4_prod/synth/v4_sft_train_clean.jsonl",
        dev_rel: str = "results/v4_prod/synth/v4_sft_dev_clean.jsonl",
        epochs: int = 2,
        max_cost_usd: float = 20.0,
        export_gguf: bool = True,
    ) -> dict[str, Any]:
        sys.path.insert(0, "/workspace")
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from train.v4_sft_colab import (
            DEFAULT_MODEL_ID,
            SFTConfig,
            export_merged_gguf,
            load_jsonl,
            run_gpu_training,
        )

        t0 = time.time()
        ws = Path("/workspace")
        train_p = ws / train_rel
        dev_p = ws / dev_rel
        out_dir = Path("/checkpoints/v4_sft")
        dev_rows = load_jsonl(dev_p)

        # 1. Base model baseline evaluation
        tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_ID)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        base_model = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL_ID, torch_dtype=torch.bfloat16).cuda()
        base_eval = evaluate_dev_split(base_model, tok, dev_rows, enable_thinking=False)
        del base_model
        torch.cuda.empty_cache()

        # 2. BF16 LoRA SFT
        cfg = SFTConfig(epochs=epochs, max_cost_usd=max_cost_usd, gpu_hourly_usd=1.10)
        train_res = run_gpu_training(train_p, dev_p, out_dir, cfg, do_export_gguf=False)

        # 3. Evaluate ep1 and ep2 checkpoints on dev
        ep_evals: dict[str, Any] = {}
        for ep in range(1, epochs + 1):
            ad_dir = out_dir / f"adapter_ep{ep}"
            if ad_dir.exists():
                m_base = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL_ID, torch_dtype=torch.bfloat16).cuda()
                m_peft = PeftModel.from_pretrained(m_base, str(ad_dir), is_trainable=False)
                ep_evals[f"ep{ep}"] = evaluate_dev_split(m_peft, tok, dev_rows, enable_thinking=False)
                del m_peft, m_base
                torch.cuda.empty_cache()

        # 4. Merge & export GGUF (Q4_0, Q4_K_M, Q8_0) from final adapter
        gguf_res = None
        if export_gguf:
            gguf_res = export_merged_gguf(
                DEFAULT_MODEL_ID,
                Path(train_res["final_adapter"]),
                out_dir / "gguf",
                quants=("Q4_0", "Q4_K_M", "Q8_0"),
                llama_cpp_dir=Path("/tmp/llama.cpp"),
            )

        vol.commit()
        return {
            "schema": "vehiclegpt.v4_sft_modal_report.v1",
            "total_wall_clock_s": round(time.time() - t0, 2),
            "base_dev_eval": base_eval,
            "sft_train_summary": train_res,
            "sft_dev_evals": ep_evals,
            "gguf_export": gguf_res,
        }

    @app.local_entrypoint()
    def main(epochs: int = 2, max_cost_usd: float = 20.0, export_gguf: bool = True) -> None:
        rep = modal_sft_and_export.remote(
            epochs=epochs,
            max_cost_usd=max_cost_usd,
            export_gguf=export_gguf,
        )
        out_path = ROOT / "results" / "v4_prod" / "v4_sft_modal_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
