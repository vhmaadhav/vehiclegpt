#!/usr/bin/env python3
"""Colab VM job: fast_call LoRA v2 on MiniCPM5-1B with weak-slice augmentation (Step 2).

Mirrors /data/vgpt-train/fast_call_kernel/run.py exactly (same recipe: LoRA r=16,
alpha=32, dropout=0.05 on all linear projections, lr 2e-4 cosine with 3% warmup,
batch 8, 2 epochs, loss strictly on assistant target tokens, max_len 512) — only the
DATA differs (train_combined_sft.jsonl = original 3,846 rows + verified augmentation)
and the EVAL schedule (per-epoch evaluation on dev sets for the frozen dev-only
checkpoint rule in docs/r2/MODEL_SHIP_DECISION_v2.md).

Inputs (uploaded): /content/train_combined_sft.jsonl, /content/dev_fast_eval.jsonl,
                   /content/robust_fast_eval.jsonl, /content/aug_dev_fast_eval.jsonl
Outputs (download after EACH epoch): /content/ft_v2/adapter_ep{1,2}, eval summaries,
                   merged/ (for local GGUF Q4_0 conversion)
Usage: setsid nohup python3 colab_weak_ft_job.py > /content/ft.log 2>&1 &
"""
from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import transformers
import peft
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "openbmb/MiniCPM5-1B"
NAME = "minicpm5_1b_fastcall_v2"
EPOCHS = 2
BATCH = 8
MICRO = 8
LR = 2e-4
MAXLEN = 512
SEED = 0
OUT = f"/content/ft_v2/{NAME}"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
os_makedirs = __import__("os").makedirs
os_makedirs(OUT, exist_ok=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


train_rows = load_jsonl("/content/train_combined_sft.jsonl")
dev = load_jsonl("/content/dev_fast_eval.jsonl")
rob = load_jsonl("/content/robust_fast_eval.jsonl")
aug = load_jsonl("/content/aug_dev_fast_eval.jsonl")
log("rows: train", len(train_rows), "dev", len(dev), "robust", len(rob), "aug_dev", len(aug))

tok = AutoTokenizer.from_pretrained(MODEL_ID)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "left"
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
EOS_IDS = [e for e in {IM_END, tok.eos_token_id} if e is not None and e != tok.unk_token_id]


def render(msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def enc_train(row):
    p = tok(render(row["messages"]), add_special_tokens=False)["input_ids"]
    t = tok(row["target"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return p + t, [-100] * len(p) + t


train = [enc_train(r) for r in train_rows]
n_long = sum(1 for ids, _ in train if len(ids) > MAXLEN)
train = [x for x in train if len(x[0]) <= MAXLEN]
log("train examples", len(train), "dropped >", MAXLEN, ":", n_long)
json.dump({"train_examples": len(train), "dropped_long": n_long,
           "recipe": {"lora_r": 16, "alpha": 32, "dropout": 0.05, "lr": LR, "epochs": EPOCHS,
                       "batch": BATCH, "maxlen": MAXLEN, "warmup": 0.03, "seed": SEED}},
          open(f"{OUT}/data_stats.json", "w"))


def collate(b):
    L = max(len(x[0]) for x in b)
    ids = torch.full((len(b), L), tok.pad_token_id, dtype=torch.long)
    lab = torch.full((len(b), L), -100, dtype=torch.long)
    att = torch.zeros((len(b), L), dtype=torch.long)
    for i, (x, y) in enumerate(b):
        ids[i, : len(x)] = torch.tensor(x)
        lab[i, : len(y)] = torch.tensor(y)
        att[i, : len(x)] = 1
    return ids, lab, att


@torch.no_grad()
def generate(model, prompts, max_new=18):
    model.eval()
    model.config.use_cache = True
    out = []
    for i in range(0, len(prompts), 32):
        chunk = prompts[i:i + 32]
        e = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        g = model.generate(**e, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=tok.pad_token_id, eos_token_id=EOS_IDS)
        for j in range(len(chunk)):
            out.append(tok.decode(g[j, e["input_ids"].shape[1]:], skip_special_tokens=True).strip())
    return out


def evaluate(model, tag):
    """Dev-only evaluation: original dev, robust, aug_dev overall + per vtype slice."""
    t0 = time.time()
    summary = {}
    for name, rows in (("dev", dev), ("robust", rob), ("aug_dev", aug)):
        prompts = [render(r["messages"]) for r in rows]
        preds = generate(model, prompts, max_new=18)
        exact, tool_ok = 0, 0
        by_variant: dict[str, list] = {}
        with open(f"{OUT}/{name}_pred_{tag}.jsonl", "w", encoding="utf-8") as f:
            for r, p in zip(rows, preds):
                gold = r["target"].strip()
                first_line = p.splitlines()[0].strip() if p else ""
                ok = first_line == gold
                tok_ok = bool(first_line) and first_line.split()[0] == gold.split()[0]
                exact += int(ok)
                tool_ok += int(tok_ok)
                v = r.get("variant", "")
                by_variant.setdefault(v, [0, 0])
                by_variant[v][0] += int(ok)
                by_variant[v][1] += 1
                f.write(json.dumps({"id": r["id"], "variant": v, "gold": gold,
                                    "pred": first_line, "exact": ok, "tool_ok": tok_ok},
                                   ensure_ascii=False) + "\n")
        summary[name] = {
            "n": len(rows), "exact": round(exact / len(rows), 4), "tool_ok": round(tool_ok / len(rows), 4),
            "by_variant": {k: {"exact": round(v[0] / v[1], 4), "n": v[1]} for k, v in sorted(by_variant.items())},
        }
        log(f"EVAL {tag} {name}: exact={exact}/{len(rows)} ({exact/len(rows)*100:.2f}%) "
            f"tool={tool_ok}/{len(rows)} {time.time()-t0:.0f}s")
        for v, st in sorted(summary[name]["by_variant"].items()):
            log(f"   {v}: exact={st['exact']*100:.1f}% (n={st['n']})")
    json.dump(summary, open(f"{OUT}/eval_{tag}_summary.json", "w"), indent=2)
    return summary


def main():
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).cuda()
    evaluate(model, "base")

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    for _, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    inner = model.get_base_model()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train) / BATCH)
    total = steps_per_epoch * EPOCHS
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda")
    log_f = open(f"{OUT}/train_log.jsonl", "w")
    step, t0 = 0, time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        idx = list(range(len(train)))
        random.shuffle(idx)
        losses = []
        for i in range(0, len(idx), BATCH):
            b = [train[j] for j in idx[i:i + BATCH]]
            batch_loss = 0.0
            for m in range(0, len(b), MICRO):
                part = b[m:m + MICRO]
                ids, lab, att = [t.cuda() for t in collate(part)]
                with torch.autocast("cuda", dtype=torch.float16):
                    h = inner.model(input_ids=ids, attention_mask=att).last_hidden_state
                    tgt = lab[:, 1:]
                    keep = tgt != -100
                    logits = inner.lm_head(h[:, :-1][keep])
                    loss = F.cross_entropy(logits.float(), tgt[keep])
                scaled = loss * (len(part) / len(b))
                scaler.scale(scaled).backward()
                batch_loss += scaled.item()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            losses.append(batch_loss)
            if step % 50 == 0 or step == 10:
                el = time.time() - t0
                eta = el / step * (total - step)
                log(f"ep{ep} step {step}/{total} loss {sum(losses[-50:]) / len(losses[-50:]):.4f} "
                    f"elapsed {el / 60:.1f}m eta {eta / 60:.1f}m")
        model.save_pretrained(f"{OUT}/adapter_ep{ep}")
        evaluate(model, f"ep{ep}")
        log_f.write(json.dumps({"epoch": ep, "train_loss": sum(losses) / len(losses),
                                "seconds": time.time() - t0}) + "\n")
        log_f.flush()
        log(f"EPOCH {ep} done train_loss={sum(losses) / len(losses):.4f} {(time.time() - t0) / 60:.1f}m")

    model.save_pretrained(f"{OUT}/adapter")
    merged = model.merge_and_unload()
    merged.save_pretrained(f"{OUT}/merged", safe_serialization=True)
    tok.save_pretrained(f"{OUT}/merged")
    log("DONE")


if __name__ == "__main__":
    main()
