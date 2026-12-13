#!/usr/bin/env python3
"""LoRA SFT of MiniCPM5-1B on Colab (T4). Loss on the target only (CALL line or ANSWER text).

Inputs (uploaded): sft_rows.jsonl (prefix, target), dev_prefix.jsonl (prompts for dev scoring).
Per epoch: save the adapter and write dev predictions (greedy CALL and ANSWER) for scoring locally.
Config: r=16, alpha=32, dropout 0.05, all linear layers, lr 2e-4 cosine, warmup 3%, batch 8, 3 epochs.
"""
import json
import math
import os
import random
import sys
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "openbmb/MiniCPM5-1B"
EPOCHS = int(os.environ.get("EPOCHS", 2))
BATCH = 8
MICRO = int(os.environ.get("MICRO", 8))
DT = torch.bfloat16 if os.environ.get("DTYPE", "bf16") == "bf16" else torch.float16
LR = 2e-4
MAXLEN = 1536
OUT = "/content/out"
os.makedirs(OUT, exist_ok=True)


def enc(tok, prefix, target):
    p = tok(prefix, add_special_tokens=False)["input_ids"]
    t = tok(target, add_special_tokens=False)["input_ids"]
    ids = (p + t)[:MAXLEN]
    labels = ([-100] * len(p) + t)[:MAXLEN]
    return ids, labels


def batches(rows, shuffle):
    idx = list(range(len(rows)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), BATCH):
        yield [rows[j] for j in idx[i:i + BATCH]]


def collate(b, pad):
    L = max(len(x[0]) for x in b)
    ids = torch.full((len(b), L), pad, dtype=torch.long)
    lab = torch.full((len(b), L), -100, dtype=torch.long)
    att = torch.zeros((len(b), L), dtype=torch.long)
    for i, (x, y) in enumerate(b):
        ids[i, :len(x)] = torch.tensor(x); lab[i, :len(y)] = torch.tensor(y); att[i, :len(x)] = 1
    return ids, lab, att


@torch.no_grad()
def predict(model, tok, prompts, max_new):
    out = []
    model.eval()
    for i in range(0, len(prompts), 16):
        chunk = prompts[i:i + 16]
        e = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        g = model.generate(**e, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id,
                           eos_token_id=[tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id])
        for j in range(len(chunk)):
            out.append(tok.decode(g[j, e["input_ids"].shape[1]:], skip_special_tokens=True).strip())
    model.train()
    return out


def main():
    random.seed(0); torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=DT).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    # base-model dev predictions with the same HF greedy decode (like-for-like with the fine-tuned epochs)
    dev_rows = [json.loads(l) for l in open("/content/dev_prefix.jsonl")]
    if not os.path.exists(f"{OUT}/dev_pred_base.jsonl"):
        base_calls = predict(model, tok, [d["p_call"] for d in dev_rows], 60)
        base_answers = predict(model, tok, [d["p_answer"] for d in dev_rows], 90)
        with open(f"{OUT}/dev_pred_base.jsonl", "w") as f:
            for d, c, a in zip(dev_rows, base_calls, base_answers):
                f.write(json.dumps({"id": d["id"], "call": c, "answer": a}, ensure_ascii=False) + "\n")
        print("BASE dev predictions written", flush=True)
    model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    rows_raw = [json.loads(l) for l in open("/content/sft_rows.jsonl")]
    rows = [enc(tok, r["prefix"], r["target"]) for r in rows_raw]
    dev = [json.loads(l) for l in open("/content/dev_prefix.jsonl")]
    steps_per_epoch = math.ceil(len(rows) / BATCH)
    total = steps_per_epoch * EPOCHS
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    step, t0 = 0, time.time()
    log = open(f"{OUT}/train_log.jsonl", "w")
    for ep in range(1, EPOCHS + 1):
        model.train()
        losses = []
        for b in batches(rows, True):
            # one optimizer step per BATCH=8 examples, run as two micro-batches of 4 (T4 memory: the
            # full-vocabulary logits of 8 x 1536 tokens do not fit)
            batch_loss = 0.0
            for m in range(0, len(b), MICRO):
                part = b[m:m + MICRO]
                ids, lab, att = collate(part, tok.pad_token_id)
                ids, lab, att = ids.cuda(), lab.cuda(), att.cuda()
                with torch.autocast("cuda", dtype=DT):
                    # chunked loss: run the backbone, then the LM head only on target positions
                    inner = model.get_base_model()
                    h = inner.model(input_ids=ids, attention_mask=att).last_hidden_state
                    tgt = lab[:, 1:]
                    keep = tgt != -100
                    logits = inner.lm_head(h[:, :-1][keep])
                    loss = torch.nn.functional.cross_entropy(logits.float(), tgt[keep])
                scaled = loss * (len(part) / len(b))
                scaled.backward()
                batch_loss += scaled.item()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); opt.zero_grad(set_to_none=True); sched.step()
            step += 1
            losses.append(batch_loss)
            if step in (10, 30):
                print(f"TIMING step {step} {time.time() - t0:.1f}s ({(time.time() - t0) / step:.2f} s/step)", flush=True)
            if step % 50 == 0:
                print(f"ep{ep} step {step}/{total} loss {sum(losses[-50:]) / 50:.4f} {time.time() - t0:.0f}s", flush=True)
        model.save_pretrained(f"{OUT}/ep{ep}")
        calls = predict(model, tok, [d["p_call"] for d in dev], 60)
        answers = predict(model, tok, [d["p_answer"] for d in dev], 90)
        with open(f"{OUT}/dev_pred_ep{ep}.jsonl", "w") as f:
            for d, c, a in zip(dev, calls, answers):
                f.write(json.dumps({"id": d["id"], "call": c, "answer": a}, ensure_ascii=False) + "\n")
        log.write(json.dumps({"epoch": ep, "train_loss": sum(losses) / len(losses), "seconds": time.time() - t0}) + "\n")
        log.flush()
        print(f"EPOCH {ep} done train_loss={sum(losses) / len(losses):.4f} {time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
