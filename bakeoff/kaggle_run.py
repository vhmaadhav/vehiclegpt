#!/usr/bin/env python3
"""Kaggle GPU kernel: LoRA SFT + greedy eval for ONE candidate (bake-off).

Generated per candidate by bakeoff/make_kernels.py (placeholders __MODEL_ID__ and __NAME__ are filled in).
Recipe = train/sft.py: LoRA r16 / alpha32 / dropout 0.05 on all linear layers, lr 2e-4 cosine with 3% warmup,
batch 8 (micro 4), 2 epochs, loss on assistant targets only (CALL line or ANSWER text), chunked LM head.
Differences forced by the T4 (no bf16): fp16 base weights, fp32 LoRA weights, GradScaler.
The kernel only generates. All scoring happens locally with train/score_gen.py (no model on the laptop).

Inputs : /kaggle/input/<dataset>/{sft_rows,dev_prefix,robust_prefix}.jsonl (MiniCPM-format prefixes)
Outputs: /kaggle/working/<NAME>/{train_log.jsonl, dev_pred_{base,ft}.jsonl, robust_pred_{base,ft}.jsonl,
         adapter/, merged/}
"""
import glob
import json
import math
import os
import random
import subprocess
import sys
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
MODEL_ID = "__MODEL_ID__"
NAME = "__NAME__"
EPOCHS = 2
BATCH = 8
MICRO = 4
LR = 2e-4
MAXLEN = 2048
OUT = f"/kaggle/working/{NAME}"
os.makedirs(OUT, exist_ok=True)
random.seed(0)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# Kaggle ships torchao 0.10 which breaks peft's import check; LoRA does not need torchao.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import transformers  # noqa: E402
import peft  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

log("MODEL", MODEL_ID, "| torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__,
    "| gpus", torch.cuda.device_count(), torch.cuda.get_device_name(0))

DATA = os.path.dirname(glob.glob("/kaggle/input/**/sft_rows.jsonl", recursive=True)[0])


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def parse_prefix(s):
    """MiniCPM-rendered prefix -> role/content messages (model-agnostic). The open assistant header
    with its empty think block is dropped; add_generation_prompt re-creates it per model."""
    if s.startswith("<s>"):
        s = s[3:]
    msgs = []
    for part in s.split("<|im_start|>")[1:]:
        role, _, body = part.partition("\n")
        if body.endswith("<|im_end|>\n"):
            body = body[: -len("<|im_end|>\n")]
        elif body.endswith("<|im_end|>"):
            body = body[: -len("<|im_end|>")]
        else:
            if body.strip() in ("", "<think>\n\n</think>", "<think>\n\n</think>\n\n"):
                continue
            raise ValueError("unexpected prefix tail: %r" % body[-80:])
        msgs.append({"role": role, "content": body})
    return msgs


sft = load_jsonl(f"{DATA}/sft_rows.jsonl")
dev = load_jsonl(f"{DATA}/dev_prefix.jsonl")
rob = load_jsonl(f"{DATA}/robust_prefix.jsonl")
log("rows: sft", len(sft), "dev", len(dev), "robust", len(rob))

tok = AutoTokenizer.from_pretrained(MODEL_ID)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "left"
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
EOS_IDS = [e for e in {IM_END, tok.eos_token_id} if e is not None and e != tok.unk_token_id]
log("pad", tok.pad_token, "eos ids", EOS_IDS)


def render(msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def enc_train(row):
    p = tok(render(parse_prefix(row["prefix"])), add_special_tokens=False)["input_ids"]
    t = tok(row["target"], add_special_tokens=False)["input_ids"]
    return p + t, [-100] * len(p) + t


train = [enc_train(r) for r in sft]
n_long = sum(1 for ids, _ in train if len(ids) > MAXLEN)
train = [x for x in train if len(x[0]) <= MAXLEN]
log("train examples", len(train), "dropped as longer than", MAXLEN, ":", n_long,
    "| max len", max(len(x[0]) for x in train))
json.dump({"sft_examples": len(train), "dropped_long": n_long}, open(f"{OUT}/data_stats.json", "w"))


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
def generate(model, prompts, max_new):
    model.eval()
    model.config.use_cache = True
    out = []
    for i in range(0, len(prompts), 16):
        chunk = prompts[i:i + 16]
        e = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        g = model.generate(**e, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id,
                           eos_token_id=EOS_IDS)
        for j in range(len(chunk)):
            out.append(tok.decode(g[j, e["input_ids"].shape[1]:], skip_special_tokens=True).strip())
    return out


def evaluate(model, tag):
    t0 = time.time()
    for name, rows in (("dev", dev), ("robust", rob)):
        pc = [render(parse_prefix(r["p_call"])) for r in rows]
        pa = [render(parse_prefix(r["p_answer"])) for r in rows]
        calls = generate(model, pc, 60)
        answers = generate(model, pa, 90)
        with open(f"{OUT}/{name}_pred_{tag}.jsonl", "w", encoding="utf-8") as f:
            for r, c, a in zip(rows, calls, answers):
                f.write(json.dumps({"id": r["id"], "call": c, "answer": a}, ensure_ascii=False) + "\n")
        log(f"EVAL {tag} {name} n={len(rows)} empty_calls={sum(1 for c in calls if not c)} "
            f"{time.time() - t0:.0f}s")


def main():
    model = None
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).cuda()
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).cuda()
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
        log_f.write(json.dumps({"epoch": ep, "train_loss": sum(losses) / len(losses),
                                "seconds": time.time() - t0}) + "\n")
        log_f.flush()
        log(f"EPOCH {ep} done train_loss={sum(losses) / len(losses):.4f} {(time.time() - t0) / 60:.1f}m")

    model.save_pretrained(f"{OUT}/adapter")
    evaluate(model, "ft")
    merged = model.merge_and_unload()
    merged.save_pretrained(f"{OUT}/merged", safe_serialization=True)
    tok.save_pretrained(f"{OUT}/merged")
    log("DONE")


if __name__ == "__main__":
    main()
