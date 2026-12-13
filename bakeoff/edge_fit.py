#!/usr/bin/env python3
"""Edge fit (analytic, no model load): Q4_0 GGUF size, KV cache at 2,048 context, and Pi 5 speed estimates.

Architecture numbers come from each model's config.json (fetched 2026-11-29). Q4_0 = 4.5 bits per weight for
block tensors, token embedding / output head at Q6_K (6.5625 bpw, conservative), norms and metadata ~ negligible
(+8 MB for tokenizer and metadata). Pi estimates scale MiniCPM5-1B's measured Q4_0 numbers (prefill ~82 tok/s,
decode ~19 tok/s at 2 threads) by the ratio of per-token work: decode reads all block + head bytes per token,
prefill is compute bound on the block params. Estimates, not Pi measurements.
"""
import json
import os

OUT = "/home/maadhav/Documents/Development/vsl-wt-int/results/bakeoff/edge_fit.json"
CANDS = {
    "MiniCPM5-1B (control)": dict(hidden=1536, layers=24, heads=16, kv=2, hd=128, inter=4608, vocab=130560, tie=False),
    "Qwen2.5-1.5B-Instruct": dict(hidden=1536, layers=28, heads=12, kv=2, hd=128, inter=8960, vocab=151936, tie=True),
    "Qwen3-1.7B": dict(hidden=2048, layers=28, heads=16, kv=8, hd=128, inter=6144, vocab=151936, tie=True),
    "SmolLM2-1.7B-Instruct": dict(hidden=2048, layers=24, heads=32, kv=32, hd=64, inter=8192, vocab=49152, tie=True),
}
Q4_BPW, Q6_BPW = 4.5, 6.5625
CTX = 2048
MINI = {"prefill": 82.0, "decode": 19.0}
MIB = 2 ** 20
GIB = 2 ** 30


def analyse(c):
    q = c["heads"] * c["hd"]
    kvd = c["kv"] * c["hd"]
    per_layer = c["hidden"] * q + 2 * c["hidden"] * kvd + q * c["hidden"] + 3 * c["hidden"] * c["inter"]
    blocks = per_layer * c["layers"]
    emb = c["vocab"] * c["hidden"]
    head_params = emb  # output head (tied or untied) is one matmul per token
    total = blocks + emb + (0 if c["tie"] else emb)
    q4_bytes = blocks * Q4_BPW / 8 + (emb * Q6_BPW / 8 if c["tie"] else emb * Q4_BPW / 8 + emb * Q6_BPW / 8)
    q4_bytes += 8 * MIB
    kv_bytes = 2 * c["layers"] * kvd * 2 * CTX  # f16 K and V
    return dict(total_params=total, block_params=blocks, q4_0_bytes=q4_bytes, kv_2048_bytes=kv_bytes,
                q4_plus_kv_gib=(q4_bytes + kv_bytes) / GIB, head_params=head_params)


def main():
    res = {}
    ref = analyse(CANDS["MiniCPM5-1B (control)"])
    # decode bytes per token = block weights (Q4) + output head (Q6, read every token)
    ref_dec = ref["block_params"] * Q4_BPW / 8 + ref["head_params"] * Q6_BPW / 8
    ref_pre = ref["block_params"]
    for name, c in CANDS.items():
        a = analyse(c)
        dec = a["block_params"] * Q4_BPW / 8 + a["head_params"] * Q6_BPW / 8
        a["pi_decode_tok_s_est"] = round(MINI["decode"] * ref_dec / dec, 1)
        a["pi_prefill_tok_s_est"] = round(MINI["prefill"] * ref_pre / a["block_params"], 1)
        a["q4_0_mib"] = round(a["q4_0_bytes"] / MIB, 0)
        a["kv_2048_mib"] = round(a["kv_2048_bytes"] / MIB, 0)
        a["q4_plus_kv_gib"] = round(a["q4_plus_kv_gib"], 3)
        a["flag_over_1_3_gib"] = a["q4_plus_kv_gib"] > 1.3
        a["total_params_b"] = round(a["total_params"] / 1e9, 3)
        res[name] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in a.items()}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)
    for k, v in res.items():
        print(f"{k:24s} params={v['total_params_b']}B Q4_0={v['q4_0_mib']:.0f} MiB KV@2048={v['kv_2048_mib']:.0f} MiB "
              f"Q4+KV={v['q4_plus_kv_gib']} GiB flag={v['flag_over_1_3_gib']} "
              f"prefill~{v['pi_prefill_tok_s_est']} decode~{v['pi_decode_tok_s_est']} tok/s")


if __name__ == "__main__":
    main()
