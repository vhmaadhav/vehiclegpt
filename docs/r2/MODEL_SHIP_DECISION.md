# Stage 2 Model Ship Decision (Made Strictly on Dev Split Before OOD/Robust Scoring)

**Decision Date:** 2026-12-02 (prior to running `bench/ood_r2/ood_v1.jsonl` or `robust` on the `fast_call`-native checkpoint)

## Frozen Ship Model
- **Model:** `MiniCPM5-1B-fastcall-Q4_0.gguf` (`1.08B` params, `629.25 MiB` Q4_0)
- **Base model & licence:** `openbmb/MiniCPM5-1B` (Apache-2.0)
- **Training recipe:** LoRA `r=16, alpha=32, dropout=0.05` on all linear projections, `lr=2e-4` cosine, 2 epochs on `3,846` zero-overlap `fast_call` rows (`train/build_fast_call_sft.py`, `train/kaggle_fast_call_run.py`, private dataset `maadhavvh/vgpt-fast-call-sft-priv`)
- **GGUF SHA-256 (frozen):** `cd9926366a2935f2b8a22d1804eedf73a15911ac356cc61c44ffa671879243a2`
- **Private HF Backup:** `vhmaadhav/vehiclegpt-models` (`minicpm5_1b_fastcall_v1/MiniCPM5-1B-fastcall-Q4_0.gguf`, commit `a553fb95defaa761280c2ade3559f74870bd16a0`)

## Dev-Split Evidence (Pi 5, 2 Pinned A76 Cores, 2 GiB / 0 Swap, `-lm dio -fa on`)
Raw files: `results/pi5/dev_ablation/grammar_dev_{base,sft_old,fastcall}_q4_0.json` (+ `.run-manifest.json`), evaluated on `n=60` evenly-spaced items from `dev_fast_eval.jsonl` (300-item full dev unconstrained FP16 score on Kaggle: `100.0%` exact `300/300`).

| Model | Grammar | Invalid | Truncated | `tool_exact` | `slot_exact` | `p50 (ms)` | `p95 (ms)` |
|---|---|---:|---:|---:|---:|---:|---:|
| Base `MiniCPM5-1B-Q4_0` | ON | `2` (`3.3%`) | `2` (`3.3%`) | `45.0%` | `35.0%` | `1,220.9` | `1,538.0` |
| Base `MiniCPM5-1B-Q4_0` | OFF | `60` (`100.0%`) | `60` (`100.0%`) | `0.0%` | `0.0%` | `1,898.8` | `2,021.2` |
| Old-SFT `MiniCPM5-1B-ft-Q4_0` | ON | `0` (`0.0%`) | `0` (`0.0%`) | `90.0%` | `46.7%` | `1,303.2` | `1,832.1` |
| Old-SFT `MiniCPM5-1B-ft-Q4_0` | OFF | `59` (`98.3%`) | `56` (`93.3%`) | `1.7%` | `1.7%` | `1,953.7` | `2,134.5` |
| **`fast_call`-SFT `MiniCPM5-1B-fastcall-Q4_0`** | **ON** | **`0` (`0.0%`)** | **`0` (`0.0%`)** | **`98.3%`** | **`98.3%`** | **`1,220.7`** | **`1,562.6`** |
| **`fast_call`-SFT `MiniCPM5-1B-fastcall-Q4_0`** | OFF | `0` (`0.0%`) | `0` (`0.0%`) | `98.3%` | `98.3%` | `1,388.9` | `1,786.1` |

## Runtime Policy Frozen on Dev
1. **Format:** Compact single-turn `fast_call` (`~210`-token cached `FAST_SYSTEM` prefix + `3–12`-token `<tool> [slot...]` output) + deterministic date/window assembly + immediate verified template rendering (`demo/render.py`).
2. **Grammar:** **ON** (`demo.agent.fast_call.build_fast_gbnf()`). Accuracy is identical (`98.3%` ON vs `98.3%` OFF), while grammar ON guarantees zero invalid schema output and is `168 ms` faster at p50 (`1,220.7 ms` vs `1,388.9 ms`).
3. **CALL Guard (`VGPT_CALL_GUARD`):** Primary ship mode is **unaided (`VGPT_CALL_GUARD=off`, `VGPT_CALL_CONSTRAINT=free`)**. Note: guarded dev accuracy for `MiniCPM5-1B-fastcall-Q4_0` was not separately measured — `guard=off` was chosen on reasoning given the `98.3%` unaided dev accuracy (avoiding rules-router overrides), not from a guarded vs unaided dev A/B. Both unaided and guarded passes are reported on `ood_v1` and `robust` in Stage 2d.
4. **A55-Tier Small-Model Screen (Stage 2b):** `Qwen/Qwen3-0.6B` (**Apache-2.0**; chosen over `LFM2.5-350M` which uses Liquid AI's custom LFM Open License v1.0) is queued/training on Kaggle (`maadhavvh/vgpt-fast-call-qwen3-06b`) and will be evaluated on the exact same dev split once complete.

## Post-Run Provenance Log (Added 2026-12-02 22:30 IST / 17:00 UTC)
- **Ship decision commit pushed alone to `origin/feat/r2-agent-ingest-isolation`:** `1c078d9e3fedc84d8cc347acce17fd1c382ae195` at `2026-12-02T16:46:52Z` (`22:16:52+05:30`).
- **Pi 5 OOD & robust evaluation completion timestamps (UTC, from raw JSON `generated_utc`):**
  - `results/pi5/ood_eval/ood_v1_base_q4_0.json`: `2026-12-02T16:44:40Z` (baseline run started prior to push; no decision depended on it)
  - `results/pi5/ood_eval/ood_v1_sft_old_q4_0.json`: `2026-12-02T16:48:36Z` (after decision push)
  - `results/pi5/ood_eval/ood_v1_fastcall_q4_0.json`: `2026-12-02T16:52:19Z` (after decision push)
  - `results/pi5/fast_call_eval/fast_call_acc_fastcall_q4_0.json`: `2026-12-02T16:56:18Z` (after decision push)
- **No post-hoc retuning:** The frozen model (`cd9926366a29...`), grammar ON policy, and unaided default mode were unchanged after `ood_v1` / `robust` scoring.
