# Weak-slice v2 results (Pi 5, capped, fixed harness) — 3 Dec 2026

Step-2 fix report. Raw files: `results/pi5/v2_eval/` (8 pre-fix JSONs + 2 post-fix JSONs + 10 run manifests + env logs).
Models: v1 `MiniCPM5-1B-fastcall-Q4_0.gguf` sha `cd9926366a29…`; v2
`MiniCPM5-1B-fastcall-v2-Q4_0.gguf` sha `306fed4e52d1…`. Both runs unaided, grammar ON,
fast_call, inside `MemoryMax=2G / MemorySwapMax=0 / AllowedCPUs=2-3` scopes
(`host.cgroup_cap.canonical_cap_verified: true` in **10/10** `results/pi5/v2_eval/*.run-manifest.json`
manifests — 8/8 pre-fix + 2/2 post-fix — warm peaks `812.7–830.8 MiB`; across the broader
`results/pi5/` directory prior to this update, `14/28` manifests were cap-verified while earlier
exploratory runs were uncapped). `ood_v1` was run ONCE for v2 after the decision doc was frozen
(§ `MODEL_SHIP_DECISION_v2.md`); for v2 it was already "seen during development", and after the
post-`d25a4ed` `fast_call.py` fixes (`_SUBSYSTEM_RE` / `minutes` handling matching `ood-technician-02`
and `ood-technician-04`), **`ood_v1` is NOT a clean OOD set for the post-fix pipeline** — post-fix
OOD claims come exclusively from the sealed `ood_v2` run.

## ood_v1 (n=60, frozen set)

| | v1 | v2 |
|---|---|---|
| call_exact (Wilson 95%) | 81.67% [70.1, 89.4] | **85.0% [73.9, 91.9]** |
| tool_exact | 85.0% | 93.3% |
| silent_wrong | 16.7% | 13.3% |
| refusal | 1.67% | 1.67% |
| p50 / p95 | 1244 / 1745 ms | 1407 / 2076 ms (clock 1500 MHz vs 1700 — not comparable) |

Per-slice call_exact: **technician 60→90%**, distractor 70→80%, hinglish 60→70%,
asr_noise 100→100%, date_formats 100→90%, owner_casual 100→80%.

Paired bootstrap (v2 − v1): **+3.33pp, CI [−6.67, +13.33], p=0.65 — not significant at
n=60.** Items v1 got right and v2 got wrong: 2 owner_casual, 1 hinglish, 1 date_formats.

## robust (n=60, the regression guard)

v1 100% [93.98, 1.0], v2 100% [93.98, 1.0] — **zero-point regression on every slice.**
Guard passed.

## dev (n=300)

v1 95.0% [91.9, 96.9] → v2 96.67% [94.0, 98.2]. public_bench 98→100%, hinglish dev 83→100%.
Both models share identical failures on the asr (84.2%) and plain (90.4%) dev slices —
pipeline-level (normaliser/assembly), not model-level; see known-limits.

## aug_dev (n=177, the new weak-slice dev set)

| | v1 | v2 |
|---|---|---|
| call_exact | 74.6% | **89.8%** [84.5, 93.5] |
| technician | 54/69 (78.3%) | **63/69 (91.3%)** |
| hinglish | 25/40 (62.5%) | **32/40 (80.0%)** |
| distractor | 53/68 (77.9%) | **64/68 (94.1%)** |

Paired bootstrap: **+15.25pp, CI [+10.17, +20.90] — significant.** This is the
pre-registered dev evidence for the fix; ood_v1 confirms directionally (+3.3pp, n.s.).

## Verdict against the frozen decision doc (§4)

1. Selected checkpoint ep2 by the frozen rule; ship guard met (dev ≥ 98% on the Colab
   unconstrained eval; the Pi pipeline-level dev numbers are 96.7% — see known-limits for
   the pipeline/model gap).
2. Regression guard: robust 0-point drop → PASSED. No in-distribution slice dropped more
   than 2 points on robust.
3. Small ood regressions (owner_casual −2/10, date_formats −1/10) are reported; n=10 per
   slice, not separable from noise, but honestly logged.
4. ood_v1 for v2 = "seen during development"; headline from sealed ood_v2 after the
   reviewer hands it over (model hash `306fed4e…` is frozen).

## Post-fix `fast_call.py` Pi 5 capped re-score (`dev_v2` & `aug_dev_v2` only — 4 Dec 2026)

Re-scored on Pi 5 inside `MemoryMax=2G / MemorySwapMax=0 / AllowedCPUs=2-3` (`canonical_cap_verified: true`,
`throttled=0x0`, `51.6–62.6 °C`, `v2_postfix_env.log`) using the exact same `MiniCPM5-1B-fastcall-v2-Q4_0.gguf`
model, unaided, grammar ON:

| Split | Pre-fix (`d25a4ed`) | Post-fix (`f6075e8`) | Delta | Raw JSONs |
|---|---|---|---|---|
| `dev_v2` (`n=300`, **in-distribution, fix diagnosed on this set**) | `96.67% [94.0, 98.2]` (`290/300`) | **`100.0% [98.7, 100.0]` (`300/300`)** *(in-distribution, fix diagnosed on this set)* | **`+3.33 pp`** (`asr 84.2→100%`, `plain 90.4→100%`) | `dev_v2.json` → `dev_v2_postfix.json` |
| `aug_dev_v2` (`n=177`) | `89.83% [84.5, 93.5]` (`159/177`) | **`89.83% [84.5, 93.5]` (`159/177`)** | **`0.00 pp`** (`distractor 94.1%`, `hinglish 80.0%`, `technician 91.3%`) | `aug_dev_v2.json` → `aug_dev_v2_postfix.json` |

**Honest conclusion & 18-miss classification (`results/pi5/v2_eval/aug_dev_miss_classification.json`, `aug_dev_v2_corrected_gold.json`):**
- `dev_v2` reached `100.0%` (`300/300`) **in-distribution, fix diagnosed on this set** (not a headline OOD figure; headline accuracy comes only from sealed `ood_v2` on 8 Dec).
- All 18 misses on `aug_dev_v2` (`159/177 = 89.83%`) were classified against model-level tool+slot accuracy (`173/177 = 97.74%`):
  - **`14/18` (`7.91 pp`) — benchmark-generator unit mismatch** in `train/build_weak_slice_aug.py`, which generated `pre_event_replay` text using `"{m} minutes"` while labelling `gold_args.window_s = m` seconds (`82/82` weak-slice `pre_event_replay` train rows / `8.0%` of `1,023` `aug_train`, and `14/14` dev rows). Generator unit bug fixed after training; it did not affect the SFT target (`window_s` is not in the target; verified `0/10` digits emitted unconstrained on Pi 5).
  - **Like-for-like corrected gold on original 177 questions (diagnosed on this set):** `89.83%` (`159/177`) raw gold bug → **`97.74%` (`173/177`, Wilson 95% CI `[94.3%, 99.1%]`)** corrected gold (fixing only `gold_args.window_s = min(3600, m * 60)` on the 14 items). Separate unit-fixed regeneration **`aug_dev_v2.1`** (`177` items: `163` byte-identical + `14` `1/2/3/5 min` items) also scores **`97.74%` (`173/177`, `[94.3%, 99.1%]`)**.
  - **`4/18` (`2.26 pp`) — genuine model-wrong** Hinglish `explain_change` → `largest_daily_drop` confusions (disclosed limit; no retraining).
  - **`0/18` — runtime pipeline bugs.**
- `ood_v1` was deliberately NOT re-scored post-fix.

## Known follow-ups (not claims)

- `aug_dev_v2` raw `89.83%` vs Colab `99.44%` is fully explained (`14` generator unit-label mismatches + `4` model-wrong Hinglish items); `fast_call.py` runtime has `0` remaining bugs on `aug_dev`.
- Latency needs the 8 Dec canonical run (clocks differed between the v1/v2 sessions).
