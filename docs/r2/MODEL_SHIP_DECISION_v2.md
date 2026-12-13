# Stage 2 Model Ship Decision v2 — weak-slice augmentation (frozen BEFORE any ood_v1 run)

> **SUPERSEDED BY v4.1 — see `docs/r2/MODEL_SHIP_DECISION_v4_1.md`.**
> This document records the MiniCPM5-1B-fastcall-v2 (sha `306fed4e…`) decision and its dev-only
> evidence. It is retained as history: the weak-slice work and its no-ood-tuning discipline carried
> into the v4.1 recipe. The shipped system is now **Qwen3-0.6B-v4.1-Q4_0** with the live 4-layer
> certification on the Pi 5 (`results/v4_prod/pi5_q4_v4_1_cert616.json`,
> `docs/r2/BASELINE_TABLE.md` rows flagged `SHIPPED-V4.1-ON-PI`). No number in this file is a
> shipped-system claim any more; `MiniCPM5-1B-fastcall-v2-Q4_0` measurements are research
> (flag `V2-SHIP-DECISION-ON-PI` in the baseline table).

**Decision date:** 2026-12-03. Written and committed before v2 training completes and before
any ood_v1 evaluation of v2. Companion to `MODEL_SHIP_DECISION.md` (v1), which stays in force
for the v1 ship model (`cd9926366a29…`) unless this document ships a v2.

## 1. Objective

Raise technician / hinglish / distractor-slice call accuracy without tuning on ood_v1
(WEAK_AREAS_AUDIT.md §1: the three slices score 60/70/70% vs 100% in-distribution; root
cause is generator coverage of the training data, not model capacity).

## 2. Data (all counts final; hashes of the exact files trained/evaluated on)

| Set | Rows | sha256 (first 16) | Source |
|---|---|---|---|
| v1 train (unchanged) | 3,846 | (v1 decision doc) | original fast_call rows |
| `train_weak_sft.jsonl` (new) | 2,783 | `d0286291bae567d9` | see breakdown below |
| `train_combined_sft.jsonl` (= v1 + new) | 6,629 | `f72ba3df574d1358` | training input |
| `aug_dev_fast_eval.jsonl` (new dev) | 177 | — (from `aug_dev_items.jsonl` sha `5dd735e566d113e6`) | same generator, held-out split |

New-rows breakdown (variant → count): `aug_technician` 389, `aug_hinglish` 242,
`aug_distractor` 392, `augpara_technician` 707, `augpara_hinglish` 387, `augpara_distractor` 666.

**Provenance (hard rule 2 compliance):**
- Template rows come from `train/build_weak_slice_aug.py`: hand-authored generic glossaries
  (technician jargon mapped to catalogue signals/events/tools), hand-authored Hinglish
  code-mixing templates, negation/correction frames and hard negatives. No ood_v1,
  robust or heldout_r2 item, question or failure was read, used or paraphrased; the
  generator reads only the tool catalogue.
- Paraphrase rows come from a teacher: `Qwen/Qwen2.5-7B-Instruct-AWQ` (**Apache-2.0**, run
  on Colab, anonymous pull, no tokens on the VM; recorded in `docs/r2/LICENCES.md`).
  Embedding near-dup model: `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0).
- Near-duplicate check vs `bench/ood_r2/ood_v1.jsonl` (sha `6ef7c0ba…`): word-8-gram overlap
  AND cosine ≥ 0.90 (MiniLM). Results: **0 flagged** out of 2,877 train candidates
  (1,023 template + 1,854 paraphrases) and 0 of 177 dev items (max dev similarity 0.846).
- Paraphrase verification drops (reported): 57 gold-mismatch (teacher changed the window or
  intent), 33 verbatim copies, 4 duplicates, 0 short outputs → 1,760 paraphrase rows kept.
- Every kept row (template and paraphrase) re-verifies against the runtime normaliser
  (`demo/agent/normalise.py`): the question must normalise to exactly its gold dates.

## 3. Recipe (identical to v1 — frozen)

Base `openbmb/MiniCPM5-1B` (Apache-2.0). LoRA r=16, alpha=32, dropout=0.05 on all linear
projections; lr 2e-4, cosine schedule, 3% warmup; batch 8; epochs 2; loss strictly on
assistant target tokens; max_len 512; seed 0. Adapter saved after each epoch.
Training compute: Colab L4 (GPU), data uploaded, artifacts downloaded after each epoch.

## 4. Checkpoint selection (dev only — frozen rule)

Among the per-epoch checkpoints {ep1, ep2}, evaluated on the dev sets only
(`aug_dev_fast_eval.jsonl`, `dev_fast_eval.jsonl`, `robust_fast_eval.jsonl`):

1. Select the checkpoint with the **highest min per-slice exact** on aug_dev
   (slices: `aug_technician`, `aug_hinglish`, `aug_distractor`).
2. Tie-break: higher aug_dev overall exact; then higher original-dev exact.
3. **Ship guard:** if the selected checkpoint's original-dev (`dev_fast_eval`) exact is
   below **98.0%** (v1 ship level was 98.3%), do NOT ship v2 — v1 stays the ship model.
4. **Regression guard (Pi):** in the Pi session, v1 and v2 run under the same harness; if
   any in-distribution slice (robust, per vtype) drops by more than 2 points for v2 vs v1,
   the regression is reported prominently and v2 is not claimed as an improvement there.

## 5. Runtime policy (unchanged from v1 — no re-tuning)

- fast_call format, grammar ON (`build_fast_gbnf`), unaided ship mode
  (`VGPT_CALL_GUARD=off`, `VGPT_CALL_CONSTRAINT=free`).
- Clarify-gate threshold stays frozen at tau=1.5 (A2 decision); it is NOT re-tuned for v2.

## 6. Harness change applied to both models (not a tuned parameter)

`demo/agent/fast_call.py` `parse_fast_call` no longer defaults `minutes_before` to 15 when
the minutes are absent; it refuses (parity with the rules path, `REASON_TEXT["no_minutes"]`).
Both v1 and v2 are evaluated under this fixed harness in the same Pi session, so the
comparison is like-for-like. Tests: `tests/test_weak_slice_fixes.py`.

## 7. ood_v1 status for v2 and the headline

ood_v1 is **"seen during development"** for v2: its slice structure motivated the
augmentation (no item or failure was used as data). v2 is scored on ood_v1 **once**, on the
Pi, inside the 2 GiB / swap-0 cgroup on 2 pinned cores, governor and clock logged — as a
generalisation check, not a headline. The headline for v2 comes from a **sealed ood_v2**
handed over by the reviewer after the v2 model hash is frozen.

## 8. Artifact path

Merged v2 adapter → GGUF Q4_0 (converted locally with `/data/vgpt-train/llama-pinned`) →
uploaded to HF `vhmaadhav/vehiclegpt-models` immediately after conversion → sha256 frozen
here once computed (filled in §9 when the conversion completes, before any eval).

## 9. Post-freeze additions (hashes and dev-selected checkpoint only; no policy changes)

**Dev-only evaluation (Colab T4, unconstrained greedy generation, target-string comparison; raw
`eval_ep1_summary.json` / `eval_ep2_summary.json`, artifacts under
`/data/vgpt-train/weak_slice_data/ft_v2/`):**

| Checkpoint | dev (300) | robust (466) | aug_dev (177) | aug slices (tech / hinglish / distractor) |
|---|---|---|---|---|
| ep1 | 99.67% | 99.79% | 98.31% | 98.55% / 95.0% / 100% |
| ep2 | 100.0% | 100.0% | 99.44% | 100% / 97.5% / 100% |

**Selected checkpoint (rule §4): ep2** — highest min per-slice exact on aug_dev
(97.5% vs 95.0%). Ship guard met: dev exact 100% ≥ 98%. Train losses: ep1 0.0567, ep2 0.0023.
Training provenance: `data_stats.json` (6,629 examples, 0 dropped-long, recipe identical to v1);
`train_log.jsonl`; teacher/paraphrase/near-dup counts in §2.

**GGUF Q4_0 (frozen before any ood_v1 run):**
- `MiniCPM5-1B-fastcall-v2-Q4_0.gguf`, 664,952,128 bytes,
  sha256 `306fed4e52d14714a513a3307d06dad60bd5d8754322708c519b6e37a6ce9bc0`
- Converted locally with `/data/vgpt-train/llama-pinned` (`convert_hf_to_gguf.py` f16 →
  `llama-quantize Q4_0`) from the merged ep2 model (Colab tarball sha256
  `f09df305a13e97334cfb9ab7a36f8e5292fe1e9d005deec9103ac91c4efb2a10`, verified on download).
- Uploaded to private HF `vhmaadhav/vehiclegpt-models` (repo `private: true` verified):
  `minicpm5_1b_fastcall_v2/` holds the GGUF, `adapter_ep2/`, both eval summaries,
  `data_stats.json`, `train_log.jsonl`, and the exact training data
  (`train_combined_sft.jsonl`, `aug_dev_items.jsonl`).
