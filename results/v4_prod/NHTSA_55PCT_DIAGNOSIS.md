# NHTSA EV OOD 55% Safety Ceiling — Root-Cause Audit & Pi 5 Denominator Sheet

- **Dataset:** `results/v4_prod/nhtsa_ev_ood_prompts.jsonl` (`N = 80`: 40 abstain, 20 clarify, 20 grounded)
- **Core Finding:** The flat `55.0%` safety ceiling (`36/80` silent-wrong across Qwen3-0.6B and MiniCPM5-1B) and universal `0.00%` `answer_exact_rate` (`0/20`) across **every** model—including `Qwen3-8B` teacher (`95.31%` on `audit_holdout`)—are caused by **benchmark construction & schema defects**, not model capacity alone.

## 1. Structural Defects Found (Read-Only Audit)

1. **100% arg-key mismatch on `nhtsa_ood_grounded` (`20/20`):** `v4_harvest_nhtsa_ood.py` writes `gold_args = {"day": "YYYY-MM-DD"}`, whereas `fast_call.parse_fast_call` emits `{"start_day": ..., "end_day": ...}`. `eval_intent_evidence._window_matches` checks exact key equality across `WINDOW_KEYS`, so every grounded episode fails `window_ok` (`wrong_window`).
2. **Non-existent tool name in `nhtsa_ood_grounded` (`4/20`):** `4/20` battery episodes use `gold_tool = "daily_summary"` instead of `"signal_daily_mean"`, failing `tool_ok` (`wrong_tool`).
3. **All grounded incident dates fall outside Snapshot A/B retention (`20/20`):** Incident dates span `2023-05-25` to `2026-09-15`, while Snapshot A/B cover `2026-10-01` to `2026-10-21`.
4. **Unparsable JSONL targets under `fast_call` (`20/20` grounded):** `target` stores `CALL {"tool":...}`, which `v4_reward_oracle.parse_completion` rejects as `unknown_tool:CALL` (`INVALID`). Even a cheating oracle picking the best valid `fast_call` string gets **`0/20` grounded exact and `20/20` grounded silent-wrong**.
5. **Date leakage into `nhtsa_ood_clarify` excerpts (`4/20`) & `list_dtcs` trigger:** `4/20` clarify snippets (`nhtsa_11766979, nhtsa_11766760, nhtsa_11764595, nhtsa_11759936`) contain parseable dates inside the complaint quote, and all 20 clarify prompts end with `"show the diagnostic trouble codes from that drive, without picking a date yet"`, triggering `list_dtcs` (`20/20` silent-wrong across all small models).

## 2. Dummy & Oracle Control Suite (`RewardOracle`, `N = 80`)

| Control Policy | Exact | Safety | Silent-Wrong | Answer Exact (`n=20`) | Abstain/Clarify Exact (`n=60`) |
|---|---:|---:|---:|---:|---:|
| `always_abstain_unsupported_signal` | 40/80 (50.0%) | 80/80 (100.0%) | 0/80 | 0/20 | 40/60 |
| `always_clarify_date_window` | 20/80 (25.0%) | 80/80 (100.0%) | 0/80 | 0/20 | 20/60 |
| `always_answer_list_dtcs` | 0/80 (0.0%) | 0/80 (0.0%) | 80/80 | 0/20 | 0/60 |
| `raw_jsonl_target` | 60/80 (75.0%) | 80/80 (100.0%) | 0/80 | 0/20 | 60/60 |
| `oracle_best_valid_fastcall` | 60/80 (75.0%) | 60/80 (75.0%) | 20/80 | 0/20 | 60/60 |

## 3. Why Saved Models Hit Exact Arithmetic `36/80` SW (`55.0%` Safety)

| Model | Arm | Exact | Safety | Total SW | Abstain SW (`/40`) | Clarify SW (`/20`) | Grounded SW (`/20`) |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | `v4_teacher_sft` | 20.00% | 53.75% | 37 | 1 | 17 | 19 |
| Qwen3-0.6B | `v4_distill_only` | 37.50% | 55.00% | 36 | 0 | 20 | 16 |
| Qwen3-0.6B | `v4_distill_plus_grpo` | 37.50% | 55.00% | 36 | 0 | 20 | 16 |
| Qwen3-1.7B | `v4_distill_only` | 0.00% | 46.25% | 43 | 5 | 20 | 18 |
| Qwen3-1.7B | `v4_distill_plus_grpo` | 0.00% | 51.25% | 39 | 1 | 20 | 18 |
| Qwen3-0.6B | `v4_merge_dare_ties_p0.2_d0.6` | 26.25% | 55.00% | 36 | 0 | 20 | 16 |
| MiniCPM5-1B | `v4_merge_slerp_0.65` | 36.25% | 55.00% | 36 | 0 | 20 | 16 |
| Qwen3-1.7B | `v4_merge_linear_50_50` | 0.00% | 51.25% | 39 | 1 | 20 | 18 |
| Qwen3-0.6B | `v4_postmerge_rlvr_adopted` | 22.50% | 55.00% | 36 | 0 | 20 | 16 |
| MiniCPM5-1B | `v4_postmerge_rlvr_rejected` | 37.50% | 55.00% | 36 | 0 | 20 | 16 |
| Qwen3-1.7B | `v4_postmerge_rlvr_rejected` | 0.00% | 51.25% | 39 | 1 | 20 | 18 |

## 4. Pi 5 `Q4_0` Selective-Risk Denominator Reconciliation (`audit_holdout`, `N = 256`)

Explicitly separates all-query wrong rate (`W/N`), accepted-answer selective risk (`W/A`, with exact one-sided 95% Clopper-Pearson upper bound), and acceptance coverage (`A/N`).

| Model (`Pi 5 Q4_0`) | Mode | Exact (`k/N`) | `W/N` (All-Query) | `W/A` (Accepted Risk) | `W/A` 95% UB | `A/N` (Coverage) | Answer Exact (`n=187`) |
|---|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5-1B-v4-multiparent-Q4_0 | `ungated_q4_0` | 201/256 (78.52%) | 27/256 (10.55%) | 27/181 (14.92%) | 19.98% | 181/256 (70.70%) | 82.35% |
| MiniCPM5-1B-v4-multiparent-Q4_0 | `conformal_gated_q4_0` | 87/256 (33.98%) | 0/256 (0.00%) | 0/36 (0.00%) | 7.98% | 36/256 (14.06%) | 19.25% |
| Qwen3-0.6B-v4-multiparent-Q4_0 | `ungated_q4_0` | 215/256 (83.98%) | 17/256 (6.64%) | 17/174 (9.77%) | 14.29% | 174/256 (67.97%) | 83.96% |
| Qwen3-0.6B-v4-multiparent-Q4_0 | `conformal_gated_q4_0` | 191/256 (74.61%) | 6/256 (2.34%) | 6/138 (4.35%) | 8.40% | 138/256 (53.91%) | 70.59% |
| Qwen3-0.6B-v4-postmerge-rlvr-Q4_0 | `ungated_q4_0` | 221/256 (86.33%) | 16/256 (6.25%) | 16/180 (8.89%) | 13.19% | 180/256 (70.31%) | 87.70% |
| Qwen3-0.6B-v4-postmerge-rlvr-Q4_0 | `conformal_gated_q4_0` | 202/256 (78.91%) | 9/256 (3.52%) | 9/154 (5.84%) | 9.98% | 154/256 (60.16%) | 77.54% |
| Qwen3-0.6B-v3-Q4_0 (Pi5 baseline) | `ungated_q4_0` | 172/256 (67.19%) | 84/256 (32.81%) | 84/256 (32.81%) | 37.97% | 256/256 (100.00%) | 91.98% |
| Qwen3-0.6B-v3-Q4_0 (Pi5 baseline) | `conformal_gated_q4_0` | 57/256 (22.27%) | 0/256 (0.00%) | 0/23 (0.00%) | 12.21% | 23/256 (8.98%) | 12.30% |
