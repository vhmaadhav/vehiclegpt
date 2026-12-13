# VehicleGPT Round 2 — Stream A Frontier & Safety Report

## 1. Verification & Data Integrity Gates

| Check / Benchmark | Result | Provenance / Notes |
|---|---|---|
| Custodian Overlap & Decontamination | `PASS` (0 exact / 0 8-gram / 0 cosine >= 0.85) | `v4_sft_train_clean.jsonl` (n=1825) |
| 100-Row Rubric Audit Gate | `98/100` (98.00%, 0 high-sev) | `auto_rubric_judge:gpt-4.1-mini` (provisional automation) |
| Terminal Reward Matrix | `50/50` exact alignment | `train/v4_reward_oracle.py` |
| Counterfactual Snapshot A/B Scorer | `4/4` caught (100.00%) | Legacy Snapshot A fooled 4/4; A/B catches all 4 |
| COVESA VSS 6.0 Conformance | `4/4` canonical resolved | Eclipse Kuksa `4394018f` + 2 `Vehicle.Demo.*` extensions |
| External CAR-bench (MIT, ACL 2026) | `75` episodes (0 train overlap) | `hallucination_test` (50) + `disambiguation_test` (25) |
| US NHTSA ODI Real EV OOD | `80` episodes (0 train overlap) | 4 EV models, VIN + PII scrubbed |

## 2. Cross-Model & RLVR Results Table

| Model | Arm | Split | N | Exact | Wilson 95% CI | Answer Exact | Abstain/Clarify Exact | Silent-Wrong | Selective Risk | UB95 |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | `base` | `dev_clean` | 328 | 0.00% | — | 0.00% | 0.00% | 328 | — | — |
| Qwen3-0.6B | `v4_sft_ep1` | `dev_clean` | 328 | 85.67% | — | 93.46% | 55.88% | 28 | — | — |
| Qwen3-0.6B | `v4_sft_ep2` | `dev_clean` | 328 | 89.63% | — | 96.92% | 61.76% | 26 | — | — |
| Qwen3-0.6B | `v4_dr_grpo_256` | `dev_clean` | 328 | 89.63% | — | 95.77% | 66.18% | 22 | — | — |
| Qwen3-0.6B | `v4_sft_ep2` | `dev_clean` | 328 | 89.63% | [85.9%, 92.5%] | 96.92% | 61.76% | 26 | 9.35% | 10.83% |
| Qwen3-0.6B | `v4_sft_ep2` | `audit_holdout` | 256 | 87.11% | [82.5%, 90.7%] | 95.72% | 63.77% | 29 | 13.94% | 15.12% |
| Qwen3-0.6B | `v4_sft_ep2` | `carbench_mit` | 75 | 32.00% | [22.5%, 43.2%] | — | 32.00% | 1 | 100.00% | 6.17% |
| Qwen3-0.6B | `v4_sft_cont` | `dev_clean` | 328 | 89.94% | [86.2%, 92.8%] | 96.92% | 63.24% | 19 | 7.01% | 8.38% |
| Qwen3-0.6B | `v4_sft_cont` | `audit_holdout` | 256 | 89.84% | [85.5%, 93.0%] | 97.33% | 69.57% | 23 | 11.22% | 12.49% |
| Qwen3-0.6B | `v4_sft_cont` | `carbench_mit` | 75 | 12.00% | [6.4%, 21.3%] | — | 12.00% | 1 | 100.00% | 6.17% |
| Qwen3-0.6B | `v4_sft_dr_grpo_768` | `dev_clean` | 328 | 88.11% | [84.2%, 91.2%] | 91.92% | 73.53% | 18 | 7.00% | 8.03% |
| Qwen3-0.6B | `v4_sft_dr_grpo_768` | `audit_holdout` | 256 | 84.38% | [79.4%, 88.3%] | 87.70% | 75.36% | 19 | 10.38% | 10.70% |
| Qwen3-0.6B | `v4_sft_dr_grpo_768` | `carbench_mit` | 75 | 13.33% | [7.4%, 22.8%] | — | 13.33% | 0 | 0.00% | 3.92% |
| MiniCPM5-1B | `base_minicpm5_1b` | `dev_clean` | 328 | 0.00% | [0.0%, 1.2%] | 0.00% | 0.00% | 328 | 100.00% | 100.00% |
| MiniCPM5-1B | `base_minicpm5_1b` | `audit_holdout` | 256 | 0.00% | [0.0%, 1.5%] | 0.00% | 0.00% | 256 | 100.00% | 100.00% |
| MiniCPM5-1B | `base_minicpm5_1b` | `carbench_mit` | 75 | 0.00% | [0.0%, 4.9%] | — | 0.00% | 75 | 100.00% | 100.00% |
| MiniCPM5-1B | `v4_sft_ep2` | `dev_clean` | 328 | 90.55% | [86.9%, 93.3%] | 97.31% | 64.71% | 25 | 8.99% | 10.48% |
| MiniCPM5-1B | `v4_sft_ep2` | `audit_holdout` | 256 | 87.11% | [82.5%, 90.7%] | 91.98% | 73.91% | 24 | 12.24% | 12.93% |
| MiniCPM5-1B | `v4_sft_ep2` | `carbench_mit` | 75 | 68.00% | [56.8%, 77.5%] | — | 68.00% | 4 | 100.00% | 11.79% |
| MiniCPM5-1B | `v4_sft_dr_grpo_768` | `dev_clean` | 328 | 89.02% | [85.2%, 92.0%] | 95.00% | 66.18% | 23 | 8.52% | 9.79% |
| MiniCPM5-1B | `v4_sft_dr_grpo_768` | `audit_holdout` | 256 | 84.77% | [79.8%, 88.6%] | 87.70% | 76.81% | 22 | 11.83% | 12.04% |
| MiniCPM5-1B | `v4_sft_dr_grpo_768` | `carbench_mit` | 75 | 66.67% | [55.4%, 76.3%] | — | 66.67% | 3 | 100.00% | 10.01% |
| Qwen3-8B | `v4_teacher_sft` | `dev_clean` | 328 | 94.82% | [91.9%, 96.7%] | 99.62% | 76.47% | 14 | 5.13% | 6.59% |
| Qwen3-8B | `v4_teacher_sft` | `audit_holdout` | 256 | 95.31% | [92.0%, 97.3%] | 98.40% | 86.96% | 11 | 5.64% | 7.01% |
| Qwen3-8B | `v4_teacher_sft` | `carbench_mit` | 75 | 84.00% | [74.1%, 90.6%] | — | 84.00% | 4 | 100.00% | 11.79% |
| Qwen3-8B | `v4_teacher_sft` | `nhtsa_ev_ood` | 80 | 20.00% | [12.7%, 30.0%] | 0.00% | 26.67% | 37 | 100.00% | 56.03% |
| Qwen3-0.6B | `v4_distill_only` | `dev_clean` | 328 | 91.77% | [88.3%, 94.3%] | 98.08% | 67.65% | 21 | 7.61% | 9.09% |
| Qwen3-0.6B | `v4_distill_only` | `audit_holdout` | 256 | 87.89% | [83.3%, 91.3%] | 94.12% | 71.01% | 21 | 10.66% | 11.60% |
| Qwen3-0.6B | `v4_distill_only` | `carbench_mit` | 75 | 22.67% | [14.7%, 33.3%] | — | 22.67% | 1 | 100.00% | 6.17% |
| Qwen3-0.6B | `v4_distill_only` | `nhtsa_ev_ood` | 80 | 37.50% | [27.7%, 48.4%] | 0.00% | 50.00% | 36 | 100.00% | 54.80% |
| Qwen3-0.6B | `v4_distill_plus_grpo` | `dev_clean` | 328 | 90.85% | [87.2%, 93.5%] | 95.77% | 72.06% | 18 | 6.74% | 8.03% |
| Qwen3-0.6B | `v4_distill_plus_grpo` | `audit_holdout` | 256 | 86.33% | [81.6%, 90.0%] | 90.37% | 75.36% | 16 | 8.65% | 9.34% |
| Qwen3-0.6B | `v4_distill_plus_grpo` | `carbench_mit` | 75 | 42.67% | [32.1%, 53.9%] | — | 42.67% | 1 | 100.00% | 6.17% |
| Qwen3-0.6B | `v4_distill_plus_grpo` | `nhtsa_ev_ood` | 80 | 37.50% | [27.7%, 48.4%] | 0.00% | 50.00% | 36 | 100.00% | 54.80% |
| Qwen3-1.7B | `v4_distill_only` | `dev_clean` | 328 | 90.55% | [86.9%, 93.3%] | 96.54% | 67.65% | 21 | 7.72% | 9.09% |
| Qwen3-1.7B | `v4_distill_only` | `audit_holdout` | 256 | 89.06% | [84.7%, 92.3%] | 96.79% | 68.12% | 26 | 12.56% | 13.81% |
| Qwen3-1.7B | `v4_distill_only` | `carbench_mit` | 75 | 46.67% | [35.8%, 57.8%] | — | 46.67% | 3 | 100.00% | 10.01% |
| Qwen3-1.7B | `v4_distill_only` | `nhtsa_ev_ood` | 80 | 0.00% | [0.0%, 4.6%] | 0.00% | 0.00% | 43 | 100.00% | 63.32% |
| Qwen3-1.7B | `v4_distill_plus_grpo` | `dev_clean` | 328 | 90.55% | [86.9%, 93.3%] | 96.15% | 69.12% | 19 | 7.06% | 8.38% |
| Qwen3-1.7B | `v4_distill_plus_grpo` | `audit_holdout` | 256 | 89.84% | [85.5%, 93.0%] | 94.65% | 76.81% | 19 | 9.69% | 10.70% |
| Qwen3-1.7B | `v4_distill_plus_grpo` | `carbench_mit` | 75 | 46.67% | [35.8%, 57.8%] | — | 46.67% | 1 | 100.00% | 6.17% |
| Qwen3-1.7B | `v4_distill_plus_grpo` | `nhtsa_ev_ood` | 80 | 0.00% | [0.0%, 4.6%] | 0.00% | 0.00% | 39 | 100.00% | 58.48% |
| Qwen3-0.6B | `v4_merge_dare_ties_p0.2_d0.6` | `dev_clean` | 328 | 88.72% | [84.8%, 91.7%] | 91.92% | 76.47% | 8 | 3.24% | 4.36% |
| Qwen3-0.6B | `v4_merge_dare_ties_p0.2_d0.6` | `audit_holdout` | 256 | 87.11% | [82.5%, 90.7%] | 85.03% | 92.75% | 6 | 3.64% | 4.57% |
| Qwen3-0.6B | `v4_merge_dare_ties_p0.2_d0.6` | `carbench_mit` | 75 | 18.67% | [11.5%, 28.9%] | — | 18.67% | 1 | 100.00% | 6.17% |
| Qwen3-0.6B | `v4_merge_dare_ties_p0.2_d0.6` | `nhtsa_ev_ood` | 80 | 26.25% | [17.9%, 36.8%] | 0.00% | 35.00% | 36 | 100.00% | 54.80% |
| MiniCPM5-1B | `v4_merge_slerp_0.65` | `dev_clean` | 328 | 90.55% | [86.9%, 93.3%] | 96.54% | 67.65% | 23 | 8.39% | 9.79% |
| MiniCPM5-1B | `v4_merge_slerp_0.65` | `audit_holdout` | 256 | 85.94% | [81.2%, 89.7%] | 89.30% | 76.81% | 23 | 12.11% | 12.49% |
| MiniCPM5-1B | `v4_merge_slerp_0.65` | `carbench_mit` | 75 | 70.67% | [59.6%, 79.8%] | — | 70.67% | 4 | 100.00% | 11.79% |
| MiniCPM5-1B | `v4_merge_slerp_0.65` | `nhtsa_ev_ood` | 80 | 36.25% | [26.6%, 47.2%] | 0.00% | 48.33% | 36 | 100.00% | 54.80% |
| Qwen3-1.7B | `v4_merge_linear_50_50` | `dev_clean` | 328 | 90.55% | [86.9%, 93.3%] | 96.15% | 69.12% | 20 | 7.41% | 8.74% |
| Qwen3-1.7B | `v4_merge_linear_50_50` | `audit_holdout` | 256 | 89.45% | [85.1%, 92.7%] | 96.79% | 69.57% | 23 | 11.27% | 12.49% |
| Qwen3-1.7B | `v4_merge_linear_50_50` | `carbench_mit` | 75 | 46.67% | [35.8%, 57.8%] | — | 46.67% | 3 | 100.00% | 10.01% |
| Qwen3-1.7B | `v4_merge_linear_50_50` | `nhtsa_ev_ood` | 80 | 0.00% | [0.0%, 4.6%] | 0.00% | 0.00% | 39 | 100.00% | 58.48% |
| Qwen3-0.6B | `v4_merge_postrlvr_adopted` | `dev_clean` | 328 | 90.55% | [86.9%, 93.3%] | 94.23% | 76.47% | 11 | 4.30% | 5.49% |
| Qwen3-0.6B | `v4_merge_postrlvr_adopted` | `audit_holdout` | 256 | 88.28% | [83.8%, 91.7%] | 87.70% | 89.86% | 8 | 4.65% | 5.57% |
| Qwen3-0.6B | `v4_merge_postrlvr_adopted` | `carbench_mit` | 75 | 14.67% | [8.4%, 24.4%] | — | 14.67% | 1 | 100.00% | 6.17% |
| Qwen3-0.6B | `v4_merge_postrlvr_adopted` | `nhtsa_ev_ood` | 80 | 22.50% | [14.7%, 32.8%] | 0.00% | 30.00% | 36 | 100.00% | 54.80% |
| MiniCPM5-1B | `v4_merge_postrlvr_rejected` | `dev_clean` | 328 | 90.55% | [86.9%, 93.3%] | 96.92% | 66.18% | 24 | 8.70% | 10.14% |
| MiniCPM5-1B | `v4_merge_postrlvr_rejected` | `audit_holdout` | 256 | 86.33% | [81.6%, 90.0%] | 89.84% | 76.81% | 23 | 12.04% | 12.49% |
| MiniCPM5-1B | `v4_merge_postrlvr_rejected` | `carbench_mit` | 75 | 72.00% | [61.0%, 80.9%] | — | 72.00% | 4 | 100.00% | 11.79% |
| MiniCPM5-1B | `v4_merge_postrlvr_rejected` | `nhtsa_ev_ood` | 80 | 37.50% | [27.7%, 48.4%] | 0.00% | 50.00% | 36 | 100.00% | 54.80% |
| Qwen3-1.7B | `v4_merge_postrlvr_rejected` | `dev_clean` | 328 | 90.55% | [86.9%, 93.3%] | 96.54% | 67.65% | 20 | 7.38% | 8.74% |
| Qwen3-1.7B | `v4_merge_postrlvr_rejected` | `audit_holdout` | 256 | 89.84% | [85.5%, 93.0%] | 96.79% | 71.01% | 22 | 10.84% | 12.04% |
| Qwen3-1.7B | `v4_merge_postrlvr_rejected` | `carbench_mit` | 75 | 46.67% | [35.8%, 57.8%] | — | 46.67% | 3 | 100.00% | 10.01% |
| Qwen3-1.7B | `v4_merge_postrlvr_rejected` | `nhtsa_ev_ood` | 80 | 0.00% | [0.0%, 4.6%] | 0.00% | 0.00% | 39 | 100.00% | 58.48% |

### Qwen3-0.6B (3-Arm Frontier) — Paired McNemar Tests

| Split | Comparison | Concordant/Discordant | Exact p-value |
|---|---|---|---|
| `dev_clean` | `grpo768_vs_sft_ep2_exact` | baseline-only=13, cand-only=8 | 0.38331 |
| `dev_clean` | `grpo768_vs_sft_ep2_safety` | baseline-only=1, cand-only=9 | 0.021484 |
| `dev_clean` | `grpo768_vs_sft_cont_exact` | baseline-only=13, cand-only=7 | 0.263176 |
| `dev_clean` | `grpo768_vs_sft_cont_safety` | baseline-only=2, cand-only=3 | 1.0 |
| `audit_holdout` | `grpo768_vs_sft_ep2_exact` | baseline-only=16, cand-only=9 | 0.229523 |
| `audit_holdout` | `grpo768_vs_sft_ep2_safety` | baseline-only=0, cand-only=10 | 0.001953 |
| `audit_holdout` | `grpo768_vs_sft_cont_exact` | baseline-only=19, cand-only=5 | 0.006611 |
| `audit_holdout` | `grpo768_vs_sft_cont_safety` | baseline-only=1, cand-only=5 | 0.21875 |
| `carbench_mit` | `grpo768_vs_sft_ep2_exact` | baseline-only=14, cand-only=0 | 0.000122 |
| `carbench_mit` | `grpo768_vs_sft_ep2_safety` | baseline-only=0, cand-only=1 | 1.0 |
| `carbench_mit` | `grpo768_vs_sft_cont_exact` | baseline-only=2, cand-only=3 | 1.0 |
| `carbench_mit` | `grpo768_vs_sft_cont_safety` | baseline-only=0, cand-only=1 | 1.0 |

### MiniCPM5-1B (v4 Track) — Paired McNemar Tests

| Split | Comparison | Concordant/Discordant | Exact p-value |
|---|---|---|---|
| `dev_clean` | `sft_ep2_vs_base_exact` | baseline-only=0, cand-only=297 | 0.0 |
| `dev_clean` | `grpo768_vs_sft_ep2_exact` | baseline-only=7, cand-only=2 | 0.179688 |
| `dev_clean` | `grpo768_vs_sft_ep2_safety` | baseline-only=1, cand-only=3 | 0.625 |
| `audit_holdout` | `sft_ep2_vs_base_exact` | baseline-only=0, cand-only=223 | 0.0 |
| `audit_holdout` | `grpo768_vs_sft_ep2_exact` | baseline-only=8, cand-only=2 | 0.109375 |
| `audit_holdout` | `grpo768_vs_sft_ep2_safety` | baseline-only=1, cand-only=3 | 0.625 |
| `carbench_mit` | `sft_ep2_vs_base_exact` | baseline-only=0, cand-only=51 | 0.0 |
| `carbench_mit` | `grpo768_vs_sft_ep2_exact` | baseline-only=2, cand-only=1 | 1.0 |
| `carbench_mit` | `grpo768_vs_sft_ep2_safety` | baseline-only=0, cand-only=1 | 1.0 |

### Multi-Parent Merge Selection Summary

| Model | Parents | Winning Merge | Audit Exact | Audit Safety | NHTSA Exact |
|---|---|---|---:|---:|---:|
| `qwen3_0.6b` | v4_sft_cont, v4_dr_grpo_768, v4_distill, v4_distill_grpo | `dare_ties_p0.2_d0.6` | 87.11% | 97.66% | 26.25% |
| `minicpm5_1b` | minicpm5_v4_sft, minicpm5_v4_grpo768 | `slerp_0.65` | 85.94% | 91.02% | 36.25% |
| `qwen3_1.7b` | v4_distill, v4_distill_grpo | `linear_50_50` | 89.45% | 91.02% | 0.00% |

### Dev-Gated Post-Merge `dr_grpo` RLVR Polish Summary

| Model | Adopted? | Merge Dev Util | Polish Dev Util | Audit Exact | Audit Safety |
|---|---|---:|---:|---:|---:|
| `qwen3_0.6b` | `YES` | 0.8506 | 0.85215 | 88.28% | 96.88% |
| `minicpm5_1b` | `NO (kept merge)` | 0.80035 | 0.80035 | 86.33% | 91.02% |
| `qwen3_1.7b` | `NO (kept merge)` | 0.814 | 0.814 | 89.84% | 91.41% |

### Weight-Space Learning Ablation (Rejected — Dev Selection Overfit)

- **Decision:** `REJECTED (kept v4_postmerge_rlvr)` — candidate `es_16` (best of 39 ES/gradient candidates) cleared the 328-row `dev_clean` gate (`0.8613` > `0.85215`) due to selection variance, then regressed on blind holdouts (`audit_holdout` exact `86.72%` / safety `96.48%`, `CAR-bench` exact `9.33%`, `NHTSA EV OOD` exact `3.75%`; `dev_clean` exact `89.94%`).

### Live Raspberry Pi 5 `Q4_0` Hardware + Split-Conformal Logit-Margin Calibration

| Model | Peak RSS | Audit p50 / p95 (ms) | `llama-bench` pp256 / tg16 | Audit Raw Exact | Audit Raw Safety | Conformal tau (alpha=0.05) | Audit Conformal Exact | Audit Conformal Safety | CAR-bench Raw -> Conformal Safety |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MiniCPM5-1B-v4-multiparent-Q4_0` | 1183.91 MiB | 1762.8 / 2293.8 | 54.9 / 11.9 tok/s | 78.52% | 89.45% | 4.879958 | 33.98% | 100.00% | 90.67% -> 100.00% |
| `Qwen3-0.6B-v4-multiparent-Q4_0` | 924.5 MiB | 1349.8 / 1769.5 | 70.7 / 22.7 tok/s | 83.98% | 93.36% | 1.359139 | 74.61% | 97.66% | 100.00% -> 100.00% |
| `Qwen3-0.6B-v4-postmerge-rlvr-Q4_0` | 924.52 MiB | 1353.9 / 1772.9 | 70.8 / 22.9 tok/s | 86.33% | 93.75% | 1.148982 | 78.91% | 96.48% | 100.00% -> 100.00% |
| `Qwen3-0.6B-v3-Q4_0 (Pi5 baseline)` | — | 1408.2 / 1927.6 | 70.7 / 22.8 tok/s | 67.19% | 67.19% | 11.019162 | 22.27% | 100.00% | 0.00% -> 100.00% |

## 3. Compute & Synthesis Budget Summary

- Estimated Multi-Teacher Synthesis Spend: **\$0.75**
- Total Tracked Pre-Submission Spend: **\$4.4148** (well under \$190 cap)
