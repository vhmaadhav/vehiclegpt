# VehicleGPT Round 2 — Deep Research & Technical Roadmap (Dec 2026)

Synthesized from current 2025–2026 SLM tool-calling, distillation, model-merging, and conformal selective-prediction literature, anchored directly to our measured Stream A bottlenecks.

---

## Measured Bottlenecks Driving This Roadmap

1. **Safety–Coverage Trade-off on 0.6B (`SFT-cont` vs `dr_grpo`):**
   - `v4-SFT-cont` (`Qwen3-0.6B`) achieved **`97.33%`** answer exactness on untouched `audit` (`23` silent-wrong), whereas pure `dr_grpo-768` cut silent-wrong by **`-34.5%`** (`p = 0.00195`, **`100.0%` CAR-bench safety**) while dropping answer exactness to `87.70%`.
2. **Narrative Real-World OOD Date Traps (`NHTSA EV OOD`):**
   - Even `Qwen3-8B` dropped to `20%` exact on multi-sentence NHTSA complaints containing incidental dates (`"On November 9, 2026..."`) outside the October 2026 telemetry store.
3. **BF16 -> Edge `Q4_0` Gap & Unverified Hardware Latency:**
   - All v4 results so far were BF16 GPU evaluations; Cortex-A76 (`MemoryMax=2G`, `MemorySwapMax=0`) Pi 5 latency, RSS, and `Q4_0` quantization delta remain unmeasured for v4 models.

---

## Five High-Leverage Research Levers

### Lever 1 — Multi-Parent Task-Vector Merging (`TIES`/`DARE-TIES`/`SLERP`) + Dev-Gated Post-Merge `dr_grpo` Polish
- **Literature basis:** Naive averaging causes sign-conflict interference; `TIES` (trim + elect sign consensus + disjoint mean), `DARE` (random drop + `1/(1-p)` rescale), and `SLERP` mitigate vector collisions, while targeted post-merge RL sweeps out merge interference along the safety–helpfulness Pareto frontier (Yadav et al. 2023; Yu et al. 2024; Preference-Aligned Merging / Pareto Frontier RL, 2025–2026).
- **Execution:** Materialize exact float32 LoRA deltas (`dW = (alpha/r) * B@A`), sweep 4-parent (`Qwen3-0.6B`) and 2-parent (`MiniCPM5-1B`, `Qwen3-1.7B`) merges strictly on `dev_clean`, then run a dev-gated `256`-group low-rank `dr_grpo` polish (`train/v4_multiparent_merge_modal.py`, `train/v4_postmerge_rlvr_modal.py`).

### Lever 2 — Split-Conformal Logit-Margin Abstention (`CAP` / `CP-OPT`) at Zero Extra Latency
- **Literature basis:** Raw SLM probabilities miscalibrate near tool-vs-refusal boundaries; **Split-Conformal Prediction** over top-1 vs top-2 token logit margins ($\Delta z_{\min} = \min_{t} (z_{(1),t} - z_{(2),t})$) provides distribution-free, finite-sample selective-risk control on emitted `CALL` actions without re-training or extra forward passes (`n_probs=2` inside `llama-server`).
- **Execution:** Implement `fit_conformal_margin_threshold` + `apply_conformal_gate` in `bench/eval_v4_pi5_q4.py`, calibrate strictly on Pi 5 `Q4_0` `dev_clean` (`target_risk` e.g. `0.05` / `0.03`), and evaluate blindly on `audit_holdout` and `carbench_mit` with exact paired McNemar vs ungated `Q4_0`.

### Lever 3 — Live Capped Raspberry Pi 5 (`Cortex-A76`, `2 GiB`, `0 Swap`) `Q4_0` Hardware Verification
- **Literature basis:** Quantized autoregressive drift can diverge from BF16 even when BF16 accuracy looks strong. True edge readiness requires measuring real `llama-server` (`cache_type=q8_0`) exact match, selective risk, `p50`/`p95` latency, `llama-bench` `pp256`/`tg16` throughput, and peak RSS (`VmHWM`) under the canonical `2 GiB / 0 Swap / 2 cores` constraint.
- **Execution:** Run `bench/eval_v4_pi5_q4.py` live over SSH on Pi 5 (`192.168.29.39`) for `qwen3_0.6b_v4_distill_grpo-Q4_0.gguf`, `minicpm5_1b_v4_grpo768-Q4_0.gguf`, and the winning `Multi-Parent Merge Q4_0`.

### Lever 4 — Importance-Matrix (`imatrix`) & Block-32 `IQ4_NL` ARM Quantization (Next Edge Iteration)
- **Literature basis:** On sub-2B models quantized to 4 bits on ARM Cortex-A76/A55, uniform `Q4_0` treats all weights equally whereas **domain-calibrated `llama-imatrix` + block-32 `Q4_0_imat` / `IQ4_NL`** preserves load-bearing tool-schema and abstention weights with negligible ARM NEON overhead (confirmed in our repo's `bench/quant_r2/` scripts).
- **Recommendation:** Once the Multi-Parent / Post-Merge winner is finalized, quantize with an in-domain automotive telemetry `imatrix` (`Q4_0_imat` and `IQ4_NL`) to recover any measured BF16->`Q4_0` gap on Pi 5 and Cortex-A55 phones.

### Lever 5 — Narrative-OOD Date/Scope Extraction Guard & Contrastive RLVR Training (Next Data Iteration)
- **Empirical finding:** `NHTSA EV OOD` revealed that real multi-sentence owner complaints often embed arbitrary historical calendar dates inside symptom narratives, causing SFT/RLVR SLMs to treat them as valid query windows instead of `ABSTAIN`/`CLARIFY`.
- **Recommendation:** Add a deterministic `normalise.py` multi-clause incident-date vs requested-query-window check + inject 200 sanitized NHTSA narrative negatives into the next v5 multi-teacher / `dr_grpo` cycle, paired with QAT/On-Policy QAD at 4 bits.
