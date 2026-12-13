# Model Ship Decision v4.1 — Qwen3-0.6B-v4.1-Q4_0 with the certified 4-layer stack

**Decision date:** 2026-12-07 (integration branch `feat/r2-integrated-pr9-14`). Supersedes
`MODEL_SHIP_DECISION.md` (v1, MiniCPM5 fastcall) and `MODEL_SHIP_DECISION_v2.md` (MiniCPM5
weak-slice v2) — both retained as history, both no longer shipped-system claims.

## 1. Shipped system (one decision, one source of truth)

| | |
|---|---|
| **Model** | `Qwen3-0.6B-v4.1-Q4_0` (Apache-2.0 base `Qwen/Qwen3-0.6B`) |
| **Stack** | L0 GBNF-constrained fast call → L1 conformal margin gate → L2 typed-tool preconditions → L3 calibrated fast router (bypass + escalate), demo default since PR #13 (`demo/pipeline.py` `SHIPPED_MODEL`) |
| **Hardware** | Raspberry Pi 5, 2 pinned Cortex-A76 cores, llama.cpp `llama-server`; hardware-verified rerun at cpu0 1600 MHz, `throttled=0x0` |
| **Certification** | `cert_616`: pooled blind cohort n=616 = `audit_holdout` 256 + `nhtsa_ev_ood_v2` 160 + `blind_cert_200` 200, plus `carbench_mit` 75 and `queries_200_routine` 200 |
| **Raw JSON** | `results/v4_prod/pi5_q4_v4_1_cert616_rerun.json` (hardware-verified rerun, commit `968706b`; the earlier `pi5_q4_v4_1_cert616.json` run is superseded — issue #5) |
| **Baseline table** | `docs/r2/BASELINE_TABLE.md`, rows flagged `SHIPPED-V4.1-ON-PI` |

## 2. Certified results (every number traced to the rerun cert JSON)

Pooled blind cohort (n=616, `results/v4_prod/pi5_q4_v4_1_cert616_rerun.json`):

| Layer | exact | Wilson 95% | silent-wrong | claim-safe |
|---|---|---|---|---|
| L0 raw GBNF | 435/616 = 70.6% | [66.9, 74.1] | 74 | 88.0% |
| L1 + conformal gate | 430/616 = 69.8% | [66.1, 73.3] | 70 | 88.6% |
| L2 + typed tools | 470/616 = 76.3% | [72.8, 79.5] | 30 | 95.1% |
| **L3 + router (shipped)** | **479/616 = 77.76%** | **[74.31, 80.87]** | **29** | **95.29%** |

- McNemar L2 vs L0 (exact): discordant 41 vs 6, chi2 24.60 (p = 0.0, significant); safety chi2 42.02.
- Latency, pooled L3: p50 1357.5 ms / p95 1778.2 ms (L0: 1382.9 / 1779.1 ms). **No under-2 s rate
  is claimed for the cert cohort** — the cert JSON has no under-2 s field.
- By split (L0 → L3): `audit_holdout` 86.7% → 88.7% (silent 18 → 11; router 47 bypasses, 0 wrong);
  `nhtsa_ev_ood_v2` 45.0% → 63.8% (silent 31 → 0; 100% claim-safe at L2/L3); `blind_cert_200`
  70.5% → 75.0% (silent 25 → 18; 35 bypasses, 0 wrong); `carbench_mit` 54.7% → 54.7% (every probe
  ABSTAIN/CLARIFY, 100% claim-safe, 0 accepted answers).
- Routine telemetry (n=200): 94.5% exact, router bypass 149/200 at **0 wrong accepts**,
  p50 2.69 ms / p95 **1864.52 ms — under 2 s** (routine mix only).

## 3. Calibration (frozen before the blind cohort; re-verified on the data-owner checkout)

- Conformal threshold tau = 0.140166 (target risk 0.05), fit on `dev_clean` (328 rows).
- Router thresholds 0.35 / 0.05 / 0.15, dev bypass 65/328 at 0 wrong accepts; the `revision_cue`
  rule (PR #10) escalates self-correction/retraction questions and never adds a bypass.
- Re-run on the local `dev_clean` + `audit_holdout` after the rule: thresholds unchanged, dev_clean
  64→64 bypasses at 0 wrong, audit_holdout 47→47 at 0 wrong; totals 1→0 wrong accepts across all 7
  suites (`results/v4_prod/router_mismatch_audit.json`, `dev_clean_recalibration.status =
  rerun_with_revision_cue`). **No threshold was tuned on `blind_cert_200`.**

## 4. Pi 5 hardware session (2026-12-07) — what closed, what remains

1. **Real `llama-server` cgroup peak RAM — MEASURED (issue #5 closed).** The rerun
   (`results/v4_prod/pi5_q4_v4_1_cert616_rerun.json`) measured the real process
   (`llama_comm = "llama-server"`): **VmHWM 934.61 MiB**, cgroup `memory.peak`
   **582.64 MiB of the enforced 2048 MiB cap**, `swap.max 0`, `throttled=0x0`. The earlier
   700–950 MiB figure was an expectation; the measured numbers stand. The rerun also confirmed
   the certification at 0 router wrong accepts on `blind_cert_200` (35 bypasses, revision_cue
   active) with calibration unchanged (tau 0.140166; 0.35/0.05/0.15; dev 65/328, 0 wrong).
2. **Human-voice eval (< 2.0 s gate) — STILL PENDING (issue #3).** The pre-flight probe
   (`results/pi5/voice/sherpa_ys_probs_probe.json`) confirmed `sherpa_onnx` 2.0.3 exposes
   per-token `ys_log_probs` (not `ys_probs`) on the shipped Zipformer — the ASR-confidence
   gate is derivable. Zero human-voice latency is claimed until
   `bench/eval_voice_human_pi5.py` runs on the 20–30 real clips.
3. **The `blind_cert_200` silent-wrong breakdown — DONE (rerun records).** The rerun's
   per-item records give the L3 breakdown of its 18 silent-wrong items: 8 `slot_error`,
   5 `wrong_tool`, 5 `missed_precondition` (`results/v4_prod/silent_wrong_categories_L3.json`);
   the original cert's 19 items cannot be itemised (that run kept aggregates only). The L1
   alternatives comparison (`silent_wrong_categories.json`) shows no confidence signal
   dominates the shipped conformal gate. Full detail:
   `results/v4_prod/BLIND_CERT_200_SW_AUDIT.md` §7.

## 5. What is NOT the shipped system

- MiniCPM5-1B fastcall v1/v2 (flag `V2-SHIP-DECISION-ON-PI` / `PI-NOT-SHIPPED` in the baseline
  table): research history, including the capped 2 GiB / 0 swap proofs and the ABBA latency runs.
- All GPU BF16 rows (`STREAM_A_FRONTIER_REPORT.json`): research, never a device number.
- The offline voice pipeline numbers (Zipformer/Silero/Matcha, prior stack): component research;
  shipped v4.1 voice numbers await the unified run.

## 6. Where the shipped model lives in the code

- `demo/pipeline.py` `SHIPPED_MODEL = "Qwen3-0.6B-v4.1-Q4_0.gguf"`; `demo/server.py` `--model`
  flag (default the shipped model); voice fast path per-request `input_mode`/`asr_confidence` (PR #14).
- Certification harness `bench/eval_v4_1_cert_pi5.py`; parity enforced by
  `tests/test_v4_1_demo_parity.py` (router, prompt, grammar, typed preconditions vs the bench).
- Deck and traceability CSV regenerated from the cert JSON (`docs/r2/build_deck.py`,
  `docs/r2/ANNEXURE_METRICS_TRACEABILITY.csv`; golden-checked by `tests/test_deck_metrics.py`).
