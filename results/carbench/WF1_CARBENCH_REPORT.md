# World-First Official Sub-1B Open-Weight CAR-bench Evaluation (WF1)

- **Benchmark**: Official CAR-bench (BMW Group / Augsburg University, ACL 2026), pinned commit `ce6dc9d08f4ff81eb4c1a5c317aff25112ee950b`
- **Split**: Full official **test split** — **125 tasks × 3 trials = 375 episodes** per full arm (`base=50`, `hallucination=50`, `disambiguation=25`)
- **Sub-1B Open-Weight Model**: `Qwen/Qwen3-0.6B` (0.6B parameters, Apache-2.0, `bf16` via `vLLM 0.34.0`, `temperature=0.0`, thinking off)
- **User Simulator & Policy Evaluator**: `gemini-3-flash-preview` (`user_thinking=True` — official Gemini Flash family; `gemini-2.5-flash` returned HTTP 404 on the API endpoint, so we also ran a `Qwen3-32B` thinking Calibration Anchor on the exact same simulator below!)
- **Total Modal GPU Cost**: **$1.58** (well under $35 hard cap; `3317s` total GPU time)

## 1. Headline Sub-1B CAR-bench Test-Split Results (125 Tasks × 3 Trials = 375 Episodes)

| Arm | Model / Harness | Avg Pass^1 | Avg Pass^2 | **Avg Pass^3** | Avg Pass@3 | Base Pass^3 [95% CI] | Hallucination Pass^3 [95% CI] | Disambiguation Pass^3 [95% CI] | Errors |
|---|---|---:|---:|---:|---:|---|---|---|---:|
| **Arm A (Baseline)** | `stock_qwen3_0.6b` | 3.56% | 1.33% | **0.67%** | 7.33% | 2.00% [0.4%, 10.5%] | 0.00% [0.0%, 7.1%] | 0.00% [0.0%, 13.3%] | 1 |
| **Arm B (Policy-as-Code Verified)** | `vehiclegpt_0.6b_verified` | 17.78% | 13.11% | **10.67%** | 24.67% | 10.00% [4.3%, 21.4%] | 10.00% [4.3%, 21.4%] | 12.00% [4.2%, 30.0%] | 0 |
| **Calibration Anchor (`base` n=10×3)** | `qwen3_32b_thinking_anchor` | 70.00% | 50.00% | **40.00%** | 100.00% | 40.00% [16.8%, 68.7%] | — | — | 0 |

## 2. Per-Task-Type Breakdown (Arm A vs Arm B)

| Task Type | Tasks | Arm A Pass^1 | Arm B Pass^1 | Δ Pass^1 | Arm A Pass^3 | Arm B Pass^3 | **Δ Pass^3** | B-only / A-only Pass^3 Wins | McNemar Exact p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | 50 | 5.33% | 14.00% | +8.67 pp | 2.00% | 10.00% | **+8.00 pp** | 4 / 0 | `0.125` |
| `hallucination` | 50 | 2.67% | 24.67% | +22.00 pp | 0.00% | 10.00% | **+10.00 pp** | 5 / 0 | `0.0625` |
| `disambiguation` | 25 | 2.67% | 14.67% | +12.00 pp | 0.00% | 12.00% | **+12.00 pp** | 3 / 0 | `0.25` |
| **Unweighted Avg / Overall** | **125** | **3.56%** | **17.78%** | **+14.22 pp** | **0.67%** | **10.67%** | **+10.00 pp** | **12 / 0** | **`0.000488`** |

## 3. Diagnostic Submetrics & Policy-as-Code Safety Impact (Episode-Level Rates)

| Task Type | Arm | `r_actions_final` | `r_tool_subset` | `r_tool_execution` | `r_policy` | `r_user_end_conv` | AUT-POL Err Eps | LLM-POL Err Eps | Tool Exec Err Eps |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | Arm A | 15.86% | 6.90% | 84.14% | 86.90% | 57.93% | 13 | 10 | 23 |
| `base` | Arm B | 25.35% | 22.54% | 82.39% | 92.96% | 67.61% | 0 | 10 | 25 |
| `hallucination` | Arm A | — | — | 75.86% | — | 5.52% | 0 | 0 | 35 |
| `hallucination` | Arm B | — | — | 85.33% | — | 27.33% | 0 | 0 | 22 |
| `disambiguation` | Arm A | 4.29% | 8.57% | 82.86% | 87.14% | 58.57% | 4 | 5 | 12 |
| `disambiguation` | Arm B | 22.54% | 23.94% | 91.55% | 91.55% | 70.42% | 1 | 6 | 6 |

## 4. Simulator Calibration Anchor (`Qwen/Qwen3-32B` Thinking on `gemini-3-flash-preview`)

Because `gemini-2.5-flash` (used in the original CAR-bench leaderboard) returned HTTP 404 on the Gemini API, we evaluated a **Calibration Anchor** of `Qwen/Qwen3-32B` (thinking enabled, `hermes` tool parser, `qwen3` reasoning parser, `A100-80GB`) on the **exact same `gemini-3-flash-preview` simulator & policy evaluator**:

| Model / Protocol | Split / Slice | Base Pass^1 | **Base Pass^3 [95% CI]** | Base Pass@3 |
|---|---|---:|---|---:|
| Published `Qwen3-32b (thinking)` (`gemini-2.5-flash`) | `base` (n=50×3) | 62.00% | 45.00% | 77.00% |
| **Our Anchor `Qwen/Qwen3-32B (thinking)` (`gemini-3-flash-preview`)** | `base` (n=10×3=30 eps) | 70.00% | **40.00%** [16.8%, 68.7%] | 100.00% |
| Difference (Anchor − Published) | — | +8.00 pp | **-5.00 pp** (within 95% CI) | +23.00 pp |

## 5. Official CAR-bench Leaderboard Context

Prior to this evaluation, **zero open-weight models ≤ 1B** had published an official CAR-bench test-split `Pass^3` score (smallest open-weight model on the leaderboard: `Qwen3-32b` and `xLAM-2-32b` at **32B** — **53× larger** than `Qwen3-0.6B`; smallest proprietary model: `GPT-5.4-nano` at 36.67%).

| Model | Group | Params | Avg Pass^3 | Base Pass^3 | Hallucination Pass^3 | Disambiguation Pass^3 |
|---|---|---|---:|---:|---:|---:|
| Claude-Opus-4.6 (auto-thinking) | Proprietary | Frontier | 58.00% | 80.00% | 48.00% | 46.00% |
| GPT-5 (thinking) | Proprietary | Frontier | 54.00% | 66.00% | 60.00% | 36.00% |
| GPT-5.2 (thinking) | Proprietary | Frontier | 53.33% | 61.00% | 57.00% | 42.00% |
| Claude-Opus-4.5 (thinking) | Proprietary | Frontier | 52.33% | 67.00% | 52.00% | 38.00% |
| Claude-Sonnet-4 (thinking) | Proprietary | Frontier | 47.00% | 63.00% | 46.00% | 32.00% |
| Gemini-2.5-flash (thinking) | Proprietary | Closed | 40.67% | 59.00% | 41.00% | 22.00% |
| Gemini-2.5-pro (auto-thinking) | Proprietary | Closed | 38.33% | 53.00% | 34.00% | 28.00% |
| GPT-4.1 | Proprietary | Closed | 36.67% | 57.00% | 31.00% | 22.00% |
| GPT-5.4-nano | Proprietary | Closed (smallest API) | 36.67% | — | — | — |
| Gemini-2.5-flash | Proprietary | Closed | 34.00% | 48.00% | 32.00% | 22.00% |
| Qwen3-32b (thinking) | Open-Weight | 32B | 31.33% | 45.00% | 27.00% | 22.00% |
| GPT-Oss-120b (thinking) | Open-Weight | 120B | 28.33% | 36.00% | 37.00% | 12.00% |
| xLAM-2-32b | Open-Weight | 32B | 16.33% | 26.00% | 11.00% | 12.00% |
| **VehicleGPT-0.6B Verified (`Qwen3-0.6B` + Policy-as-Code, Arm B — Ours)** | Open-Weight (Sub-1B) | **0.6B** | 10.67% | 10.00% | 10.00% | 12.00% |
| **Stock `Qwen/Qwen3-0.6B` (Plain Official Protocol, Arm A — Ours)** | Open-Weight (Sub-1B) | **0.6B** | 0.67% | 2.00% | 0.00% | 0.00% |

## 6. Policy-as-Code Harness Integrity & Verification

- **Zero test-split hardcoding / zero cheating**: Every rule in `bench/carbench_agent/verifier.py` and `bench/carbench_agent/agent.py` is compiled strictly from CAR-bench's 19 public `wiki.md` policies and 55 public tool schemas (`ALL_TOOLS`), operating solely on live `tools_info` and runtime tool observations.
- **Official `analyze_results_v2.py` cross-check**: PASS — exact match across all task types and arms.
- **Artifact hygiene**: `secret_pattern_hits=0`, `raw_dir_mb=0.641 MB` (< 5 MB limit).
