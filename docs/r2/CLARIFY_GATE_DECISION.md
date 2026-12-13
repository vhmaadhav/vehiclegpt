# Phase A2 Clarify Gate Decision (Frozen Strictly on Dev Split)

**Decision Date:** 2026-12-02  
**Raw Evidence:** `results/pi5/phase_a/a2_clarify_gate.json` (+ `.run-manifest.json`)  
**Model (frozen):** `MiniCPM5-1B-fastcall-Q4_0.gguf` (`cd9926366a29...`, unaided, `fast_call=True`, grammar ON)

## 1. Dev-Only Threshold Selection (`n=60` evenly spaced from `dev_fast_eval.jsonl`)
- **Rule:** Select the lowest log-prob margin threshold `tau` in `{0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0}` minimizing `silent_wrong_rate` on dev subject to `coverage >= 0.90`. Safety intents are **never** clarify-gated. Note: dev only had a single error (`1/60`), so `tau = 1.5` was set around a single dev error.
- **Selected & Frozen Threshold:** **`tau = 1.5`** (`VGPT_N_PROBS=5`, `VGPT_CLARIFY_MARGIN=1.5`).
- **Dev Before (`tau = 0`):** `coverage = 100.0%`, `silent_wrong = 1/60 (1.67%)`, `selective_accuracy = 98.33%`, `AURC = 0.0003`, `ECE = 0.0137`.
- **Dev After (`tau = 1.5`):** `coverage = 98.33%` (`59/60`), **`silent_wrong = 0/60 (0.0%)`**, **`selective_accuracy = 100.0%`**.
- **Latency Cost of `n_probs = 5` on Pi 5 (paired bootstrap, `n=60`, `2,000` resamples):**
  - `n_probs=0`: `p50 = 1,244.0 ms`, `p95 = 1,664.8 ms`
  - `n_probs=5`: `p50 = 1,414.1 ms`, `p95 = 1,836.3 ms`
  - Paired mean delta: **`+171.9 ms`** (`95% CI [+150.1, +194.5] ms`, `p = 0.001`).

## 2. Frozen `ood_v1.jsonl` Generalisation (`n=60`, Synthetic OOD, Unaided)
- **Before (`tau = 0`):** `coverage = 98.3%`, `silent_wrong = 10/60 (16.7%)`, `selective_accuracy = 83.1%`, `AURC = 0.0587`, `ECE = 0.1255`, `p50 = 1,275.9 ms`, `p95 = 1,730.4 ms`.
- **After (`tau = 1.5`):** `coverage = 88.3%` (`53/60` answered, `7` clarified), **`silent_wrong = 7/60 (11.7%)`**, **`selective_accuracy = 86.8%`**, `p50 = 1,346.1 ms`, `p95 = 1,796.5 ms`.
- **Paired bootstrap on `silent_wrong` (`ood_v1`, `n=60`):** `-5.0 pp` (`95% CI [-11.7, 0.0] pp`, `p = 0.096`) — **directional, not statistically significant** at `n=60` (CI touches 0).

## 3. Telemetry (Exploratory, Uncapped — Pi 5, 2 Pinned A76 Cores, `-lm dio -fa on`)
- **Cgroup cap notice:** Initial Phase A runs (`00b2da4`) ran outside the `MemoryMax=2G / MemorySwapMax=0` cgroup (`memory_max_bytes = "max"`) and are therefore marked **"uncapped, exploratory"**. Capped 2 GiB / 0-swap reruns are enforced in `run_manifest.py` (`canonical_cap_verified=True`).
- Governor: `ondemand` | ARM Clock: `1,500–2,400 MHz` | Throttled: `0x0` | Repack: `True` | Threads: `2` | Peak RAM (uncapped, exploratory): `835.9 MiB` (warm session) / `1,402.3 MiB` (cold load).
