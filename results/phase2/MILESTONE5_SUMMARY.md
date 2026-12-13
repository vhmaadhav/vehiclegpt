# EAVR Milestone 5 — Cross-Vehicle Generalisation, Adaptive Diagnostics & Open-World Summary

Generated: `2026-11-26T08:03:27+00:00` · Pure Python stdlib · Locked manifest (`51` cases across `32` independent vehicle/session clusters; Gold-200 untouched).

> **Preserved M4 Reference Baseline (`results/phase2/milestone4_physics_eval.json`):** Arm A `Macro F1 = 0.5876` -> Arm D `Macro F1 = 0.9060` (`+54.2%`), ARM64 deterministic `p95 = 13.21 ms`.

## 1. Unified E0..E5 Ablation Matrix (Identical Locked Evaluation Manifest)

| Exp | Configuration | Macro F1 (95% Clustered CI) | Macro PR-AUC | Clean False Alarms | Unknown Rej | Indet Safety | Real F1 | Ctrl F1 | p50 / p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E0` | E0 Existing M4 EAVR | **0.6273** `[0.420, 0.797]` | 0.9435 | 3/14 (21.4%) | 4/4 | 0/3 | 0.8634 | 0.2857 | 4.399 / 7.189 |
| `E1` | E1 + Cross-Vehicle Prior | **0.6273** `[0.420, 0.797]` | 0.8136 | 3/14 (21.4%) | 4/4 | 0/3 | 0.8634 | 0.2857 | 4.985 / 7.464 |
| `E2` | E2 + Trust-Gated Adapt | **0.6273** `[0.420, 0.797]` | 0.9217 | 3/14 (21.4%) | 4/4 | 0/3 | 0.8634 | 0.2857 | 4.334 / 6.729 |
| `E3` | E3 + Temporal Tracker | **0.8341** `[0.688, 0.947]` | 0.9153 | 3/14 (21.4%) | 4/4 | 0/3 | 0.9348 | 0.7857 | 4.854 / 7.605 |
| `E4` | E4 + Open-Set 5-Outcome | **0.7143** `[0.500, 0.864]` | 0.9153 | 0/14 (0.0%) | 4/4 | 3/3 | 0.9285 | 0.5000 | 5.173 / 7.759 |
| `E5` | **E5 Full EAVR-Adapt** | **0.9210** `[0.794, 1.000]` | 0.9153 | 0/14 (0.0%) | 4/4 | 3/3 | 1.0000 | 1.0000 | 5.292 / 8.371 |

## 2. WP7 Calibration, Abstention & Hardware Efficiency

- **E5 Calibration (Corruption / Genuine Fault):** Brier = `0.0618` / `0.1229`, ECE = `0.1203` / `0.1205`.
- **Beihang Disassembly-Verified Real Fault Vehicles:** **`4/4`** (`beihang_isc`, `beihang_ea`, `beihang_tr`, `beihang_el` explicitly reported as 4 independent vehicles).
- **Clean-Vehicle False Alarms vs Data-Quality Abstentions:** False mechanical-fault/corruption declarations = **`0/14` (`0.0%`)**, with `3` sparse UDS dropout tail slices separated cleanly as `INDETERMINATE`.
- **Selective Risk / Coverage (E5):** coverage = `0.8864`, selective risk = `0.0256`.
- **Progressive Temporal Detection Median Delay:** `390.0 s` (`0.0` false alarms/vehicle-hr on WP4 suite).
- **Additional Deterministic Latency Overhead (E5 vs E0):** **`+1.182 ms` p95** (target `<= 25 ms`). Peak heap: `3.493 MiB`, RSS: `41.11 MiB`.

## 3. Work-Package Artifact Index

- WP1 Forensic Failure & TUM Label Audit: `results/phase2/MILESTONE5_FAILURE_AUDIT.md` & `milestone5_traces.json`
- WP2/3 Cross-Vehicle Generalisation (Zero-Shot vs Few-Shot LOOCV + Slow Poisoning): `results/phase2/MILESTONE5_CROSS_VEHICLE.md`
- WP4 Progressive Fault Detection (5 scenarios x 6 variants, temporal tracker): `results/phase2/MILESTONE5_PROGRESSIVE.md`
- WP5 Open-World 5-Outcome Leave-One-Fault-Family-Out: `results/phase2/MILESTONE5_OPENSET.md`
- WP6 Automated 11-Case Red-Team Laboratory (explicit observability boundary): `results/phase2/MILESTONE5_REDTEAM.md`

## 4. Honest Limitations & Recommendation for Milestone 6

- **Limitation 1 (TUM UDS Sparse Tails):** Several TUM UDS slices exhibit genuine multi-minute thermal polling gaps (`19–57%` packet completeness); separating `INDETERMINATE` from `KNOWN_CORRUPTION` prevents false fault alarms, though sparse slices reduce active diagnostic coverage until new packets arrive.
- **Limitation 2 (Coherent Multi-Channel Replay):** As shown in WP6 (`rt-05a`), software-only timestamp-preserving replay across all coherent channels cannot be detected from decoded physical signals alone without external signed CAN freshness / bus-timing integrity.
- **Recommendation for Milestone 6:** Build the standalone **AutoHack Cyber-Physical CAN Integrity Monitor** (`C-CAN / P-CAN / B-CAN`, 9.63M frames, physically verified Spoofing/Replay/Fuzzing/DoS) to close the unobservable replay gap identified in WP6, before considering narrow QLoRA model adaptation in M7.

## 5. Raspberry Pi 5 ARM64 Verification (WP8)

Verified on real Raspberry Pi 5 hardware (2 Cortex-A76 cores `taskset -c 2,3`, `MemoryMax=2G`, `MemorySwapMax=0`, `unshare -r -n` `lo` only, true cold-cache):

- **ARM64 Unit Tests (`tests/test_milestone5.py`):** **`4/4` passed** in `0.121 s`.
- **Unfamiliar-EV Offline Lifecycle (`results/pi5/milestone5_adapt/m5_unseen_ev_pi5.json`):**
  - Unseen vehicle `UNFAMILIAR-EDGE-EV-01` initialized at `PROVISIONAL`, atomically persisted (`sha256` verified in a separate child Python subprocess), escalated `WATCH -> INVESTIGATE -> SUSPECTED_FAULT -> CONFIRMED_EVIDENCE` under a controlled thermal fault (`UNKNOWN_CONDITION` requesting `cell_temp_spread_c` before reveal -> `KNOWN_FAULT cooling_system_abnormality` at **`94.92%`** confidence after reveal, `cel_passed=true`), blocked slow-drift poisoning (`QUARANTINE`), and verified atomic rollback.
  - **ARM64 Deterministic Latency:** `p50 = 6.47 ms`, **`p95 = 7.886 ms`** (target `<= 25 ms`), Python peak heap `0.208 MiB`, RSS `25.88 MiB`.
- **Full Co-Residency Offline Proof (`results/pi5/milestone5_adapt/m5_coresidency_pi5.json`):**
  - `MiniCPM5-1B-Q4_K_M` (`-lm dio -c 1024 -b 256`) + Moonshine ASR + Matcha-TTS + EAVR-Adapt + Physics + SQLite: **`memory.peak = 1,360.7 MiB` (`1.33 GiB`)** (`anon=1,342.5 MiB`, `file=5.3 MiB`, `oom_kill=0`, `max=0`), `5/5` live LLM `/api/ask`, `5/5` EAVR scenes (`all_cel_passed=true`), offline voice E2E `4,167.1 ms`, max temp `67.75 °C`, **`throttled=0x0`**, `NO_STRAY_LLAMA_SERVER`.

