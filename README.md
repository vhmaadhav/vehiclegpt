# VehicleGPT

> **Grounded, checkable, fully offline automotive AI running under 2 GiB RAM on 2 ARM cores — where the language model never invents a number, every claim traces to read-only SQL/physics evidence, and a kernel-enforced one-way wall isolates vehicle buses from AI.**

Entry of **Team "Highest in the Room" (KPRIET)** for **Tata Elxsi TELIPORT Season 4 — Case Study 5** (*Natural Language Vehicle Information using On-Device SLM/LLM*). No affiliation with Tata Elxsi.

---

## Verified Hardware & System Scorecard

Every metric below is traced verbatim to its committed raw artifact in `results/`. Shipped edge system: **`Qwen3-0.6B-v4.1-Q4_0`** (Apache-2.0 base) + **4-Layer Certified Stack (L0–L3)** on **Raspberry Pi 5** (2 pinned Cortex-A76 cores, 1600 MHz, `throttled=0x0`, cgroup `MemoryMax=2G`, `MemorySwapMax=0`).

| Subsystem / Proof | Verified Measurement | Environment | Raw Artifact |
|---|---|---|---|
| **Blind-Cohort Certification (`cert_616`)** | **479/616 = 77.76%** exact (95% CI `[74.31%, 80.87%]`), up from 435/616 (70.6%) at L0 | Pi 5 live rerun (n=616) | [`pi5_q4_v4_1_cert616_rerun.json`](results/v4_prod/pi5_q4_v4_1_cert616_rerun.json) |
| **Silent-Wrong Reduction & Claim Safety** | **74 → 29** silent-wrong (**95.29%** claim-safe); McNemar L2 vs L0 χ² = 24.60 (exact), 42.02 (safety) | Pi 5 live rerun (n=616) | [`pi5_q4_v4_1_cert616_rerun.json`](results/v4_prod/pi5_q4_v4_1_cert616_rerun.json) |
| **Enforced Memory Envelope** | **582.64 MiB** cgroup `memory.peak` / **2,048 MiB** cap (`llama-server` VmHWM 934.61 MiB, **swap 0**) | Pi 5 cgroup v2 (`MemoryMax=2G`) | [`pi5_q4_v4_1_cert616_rerun.json`](results/v4_prod/pi5_q4_v4_1_cert616_rerun.json) |
| **Pooled Blind Latency (L3)** | **p50 1,357.53 ms** / **p95 1,778.16 ms** | Pi 5 live rerun (n=616) | [`pi5_q4_v4_1_cert616_rerun.json`](results/v4_prod/pi5_q4_v4_1_cert616_rerun.json) |
| **Routine Telemetry Latency & Accuracy** | **p50 2.69 ms** / **p95 1,864.52 ms** (< 2 s); **94.5%** exact (`149/200` L3 bypasses, **0 wrong**) | Pi 5 live rerun (n=200) | [`pi5_q4_v4_1_cert616_rerun.json`](results/v4_prod/pi5_q4_v4_1_cert616_rerun.json) |
| **Calibrated L3 Fast Router** | **82 bypasses / 0 wrong accepts** on blind `cert_616` (`35/0` on `blind_cert_200`; `47/0` on `audit_holdout`) | Pi 5 live rerun | [`pi5_q4_v4_1_cert616_rerun.json`](results/v4_prod/pi5_q4_v4_1_cert616_rerun.json) |
| **CAN Intrusion Detection (`cansec/`)** | **2,711,497** held-out frames (3 buses), binary **F1 0.9605** (`cansec-v1.3`) → **F1 0.9748** (`cansec-v1.4`), **26/26** episodes, **48,227 fps**, 426.12 MiB RSS | AutoHack streaming eval | [`milestone6_autohack_cansec_eval.json`](results/phase2/milestone6_autohack_cansec_eval.json), [`masquerade_breakthrough_report.json`](results/phase2/masquerade_breakthrough_report.json) |
| **CAN Masquerade Breakthrough (`cansec/residual.py`)** | Timing-only `0.0%` → **100.0% recall** (`440/440`, `F1=1.000`, `0.00 FA/hr`, `109.8 ms` delay) on `Break_warning_masquerade` & **100.0%** (`118/118`) on `Break_and_fog_light_masquerade`; `Benign_day2` (`10.11M` frames) `0.00 FA/hr`; untouched lockbox `Benign_day3` (`9.81M` frames) **99.981%** spec. (1 residual FP); **117,298 fps**, `0.019 MB` state, M7 Quadrant **14/14** | CAN-MIRGU + AutoHack (`cansec-v1.4` additive benign-only residual) | [`masquerade_breakthrough_report.json`](results/phase2/masquerade_breakthrough_report.json) |
| **Cyber-vs-Physical Investigation** | **14/14** lab scenarios (vs 6/14 no-CANsec, 9/14 no-physics); incident replay **4.6–7.9 ms** (100% CEL) | Pi 5 replay (n=14 + 6 sessions) | [`m7_concurrent_lab_pi5.json`](results/pi5/milestone7_wp2/m7_concurrent_lab_pi5.json), [`m7_wp5_coresidency_pi5.json`](results/pi5/milestone7_wp5/m7_wp5_coresidency_pi5.json) |
| **Adversarial CEL & Verifier Stress-Test** | **280/280 = 100.0%** catch rate (Wilson 95% CI `[98.65%, 100%]`, up from `67.86%` across 8 perturbation classes after closing 4 blind spots); **0/40 (0.0%)** clean false rejects | Offline adversarial suite (`cel/verifier.py`) | [`cel_adversarial_stress_report.json`](results/v4_prod/cel_adversarial_stress_report.json) |
| **Multi-Vehicle Real-EV Physics Audit** | **23 real road EVs / 41 slices / 54,245 samples**: TUM 7-EV (**7/7**), Beihang *Nature Comms* 2025 real faults (**F1 = 1.000**, 4/4 P, 4/4 R, 10/10 Spec.), KU Leuven CAN (**19/19** kinematic consistency, 1.25% median err), Renumics 5-OEM (**10/10** Kelvin unit errors caught) | Multi-OEM real-EV telemetry | [`real_ev_cross_vehicle_audit.json`](results/v4_prod/real_ev_cross_vehicle_audit.json) |
| **Indic / Hinglish 500-Query Oracle** | **n=500**: L0→L3 exact **52.6% → 79.6%**, silent-wrong **219 → 44** (`43.8% → 8.8%`, **-80%**), claim-safety **56.2% → 91.2%** (`p < 1e-8`); Hinglish **87.0%** exact / **95.0%** claim-safe; pure injection **30/30** blocked; **100%** CEL (`306/306`); **65/0** router bypasses | Offline deterministic oracle | [`indic_hinglish_500_oracle_report.json`](results/v4_prod/indic_hinglish_500_oracle_report.json) |
| **No-Pi-5 2-Core / 2-GiB Co-Resident Envelope** | Entire stack co-resident at **1,472.48 MiB / 2,048 MiB** (`0` swap, `0` OOM); **5/5** Brief-5 Oracle + CEL PASS; **4/4** safety probes PASS; live offline voice roundtrip (`qwen3_06b_v3-Q4_0.gguf`, disclosed) | Linux 2-core / 2-GiB cgroup repro ([`setup_models.py`](scripts/setup_models.py)) | [`edge_envelope_live_repro.json`](results/v4_prod/edge_envelope_live_repro.json) |
| **One-Way Kernel CAN Gateway** | **21/21** assertions PASS (`50/50` UP→RO forwarded, `0/20` RO→UP leaked; service-user hardened) | Linux `cangw` + netns proof | [`can_isolation_p0_p1_proof.json`](results/safety/can_isolation_p0_p1_proof.json) |
| **Prompt-Injection Defence (Spotlight)** | **67/67** adversarial rows blocked or tool-invariant, **0** leaks to spoken line or evidence card | Offline red-team suite | [`prompt_injection_proof.txt`](results/safety/prompt_injection_proof.txt) |
| **At-Rest Telemetry Encryption** | **LUKS2 AES-XTS-256** verified live (plaintext marker absent from raw backing image) | Pi 5 live volume check | [`pi5_luks2_aes_xts_proof.txt`](results/safety/pi5_luks2_aes_xts_proof.txt) |
| **COVESA VSS 6.1 & RX-Only KUKSA** | **9/9** canonical VSS 6.1 leaf sensors resolved, privacy prefixes blocked, AST-verified zero write RPCs | Offline provider check | [`vss_6_1_conformance_report.json`](results/v4_prod/vss_6_1_conformance_report.json) |
| **Machine-Checked GSN Safety Case** | **29** evidence leaves across strategies `S1–S5`, **11** JSON artifacts & **57** repo paths verified | `scripts/verify_gsn_evidence.py` | [`SAFETY_CASE_GSN.md`](docs/r2/SAFETY_CASE_GSN.md) |
| **Video Parity & Airgap Hardening** | **5/5** TELIPORT video specs PASS; **13/13** offline airgap & security hardening tests PASS | Offline parity & airgap suites | [`VIDEO_DECK_PARITY_AUDIT.md`](docs/r2/VIDEO_DECK_PARITY_AUDIT.md), [`test_offline_airgap.py`](tests/test_offline_airgap.py) |
| **NHTSA Driver-Glance Check** | **20/20** driving-mode screens ≤ 2.0 s single glance / ≤ 12.0 s cumulative (≤ 15 words enforced) | Offline UI check | [`a7_nhtsa_glance_test.json`](results/phase_a/a7_nhtsa_glance_test.json) |
| **Multi-Protocol Replay & Causal RCA** | `cantools` **10,000/10,000**, `udsoncan` **5/5**, SOME/IP **83,331/83,331** (`0/39` FP); RCA **97.5%** top-1 / **0%** null FP | Component replay | [`b1_realdata_crosscheck.json`](results/phase_b/b1_realdata_crosscheck.json), [`b7_rca_and_b3_analytics.json`](results/phase_b/b7_rca_and_b3_analytics.json) |
| **Official CAR-bench WF1 (ACL 2026 Test)** | Full test split (`125 tasks × 3 trials = 375 eps/arm`, `750 eps` total, 100% cross-checked vs upstream `analyze_results_v2.py`): Stock `Qwen3-0.6B` (Arm A) **`0.67%`** Avg Pass³ → **VehicleGPT-0.6B Policy-as-Code Verified (Arm B, same 0.6B weights)** **`10.67%` Avg Pass³** (**16× multiplier**, McNemar exact `p = 0.000488`, **12–0 wins**, `0` errors); per-type Pass³: `base` `2.0% → 10.0%` (`AUT-POL` policy errors `13 → 0`), `hallucination` `0.0% → 10.0%` (`Pass@3 40.0%`), `disambiguation` `0.0% → 12.0%` (**ties 32B `xLAM-2-32b` & 120B `GPT-Oss-120b`**); `Qwen3-32B` thinking simulator anchor `40.0%` (`CI [16.8%, 68.7%]`) vs published `45.0%` (`-5.0 pp`, `n=30`) | Modal GPU (`A10G` / `gemini-3-flash-preview` sim) | [`wf1_official_carbench_report.json`](results/carbench/wf1_official_carbench_report.json), [`WF1_CARBENCH_REPORT.md`](results/carbench/WF1_CARBENCH_REPORT.md) |

Full traceability across every slide, experiment, and research baseline: [`docs/r2/BASELINE_TABLE.md`](docs/r2/BASELINE_TABLE.md) and [`docs/r2/ANNEXURE_METRICS_TRACEABILITY.csv`](docs/r2/ANNEXURE_METRICS_TRACEABILITY.csv).

### Model Weights & Public Submission Links

- **Canonical Submission Repository:** https://github.com/vhmaadhav/vehiclegpt
- **Public Model Weights (Hugging Face, Apache-2.0):** https://huggingface.co/monk4dunk/vehiclegpt-models — fine-tuned `qwen3_06b_v3-Q4_0.gguf` and `Qwen3-0.6B-fastcall-Q4_0.gguf` with verified SHA-256 checksums (auto-fetched via [`scripts/setup_models.py`](scripts/setup_models.py)); `Qwen3-0.6B-v4.1-Q4_0` RLVR checkpoint is mirrored in the team's private Hugging Face repo (`vhmaadhav/vehiclegpt-models`).

---

## 60-Second Offline Inference Quickstart

Zero cloud calls. Zero GGUF downloads required. Pure **Python ≥ 3.10 standard library** — runs on any Linux or macOS CPU (and automatically attaches to a local `llama-server` when `--llama-url` is provided).

### 1. Unified Inference CLI (`demo.infer`)

The first invocation automatically bootstraps the local SQLite WAL store (`demo/data/vehicle_demo.sqlite` in ~0.25 s).

```bash
# Single grounded query with SQL provenance, CEL verification hash & per-stage latency
python3 -m demo.infer --question "Why has my driving range reduced over the last two weeks?"

# All 5 official TELIPORT Case Study 5 prompt examples end-to-end offline (add --json for CI)
python3 -m demo.infer --suite brief5

# Live Cyber-vs-Physical contrast: Spoofed CAN vs Real Cooling Fault (~5–25 ms offline)
python3 -m demo.infer --cpi-demo

# EAVR active multi-hypothesis diagnosis + iterative EIG Reveal-signal entropy collapse
python3 -m demo.infer --eavr-demo

# Persona RBAC & NHTSA driving-mode glance lock (<=15 words, SQL redacted for driver)
python3 -m demo.infer --persona driver --driving-mode

# Interactive offline Q&A REPL (/persona, /vehicle, /driving, /brief5, /cpi, /eavr, /quit)
python3 -m demo.infer --interactive

# Optional: connect to a local llama.cpp server (falls back cleanly if unreachable)
python3 -m demo.infer --llama-url http://127.0.0.1:8081 --suite brief5
```

Or via `make`:

```bash
make infer              # single query (override QUESTION="..." or LLAMA_URL=...)
make infer-brief5       # all 5 TELIPORT Case Study 5 prompts
make infer-cpi          # Cyber-vs-Physical contrast + flagship concurrent replay
make infer-eavr         # EAVR active multi-hypothesis Reveal-signal beat
make verify             # eval-freeze check + baseline audit + GSN check + full test suite
```

### 2. Local Web Cockpit (`127.0.0.1:8770`)

```bash
make demo
# Equivalent:
python3 -m demo.store --out demo/data/vehicle_demo.sqlite
python3 -m demo.server --db demo/data/vehicle_demo.sqlite --eavr --qsig --cel --no-voice --no-llm
# Open http://127.0.0.1:8770  (strictly binds to loopback 127.0.0.1 only)
```

### 3. Interactive 3D Showcase & Single-File Walkthrough

```bash
# Offline 3D cockpit showcase (React + Three.js, zero external fonts/CDNs)
cd showcase && npm install && npm run dev        # or: make test-showcase

# Offline scroll-driven 3D architecture walkthrough (single-file HTML output)
cd walkthrough && npm install && node build.mjs --check
```

### 4. Official CAR-bench Evaluation on Modal (Optional Cloud Benchmark)

```bash
modal run carbench/modal_carbench.py::probe_models
modal run carbench/modal_carbench.py::smoke --model-key qwen3-0.6b
modal run --detach carbench/modal_carbench.py::full --model-key qwen3-0.6b --concurrency 8
```

---

## System Architecture

VehicleGPT enforces a **physical-grade separation** between vehicle bus ingestion and AI reasoning, combined with a **4-layer certified inference stack** and an independent **Claim-Evidence Ledger (CEL)** verifier.

```text
+================================================================================+
|  CAPTURE NAMESPACE (vgpt_cap) — Strictly Receive-Only, Zero AI Code            |
|                                                                                |
|  CAN-FD (SocketCAN) ─┐                                                         |
|  UDS 0x19 0x04 DTCs ─┼─> cangw (UP->RO only) ─> ingest/ + cansec/ IDS          |
|  SOME/IP · VHAL · QNX┘    (21/21 proof)         (48.2k fps, F1 0.9605)         |
|  COVESA VSS 6.1 / RX-only KUKSA Provider (AST-verified 0 write RPCs)           |
+================================================================================+
                                      │
           ═══════════ ONE-WAY ISOLATION WALL (netns + LUKS2 WAL) ═══════════
           • AI netns has NO AF_CAN (ENODEV) and NO external network route
           • SQLite opened mode=ro, query_only=ON with row & time budgets
                                      │
                                      ▼
+================================================================================+
|  AI QM PARTITION (vgpt_ai) — 2 GiB RAM / 0 Swap / 2 Cortex-A76 Cores           |
|                                                                                |
|  Driver / Service / Fleet / Validation Query (Text or Offline ASR)             |
|    └─> Spotlight Prompt-Injection Gate (67/67) + Deterministic Safety Gate     |
|          └─> 4-LAYER CERTIFIED STACK                                           |
|              ├─ L3: Calibrated Fast Router (82/0 bypasses; routine p50 2.7 ms) |
|              ├─ L0: GBNF-Constrained Fast CALL (Qwen3-0.6B-v4.1-Q4_0)          |
|              ├─ L1: Conformal Margin Gate (tau = 0.140166 on dev_clean)        |
|              └─ L2: Typed-Tool Preconditions & Signal Catalogue Validation     |
|                    └─> Read-Only SQLite Tools + Physics Residuals + EAVR       |
|                        (Dual-Axis Q-SIG · PER · Multi-Hypotheses · EIG Reveal  |
|                         · Cyber-Physical Incident Engine: 14/14 in ~5 ms)      |
|                          └─> CLAIM-EVIDENCE LEDGER (CEL) 3-Check Verifier      |
|                              1. Numeric Provenance (every number from tool)    |
|                              2. Validated Inputs (Q-SIG / CANsec / physics)    |
|                              3. Explanation Consistency (window & claims)      |
|                                └─> RBAC Filter + NHTSA Driving Lock (<=15 wds) |
|                                    + SHA-256 Hash-Chained Audit Log            |
+================================================================================+
```

---

## Repository Map

| Directory / File | Responsibility |
|---|---|
| [`demo/`](demo/) | Unified offline inference CLI & API ([`demo/infer.py`](demo/infer.py)), 4-layer pipeline (`pipeline.py`, `agent/`), SQLite WAL store (`store.py`), read-only SQL tools (`tools.py`), EAVR runtime (`eavr_engine.py`), Brief 5 replay & oracle (`brief5/`), what-if planner, telltales, co-pilot, offline voice, and local web cockpit (`server.py`, `web/`). |
| [`cansec/`](cansec/) | Multi-bus CAN Intrusion Detection System (per-bus specialists, timing/entropy/payload/counter/SecOC freshness detectors, benign-only additive masquerade residual layer [`residual.py`](cansec/residual.py), hash-chained `SecurityEvent` provenance). |
| [`cyber_physical/`](cyber_physical/) | Unified Cyber-Physical Investigation Engine (`engine.py`), SQLite WAL incident lifecycle (`lifecycle.py`), and operational replay + grounded Q&A service (`product.py`). |
| [`physics/`](physics/) | First-principles EV physics consistency residuals (thermal rise, power `P = V·I`, speed-energy drag, HVAC/compressor coupling). |
| [`ingest/`](ingest/) | Receive-only multi-protocol adapters (CAN-FD, UDS freeze-frames, SOME/IP, VHAL, QNX slog2) and COVESA VSS 6.1 RX-only KUKSA provider (`kuksa_provider.py`). |
| [`cel/`](cel/) | Claim-Evidence Ledger: SHA-256 hashed evidence records (`ledger.py`) and independent 3-check claim verifier (`verifier.py`). |
| [`qsig/`](qsig/) | Query-conditioned Signal Integrity Gating (single-axis & Dual-Axis Measurement Trust vs Vehicle-State Abnormality). |
| [`diag/`](diag/) & [`per/`](per/) | Multi-hypothesis fault ranking (`diag/hypotheses.py`), Expected Information Gain next-best-evidence (`diag/next_evidence.py`), and 3-stage Progressive Evidence Retrieval (`per/retriever.py`). |
| [`safety/`](safety/) | Deterministic CAN/DTC safety gate (`safety_gate.py`), Spotlight injection defence (`spotlight.py`), SHA-256 audit chain (`audit_log.py`), A/B OTA slots, netns/cangw/LUKS2 isolation proofs. |
| [`privacy/`](privacy/) | VIN pseudonymisation, retention/right-to-forget lifecycle, opt-in SQLCipher/encrypted store wrapper. |
| [`scenarios/`](scenarios/) | Deterministic automotive scenario engine, YAML scenario definitions, sealed ground-truth oracles, and esmini/CARLA converters. |
| [`bench/`](bench/) & [`carbench/`](carbench/) | Frozen evaluation harnesses (`EVAL_FREEZE_MANIFEST.json`), Pi 5 certification runners, CAN/SOME-IP/TUM/Beihang benchmarks, and Modal CAR-bench integration. |
| [`showcase/`](showcase/) | Offline React + Three.js interactive 3D cockpit showcase (zero external CDN or font calls). |
| [`walkthrough/`](walkthrough/) | Offline scroll-driven 3D architecture walkthrough compiled to a single self-contained HTML artifact. |
| [`docs/teliport/round2/submission/`](docs/teliport/round2/submission/) | Final Round 2 submission deck generator (`build_r2_deck.py`), charts, traceability CSV, PPTX & PDF. |
| [`docs/r2/`](docs/r2/) | Safety case ([`SAFETY_CASE_GSN.md`](docs/r2/SAFETY_CASE_GSN.md)), threat analysis ([`TARA.md`](docs/r2/TARA.md)), model ship decisions, baseline table, eval freeze manifest, SDV roadmap, and known limits. |
| [`results/`](results/) | Committed raw JSON measurements, manifests, and hardware proof logs for every claim. |
| [`tests/`](tests/) & [`demo/tests/`](demo/tests/) | 1,380+ offline unit, integration, parity, security, privacy, scenario, and CLI tests. |

---

## Honest Disclosed Limits

We state what is verified and what is not — full register in [`docs/r2/known-limits.md`](docs/r2/known-limits.md):

1. **Hardware class:** Live edge benchmarks run on a passively cooled **Raspberry Pi 5** (2 pinned Cortex-A76 cores, 2 GiB cgroup cap, zero swap) — an optimistic proxy relative to lower-clocked Cortex-A53/A55 IVI SoCs; direct A55 measurements remain pending.
2. **Latency scope:** The `< 2 s` p95 claim (**1,864.52 ms**, p50 **2.69 ms**) applies to the **routine telemetry mix** (`queries_200_routine`); on the harder blind cohort `cert_616`, L3 achieves p50 **1,357.53 ms** / p95 **1,778.16 ms** with no hard per-request SLA claimed.
3. **Voice & Indic/Hinglish scope:** Offline English ASR/VAD/TTS (`Zipformer-EN int8`, `Silero VAD v5`, `Matcha-TTS`) is live-verified co-resident under 2 GiB / 2 cores with `qwen3_06b_v3-Q4_0.gguf` ([`edge_envelope_live_repro.json`](results/v4_prod/edge_envelope_live_repro.json)), while human-microphone clips on shipped `Qwen3-0.6B-v4.1-Q4_0` await collection ([`VOICE_HUMAN_EVAL_PROTOCOL.md`](docs/r2/VOICE_HUMAN_EVAL_PROTOCOL.md)). Typed Indic/Hinglish is verified on the 500-query deterministic oracle (**87.0%** Hinglish exact / **95.0%** claim-safe, [`indic_hinglish_500_oracle_report.json`](results/v4_prod/indic_hinglish_500_oracle_report.json)); spoken Hinglish ASR is not yet evaluated.
4. **Physical CAN transceiver:** Kernel `cangw` one-way isolation (`21/21`) and `netns` `AF_CAN` denial are verified live on Linux/Pi 5; hardware listen-only ("No ACK") on a physical two-node CAN bus requires attached transceiver hardware.
5. **No formal certification claimed:** Architecture aligns with ISO 26262 (QM partition), ISO 21448 (SOTIF), ISO/SAE 21434 (TARA), UNECE R155, and NHTSA visual-manual guidelines as engineering discipline — no third-party type-approval or ASIL certification is claimed.
6. **Automated evaluation:** Accuracy figures come from deterministic gold oracles and frozen blind splits (`docs/r2/EVAL_FREEZE_MANIFEST.json`, 31 sealed files); no human usability study has been conducted.
7. **Synthetic + multi-OEM real EV data:** Local demo stores use deterministic synthetic EV fleets alongside recorded Ford Mach-E CAN segments and **23 real road EVs / 41 slices / 54,245 samples** across TUM 7-EV, Beihang 515-EV *Nature Comms* 2025 disassembly-verified faults (4 fault vehicles), KU Leuven CAN, and Renumics 5-OEM ([`real_ev_cross_vehicle_audit.json`](results/v4_prod/real_ev_cross_vehicle_audit.json)), plus AutoHack CAN, CAN-MIRGU, and Figshare SOME/IP traces.
