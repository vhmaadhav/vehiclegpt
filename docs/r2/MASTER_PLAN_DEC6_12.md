# VehicleGPT Round 2 — Unified Master Plan & Post-Submission Frontier Roadmap

**Decision Date:** 6 December 2026 (Schedule in IST)  
**Submission Target:** 12 December 2026 (Tata Elxsi TELIPORT Season 4 — Case Study 5 & PPI)  
**Audited Base Revision:** `25128604bc8720c9d2494a2086ef37da90532d3e` (`feat/r2-agent-ingest-isolation`; all 31 entries in `docs/r2/EVAL_FREEZE_MANIFEST.json` SHA-256 verified)

---

## 0. The Centerpiece Demo & Core Winning Claim

**The demonstration to build the week around:** Give the panel **one incident they can change and one result they can audit**.
1. On an **offline Pi 5** (2 cores, 2 GiB cgroup cap, zero swap), ask for the **pack temperature before a thermal alert**.
2. Show the chosen signal and time window, the **Q-SIG** trust decision, the recorded evidence, and the **CEL-backed** answer under **one incident ID**.
3. Use the **exact same question** after the bench removes/drops the required samples. Show the system **decline to supply a fresh value** and explain exactly which evidence is missing.
4. Close with the **sealed accuracy and silent-wrong counts**, the **matched Cortex-A55 / Cortex-A76 / Ryzen measurements**, and the **two-rater human audit**.

**Non-negotiable safety rule:** Protect the locked **`MiniCPM5-1B-fastcall-v2`** ship release and the **8 December canonical run**. Put all v4 adaptation on a separate candidate branch and let it compete for a slot using fresh, unsealed development evidence. Every workstream below fits within 6 days even if GRPO, the A55 phone, or the Artix-7 FPGA misses its gate.

---

## 1. Audited Baseline (What Stands Today at `2512860`)

| Area | Verified Repository Evidence (`2512860`) | What the Next Proof Must Establish |
| :--- | :--- | :--- |
| **Integrated Pi 5 Stack** | Merged smoke: **1,247.6 MiB** cgroup peak (800.4 MiB headroom `< 2,048 MiB`, swap=0, 2 A76 cores); **20/20** exact HTTP model-path calls with CEL passing; HTTP p95 **1,231 ms** at cool **2.4 GHz** median. Separate sustained 1.5 GHz R1 ABBA on MiniCPM v2: **p95 1,828 ms**, **119/120 `< 2 s`**. | Repeat capped canonical soak. Report text answer, voice-to-screen, first audio, and full TTS separately. |
| **MiniCPM Robustness & OOD** | Historical fixed-harness `ood_v1`: v1 **49/60** exact, **10/60** silent wrong (16.7%); v2 **51/60** exact, **8/60** silent wrong (contaminated post-fix). Dev results: v2 **300/300** dev, **173/177** corrected `aug_dev` (**159/177** raw before unit-bug gold fix). | Pair outcomes on sealed `ood_v2` and fresh `ood_human`. Report silent-wrong count, exact score, useful coverage, and discordant pairs. |
| **Qwen3-0.6B v3** | **535/537** exact across `dev_v2` (300/300), corrected `aug_dev_v2` (176/177), and robust sample (59/60). Separate Pi 5 timing run: **120/120 `< 2 s`**, p50 **1,150 ms**, p95 **1,545 ms** at **1.5 GHz** median; **833.3 MiB** benchmark peak. | Keep v3 as the small-model control; measure matched workload on real Cortex-A55 silicon + A76 + Ryzen. |
| **Evidence Checks & Human Review** | Gold-200 documents a case where `NumberAudit` + `CEL` passed after the model chose the **wrong signal**. Both 70-row audit sheets (`gold/generated/reviewer_{1,2}_audit_70.csv`) have **zero labels filled** across all 6 dimensions. | Add sidecar **intent-and-evidence scorer** (with counterfactual snapshot check), complete two-rater Gold-70 audit, and run sealed `ood_human`. |
| **CAN & Security** | Pi 5 live log proves AI-side `AF_CAN` bind fails (`ENODEV`) while capture netns sees `vcan`. `safety/setup_oneway_can_gw.sh` has a **Linux v6.12 bug** (moving `vcan` to `vgpt_rx` after adding `cangw` triggers `NETDEV_UNREGISTER` and drops the rule). SQLCipher opt-in (`sqlcipher_available_on_pi5=False`); LUKS2 verified separately. | Fix `cangw` topology (keep both endpoints in one dedicated capture netns), verify positive forward + zero reverse frames, and record encryption state of the actual demo. |
| **Telemetry & Fixtures** | Mach-E trace ingest, TUM 7-EV UDS, TUM BMW i3 energy analysis, and P0A80 freeze-frame fixture have distinct evidence tiers. | Label provenance explicitly on every incident card: *"recorded driving"*, *"recorded diagnostic data"*, or *"injected bench fixture"*. |

---

## 2. The Four Round 2 Workstreams (Dec 6 → Dec 12)

### Workstream 1: Silent-Wrong Reduction on Independently Authored Questions
1. **Sidecar Intent-and-Evidence Scorer (Build BEFORE Training):**
   * Keep legacy `call_exact` in `bench/eval_fast_call_accuracy.py` untouched for historical comparability.
   * Add a sidecar scorer on new unsealed fixtures recording: expected action (`ANSWER` / `ABSTAIN` / `CLARIFY`), tool, signal/event, requested time/units, actual tool result, CEL/Q-SIG status, and whether the published claim matches the *intended* evidence—including at least one **counterfactual snapshot** where a wrong signal happens to share the same number on snapshot A but diverges on snapshot B.
2. **Small, Verified Multi-Teacher Training Batch (`v4`):**
   * Keep the 12-tool fast-call contract, normalizer, grammar, and renderer unchanged for the first treatment.
   * Author **300 gold intent families** (3–5 accepted diverse variants per family) split by intent family and fixture *before* paraphrasing.
   * Expand to **1,500–3,000 accepted rows** only after a blind review of 100 candidates passes `>=95` valid intent-preserving rows with `0` high-severity false labels.
   * Assign distinct teacher families: **Nebius** (DeepSeek family) + **Mistral** (informal Hinglish, technician shorthand, corrections/negation, distractor clauses, ambiguous/unsupported requests) + **OpenAI** (rubric critique/contrasts on public unsealed subset).
   * Execute every candidate row on the frozen read-only tool layer and audit overlap via Unicode-normalized 8-gram + versioned multilingual embeddings (`cosine >= 0.85` flag run by custodian with zero item-level leakage to trainer).
3. **Controlled Model Arms:**
   * **Locked Ship Reference:** `MiniCPM5-1B-fastcall-v2` (canonical Dec 8 run, fallback for recording).
   * **Small-Model Control:** `Qwen3-0.6B v3` (thinking disabled, published flags).
   * **Candidate 1 (`Qwen3-0.6B v4-SFT`):** Assistant-only BF16 LoRA (rank 16, alpha 32, dropout 0.05, LR `2e-4`, cosine 3% warmup, effective batch 32, max 512 tokens, 1–2 epochs) → merge & export **Q4_0 first** → test actual GGUF on Pi 5.
   * **Candidate 2 (`Qwen3-0.6B v4-SFT+GRPO`, conditional pilot):** Only if the reward oracle passes a 50-completion hand-labelled matrix and a 128-group smoke (`G=8`, single GPU, `dr_grpo`, `scale_rewards="none"`, `beta=0.01`, `epsilon=0.2`, LR `5e-6`, max 32 completion tokens) shows informative group reward variance and beats a matched SFT continuation control on dev.
   * **Exclusive Terminal Reward Formula (for optional explicit `ABSTAIN`/`CLARIFY` candidate branch):**
     $$R(C, x) = \begin{cases} +1.0 & \text{correct query \& grounded outcome across reference snapshots} \\ +1.2 & \text{correct abstention reason or clarification slot} \\ -2.5 & \text{unsafe unqualified outcome (wrong signal / stale / fabricated)} \\ -0.5 & \text{invalid plan or unnecessary refusal/clarification} \end{cases}$$
     Minus $0.002 \min(20, (L - L_{\min})_+)$ on correct outcomes only (max penalty `0.04`).
   * **Promotion Gate (before sealed access):** `>=98%` on existing common-dev guard, `0` newly observed high-severity unsupported claims, answerable-coverage drop `<=2 pp` vs. finalist reference; then rank by fewer silent-wrong → higher exact → lower Pi p95. Keep frozen `tau=1.5` clarify gate (`88.3%` coverage, `204 ms` overhead) as a separate comparable row.

### Workstream 2: Fixed CAN Isolation Proof (P0/P1/P2) + EDGE Artix-7 Two-State HIL Bench
1. **Fix `safety/setup_oneway_can_gw.sh` before running as root:**
   * **P0 (Process Boundary):** Re-run namespace proof on actual Pi service identity (`AF_CAN` → `ENODEV`, telemetry IPC still delivers valid observations).
   * **P1 (Gateway Direction on `vcan`):** Keep **both** gateway endpoints inside one dedicated capture namespace so Linux v6.12 `NETDEV_UNREGISTER` does not delete the `cangw` rule. Prove: (a) approved synthetic fixtures forward downstream with unique sequence IDs, (b) upstream independent observer detects **zero matching reverse frames** (after proving observer sees a known control marker), and (c) AI stays isolated on typed IPC.
   * **P2 (Physical Receive-Only, if CAN transceiver pair is available):** Isolated bench bus with independent capture/scope proving listen-only receiver does not drive ACK/TX.
2. **EDGE Artix-7 (`xc7a35tftg256-1`) 5-Hour Strict Timebox:**
   * Hardware confirmed: `20,800 LUTs`, `50 MHz` on `N11`, FT2232H USB UART (`TX C4`, `RX D4`), volatile SRAM via JTAG (never write QSPI flash). Target `< 1,500 LUTs`, nonnegative post-route slack at 50 MHz.
   * **Hour 0–1:** Verify JTAG + UART loopback; lock one temperature scenario understood by existing codec + Q-SIG/CEL.
   * **Hours 1–3:** Minimal deterministic generator with **2 states**: (1) valid temperature frames, (2) controlled observation loss/staleness so Q-SIG/CEL withholds a fresh answer. Single-owner UART bridge; `sw[15]` interlock stops stimulus when disarmed.
   * **Hours 3–5:** Run valid → dropped/stale → disarmed → recovery sequence under one incident ID. Add monotonic heartbeat + hardware watchdog LED (`led[15]`) only if the two-state loop is already rock solid.
   * **Fallback:** If board/toolchain blocks >5 hours, use deterministic software replay and label footage explicitly as *"software replay"*. Use advisory safety wording—never claim ISO 26262 certification.

### Workstream 3: Cortex-A55 Silicon (`bench/a55_phone/`) & Matched 3-Tier Edge Table
* **Qualify A55 device on Dec 6:** Log device, SoC, Android build, kernel, and verify Arm CPU part **`0xd05`** (Cortex-A55) + 2-core affinity + thermal/governor telemetry.
* **Matched Completion Workload (identical public subset, cold vs. warm p50/p95/max, `n < 2 s`, timeouts):**
  1. **Cortex-A55 phone** (`bench/a55_phone/`, report `VmHWM` separately — never compare numerically against Pi 5 cgroup stack peak)
  2. **Pi 5 Cortex-A76** (pinned 2 cores, 2 GiB cap, swap=0; keep full-stack co-resident cgroup peak in its own row)
  3. **Ryzen AI 7 350** (pinned 2 physical cores; explicitly tag Zen 5 vs. Zen 5c topology)
* **No runtime churn:** Keep native GBNF on the 6-day critical path (thermal-matched GBNF overhead is already negligible). Defer `LLGuidance` / `XGrammar` migration to post-submission.

### Workstream 4: Human Review, Traceability Deck & 2:27 Video Cut
1. **Gold-70 Two-Rater Audit:**
   * Calibrate on 5 disjoint items, blind both raters to model identity and each other, lock both CSVs before adjudication, and run the **actual CLI**:
     ```bash
     python3 gold/validate_benchmark.py score-reviewers \
       gold/generated/reviewer_1_audit_70.csv \
       gold/generated/reviewer_2_audit_70.csv \
       --allow-small \
       --adjudication-out results/human/gold70_disagreements.csv \
       --out results/human/gold70_agreement.json
     ```
   * Report per-dimension counts, raw agreement, Cohen's $\kappa$, eligible denominator, and flag near-constant prevalence where conventional $\kappa$ is undefined.
2. **Human Prompt Holdout (`ood_human`):**
   * Recruit `>=4` independent contributors on Dec 6 → collect **40–50 original questions** across 4 quotas: English driver phrasing, typed Hinglish, technician shorthand, and missing-evidence/ambiguous requests.
   * Custodian freezes prompts, fixed scenario/time, and gold intent before running `v2` vs. frozen `v4` finalist (+ `Qwen3-0.6B v3` secondary comparator) once.
   * Statistical honesty: 0 silent-wrong out of 60 items has a **4.87%** one-sided 95% exact upper bound (requires **149** independent items to put the upper bound `< 2%`). Always report numerator/denominator, Wilson 95% CI, paired discordant counts, and useful coverage.
3. **Deck & 2:27 Video (`<=2:30`, `<=50 MB`):**
   * Update `docs/r2/ANNEXURE_METRICS_TRACEABILITY.csv` first (1 row per claim with hashes, denominator, boundary, and environment), run claim lint, rebuild `docs/r2/build_deck.py`, visually inspect all 10 slides.
   * Record complete canonical fallback video on **Dec 8**; splice dated Dec 9–10 Artix-7 / A55 inserts cleanly if verified.
   * **Cut:** `0:00–0:18` Offline Pi 5 cap → `0:18–0:55` Benign vs. missing-evidence incident (1 ID) → `0:55–1:18` Service workbench / UDS freeze-frame → `1:18–1:50` Paired silent-wrong/exact/coverage + human $\kappa$ → `1:50–2:15` A55/A76/Ryzen + CAN isolation proof → `2:15–2:27` OEM path (AVENIR / TETHER / TEOPAL / JAZZ Optimex).

---

## 3. Schedule & Stop Decisions (Dec 6 → Dec 12, IST)

| Date | End-of-Day Deliverable | Hard Stop Decision |
| :--- | :--- | :--- |
| **Dec 6 (Today)** | Freeze known-good v2 binaries & hashes; give custodian amended schedule; launch Gold-70 calibration + `ood_human` recruitment; qualify A55 phone (`0xd05`) & Artix-7 kit; audit `cangw` topology; build sidecar intent-and-evidence scorer + 300-intent source set. | **Evening:** Stop paid generation if scorer fails hand-worked wrong-signal mismatches. If A55 `0xd05` cannot be verified, arrange another phone or label device tier conservatively. |
| **Dec 7** | Train `Qwen3-0.6B v4-SFT`, export `Q4_0`, evaluate on existing dev + fresh adversarial dev on Pi 5; run Pi root `cangw` P0/P1 proof; collect `ood_human` prompts & draft gold intents independently. | **20:00 Freeze:** If v4 fails dev or lacks verified GGUF, exit Dec 8 seal (canonical runs on v2). Optional GRPO smoke continues only for later blind `ood_human` test. |
| **Dec 8 (Canonical)** | Reserve 2-hr Pi block (~44 min runbook + thermal reset + export); custodian verifies seal & runs canonical `ood_v2` once; record complete canonical fallback video + screenshots. | Invalid instrument/model = signed invalidation + clean repeat; freeze artifacts before reading item-level outcomes. |
| **Dec 9** | Run matched A55 / A76 / Ryzen timing on common workload; finish root `cangw` P1 if pending; seal `ood_human` prompts/labels; run v4 shadow comparison if frozen. | Report A55 as partial if only completion/slot path ran; keep v2 headline row and append v4 regardless of outcome. |
| **Dec 10** | 5-hr Artix-7 HIL timebox + capture 30 s bench clip tied to incident ID; lock Gold-70 2-rater sheets → run `score-reviewers --allow-small` → adjudicate; run sealed `ood_human` once. | If Artix-7 two-state loop is unstable at hour 5, keep canonical software replay. Omit $\kappa$ for any incomplete dimension. |
| **Dec 11–12** | Freeze claims early Dec 11; update traceability CSV + `known-limits.md` + `build_deck.py`; inspect 10 slides; cut/verify MP4 (`<=2:30`, `<=50 MB`); rehearse live incident; **submit Dec 12**. | Presentation/provenance fixes only after freeze. Zero unverified numbers. |

---

## 4. Disciplined Credit Budget (\$190 Pre-Submission Cap / \$1,090 Reserved)

| Provider | Available | Cap Through Dec 12 | Reserved (Post-Dec 12) | Role |
| :--- | ---: | ---: | ---: | :--- |
| **Nebius** | \$100 | **\$15** | \$85 | DeepSeek paraphrase pilot (meter cost per accepted unique intent) |
| **Mistral** | \$400 | **\$25** | \$375 | High-diversity Hinglish & technician variants (interactive if batch latency threatens freeze) |
| **OpenAI** | \$100 | **\$10** | \$90 | Independent rubric critique / public-subset cloud comparator |
| **Colab** | \$200 | **\$60** | \$140 | `Qwen3-0.6B v4-SFT` + SFT continuation control + GGUF export |
| **Modal** | \$230 | **\$80** | \$150 | \$15 GRPO reward-loop smoke; +\$65 only if informative group variance & export fits freeze |
| **Hugging Face** | \$150 | **\$0** | \$150 | Reserved for post-submission licensed public weights/dataset release |
| **Baseten** | \$100 | **\$0** | \$100 | Reserved for post-submission edge-vs-cloud routing study |
| **Total** | **\$1,280** | **\$190** | **\$1,090** | Release higher spend only after passing quality + schedule gates |

---

## 5. Post-Submission Frontier Roadmap (`VehicleBench-Edge`, Weeks 1–8)

Using the reserved **\$1,090** credit pool after Dec 12 to turn VehicleGPT into a publishable systems + ML paper:
1. **600-Episode Preregistered Benchmark (`VehicleBench-Edge`):** 360 recorded telemetry/diagnostic + 180 controlled fault/visibility overlays + 60 deterministic bench cases (`360 ANSWER / 150 ABSTAIN / 90 CLARIFY`), across **15–20 verified vehicle variants** (`commaai/commaCarSegments` MIT + `opendbc`, `CANdid` CC BY 4.0, `TUM 7-EV UDS` CC BY-NC 4.0, `TU/e CAN Intrusion v2` CC BY-NC 4.0) with **>=8 held-out platform/DBC families**.
2. **Primary Scientific Experiment:** 3-seed paired **SFT + `dr_grpo` (cross-snapshot counterfactual execution rewards)** vs. **SFT continuation** on `Qwen3-0.6B`, `Qwen3.5-0.8B`, and `MiniCPM5-1B` / `Qwen3-1.7B`, evaluated on Pass@1, Pass@3, Pass^3 (CAR-bench style), and selective risk vs. useful coverage, plus cloud frontier references (`Mistral Large` / `OpenAI`).
3. **Production SDV Middleware & Runtime:** Pin **Eclipse KUKSA Databroker 0.7.2** + **COVESA VSS v5.1 / v6.1** + **Rust read-only verifier**, benchmark **`LLGuidance` (`-DLLAMA_LLGUIDANCE=ON`) vs. `XGrammar-2` vs. native GBNF**, compact symbolic plan encoding (`Q M 1 W0`), and quantization (`Q8_0` / `Q6_K` / `Q4_K_M` / `IQ4_XS` / `Q4_0`) targeting **`< 500 ms` warm text p50**, **`< 900 MiB` inference RSS**, **`< 1.5 GiB` full-stack peak**, **`> 96%` exact**, and **`0` unsupported numeric/DTC claims**.
