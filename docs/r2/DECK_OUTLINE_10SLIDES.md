# VehicleGPT Round 2 — 10-Slide Deck Blueprint (Shipped v4.1 Baseline)

> **Discipline:** every figure maps to a committed raw JSON, named beside it. Shipped-system numbers come from the hardware-verified rerun `results/v4_prod/pi5_q4_v4_1_cert616_rerun.json` (Pi 5, live, commit `968706b`); the earlier `pi5_q4_v4_1_cert616.json` run is superseded (its telemetry measured the bash wrapper, issue #5) and is never quoted. GPU BF16 numbers are labelled research. Component numbers come from offline replays and are labelled as such. Conflicts K01–K22 are resolved in `BASELINE_TABLE.md` (check: `python3 scripts/check_baseline_conflicts.py`). No human evaluation is claimed. Memory is quoted from the rerun (see Slide 4).

## Slide 1 — Title & Problem: Offline, Private In-Vehicle Assistant
- **Case Study 5 (TELIPORT S4):** natural-language vehicle information from an on-device small language model.
- **Core promise:** runs offline on a Raspberry Pi 5 (2 pinned Cortex-A76 cores). No cloud telemetry. Every figure is computed by deterministic tools, not by the model.
- **Shipped system:** `Qwen3-0.6B-v4.1-Q4_0` (Pi 5, live). Blind cohort N=616 (`results/v4_prod/pi5_q4_v4_1_cert616_rerun.json`, `cert_616_pooled`):
  - Raw model (L0): exact **435/616 = 70.6%** [66.9, 74.1], silent-wrong **74**.
  - Full 4-layer system (L3): exact **479/616 = 77.76%** [74.31, 80.87], silent-wrong **29**.
- **Latency (same JSON):** pooled L3 p95 **1778.16 ms** (p50 1357.53 ms). Routine traffic p95 **1864.52 ms — under 2 s** (p50 2.69 ms via the router fast path).

## Slide 2 — Architecture: Deterministic Tools + Grammar-Constrained SLM
- **Two-channel isolation:** the SLM picks a tool and its slots under a GBNF grammar. Deterministic SQL and physics tools compute every figure. A verified template renders the answer.
- **Four certified layers (Pi 5):** L0 raw model with grammar; L1 conformal gate; L2 typed tools (preconditions); L3 full router. Slide 3 gives their measured effects.
- **Cross-check:** `bench/independent_crosscheck_20.py` is the independent raw-SQLite check. No committed result JSON exists for it yet, so it is not quoted with a count (see `known-limits.md`).

## Slide 3 — Accuracy & Honest Generalisation (shipped v4.1, Pi 5 live cert)
- **Four layers, pooled N=616** (`cert_616_pooled`; Wilson 95% CI):

| Layer | Exact | Silent-wrong |
|---|---|---|
| L0 raw v4.1 (GBNF) | 435/616 = 70.6% [66.9, 74.1] | 74 |
| L1 conformal gate | 430/616 = 69.8% [66.1, 73.3] | 70 |
| L2 typed tools | 470/616 = 76.3% [72.8, 79.5] | 30 |
| L3 full 4-layer router | 479/616 = 77.8% [74.3, 80.9] | 29 |

- **Where the gain comes from:** L0→L1 (conformal margin) cuts silent-wrong **74→70** (−4) and drops 5 exact answers (435→430). **L1→L2 (typed preconditions) cuts silent-wrong 70→30** (−40) and adds 40 exact answers (430→470). L2→L3 (router) adds 9 exact answers (470→479) and cuts silent-wrong to 29, with **82 bypasses and 0 wrong accepts** (35 on blind_cert_200, 0 wrong).
- **Split spread (L0 → L3, exact):** audit_holdout (256) 86.7% → 88.7%; nhtsa_ev_ood_v2 (160) 45.0% → 63.8%; blind_cert_200 (200) 70.5% → 75.0%; carbench_mit (75) 54.7% → 54.7% (exact-ABSTAIN, 0 silent-wrong, 100% claim-safe).
- **`carbench_mit` citation footnote (licence, not authors):** CAR-bench is Kirmayr, Stappen and André — BMW Group / Augsburg University (ACL 2026, arXiv:2601.22027), MIT-licensed (`github.com/CAR-bench/car-bench`). Never "MIT-authored".
- **Significance (McNemar, exact, L2 vs L0):** 41 items correct only at L2 vs 6 only at L0, chi-square 24.60, significant at 95%. Safety-claim, L2 vs L0: chi-square 42.02. (The JSON prints a p-value of 0.0; it is not quoted.)
- **Routine telemetry (`by_split.queries_200_routine`):** 189/200 = 94.5% exact at L3, 0 silent-wrong, 149 of 200 bypassed.
- **Calibration (dev, n=328):** conformal threshold 0.140166 at target risk 0.05; router bypass 65/328 with 0 wrong accepts.

## Slide 4 — Edge Performance on Pi 5 (live cert rerun, hardware-verified)
- **Latency, pooled N=616 (`cert_616_pooled`, p50 / p95):** L0 1382.9 / 1779.1 ms; L1 1382.9 / 1779.1 ms; L2 1382.9 / 1779.1 ms; L3 1357.5 / 1778.2 ms.
- **Routine traffic (`queries_200_routine`):** p50 2.69 ms (149 of 200 bypass); p95 **1864.52 ms — under 2 s**.
- **Clock and throttling at sampling:** cpu0 1600 MHz, `throttled=0x0` (same JSON, `hardware`).
- **Memory (2026-12-07 rerun, fixed telemetry):** llama-server VmHWM **934.61 MiB**; cgroup memory.peak **582.64 MiB of the enforced 2048 MiB cap** (`MemoryMax=2G`, `MemorySwapMax=0`), swap **0**. The original cert's telemetry had measured the bash wrapper (issue #5; PID lookup fixed to `pgrep -x llama-server`), which is why the rerun is the quoted source.
- **Scaling tiers:** removed. They were external vendor figures that this repo did not measure.

## Slide 5 — Offline Voice (English-only): Shipped-System Measurement Pending
- **Stack:** Zipformer-EN int8 ASR, Silero VAD v5, Matcha-TTS en_US. English only, offline. Hinglish is typed input only.
- **Status:** no voice run exists for the v4.1 shipped system. Voice numbers from earlier MiniCPM5 candidates are removed from this deck. The unified shipped run (issue #2) will provide them, with the raw JSON committed.
- **Not evaluated:** real microphone speech, Hinglish voice, and cross-accent performance on the shipped system.

## Slide 6 — Real-Format Multi-Protocol Ingest (component evidence, offline replay)
- **Not part of the shipped LLM path.** Laptop replay of committed real captures.
- **cantools 45.3.0:** 10,000/10,000 bit-exact encode/decode on `ingest/dbc/bms_fd.dbc` (`results/phase_b/b1_realdata_crosscheck.json`, `data_1_cantools_10k`).
- **udsoncan 1.26.1:** 5/5 DTC codes and status bytes agree (same file, `data_10_udsoncan_crosscheck`).
- **Figshare 30970450 SOME/IP (CC BY 4.0):** 83,331/83,331 header exact matches. Held-out benign: 0/39 false positives. DoS flood 98.1% of 1-s windows (158/161, first detection 3 s). Single-attacker MITM 95.5% (128/134). Fuzzy SD offer 58.2% (110/189, first detection 4 s). Source: `results/phase_b/b1_someip_figshare_30970450.json`.
- **CAN-MIRGU (NDSS VehicleSec 2024, CC BY 4.0):** held-out benign 1/97 false positives (1.03%). Injection precision 100%, recall 100%. ECU suspension precision 97.8%, recall 100%. Timing-preserving masquerade recall **0.0%**, an honest boundary for timing-based IDS. Source: `results/phase_b/b1_can_mirgu_real.json`.

## Slide 7 — Analytics & Planted-Fault RCA (component evidence)
- **AutoHack CAN IDS (`cansec/`, official held-out 2.71 M frames):** binary F1 **0.9605** (per-bus specialists), **26/26 attack episodes**, 48,226.9 fps, 426.12 MiB peak RSS, detection delay p50 190 ms; 2,333 hash-chained SecurityEvents verified. Source: `results/phase2/milestone6_autohack_cansec_eval.json`.
- **Cyber-vs-physical quadrant lab (`cyber_physical/`, Pi 5):** **FULL 14/14 vs no-CANsec 6/14 vs no-physics 9/14**; concurrent incident replay **~4.9 ms** on Pi 5 (`OPINC-44561d7ef1`), deterministic CEL-verified, LLM optional — the UNECE R155 "AI-enabled intrusion detection" direction. Sources: `results/pi5/milestone7_wp2/m7_concurrent_lab_pi5.json`, `results/phase2/MILESTONE7_WP5.md`.
- **Planted-fault RCA (400 synthetic episodes):** top-1 97.5%, top-3 99.8%, null-control false-positive rate 0.0% (n=100), permutation control top-1 26.25%, intervention collapse 100%. Source: `results/phase_b/b7_rca_and_b3_analytics.json`.
- **Real TUM BMW i3 trips (CC BY 4.0, 69 usable trips):** physical HVAC contrast is **weak**: low-HVAC (<100 W) n=**2** trips at 11.55 kWh/100 km, against high-HVAC (≥1,000 W) n=47 at 18.28 kWh/100 km. Stated only as "associated with". Held-out MAE for the physics-decomposed ridge is 1.337 against 1.912 for temperature-only (n=23 held-out). The paired bootstrap CI of the difference is [−1.467, +0.568] and crosses zero, so the gain is directional. Naive OLS gives 2.146. Source: `results/phase_b/b3_tum_i3_real_attribution.json`.

## Slide 8 — Driver-Safe UI & Four Personas
- **NHTSA glance check (engineering check, not a compliance claim):** 20 of 20 screens within 2.0 s single glance and 12.0 s cumulative; max 15 words per answer; charts stripped while driving. Source: `results/phase_a/a7_nhtsa_glance_test.json`.
- **Four personas:** Driver (trip feasibility, ask-back chips), Service (cited time machine, guided fault finding, DTC recurrence watch list), Fleet (morning brief, NL query), Validation (live fault injection and diff). Role checks are enforced server-side.
- **Design intent:** WCAG 2.2 targets and a five-field evidence drawer. Not audited.

## Slide 9 — Security, Privacy & Regulatory Alignment
- **Docs:** `docs/r2/TARA.md`, `docs/r2/PRIVACY_DATAFLOW.md`, `docs/r2/LICENCES.md`, `docs/r2/sbom.json`.
- **Live on Pi 5:** AI-namespace AF_CAN bind fails with ENODEV (`results/pi5/safety/netns_can_split_live.log`). LUKS2 AES-XTS-256 at-rest store with the plaintext marker absent (`results/pi5/safety/luks2_store_live.log`).
- **Software controls:** Spotlight prompt-injection check, SHA-256 hash-chained audit log (`/api/audit/verify`), server-side RBAC, offline network namespace (`results/safety/netns_offline_proof.txt`).
- **Limits:** Kernel one-way CAN bus isolation needs root-configured `cangw` (not yet live-verified). Full login and OAuth are out of scope. Engineering alignment with UN R155/R156, ISO/PAS 8800:2024 and India DPDP is claimed only as alignment, never certification.

## Slide 10 — Honesty, Known Limits & Roadmap
- **Headline:** `Qwen3-0.6B-v4.1-Q4_0` on Pi 5, blind cohort N=616. Raw model 435/616 (70.6%, silent-wrong 74). Full system 479/616 (77.76%, silent-wrong 29), 82 router bypasses at 0 wrong accepts, memory 582.64 MiB of the enforced 2 GiB cap. Source: `results/v4_prod/pi5_q4_v4_1_cert616_rerun.json`.
- **Open before submission:** human-voice eval on the shipped system (issue #3, protocol in `docs/r2/VOICE_HUMAN_EVAL_PROTOCOL.md`); presenter video; owner sign-off on the shipped-model decision (`MODEL_SHIP_DECISION_v2.md` still names MiniCPM5 v2). The memory telemetry fix (issue #5) is closed by the rerun.
- **Disclosed limits:** zero human evaluation; English-only voice; Cortex-A76 only (A55 pending); pooled cert p95 1778.16 ms with routine p95 1864.52 ms (under 2 s only for the routine mix); TUM HVAC contrast rests on 2 low-HVAC trips; CAN masquerade 0% on a timing-based IDS. See `docs/r2/known-limits.md`.
