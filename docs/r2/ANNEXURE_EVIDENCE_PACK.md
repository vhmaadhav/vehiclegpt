# VehicleGPT — Round 2 Technical Evidence Pack (Annexure)

**Competition:** Tata Elxsi TELIPORT Season 4 — Case Study 5 (Natural Language Vehicle Information using On-Device SLM)  
**Team:** Highest in the Room — KPR Institute of Engineering and Technology (KPRIET, Coimbatore)  
**Members:** Maadhav V H (Team Leader), Sachin A S, Nakul T *(zero affiliation with Tata Elxsi claimed)*  
**Target edge hardware:** Raspberry Pi 5 (ARM64 Cortex-A76, CPU only, 2 pinned cores, passive cooling)  
**Shipped deployment model:** `Qwen3-0.6B-v4.1-Q4_0` (per `results/v4_prod/pi5_q4_v4_1_cert616_rerun.json`, `model`). File size and SHA-256 are not recorded in the cert JSON and will be added with the unified shipped-demo run (issue #2). The ship decision in `MODEL_SHIP_DECISION_v2.md` still names MiniCPM5-1B-fastcall-v2 and is an open owner decision (see `known-limits.md`).  
**Companion machine-readable ledger:** [`ANNEXURE_METRICS_TRACEABILITY.csv`](ANNEXURE_METRICS_TRACEABILITY.csv). **Full research trail with flags and checks:** [`BASELINE_TABLE.md`](BASELINE_TABLE.md) (`python3 scripts/check_baseline_conflicts.py` must pass).

**Rule for this annexure.** Shipped-system numbers come from the hardware-verified live Pi 5 cert rerun (`results/v4_prod/pi5_q4_v4_1_cert616_rerun.json`, commit `968706b`); the earlier `pi5_q4_v4_1_cert616.json` run is superseded (issue #5 telemetry bug) and is never quoted. GPU BF16 numbers are research and are kept apart in Section 2. Component numbers (offline replays) are in Section 4. Nothing else is quoted.

---

## 1. Shipped System: Live Pi 5 Four-Layer Certification (hardware-verified rerun)

Source: `results/v4_prod/pi5_q4_v4_1_cert616_rerun.json`, schema `vehiclegpt.pi5_v4_1_cert616.v1`, key `cert_616_pooled`. Blind cohort N=616 = audit_holdout 256 + nhtsa_ev_ood_v2 160 + blind_cert_200 200. Dev calibration n=328 (separate set). Wilson 95% CIs as stored in the JSON.

| Layer | Exact (k/616) | Silent-wrong W | W/A (answered wrong) | A/N (answered) | p50 / p95 (ms) |
|---|---|---|---|---|---|
| L0 raw v4.1 (GBNF) | 435/616 = 70.6% [66.9, 74.1] | 74 | 19.8% (74/374) | 60.7% | 1382.9 / 1779.1 |
| L1 conformal gate | 430/616 = 69.8% [66.1, 73.3] | 70 | 19.2% (70/364) | 59.1% | 1382.9 / 1779.1 |
| L2 typed tools | 470/616 = 76.3% [72.8, 79.5] | 30 | 9.3% (30/324) | 52.6% | 1382.9 / 1779.1 |
| L3 full 4-layer router | 479/616 = 77.76% [74.31, 80.87] | 29 | 8.73% (29/332) | 53.9% | 1357.5 / 1778.2 |

**Contribution of each layer (exact counts from the JSON; silent-wrong from the JSON):**

- **L0 → L1, conformal margin (Q4):** silent-wrong **74 → 70 (−4)**. Exact 435 → 430 (−5). Per split, silent-wrong falls by 2 on audit_holdout, 1 on nhtsa_ev_ood_v2 and 1 on blind_cert_200. The gate is a small contributor and costs exact answers.
- **L1 → L2, typed preconditions:** silent-wrong **70 → 30 (−40)**. Exact 430 → 470 (+40). Per split, silent-wrong falls by 5 on audit_holdout, 30 on nhtsa_ev_ood_v2 and 5 on blind_cert_200. Most of the reduction comes from L2.
- **L2 → L3, router:** exact 470 → 479 (+9). Silent-wrong 30 → 29. The router bypasses 82 items (47 audit_holdout, 35 blind_cert_200) with **0 wrong accepts**.
- **Paired significance (McNemar, exact):** L2 vs L0, 41 items correct only at L2 against 6 correct only at L0, chi-square (continuity-corrected) 24.60, significant at 95%. For the safety claim (no silent-wrong), L2 vs L0: chi-square 42.02, significant at 95%. The JSON prints a p-value of 0.0; it is not quoted.

**Per-split results (L0 → L3; exact and silent-wrong):**

| Split (n) | L0 exact | L0 silent-wrong | L3 exact | L3 silent-wrong |
|---|---|---|---|---|
| audit_holdout (256) | 222/256 = 86.7% | 18 | 227/256 = 88.7% | 11 |
| nhtsa_ev_ood_v2 (160) | 72/160 = 45.0% | 31 | 102/160 = 63.8% | 0 |
| blind_cert_200 (200) | 141/200 = 70.5% | 25 | 150/200 = 75.0% | 18 |
| carbench_mit (75) | 41/75 = 54.7% | 0 | 41/75 = 54.7% | 0 |

Abstain/clarify exact rates (from the JSON, L3): audit_holdout 87.0%, nhtsa_ev_ood_v2 60.0%, blind_cert_200 73.3%, carbench_mit 54.7%.

**`carbench_mit` naming (citation honesty).** The split name carries the benchmark's *licence*, never an authorship: CAR-bench is **Kirmayr, Stappen and André — BMW Group / Augsburg University (ACL 2026, arXiv:2601.22027)**, released under an **MIT licence** (`github.com/CAR-bench/car-bench`, commit `ce6dc9d0`; mirrored in `results/v4_prod/carbench_manifest.json`). Do not say or imply "CAR-bench (MIT)" as authors, and never compare our 75 curated episodes under our stack with any external CAR-bench leaderboard run.

**Routine telemetry (`by_split.queries_200_routine`, n=200, L3):** exact 189/200 = 94.5%; silent-wrong 0; bypassed 149/200 with 0 wrong; p50 2.69 ms; **p95 1864.52 ms — under 2 s** (the pooled blind-cohort p95 is 1778.16 ms).

**Calibration (dev, `router_calibration_dev` and `conformal_calibration_dev`):** conformal threshold 0.140166, target risk 0.05, dev kept 250 with 12 wrong (selective risk 0.048). Router thresholds: confidence 0.35, margin 0.05, raw score 0.15; dev bypass 65/328 with 0 wrong accepts.

**Hardware telemetry (rerun, quoted):** llama-server VmHWM **934.61 MiB**; cgroup memory.peak **582.64 MiB of the enforced 2048 MiB cap** (`MemoryMax=2G`, `MemorySwapMax=0`), swap **0**; `vcgencmd_throttled` `throttled=0x0`, `cpu0_mhz` 1600.0. The superseded `pi5_q4_v4_1_cert616.json` run's hardware block (`llama_vmhwm_mib` 3.22, `cgroup_memory_peak` 39337984, cpu0 1500 MHz, uncapped cgroup) measured the bash wrapper, not llama-server (issue #5), and is never quoted.

---

## 2. GPU BF16 Research (not device numbers)

These are GPU BF16 runs from `results/v4_prod/STREAM_A_FRONTIER_REPORT.json`, `comparison_rows`. They are research on other models and other splits, never device numbers, and not directly comparable with Section 1.

| Model and split (GPU BF16, research) | Exact (k/n) | Wilson 95% CI | Silent-wrong |
|---|---|---|---|
| MiniCPM5-1B v4 SFT ep2, audit_holdout (n=256) | 223/256 = 87.1% | [82.4, 90.7] | 24 |
| MiniCPM5-1B v4 SFT ep2, carbench_mit (n=75) | 51/75 = 68.0% | [56.8, 77.5] | 4 |
| Qwen3-0.6B distill arm, nhtsa_ev_ood (n=80) | 30/80 = 37.5% | [27.7, 48.5] | 36 |

Across every Stream A `nhtsa_ev_ood` row (n=80 each), exact ranges from 0.0% to 37.5%. The `nhtsa_ev_ood` set in Stream A is not the `nhtsa_ev_ood_v2` split in Section 1, and the two must not be compared.

---

## 3. Pending: Unified Shipped-Demo Pi 5 Run (issue #2)

No run exists yet. When `results/pi5/unified_shipped/*.json` is committed, the builder fails loudly until its extractor is wired (`scripts/baseline/sources.json`, key `pi_unified|`). Until then this annexure quotes nothing for:

- voice (ASR, VAD, TTS) latency and accuracy on the shipped system;
- end-to-end demo latency on the unified build.

Memory under the 2 GiB / zero-swap cap is no longer pending: it is measured and quoted from the cert rerun (Section 1).

---

## 4. Component Evidence (offline laptop replays; not the shipped LLM path)

These use committed real captures and datasets. They are not part of the shipped LLM path. Their figures are carried from the cited JSON and were checked against it for this annexure.

- **Figshare 30970450 SOME/IP PCAPs (CC BY 4.0):** 83,331/83,331 header exact matches. Held-out benign: 0/39 false positives. DoS notification flood 158/161 windows (98.1%, first detection 3 s). Single-attacker MITM 128/134 windows (95.5%). Fuzzy SD offer 110/189 windows (58.2%, first detection 4 s). `results/phase_b/b1_someip_figshare_30970450.json`.
- **CAN-MIRGU moving-vehicle CAN logs (NDSS VehicleSec 2024, CC BY 4.0):** held-out benign 1/97 windows false positive (1.03%). Injection precision 100%, recall 100%. ECU suspension precision 97.8%, recall 100%. Timing-preserving masquerade recall 0.0%, a stated boundary of timing-based IDS. `results/phase_b/b1_can_mirgu_real.json`.
- **TUM BMW i3 driving trips (CC BY 4.0, 69 usable trips):** low-HVAC (<100 W) n=2 trips at 11.55 kWh/100 km vs high-HVAC (≥1,000 W) n=47 at 18.28 kWh/100 km. The low group is 2 trips, so the contrast is weak; it is stated only as "associated with". Held-out (n=23) MAE: physics-decomposed ridge 1.337, temperature-only 1.912, naive OLS 2.146 kWh/100 km. The paired bootstrap CI of the ridge's gain over the baseline is [−1.467, +0.568] and crosses zero, so the gain is directional. `results/phase_b/b3_tum_i3_real_attribution.json`.
- **Planted-fault RCA (400 synthetic episodes):** top-1 97.5%, top-3 99.8%, null-control false-positive rate 0.0% (n=100), permutation control top-1 26.25%, intervention collapse 100%. `results/phase_b/b7_rca_and_b3_analytics.json`.
- **Cross-checks:** `cantools 45.3.0` 10,000/10,000 bit-exact on `ingest/dbc/bms_fd.dbc`; `udsoncan 1.26.1` 5/5 DTC codes and status bytes. `results/phase_b/b1_realdata_crosscheck.json`.
- **Driver glance check (engineering, not compliance):** 20/20 screens within 2.0 s single glance and 12.0 s cumulative; max 15 words; charts stripped while driving. `results/phase_a/a7_nhtsa_glance_test.json`.
- **AutoHack CAN IDS streaming benchmark (`cansec/`, official held-out test set):** 2,711,497 frames (583.2 s across C-/P-/B-CAN), 0.25 s windows (2,333: 1,480 attack, 853 pure normal), calibrated on Train `Normal` frames only. Per-bus specialists (`A_PerBus_Specialists`): binary F1 **0.9605**, precision 0.9589, recall 0.9622, **26/26 attack episodes caught**, 376.58 false alarms/hr, detection delay p50 **190 ms**; throughput **48,226.9 fps**; peak RSS **426.12 MiB**; 2,333 hash-chained SecurityEvents verified. `results/phase2/milestone6_autohack_cansec_eval.json` (+ `MILESTONE6_AUTOHACK_CANSEC_EVAL.md`).
- **Cyber-vs-physical quadrant lab (`cyber_physical/`, controlled synthetic lab, Pi 5):** 14 scenarios across quadrants A (normal), B (cyber-only), C (physical-only), D (concurrent cooling + CAN compromise), I (indeterminate): **FULL 14/14 (100.0%) vs no-CANsec 6/14 (42.9%) vs no-physics 9/14 (64.3%)**; ablations without Q-SIG or CEL still score 14/14 but lose operating-state knowledge / verification. Concurrent incident replay on Pi 5: **4.9 ms** (`OPINC-44561d7ef1`, `CONCURRENT_CYBER_AND_PHYSICAL`, CRITICAL, CONFIRMED; deterministic, CEL-verified, LLM optional). `results/pi5/milestone7_wp2/m7_concurrent_lab_pi5.json` (+ `MILESTONE7_CONCURRENT_LAB.md`, `MILESTONE7_WP5.md`). Hand-authored synthetic lab telemetry — NOT an external dataset.
- **Co-pilot false alerts:** 2 false state alerts, 0.042 per driving hour (bootstrap 95% CI [0.0, 0.108]; about 47.5 null-driving hours, implied by the rate). `results/copilot/backtest.json`. **Provenance conflict (open):** the JSON records thresholds as fixed before the run, while earlier notes say they were tuned on null drives before the split. Until resolved, treat the false-alert rate as not independent.

---

## 5. Safety, Security & Privacy Proof Audit (capabilities vs. explicit limitations)

| Control / proof | Verified behaviour | Explicit boundary | Source |
|---|---|---|---|
| CAN network-namespace split (live on Pi 5) | The AI namespace cannot bind an AF_CAN socket (`ENODEV`) | Physical CAN transceiver listen-only mode is untested on a live two-node bus | `results/pi5/safety/netns_can_split_live.log`, `results/safety/pi5_netns_can_split_proof.txt` |
| LUKS2 AES-XTS-256 at-rest store (live on Pi 5) | Plaintext marker absent from the raw backing image | Default dev SQLite stays plaintext unless mounted on the LUKS2 volume | `results/pi5/safety/luks2_store_live.log`, `results/safety/pi5_luks2_aes_xts_proof.txt` |
| Offline network isolation | Outbound TCP/UDP fails inside an isolated network namespace | Host DNS over the NSS socket is separate from TCP/UDP egress | `results/safety/netns_offline_proof.txt` |
| Spotlight, hash-chained audit, RBAC | Wired on `/api/ask` and `/api/ask/stream`; `/api/audit/verify` checks the SHA-256 chain; driver role is denied on fleet and service endpoints | Unkeyed chain detects tampering, not adversarial re-signing; full OAuth login out of scope | `tests/test_live_security_and_voice_wiring.py` |
| SQLite WAL power-cut and retention | Committed batches survive a SIGKILL; integrity check passes | Run on the host filesystem, not a raw SD-card power-cut rig | `results/safety/storage_powercut_proof.txt` |
| Regulatory framing | Engineering alignment with UN R155/R156, ISO/PAS 8800:2024, India DPDP Rules, NHTSA visual-manual guideline | No formal ISO 26262, ASIL, UNECE R155, ASPICE or DPDP certification is claimed | `docs/r2/TARA.md`, `docs/r2/PRIVACY_DATAFLOW.md` |

---

## 6. Superseded and Withdrawn Claims (do not cite positively)

1. **Withdrawn — `147/147 (100%)` EAVR-Gold-200 deterministic score:** tautological hash check in `gold/run_factory_eval.py`.
2. **Withdrawn — `OLS R² 100%` explanatory accuracy:** artefact of a noiseless synthetic trip equation.
3. **Withdrawn — hard-coded `ok: true` in an M7 acceptance file and an "8-hour soak":** only a short soak was run; the canonical 30-minute Pi 5 soak is scheduled.
4. **Retired — uncommitted held-out percentages and phantom RAM figures:** enforced by `bench/check_never_claims.py`.
5. **Not shipped — MiniCPM5-1B-fastcall (v1 and v2) and the Qwen3-0.6B candidate numbers:** measured on candidate models. Their `ood_v1` figures are dev-time synthetic and CONTAMINATED for v2. They are kept as research rows with their flags in `BASELINE_TABLE.md` and are not quoted here.
6. **Removed — voice latency and accuracy from MiniCPM5 candidates:** not measured on the shipped system. Pending issue #2.
7. **Removed — memory figures from the superseded v4.1 cert run:** telemetry invalid (issue #5); the run was uncapped. The hardware-verified rerun's memory figures (582.64 MiB cgroup peak of the enforced 2 GiB, swap 0) are the only quoted memory numbers.

---

## 7. Licence Registry Pointer

Full dependency, dataset and model licence audit is in [`docs/r2/LICENCES.md`](LICENCES.md), including the CC BY 4.0 captures (CAN-MIRGU, Figshare 30970450, TUM BMW i3) and excluded CC BY-NC candidates.
