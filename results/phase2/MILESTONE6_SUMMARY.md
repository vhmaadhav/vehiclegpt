# Milestone 6 / 6.1 / 6.2 — AutoHack Cyber-Physical CAN Integrity Monitor, Hierarchical Validation & Periodic-ID Watchdog Summary

Generated: `2026-11-26` · Branch: `feat/autohack-can-integrity` · Synthetic baseline frozen at tag `milestone6-cansec-synthetic-v1` (`93bd4fe`) · M6.1 preserved at `37a2655`.

> **Scope & Honesty Distinction:** The red-team `10/10` figure is a self-authored set of synthetic cases signed with a hardcoded test key; it is not a test against a real attacker. Pi 5 synthetic throughput (`15,377 fps`) is also synthetic. Both are separated from real-world replay validation across **23,416,640 real CAN frames** (`9,634,097` AutoHack 3-bus frames + `13,782,543` CAN-MIRGU moving-vehicle frames). The signed SecOC path is not exercised on any real log: every real log is unsigned.
>
> **Defensible Claim (M6.2):** On real logs, the passive CANsec layer detects injection (DoS/fuzzing), replay, spoofing, and diagnostic (UDS) abuse, and the periodic-ID watchdog detects safety-relevant periodic message suppression (`ID_07F`: `F1 = 0.9869`). False-alarm rates are reported per component and are not all low: the CANsec layer produces `127.58 FA/hr` on benign CAN-MIRGU Day 2 and `382.75 FA/hr` on AutoHack; only the watchdog component is `0.00 FA/hr` on the same benign logs. The system runs offline on Raspberry Pi 5 (`67,550 fps` on a real AutoHack slice, `1.37 GiB` full-stack co-residency, `throttled=0x0`).
>
> **Name:** "CANsec" in this repository is an internal label. It is not the IEEE 802.1AE MACsec-based CANsec standard, nor the CAN XL CANsec standard.

---

## 1. WP1 — Real AutoHack 9.63M-Frame Forensic Audit (`MILESTONE6_AUTOHACK_AUDIT.md`)

- **Archive Provenance:** `Autohack2025_Dataset.zip` (`Zenodo 20321379`, USENIX VehicleSec '26, CC BY 4.0, exact MD5 `78193f5f4927d7799952d35044657dc2`) + `AutoHack-Benchmark.zip` (MD5 `515fa93c5373e1e3e0a5e64581ef8265`), stored strictly outside Git.
- **Exact Counts & Integrity:** Train = **`6,922,600`** (`C-CAN 4,026,488`, `P-CAN 2,655,149`, `B-CAN 240,963`), Test = **`2,711,497`** (`C-CAN 1,678,489`, `P-CAN 883,323`, `B-CAN 149,685`), Total = **`9,634,097`** frames (`0` malformed, `0` DLC mismatch, `0` non-monotonic timestamps, `100%` aligned across `both`/`data`/`label` CSVs).
- **Cross-Bus Overlap Confirmed:** Exactly **`40`** non-Fuzzing CAN IDs overlap across buses (`C∩P=33`, `C∩B=4`, `P∩B=7`, `All-3=2`), confirming arbitration IDs MUST be scoped as `(Interface, Arbitration_ID)`.
- **Disjoint Spoofing Targets:** Train vs Test spoofing target CAN IDs have **`0` overlap on every bus** (`C-CAN`, `P-CAN`, `B-CAN`).

---

## 2. WP2 & WP3 — Official 38-Feature Reproduction & Arch A vs B vs C Ablation (`MILESTONE6_AUTOHACK_38F_ML.md`)

Trained strictly on all `6,922,600` official Train frames and evaluated on all `2,711,497` official held-out Test frames (using streaming `float32` memmap cache, peak RSS `7,924 MiB`):

| Model Family | Architecture | C-CAN F1 | P-CAN F1 | B-CAN F1 | Overall Macro F1 | Overall Macro AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `XGB` (100 trees) | `Arch_B_Unified_Pooled` | 0.7549 | 0.7769 | 0.7276 | **0.7602** | 0.9867 |
| `XGB` (100 trees) | `Arch_A_PerBus_Specialists` | 0.8896 | 0.7997 | 0.7640 | **0.8243** | 0.9964 |
| `XGB` (100 trees) | `Arch_C_Hierarchical_Fusion` (ML stack) | 0.8635 | 0.5865 | 0.7605 | **0.7785** | 0.9949 |
| `RF` (40 trees) | `Arch_B_Unified_Pooled` | 0.7452 | 0.7767 | 0.6979 | **0.7483** | 0.9842 |
| `RF` (40 trees) | `Arch_A_PerBus_Specialists` | 0.7849 | 0.8930 | 0.8334 | **0.8519** | 0.9938 |

**Key Empirical Findings:**
1. **Per-bus specialists (`Arch A`) decisively beat unified pooling (`Arch B`)** across both `XGBoost` (**`+0.0641`** Macro F1) and `RandomForest` (**`+0.1036`** Macro F1), reproducing AutoHack Observation 3.
2. **Honest negative result on ML meta-stacking (`Arch C`):** Stacking a supervised meta-learner over temporally split specialist probabilities scored `0.7785` (`+0.0183` over pooled, `-0.0458` below pure `Arch A`) because temporal OOF folds had skewed per-bus attack class coverage. Cross-bus fusion belongs at the **deterministic epistemic trust gate**, not as a secondary frame-level ML stacker.
3. **Novel-Target Spoofing Blind Spot of Supervised 38f Trees:** Because AutoHack test spoofing targets disjoint CAN IDs (`0` overlap with train), supervised `XGB` achieved only **`0.003` recall (`F1 0.006`)** pooled and **`0.184` recall (`F1 0.306`)** per-bus on `Spoofing` (`22,270` frames).

---

## 3. WP4 & WP5 — Pure-Stdlib `CANsec` Benchmark & EAVR Safety on All 2.71M Test Frames (`MILESTONE6_AUTOHACK_CANSEC_EVAL.md`)

Calibrated **exclusively on Train `Normal` frames** (zero attack training labels; total 3-bus profile size = **`235 KB`** on disk) and evaluated in streaming `0.25 s` windows across all `2,711,497` test frames (`2,333` windows, `26` contiguous attack episodes, `36,533.7 fps`, all `2,333` hash-chained checkpoints verified):

| Architecture | Precision | Recall | Binary F1 | PR-AUC | FA / hr | Episodes Caught | Delay p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `B_Unified_Pooled` | 0.8398 | 0.9669 | **0.8989** | 0.7773 | 1685.33 | 26/26 | 190.0 / 306.1 |
| `A_PerBus_Specialists` | 0.9589 | 0.9622 | **0.9605** | 0.9728 | 376.58 | 26/26 | 190.0 / 306.1 |
| `C_Hierarchical_CANsec` | 0.9583 | 0.9622 | **0.9602** | **0.9731** | 382.75 | 26/26 | 190.0 / 306.1 |

- **Per-Attack Window Recall (`C_Hierarchical_CANsec`):** `DoS 1.0000`, `Fuzzing 1.0000`, **`Spoofing 0.9969`** (generalising to completely unseen spoofing target CAN IDs where supervised 38f XGBoost got `0.184`!), **`Replay 0.9902`**, **`UDS_Spoofing 0.9022`** (via ISO-TP `FlowControl` timing + session context across all 3 buses).
- **WP5 EAVR Integration & Fault Preservation:** Real AutoHack `Normal` windows certify `HIGH_TRUST_NORMAL` (`FRESHNESS_UNVERIFIABLE`, CEL passed), real AutoHack attack windows trigger `LOW_TRUST_SENSOR_FAULT` + abstention (CEL passed), and **Beihang ISC genuine physical EV fault preservation under real benign AutoHack CAN = `True`** (`HIGH_TRUST_FAULT`, `should_abstain=False`).
- **Real-Data Debugging Wins Documented:** Initial real-data evaluation exposed two failure modes invisible in synthetic tests — (1) interleaved multi-ID periodic bus n-grams repeating every `10 ms` during steady cruise, and (2) legitimate 4-bit rolling counters wrapping modulo `16` every `160 ms` — fixing both reduced AutoHack `C_Hierarchical` false alarms `13.7×` (`5,259.7 → 382.75 FA/hr`) and `CAN-MIRGU` Day-2 false alarms `113×` (`14,399.7 → 127.58 FA/hr`).

---

## 4. WP6 — Independent Secondary Dataset Generalisation (`CAN-MIRGU`, `MILESTONE6_CAN_MIRGU_EVAL.md`)

Calibrated strictly on `Benign_day1_file1.log` (`10,000,000` benign frames, `56` CAN IDs; zero AutoHack overlap) and evaluated across **`13,782,543` moving-vehicle CAN frames**:

- **All 6 real physically verified on-road attacks preserved at `F1 = 1.0000` and `0.00 FA/hr` (`0.00 WD FA/hr`):**
  - `DoS_attack.log` (`54.1 ms` delay), `EMS_replay_attack.log` (`138.5 ms`), `Fuzzing_random_IDs.log` (`40.9 ms`), `Fuzzing_valid_IDs.log` (`189.4 ms`), `Steering_angle_attack.log` (`169.0 ms`), `Steering_angle_replay.log` (`196.7 ms`).
- **M6.2 Periodic-ID Absence/Timeout Watchdog (`MILESTONE6_2_WATCHDOG.md`) Closes Suspension Gap:**
  - `ID_07F_suspension_attack.log`: **`Recall 0.9795`, `Precision 0.9943`, `F1 = 0.9869`**, watchdog detection delay **`2,991.7 ms`** (`3` trailing recovery-boundary windows after label reversion).
  - `Benign_day2_file1.log` (`10,110,000` frames / `1.47 hr`): **`127.58 FA/hr` overall (exact zero regression)** and **`0.00 Watchdog FA/hr`** across `24` monitored periodic IDs.
  - `AutoHack` (`2,711,497` test frames): **`0.00 Watchdog FA/hr`** across `194` monitored periodic IDs (`87` C-CAN, `73` P-CAN, `34` B-CAN); `A_PerBus = 0.9605` and `C_Hierarchical = 0.9602` (`PR-AUC 0.9731`) preserved with zero regression.
- **Honest Observability Boundary Confirmed on Real Vehicle Logs:**
  - `Break_warning_masquerade_attack.log` (`Recall 0.0000`): synthetic timing-matched ECU replacement on unsigned CAN confirms our controlled `rt6-02` boundary — **cryptographic freshness (SecOC MAC + counter) is strictly required** to defeat silent ECU replacement.

---

## 5. WP7 — Real Raspberry Pi 5 ARM64 Offline Verification (`results/pi5/milestone6_cansec/`)

Verified on real Raspberry Pi 5 hardware (`2` Cortex-A76 cores `taskset -c 2,3`, `MemoryMax=2G`, `MemorySwapMax=0`, `unshare -r -n` loopback-only, `thermal_run.py`):

- **ARM64 Unit & Red-Team (M6.2):** `17/17` `tests/test_cansec.py` passed (`0.092 s`), `10/10` `bench/redteam_milestone6.py` passed (`rt6-09` periodic ECU suspension & `rt6-10` bus-sleep indeterminate context included). These Pi 5 runs predate the post-review fixes (bus-bound MAC, persistent counters, fail-closed mixed streams, partial-silence watchdog) and have not been re-run.
- **Real AutoHack 50,000-Frame Held-Out Slice with Watchdog Active (`m6_cansec_pi5.json`, `235 KB` calibrated profiles):**
  - **`67,549.9 frames/sec`** (`>11.6×` real-time for a 5,800 fps 3-bus production car), **`p50 = 4.236 ms`, `p95 = 4.419 ms`** per `0.25 s` window, **`TP=27 / FP=0 / FN=2 / TN=38` (`F1 = 0.9643`, `0` false alarms)**, `ru_maxrss = 51.72 MiB`, `hash_chain_verified = True`, max `50.15 °C`, **`throttled = 0x0`**.
- **Full Offline Co-Residency Proof (`m6_coresidency_pi5.json`):**
  - `MiniCPM5-1B-Q4_K_M` (`-lm dio -c 1024 -b 256`) + Moonshine ASR + Matcha-TTS + EAVR + Physics + CANsec + SQLite: **`cgroup memory.peak = 1,404.2 MiB` (`1.37 GiB`)** (`anon=1,345.3 MiB`, `oom_kill=0`, `max=0`), `5/5` live LLM `/api/ask`, `5/5` EAVR scenes (`all CEL passed`), offline voice E2E **`4.20 s`**, max `69.95 °C`, **`throttled = 0x0`**, `NO_STRAY_LLAMA_SERVER`.

---

## 6. Limitations and Claim Boundaries

- **Red-team scope:** the `10/10` suite is self-authored and synthetic, signed with a hardcoded test key. It shows the code handles the cases it was written for, not resistance to a real attacker.
- **Signed path unexercised on real data:** SecOC MAC and counter verification is not exercised on any real log. The real-log results are all unsigned, passive or watchdog-based.
- **Hash chain is corruption detection only:** the `SecurityEvent` chain in `cansec/fusion.py` uses unkeyed SHA-256. It detects accidental corruption. It does not provide tamper evidence against an adversary who can recompute hashes.
- **Partial silence and unarmed IDs:** see `MILESTONE6_2_WATCHDOG.md`, section 3. IDs absent from the whole capture cannot be armed without an expected-ID list.
- **False alarms:** `127.58 FA/hr` (benign Day 2) and `382.75 FA/hr` (AutoHack) for the CANsec layer. Only the watchdog component is `0.00 FA/hr`.

---

## 7. Artifact Index

- Core pure-stdlib package: `cansec/` (`types.py`, `ingestion.py`, `bus_monitors.py`, `watchdog.py`, `freshness.py`, `fusion.py`)
- EAVR integration: `qsig/dual_axis.py`, `cel/ledger.py`, `diag/hypotheses.py`, `demo/eavr_engine.py`
- Benchmarks & audit scripts: `bench/audit_autohack.py`, `bench/eval_autohack.py`, `bench/eval_autohack_38f_ml.py`, `bench/eval_can_mirgu.py`, `bench/redteam_milestone6.py`
- Reports: `MILESTONE6_AUTOHACK_AUDIT.md`, `MILESTONE6_AUTOHACK_38F_ML.md`, `MILESTONE6_AUTOHACK_CANSEC_EVAL.md`, `MILESTONE6_CAN_MIRGU_EVAL.md`, `MILESTONE6_2_WATCHDOG.md`, `MILESTONE6_CYBER_PHYSICAL_REDTEAM.md`
- Pi 5 hardware proofs: `results/pi5/milestone6_cansec/` (`m6_cansec_pi5.json`, `m6_redteam_pi5.json`, `m6_coresidency_pi5.json`)
