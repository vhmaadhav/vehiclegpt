# VehicleGPT Round 2 — Video, 10-Slide Deck & Committed JSON Parity Audit

**Audit Date:** 2026-12-13  
**Auditor:** Agent 9 (Video Parity Auditor & Offline Airgap Hardener)  
**Audited Submission Video:** `https://drive.google.com/file/d/1OiCRHGWgOKHBYhC6tJC4NsVhy-tTU1dQ/view?usp=sharing`  
**Video SHA-256:** `9a45afafff618c16db659cf908af7c7f69c6ffff411ad00cc52211e7cdf0b9d7`  
**Primary 10-Slide Deck:** `docs/teliport/round2/submission/Maadhav_HighestInTheRoom_KPRIET.pptx` (`sha256: 80cb1f3f402f11e23f9f608458d50c97ff07ce1ee346714f76e6b50b5c85b3da`)  
**Companion/Legacy Deck:** `docs/r2/VehicleGPT_TELIPORT_S4_Deck.pptx` (`sha256: e3430c578f56e766689ec20e22e8d4f90d2433ab71ab0323`)

---

## 1. Executive Verdict

| Check Area | Verdict | Summary |
|---|---|---|
| **TELIPORT S4 Video Technical Specs** | **PASS (5/5)** | MP4 (H.264 + AAC), `145.37 s` (`2:25.37 <= 3:00`), `39.66 MB` (`37.83 MiB <= 50 MB`), `1920x1080 @ 30 fps`, mono 48 kHz AAC voiceover present. |
| **On-Screen Visuals vs Committed JSONs** | **PASS WITH 1 RENDER BUG** | 34/35 settled on-screen metrics trace bit-exact to committed JSONs (driven by `walkthrough/src/facts.js`). **1 Three.js render bug** freezes the 3D memory tank label at `88.61 MiB` while the DOM overlay on the exact same frame (`01:24`) shows the true `582.64 MiB`. |
| **Spoken Narration vs Visuals & JSONs** | **4 DISCREPANCIES FLAGGED** | Spoken track says `"70%"` (on-screen/JSON: `77.76%` L3 exact), `"full voice round trip takes about 4 seconds"` (contradicts on-screen Limit #02 & deck: shipped voice latency not yet measured), `"over 8 million frames plus real Mach-E captures"` (on-screen/JSON: `13,782,543` CAN-MIRGU frames; Mach-E not shown on screen), and `"600 blind questions ... around 1.3 seconds"` (on-screen/JSON: `616` questions, p50 `1357.53 ms` = `1.36 s`). |
| **Primary Deck Parity (`Maadhav_HighestInTheRoom_KPRIET.pptx`)** | **HIGH PARITY (2 WATCH ITEMS)** | Primary deck matches 100% of `walkthrough/src/facts.js` and all 8 Limit Cards on Slide 10 (supporting the video's `02:13` subtitle *"Every limit above is also on the final slide of the submission deck"*). Two watch items: (1) Box 06 says `18` (`blind_cert_200`, `n=200`) without noting `29` pooled across `n=616`; (2) in-flight swarm update to `results/phase_b/b1_can_mirgu_real.json` (`cansec-v1.4`) must NOT contradict video Limit #03 (`Timing-preserving CAN masquerade recall is 0%`) without distinguishing timing-only vs optional payload-residual mode. |
| **Legacy Deck Parity (`docs/r2/VehicleGPT_TELIPORT_S4_Deck.pptx`)** | **DO NOT SUBMIT AS-IS** | Out of sync with the video: cites `1.98M` CAN-MIRGU (vs `13.78M`), `9 esmini oracles` (vs `3`), prior-stack MiniCPM5 voice latency on Slide 6, and omits the 8 identical Limit Cards on Slide 10. Submit `Maadhav_HighestInTheRoom_KPRIET.pptx` (or sync both decks). |

---

## 2. TELIPORT Season 4 Round 2 Video Spec Compliance (`ffprobe`)

Verified via `ffprobe -show_format -show_streams` on the downloaded `submission.mp4`:

| Requirement | TELIPORT S4 Spec | Measured Value | Status |
|---|---|---|---|
| **Container Format** | `.mp4` | ISO Media MP4 (`isom` / `isomiso2avc1mp41`, Lavf63.1.102) | **PASS** |
| **Duration** | `<= 180.0 s` (`3:00`) | **`145.367 s`** (`2m 25.37s`, `34.63 s` headroom) | **PASS** |
| **File Size** | `<= 50 MB` | **`39,664,942 bytes`** (`37.83 MiB` / `39.66 MB` decimal) | **PASS** |
| **Video Stream** | Readable HD | H.264 High@L5.0 (`avc1`), **`1920x1080`** (16:9 progressive), **`30.00 fps`** (`4361` frames), `2,047.6 kbps` | **PASS** |
| **Audio Stream** | Present & intelligible | AAC LC (`mp4a`), mono, **`48,000 Hz`**, `126.6 kbps`, `145.360 s`, `eng`, clear presenter narration + facecam PiP | **PASS** |

**Format Note:** The recorded video is a narrated screen-capture of the single-file offline 3D walkthrough (`walkthrough/`) with presenter webcam overlay in the bottom-right corner — NOT a live Raspberry Pi 5 terminal/cockpit capture as drafted in `docs/r2/VIDEO_SCRIPT.md`. The shipped model identifier `Qwen3-0.6B-v4.1-Q4_0` is neither spoken aloud nor displayed on screen (visuals refer to "A small model" and the four layers `L0–L3`; the primary deck names `Qwen3-0.6B-v4.1-Q4_0` explicitly on Slides 1, 2, and 6).

---

## 3. Discrepancy Register (Flagged for Coordinator & Agent 5)

### P0 / High-Priority Findings

| ID | Severity | Timestamp | Video Content (Visual or Spoken) | Committed JSON / Deck Truth | Root Cause & Recommended Fix |
|---|---|---|---|---|---|
| **V-01** | **HIGH (Visual Bug)** | `01:22–01:27` | 3D glass tank billboard reads **`llama-server cgroup peak 88.61 MiB`** while the right-side DOM headline on the **exact same frame (`01:24`)** reads **`582.64 MiB` of a `2048 MiB` cap** (and `process VmHWM 934.61 MiB`, `swap 0`). | `results/v4_prod/pi5_q4_v4_1_cert616_rerun.json` `hardware.cgroup_memory_peak_mib = 582.64`, `llama_vmhwm_mib = 934.61`, `cgroup_memory_max = 2147483648` (`2048 MiB`), `swap = 0`. | Three.js `CanvasTexture` resize bug in `walkthrough/src/core/kit.js` (`label().setText()`): when the animated count-up widens from 9 chars (`"88.61 MiB"`) to 10 chars (`"100.00 MiB"`..`"582.64 MiB"`), `canvas.width` changes and the mipmapped WebGL texture freezes on the last 9-char frame (`88.61 MiB`). **Action:** If re-recording, fix `kit.js` to allocate a fixed-width canvas or recreate `CanvasTexture` on resize. If keeping this MP4, note that the primary DOM metric right beside it reads `582.64 MiB` cleanly. |
| **V-02** | **HIGH (Spoken Contradiction)** | `01:36` | Spoken: *"The full voice round trip takes about **4 seconds**."* | On-screen Limit Card #02 (`02:02–02:13`) & Primary Deck Slides 8, 10: *"Voice is English-only; **its latency on the shipped model is not yet measured.**"* `docs/r2/VIDEO_SCRIPT.md` Rule #4 forbids quoting prior-stack MiniCPM5 voice latency as shipped. (Prior MiniCPM5 v2 stack in `results/pi5/voice_stages/voice_stage_timing_n40.json` had `cumulative_to_first_audio_ms` p50 `2237.8 ms`, p95 `2777.45 ms`, max `3802.11 ms`.) | Presenter spoke an informal ballpark (`~4 s`) that contradicts both the video's own Limit #02 card and the deck. **Action:** If re-recording narration, replace with *"Offline English voice is wired; latency on the shipped v4.1 model is pending measurement."* Do **NOT** add "4 seconds" to the deck! Keep the deck's exact verified stance (shipped v4.1 voice pending; optional footnote to prior-stack `n=40` component benchmark only if labelled prior-stack). |
| **V-03** | **HIGH (Spoken Drift)** | `00:52` | Spoken: *"Exact right answers raise to **70%** and 95% of the answers are claim safe."* | On-screen at `00:52–00:58` & `02:17`, Primary Deck Slides 1 & 6, and `pi5_q4_v4_1_cert616_rerun.json`: L3 exact = **`77.76%`** (`479/616`), L3 claim-safe = **`95.29%`** (`587/616`). (`70.6%` is raw L0 `435/616`!) | Presenter accidentally read raw L0's ~70% instead of shipped L3's `77.76%` (~78%). Understates shipped accuracy by `7.76 pp`. **Action:** Deck MUST stay locked to exact JSON **`77.76%`** (`479/616`) with L0 **`70.6%`** (`435/616`) shown beside it so any judge sees where both figures come from. |

### P1 / Medium-Priority Findings

| ID | Severity | Timestamp | Video Content (Visual or Spoken) | Committed JSON / Deck Truth | Root Cause & Recommended Fix |
|---|---|---|---|---|---|
| **V-04** | **MEDIUM (Spoken Drift)** | `01:55` | Spoken: *"A public CAN dataset with **over 8 million frames** plus real **Mach-E** captures."* | On-screen (`01:57–02:02`): **CAN-MIRGU `13,782,543` eval frames** (`10,110,000` benign; `milestone7_wp15_can_mirgu_eval.json`), **SOME/IP `83,331` headers**, **TUM BMW i3 `1.337` MAE (`23` held-out of `69` trips)**, **Planted-Fault RCA `97.5%` (`400` synthetic episodes)**. Mach-E captures exist in the repo (`demo/data/vehicle_demo.sqlite` `mach_e` vehicle & `docs/teliport/round2/MACH_E_DECODE_REPORT.md`) but are not shown on screen or in `Maadhav_HighestInTheRoom_KPRIET.pptx`. | Technically `13.78M > 8M`, but `8 million` has no JSON anchor (likely remembered from an earlier draft). **Action:** Keep deck locked to **`13.78M` (`13,782,543`) CAN-MIRGU frames**; optionally mention real Ford Mach-E recorded CAN refusal in a footnote/demo note so the spoken Mach-E reference traces cleanly to `demo_v4_1_live_smoke.json`. |
| **V-05** | **MEDIUM (Spoken Rounding)** | `01:30` | Spoken: *"Across **600** blind questions, the median answer comes out around **1.3 seconds** inside a 2 second budget."* | On-screen (`01:28–01:34`) & `pi5_q4_v4_1_cert616_rerun.json`: **`616`** blind questions, L3 pooled p50 = **`1357.53 ms`** (`1.36 s`, rounds to `1.4 s` at 1 decimal, not `1.3 s`), pooled p95 = **`1778.16 ms`** (`1.78 s`), routine p50 = **`2.69 ms`**, routine p95 = **`1864.52 ms`**. | Casual spoken rounding (`616 -> 600`, `1.358 s -> 1.3 s`). **Action:** Keep deck locked to exact **`616`**, **`1357.53 ms` (`1.36 s`)**, **`1778.16 ms` (`1.78 s`)**. |
| **V-06** | **MEDIUM (Scope Clarity)** | `00:56`, `02:13`, `02:17` | Scene 2 & Finale show **`29`** confident wrong answers on **`616` blind questions**; Limit Card #06 (`02:13`) shows **`18 confident wrong answers remain on the blind cert set.`**. | Both are **100% mathematically true** in `pi5_q4_v4_1_cert616_rerun.json`: pooled `cert_616` silent-wrong = **`29`** (`audit_holdout` `11` + `nhtsa_ev_ood_v2` `0` + `blind_cert_200` `18` = `29`). | "Blind cohort" (`n=616`) vs "blind cert set" (`blind_cert_200`, `n=200`) sounds nearly identical to a first-time viewer. **Action for Agent 5:** On Slide 10 Limit #06 of `Maadhav_HighestInTheRoom_KPRIET.pptx`, write: `"18 confident wrong answers remain on blind_cert_200 (29 across the pooled n=616 cohort)."` |
| **V-07** | **MEDIUM (Swarm Parity Risk)** | `01:51`, `02:06–02:13` | Video explicitly displays twice: **`Timing-preserving CAN masquerade recall: 0%`** (Scene 5 + Limit #03), matching `results/phase2/milestone7_wp15_can_mirgu_eval.json` (`13.78M` frames, timing-only IDS) and `Maadhav_HighestInTheRoom_KPRIET.pptx` Slides 3, 5, 9, 10. | During the Round 2 upgrade swarm, `cansec/residual.py` and `results/phase_b/b1_can_mirgu_real.json` (`cansec-v1.4`) were modified to add an experimental payload-residual detector (`masquerade_residual`). | **Action for Coordinator & Agent 5:** Preserve the video's exact timing-only IDS boundary (**`0%` timing-preserving masquerade recall on timing-only IDS**, `milestone7_wp15_can_mirgu_eval.json`) on Slides 3/9/10. If presenting any new payload-residual detector result in the upgraded deck, explicitly label it as a *separate payload-residual layer* alongside the timing-only `0%` boundary — never erase the `0%` timing-IDS disclosure that appears twice in the video! |
| **V-08** | **MEDIUM (Two-Deck Divergence)** | `02:13` | Video subtitle states: **`"Every limit above is also on the final slide of the submission deck."`** (referring to Limit Cards `01–08`). | `docs/teliport/round2/submission/Maadhav_HighestInTheRoom_KPRIET.pptx` Slide 10 carries **all 8 exact Limit Cards `01–08`**. By contrast, `docs/r2/VehicleGPT_TELIPORT_S4_Deck.pptx` Slide 10 is a hardware roadmap slide without the 8 Limit Cards and carries older/conflicting figures (`1.98M` CAN-MIRGU, `9 esmini oracles`, prior-stack voice stats). | **Action for Coordinator & Agent 5:** Lock `docs/teliport/round2/submission/Maadhav_HighestInTheRoom_KPRIET.pptx` (rebuilt via `build_r2_deck.py`) as the **sole canonical Round 2 submission deck**, and retain all 8 Limit Cards `01–08` verbatim on Slide 10. |

### P2 / Minor Polish Observations

- **V-09 (Spoken wording slips):** Presenter says *"no **actual** authority"* (`02:09`, on-screen: *"No actuation authority"*) and *"listed on last **thing**"* (`02:13`, on-screen: *"Every limit above is also on the final slide of the submission deck"*). Benign, unambiguous in context.
- **V-10 (Visual layout minor overlaps):** Presenter webcam PiP (bottom-right) slightly occludes the rightmost words of right-side cards at `00:25`, `01:05`, `01:24`, `01:48`, and `02:03`; at `02:19` (`Finale`), `"Measured on a Raspberry Pi 5. Limits disclosed in the previous chapter."` overlaps the left-side demo answer box.

---

## 4. Complete Claim-by-Claim Parity Matrix (Video vs Primary Deck vs Raw JSON)

Every number and factual claim appearing on screen or spoken in `submission.mp4` is audited below:

| # | Scene / Beat | Video Visual | Video Spoken | Primary Deck (`Maadhav_HighestInTheRoom_KPRIET.pptx`) | Committed Raw JSON Source & Exact Value | Parity Status |
|---|---|---|---|---|---|---|
| 1 | Prologue (`00:00`) | `VehicleGPT`, `TELIPORT S4 · CASE STUDY 5`, *"A vehicle assistant that never leaves the vehicle"* | *"Team Highest in the Room from KPRIET ... fully offline on the car itself"* | Slide 1: `Highest in the Room`, `KPRIET, Coimbatore`, `Maadhav V H (Leader)`, `Sachin A S`, `Nakul T` | `walkthrough/src/facts.js` (`team`) | **MATCH** |
| 2 | Prologue (`00:09–00:12`) | `NETWORK: none`, `MEMORY CAP: 2048 MiB` (animating through `1,902`), `PEAK MEMORY IN USE: 582.64 MiB` (animating through `541.18`) | *"fully offline on the car itself"* | Slide 1 & 7: `NETWORK: none`, `2048 MiB`, `582.64 MiB` | `results/v4_prod/pi5_q4_v4_1_cert616_rerun.json` `hardware` | **MATCH** |
| 3 | Scene 1 Sources (`00:18–00:24`) | 7 source nodes + `vgpt_cap Receive-only` (`CAN-MIRGU moving-vehicle captures; receive-only`) | *"CAN bus, diagnostics, services and camera feeds"* | Slide 2 & 3: 7 vehicle sources (`CAN-FD, SOME/IP, UDS, VHAL, QNX, ADAS, Camera`), receive-only capture | `docs/r2/ADAPTER_EVIDENCE_MATRIX.md` | **MATCH** |
| 4 | Scene 1 Storage (`00:25–00:30`) | `SQLite (WAL)`, `Raw samples · 7 days`, `1-minute rollups · 56 days (8 weeks)`, `LUKS2 at rest` | *(visual only)* | Slide 2 & 4: `SQLite WAL`, raw `7 days`, 1-minute rollups `56 days` | `privacy/policy.py` (`RAW_DRIVER_DAYS=7`), `privacy/retention.py` (`ROLLUP_RETENTION_DAYS=56`), `results/pi5/safety/luks2_store_live.log` | **MATCH** |
| 5 | Scene 1 Isolation (`00:31–00:35`) | `vgpt_cap` vs `vgpt_ai`, **`50` frames forwarded**, **`0 of 20` reverse attempts got through**, **`21/21` assertions passed**, `Virtual-CAN test topology`, `AF_CAN bind ... No such device` | *"AI can read the vehicle log but it can never write it to the bus. Frames only travel one way. **0 out of 20** reverse attempts got through."* | Slide 9: `21/21` One-way CAN gateway on Pi 5, `50` forwarded, `0 of 20` reverse attempts, virtual-CAN test topology | `results/safety/can_isolation_p0_p1_proof.json`: `assertion_counts={total:21, failed:0}`, `P1_forward=50/50`, `P1_reverse=0/20` | **MATCH** |
| 6 | Scene 2 L0 (`00:40–00:54`) | `L0 Grammar-constrained call`: **`435 exact`**, **`74 silent-wrong`** (`616 blind questions`) | *"silent wrong answers dropped from **74**..."* | Slide 1 & 6: L0 `70.6%` (`435/616`), `74` silent-wrong | `pi5_q4_v4_1_cert616_rerun.json` `cert_616_pooled.L0_raw_v4_1_gbnf`: `exact_count=435`, `exact_rate=0.7062`, `silent_wrong_w=74` | **MATCH** |
| 7 | Scene 2 L1 (`00:45–00:54`) | `L1 Conformal gate`: **`430 exact`**, **`70 silent-wrong`** | *"we added four layers, each one narrows the answer"* | Slide 2 & 6 (via `DECK_TRACEABILITY.csv`) | `pi5_q4_v4_1_cert616_rerun.json` `L1_conformal_gate`: `exact_count=430`, `silent_wrong_w=70` | **MATCH** |
| 8 | Scene 2 L2 (`00:48–00:54`) | `L2 Typed tools`: **`470 exact`**, **`30 silent-wrong`** (`Confident wrong answers fall from 70 to 30`) | *"With each layer added..."* | Slide 2 & 6: L2 typed slot checks | `pi5_q4_v4_1_cert616_rerun.json` `L2_typed_tools`: `exact_count=470`, `silent_wrong_w=30` | **MATCH** |
| 9 | Scene 2 L3 & Finale (`00:55–00:59`, `02:17`) | `L3 Calibrated router`: **`479 exact`**, **`29 silent-wrong`**, **`77.76% exact`**, **`95.29% claim-safe`**, `616 blind questions` | *"dropped from **74 to 29**. Exact right answers raise to **70%** [DRIFT] and **95%** of the answers are claim safe."* | Slide 1 & 6: `77.76%` (`479/616`), `74 -> 29`, `95.29%` claim-safety | `pi5_q4_v4_1_cert616_rerun.json` `L3_full_4layer_router`: `exact_count=479`, `exact_rate=0.7776`, `silent_wrong_w=29`, `claim_safety_rate=0.9529` | **VISUAL MATCH / SPOKEN DRIFT (V-03)** |
| 10 | Scene 3 Demo Q1 (`01:02–01:08`) | `298.4 km` (`12 Oct`, `2026-10-12`) to `384.4 km` (`7 Oct`, `2026-10-07`), `6 days`, `range_km`, `Synthetic data: figures use logged driving samples only.` | *"The model never writes a number. Code computes every figure and verifies it."* | Slide 8: exact verbatim Q1 & A1 (`298.4 km on 12 Oct to 384.4 km on 7 Oct, over 6 days`) | `results/pi5/demo_v4_1_live_smoke.json` `beats.beat1.spoken` | **MATCH** |
| 11 | Scene 3 Demo Q3 (`01:09–01:12`) | *"Hey there! The sun is really bright this morning ... Can you partially close the sunshade for me?"* -> *"This vehicle does not record that signal"* | *(visual only)* | Slide 8: exact verbatim Q3 & Abstain answer | `results/pi5/demo_v4_1_live_smoke.json` `beats.beat3` | **MATCH** |
| 12 | Scene 4 Pi 5 Hardware (`01:18–01:21`) | `Raspberry Pi 5`, `2 pinned Cortex-A76`, `cpu0 1600 MHz`, `2 GiB cap`, `NETWORK: none` | *"runs on Raspberry Pi with **2 pinned cores** and a **2 GB memory cap** and **no network at all**"* | Slide 1 & 7: `Raspberry Pi 5`, `2 pinned Cortex-A76`, `cpu0 1600 MHz`, `throttled=0x0`, `2048 MiB`, `swap 0`, `none` | `pi5_q4_v4_1_cert616_rerun.json` `hardware`: `cpu0_mhz=1600.0`, `vcgencmd_throttled="throttled=0x0"`, `cgroup_memory_max=2147483648`, `swap_max=0` | **MATCH** |
| 13 | Scene 4 Memory Cap (`01:22–01:27`) | DOM: **`582.64 MiB`** of **`2048 MiB`** cap, `swap 0`, `process VmHWM 934.61 MiB`. **3D tank label frozen at `88.61 MiB` [BUG]** | *"2 GB memory cap"* | Slide 1 & 7: `582.64 MiB` peak, `2048 MiB` cap, `swap 0`, `VmHWM 934.61 MiB` | `pi5_q4_v4_1_cert616_rerun.json` `hardware`: `cgroup_memory_peak_mib=582.64`, `llama_vmhwm_mib=934.61` | **DOM MATCH / 3D LABEL BUG (V-01)** |
| 14 | Scene 4 Latency (`01:28–01:36`) | `p50 1357.53 ms`, `p95 1778.16 ms` (`1.78 s`, 616 blind questions), routine `p50 2.69 ms`, routine `p95 1864.52 ms`, live demo fast-path `10.3 ms`, `the 2 second budget`, `Cortex-A55-class hardware: pending` | *"across **600** [DRIFT] blind questions, median around **1.3 seconds** [DRIFT] inside a 2 second budget. Full voice round trip takes about **4 seconds** [CONTRADICTION]."* | Slide 7: pooled `1357.53 ms` / `1778.16 ms`, routine `2.69 ms` / `1864.52 ms`, demo fast path `10.3 ms`, Cortex-A55 pending | `pi5_q4_v4_1_cert616_rerun.json` (`1357.53`, `1778.16`, `2.69`, `1864.52`); `demo_v4_1_live_smoke.json` (`beat1.cockpit.path_ms=10.3`) | **VISUAL MATCH / SPOKEN DRIFT (V-02, V-05)** |
| 15 | Scene 5 Cyber vs Physical (`01:37–01:45`) | `14 scenarios`: Full system **`14 of 14`**, No physics checks **`9 of 14`**, No CAN security **`6 of 14`**, Incident replay p50 **`7.4 ms`**, `Deterministic, CEL-verified`, `language model: optional` | *"14 control scenarios, full system classified all **14** correctly, without physics checks it got **9**."* | Slide 9: `14/14`, `9/14`, `6/14`, `7.4 ms` Incident replay on Pi 5 p50, deterministic CEL-verified, LLM optional | `results/pi5/milestone7_wp2/m7_concurrent_lab_pi5.json` (`14/14`, `9/14`, `6/14`); `results/pi5/milestone7_wp6/m7_wp6_acceptance_pi5_q4_0.json` (`incident_replay_ingestion.p50_ms=7.4`) | **MATCH** |
| 16 | Scene 5 AutoHack CAN IDS (`01:46–01:51`) | `LAPTOP REPLAY`: F1 **`0.9605`**, test frames **`2,711,497`**, episodes **`26 of 26`**, delay p50 **`190 ms`**, throughput **`48,226.9 fps`**, peak RSS **`426.12 MiB`**. Boundary: **`Timing-preserving CAN masquerade recall: 0%`** | *(visual only)* | Slide 9: exact same 7 figures (`0.9605`, `2,711,497`, `26/26`, `190 ms`, `48,226.9 fps`, `426.12 MiB`, masquerade `0%`) | `results/phase2/milestone6_autohack_cansec_eval.json` (`A_PerBus_Specialists`); `milestone7_wp15_can_mirgu_eval.json` (`Break_warning_masquerade_attack.log: recall=0.0`) | **MATCH (WATCH V-07)** |
| 17 | Scene 6 Real Data (`01:52–02:02`) | **CAN-MIRGU:** `13,782,543` eval frames (`10,110,000` benign), Recall 1.0 on 4 attacks, Masquerade 0%. **SOME/IP:** `83,331` headers, `100%` agreement. **TUM BMW i3:** `1.337` MAE vs `1.912` temp-only (`23` held-out trips). **Planted-Fault RCA:** `97.5%` top-1, `400` episodes (labelled synthetic). | *"A public CAN dataset with **over 8 million frames** [DRIFT] plus real **Mach-E** captures."* | Slide 5: exact same 4 blocks (`13.78M`, `83,331`, `1.337 vs 1.912 n=23`, `97.5% / 400`) | `milestone7_wp15_can_mirgu_eval.json` (`13782543`, `10110000`); `b1_someip_figshare_30970450.json` (`83331`, `1.0`); `b3_tum_i3_real_attribution.json` (`1.337`, `1.912`, `n_test=23`, `valid_trips_used=69`); `b7_rca_and_b3_analytics.json` (`0.975`, `400`) | **VISUAL MATCH / SPOKEN DRIFT (V-04)** |
| 18 | Scene 6 Limits (`02:02–02:14`) | 8 Limit Cards `01–08` + Positioning: `Advisory only (QM). No actuation authority. Engineering alignment with UN R155/R156, ISO 26262 concepts and India's DPDP Act. No certification is claimed.` + `"Every limit above is also on the final slide of the submission deck."` | *"vehicle data is synthetic, real fault coverage is small, AI has no actual [actuation] authority, we claim no certification, each limit is listed on last thing."* | Slide 10 (`Maadhav_HighestInTheRoom_KPRIET.pptx`): **all 8 Limit Cards `01–08` + exact Positioning text** | `docs/r2/known-limits.md`; `pi5_q4_v4_1_cert616_rerun.json` (`blind_cert_200.L3.silent_wrong_w=18`) | **MATCH (CLARIFY V-06 & V-08)** |
| 19 | Finale (`02:15–02:25`) | `77.76%` exact on `616` blind questions, `29` confident wrong (down from `74`), `Highest in the Room`, `KPRIET, Coimbatore · Maadhav V H (Leader), Sachin A S, Nakul T` | *"VehicleGPT is offline, grounded, and safe by design. A car can explain itself. Thank you."* | Slide 1 & 10: exact match | `pi5_q4_v4_1_cert616_rerun.json` | **MATCH** |

---

## 5. Verbatim Video Audio Transcript (`00:00–02:25`)

Transcribed directly from `submission.mp4` mono audio stream (verified on critical numeric segments):

> **00:00–00:14:** Hi, we are Team Highest in the Room from KPRIET. This is VehicleGPT. It answers questions about your own car in plain language, fully offline on the car itself.
>
> **00:15–00:26:** A modern car produces data at every layer: CAN bus, diagnostics, services, and camera feeds. Drivers can't read any of it. VehicleGPT lets them ask questions and get an answer.
>
> **00:27–00:38:** Safety comes first. AI can read the vehicle log, but it can never write it to the bus. Frames only travel one way. Zero out of 20 reverse attempts got through.
>
> **00:39–00:46:** A small model can still be confidently wrong, so we added four layers. Each one narrows the answer.
>
> **00:47–00:58:** With each layer added, silent wrong answers dropped from 74 to 29. Exact right answers raise to 70% *[visual shows 77.76%]*, and 95% of the answers are claim safe.
>
> **00:59–01:12:** The model never writes a number. Code computes every figure and verifies it. Here the number in the answer links to a tool.
>
> **01:13–01:26:** All of this runs on Raspberry Pi with two pinned cores and a 2 gigabyte memory cap and no network at all.
>
> **01:27–01:38:** It's fast, too. Across 600 *[visual shows 616]* blind questions, the median answer comes out around 1.3 seconds *[visual shows 1357.53 ms / 1.36 s]* inside a 2-second budget. The full voice round trip takes about 4 seconds *[contradicts on-screen Limit #02]*.
>
> **01:39–01:51:** It can also tell faults apart. 14 controlled scenarios — full system classified all 14 correctly; without physics checks it got 9.
>
> **01:52–02:02:** We tested it on real data too: a public CAN dataset with over 8 million frames *[visual shows CAN-MIRGU 13,782,543 eval frames]* plus real Mach-E captures.
>
> **02:03–02:15:** We are open about our limits. The vehicle data is synthetic, the real fault coverage is small, and the AI has no actual *[actuation]* authority. We claim no certification. Each limit is listed on last thing *[visual: final slide of the submission deck]*.
>
> **02:16–02:25:** VehicleGPT is offline, grounded, and safe by design. A car can explain itself. Thank you.

---

## 6. Guidance for Agent 5 (Deck Designer) & Coordinator

1. **Lock Canonical Deck:** Build and submit **`docs/teliport/round2/submission/Maadhav_HighestInTheRoom_KPRIET.pptx`** (not the older `docs/r2/VehicleGPT_TELIPORT_S4_Deck.pptx`), preserving all 8 Limit Cards `01–08` on Slide 10 so the video's `02:13` promise holds 100%.
2. **Never Copy Spoken Slips into the Deck:** Keep the deck anchored strictly to committed JSONs: **`77.76%`** (`479/616`), **`1357.53 ms`** (`1.36 s`) p50 / **`1778.16 ms`** (`1.78 s`) p95, **`582.64 MiB`** cgroup peak, **`13.78M` (`13,782,543`)** CAN-MIRGU frames, and **shipped v4.1 voice latency pending** (do NOT quote "4 seconds" or "8 million" or "70% L3").
3. **Clarify `18` vs `29` on Slide 10 Limit #06:** Update wording to explicitly state `18 confident wrong answers remain on blind_cert_200 (n=200; 29 pooled across n=616)` so judges never misread `18` vs `29` as an inconsistency.
4. **Preserve Timing-Only Masquerade Disclosure (`0%`):** When incorporating any new Round 2 swarm advances (`cansec/residual.py`, `cel/verifier.py`, `ingest/kuksa_provider.py`, `SAFETY_CASE_GSN.md`, `PRODUCTION_SDV_PARTITIONING.md`), keep the timing-only IDS `0%` masquerade boundary explicitly stated alongside any new payload-residual layer so Slides 3, 9, and 10 stay 100% consistent with the recorded video.
5. **Optional Re-Record Checklist (only if time permits):** If the presenter re-records the voiceover over a fixed `walkthrough/` build, fixing `walkthrough/src/core/kit.js` (`88.61 -> 582.64 MiB` 3D tank label) + speaking `"77.8 percent"`, `"616 blind questions"`, `"1.36 seconds median"`, `"voice latency on v4.1 is pending"`, and `"13.78 million CAN-MIRGU frames"` brings the video from ~95% parity to **100.0% verbatim parity** with zero visual or audio defects.
