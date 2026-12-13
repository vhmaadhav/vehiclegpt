# Milestone 7 WP1 — Forensic False-Alarm Investigation (`AutoHack` + `CAN-MIRGU`)

Generated: `2026-11-26` · Branch: `feat/m7-unified-cyber-physical-intelligence` (stacked on M6.2 `milestone6-cansec-v1` / `58c0e71`; the WP1 audit itself changed no detector, but later M7 WP1.5 modified `cansec/bus_monitors.py`, `freshness.py`, `fusion.py` and `types.py`).

> **Strict WP1 Audit Discipline:** **Zero detector modifications** were made. Every benign false-positive window (`62` on AutoHack + `188` on CAN-MIRGU Day 2 = **`250` total FP windows** across **`12,821,497` real CAN frames**) was replayed through the exact frozen Milestone 6.2 `MultiBusCANMonitor` via [audit_m7_false_alarms.py](../../bench/audit_m7_false_alarms.py) and attributed to its exact originating detector, bus, CAN ID, cue category, payload bytes, operating regime, and incident-level episode cluster.

---

## 1. Executive Summary: Window-Level vs. Incident-Level False Alarms

| Dataset (M6.2 detector) | Benign Frames | Duration | FP Windows | Window FA/hr | Episodes (`<=0.5 s` gap) | Incident FA/hr (`0.5 s`) | Episodes (`<=5.0 s` gap) | Incident FA/hr (`5.0 s`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AutoHack Held-Out Test** (benign windows) | `2,711,497` total (`853` benign win) | `583.15 s` (`0.162 hr`) | **62** | **382.75** | 56 | 345.71 | **14** | **86.43** |
| **`CAN-MIRGU` Benign Day 2** (`Benign_day2_file1.log`) | `10,110,000` (`21,221` benign win) | `5,305.11 s` (`1.474 hr`) | **188** | **127.58** | 75 | 50.89 | **37** | **25.11** |
| **Periodic Watchdog Only** (both datasets) | `12,821,497` | `1.636 hr` | **0** | **0.00** | 0 | 0.00 | **0** | **0.00** |

**Headline Forensic Finding:** **100% (`250/250`) of all benign false-positive windows across both independent real-vehicle datasets trace to just 4 concrete, deterministic engineering root causes** — NOT random noise or unfixable statistical overlap:

| # | Root Cause | Dataset | FP Windows | Share of Dataset FPs | Originating Detector(s) |
| --- | --- | --- | ---: | ---: | --- |
| **RC-1** | **Checksum byte (`byte[6]`) misidentified as a second rolling counter on `0x340`** during steady-state calibration (triggers counter discontinuity + unlocks Cue 2 n-gram replay when `0x340` payload becomes active on Day 2) | `CAN-MIRGU` Day 2 | **188 / 188** | **100.0%** | `freshness_verifier` (`188`), `p_can_timing_payload_monitor` (`123`) |
| **RC-2** | **Single unseen session-specific benign ID (`C-CAN:0x224`)** flagged as `SUSPECTED_FUZZING` (legitimate 40 ms 3-frame event burst absent in training drive) | `AutoHack` Test | **39 / 62** | **62.9%** | `c_can_protocol_monitor` (`39`) |
| **RC-3** | **Stateless per-window ISO-TP / UDS session tracker** forgetting `0x10 DiagnosticSessionControl` and `0x10` FirstFrames across `0.25 s` window boundaries | `AutoHack` Test | **21 / 62** | **33.9%** | `p_can_timing_payload_monitor` (`13`), `c_can_protocol_monitor` (`7`), `b_can_aperiodic_uds_monitor` (`1`) |
| **RC-4** | **Immediate post-`Replay` boundary transition windows** (`prev_attack_gap_s = 0.000–0.001 s`) | `AutoHack` Test | **2 / 62** | **3.2%** | `freshness_verifier` (`2`), `c_can_protocol_monitor` (`1`), `p_can_timing_payload_monitor` (`1`) |

---

## 2. Deep-Dive Audit A: `CAN-MIRGU` Benign Day 2 (`188` FP Windows)

### 2.1 Attribution by Verdict, Detector, Cue, and CAN ID

- **Verdict:** `SUSPECTED_REPLAY`: **`188 / 188` (`100.0%`)**
- **Detector combinations:**
  - `freshness_verifier + p_can_timing_payload_monitor`: **`123`** (`65.4%`)
  - `freshness_verifier` alone: **`65`** (`34.6%`)
  - `periodic_id_absence_watchdog`: **`0`** (`0.0%`)
- **Cue categories:**
  - `freshness_counter_discontinuity`: **`188`** (`100.0%`)
  - `freshness_verbatim_ngram`: **`188`** (`100.0%`)
  - `bus_counter_discontinuity`: **`123`** (`65.4%`)
  - `bus_payload_hamming_spike`: **`36`** (`19.1%`)
  - `bus_periodic_cadence_collision`: **`2`** (`1.1%`)
- **Affected CAN IDs:** `0x340` (`123`), `0x251` (`7`), `0x2B0` (`3`), `0x553` (`1`), `0x220` (`1`), `0x130` (`1`), `0x541` (`1`).

### 2.2 Temporal Regime & Byte-Level Root Cause Proof (`RC-1`)

- **Temporal distribution across the `5,305 s` (`1.47 hr`) Day 2 drive:**
  - `00–50%` (`0` to `2,652 s` — first **44 minutes** of driving): **`0` false alarms!**
  - `50–60%`: **`85`** FP windows · `60–70%`: **`59`** · `70–80%`: **`6`** · `80–90%`: **`8`** · `90–100%`: **`30`** (`76.6%` concentrated in `50–70%`).
- **Byte-level proof on `can0:0x340` around `win#10882` (`rel_t = 2,720.37 s`):**
  - During `Benign_day1_file1.log` calibration (`505,380` frames), `fit_bus_profile` learned **two** rolling counters on `0x340`: `counter_nibbles = [[4, "high", 16], [6, "high", 16]]`.
  - Inspecting raw Day 2 frames at `rel_t = 2,720.37 s` reveals why:
    ```text
    dt(s)    payload             byte[4]>>4 (counter)  byte[6]>>4 (checksum!)
    -0.0120  0f00000c a0 00 ce 13        10                   12
    +0.0389  0f00000c f0 00 1e 13        15                    1
    +0.0480  0f00000c 00 00 2e 13         0                    2
    +0.0589  0f00000c 10 00 3e 13         1                    3
    +0.0699  2200080c 20 00 69 13         2                    6   <-- payload activates!
    +0.0810  2200060c 30 00 77 13         3                    7
    +0.0901  2200fe0b 40 00 7e 13         4                    7   <-- checksum repeats 7!
    +0.1001  2200f70b 50 00 87 13         5                    8
    +0.1100  2200ef0b 60 00 8f 13         6                    8   <-- checksum repeats 8!
    ```
  - **Mechanism:** When `0x340`'s payload bytes `0..3` are static (`0f 00 00 0c`) for `>97%` of Day 1, the ECU's additive checksum (`byte[6]`) increases by `+0x10` every frame in lockstep with the true 4-bit rolling counter (`byte[4]` high nibble). `fit_bus_profile` therefore falsely labels `byte[6]` high nibble as a second independent counter!
  - On Day 2 (`t >= 2,720 s`), when the driving regime activates `0x340` (`22 00 xx 0c`), the **true counter (`byte[4]>>4`) increments monotonically without a single error (`0..15`)**, while the **checksum (`byte[6]>>4`) naturally tracks the changing payload** (`3→6→7→7→8→8`).
  - That single false counter triggers `counter_discontinuity` (`>= 3–7` steps/window) in `FreshnessVerifier`, which in turn **unlocks Cue 2 (`verbatim non-constant 5-frame per-ID CAN payload sequence replayed`)** from normal 4-bit counter wrap on steady peer IDs in the same `0.25 s` window — producing **all `188/188` Day 2 false positives**!

---

## 3. Deep-Dive Audit B: `AutoHack` Held-Out Test Split (`62` FP Windows)

### 3.1 Attribution by Verdict, Detector, Cue, Bus, and Regime

- **Verdicts:** `SUSPECTED_FUZZING`: **`39`** (`62.9%`), `SUSPECTED_UDS_SPOOFING`: **`21`** (`33.9%`), `SUSPECTED_REPLAY`: **`2`** (`3.2%`).
- **Detectors:** `c_can_protocol_monitor`: `47`, `p_can_timing_payload_monitor`: `14`, `freshness_verifier`: `2`, `b_can_aperiodic_uds_monitor`: `1`, `periodic_id_absence_watchdog`: **`0`**.
- **Buses:** `C-CAN`: `48`, `P-CAN`: `14`, `B-CAN`: `2`.
- **Attack-boundary proximity:** `29` windows within `<= 2.0 s` of an attack window; `33` isolated benign windows.
- **Episode clustering:** `62` FP windows cluster into `56` episodes (`<= 0.5 s` gap, `345.71 inc/hr`) and **`14` episodes (`<= 5.0 s` gap, `86.43 inc/hr`)**.

### 3.2 Exact Root Causes on AutoHack

1. **`RC-2` — Unseen Session-Specific Benign ID `C-CAN:0x224` (`39/62` = `62.9%`):**
   - `C-CAN:0x224` never appeared in the AutoHack Train split (`prof = None`), but transmitted **`324` benign frames** in the Test driving session (`dt_p50 = 0.0402 s`, `dt_min = 0.0376 s`, `dt_max = 53.19 s`, repeating identical 3-frame event bursts like `540600ab50400710` × 3 and `4c06001700210001` × 3).
   - Because `CCANMonitor` triggers `SUSPECTED_FUZZING` whenever `unk_cnt >= 2` even for a **single** stable unknown ID with valid DLC and clean 40 ms event-burst timing, `0x224` alone generated **100% (`39/39`) of AutoHack's `SUSPECTED_FUZZING` false alarms**.
2. **`RC-3` — Stateless Window-Boundary UDS Session & ISO-TP Splits (`21/62` = `33.9%`):**
   - `20/21` fire `sessionless_ReadDID(0x22)` on **already-known benign UDS IDs** (`0x7E0`: 8, `0x7C4`: 4, `0x7D2`: 3, `0x7B3`: 1, `0x7C3`: 1, `0x7D0`: 1, `0x700`: 1, `0x7B7`: 1, `0x755`: 1 — all with `benign_uds_sids = [0x10, 0x22]` in training!).
   - `1/21` (`win#1081`) fires `P-CAN:0x7E0 orphaned ISO-TP FlowControl(0x30)`.
   - **Mechanism:** `_scan_isotp_uds` initializes `session_open_ts = {}` and `last_ff_ts_by_bus = {}` as **local per-window variables**, discarding active `0x10` sessions and `0x10` FirstFrames at every `0.25 s` window boundary!
3. **`RC-4` — Post-`Replay` Boundary Transitions (`2/62` = `3.2%`):**
   - `win#988` (`prev_attack_gap_s = 0.000 s` after `Replay`) and `win#2114` (`prev_attack_gap_s = 0.001 s` after `Replay`) occur on the exact frame-boundary transition out of a `Replay` attack episode.

---

## 4. Cross-Dataset Common Causes & WP4 Optimization Hypotheses (Not Yet Implemented)

Cross-referencing both independent vehicles exposes **3 systemic design flaws** to address cleanly in **WP4** (strictly after WP2 & WP3, with full ablation and zero recall regression):

1. **Counter vs. Checksum Disambiguation (`fit_bus_profile` + `FreshnessVerifier`):**
   - **Why it broke:** A byte/nibble whose `+1 mod 16` step ratio exceeds `0.97` only because payload bytes are static during calibration is often an **ECU checksum**, not a rolling counter — especially when an ID already has a primary rolling counter or when the candidate nibble correlates linearly with another byte.
   - **WP4 hypothesis:** Require counter candidates to keep `+1 mod M` **when non-counter payload bytes change** (or prefer at most one primary counter per ID unless independent under changing payloads), and scope Cue 2 (`verbatim n-gram`) strictly to the **same** `(bus, can_id)` that exhibited a counter/timing anomaly.
   - **Projected impact:** Eliminates up to **`188/188` (`100%`)** of `CAN-MIRGU` Day 2 false alarms (`127.58 → ~0 FA/hr`).
2. **Stateful Cross-Window ISO-TP / UDS Session Tracking (`_BaseBusMonitor._scan_isotp_uds`):**
   - **Why it broke:** Resetting `session_open_ts` and `last_ff_ts_by_bus` every `0.25 s` breaks legitimate multi-second UDS `0x10 → 0x22` diagnostic sessions and `FF → FC` pairs that cross a `0.25 s` boundary.
   - **WP4 hypothesis:** Maintain bounded bus-scoped `self._uds_session_ts` (`15 s` TTL) and `self._last_isotp_ff_ts` (`0.5 s` TTL) across consecutive windows on each bus monitor.
   - **Projected impact:** Eliminates up to **`21/62` (`33.9%`)** of AutoHack false alarms while preserving `UDS_Spoofing` detection (`0.9022` recall, and likely improving precision).
3. **Single Session-Specific Unknown ID vs. Multi-ID Fuzzing Distinction:**
   - **Why it broke:** Real fuzzing attacks inject **multiple distinct unknown IDs** or erratic payloads/DLCs, whereas a single unknown ID with valid DLC and repeating structured payloads (`0x224`, 3-frame event bursts) is a **session-specific unseen benign ECU feature** (insufficient evidence for `SUSPECTED_FUZZING` — should be handled as an epistemic `UNSEEN_ID_OBSERVED` / indeterminate signal unless corroborated by multiple unknown IDs, bad DLC, or abnormal rate).
   - **WP4 hypothesis:** Separate `multi-ID / bad-DLC fuzzing` from `single-ID structured unseen feature` (conservative epistemic downgrade rather than hard `SUSPECTED_FUZZING` alert).
   - **Projected impact:** Eliminates up to **`39/62` (`62.9%`)** of AutoHack false alarms (`382.75 → ~12–25 FA/hr` combined with stateful UDS!) while preserving `1.0000` `Fuzzing` recall on both AutoHack and CAN-MIRGU.

---

## 5. Reproducibility

```bash
# Re-run exact read-only WP1 forensic audit (zero detector modifications)
python3 -u bench/audit_m7_false_alarms.py \
  --autohack-dir /data/vehiclegpt_datasets/autohack \
  --mirgu-dir /data/vehiclegpt_datasets/can_mirgu/logs \
  --out-json results/phase2/milestone7_false_alarm_forensics.json
```
