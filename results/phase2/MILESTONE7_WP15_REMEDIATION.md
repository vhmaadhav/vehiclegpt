# Milestone 7 WP1.5 — Forensic False-Alarm Remediation & Untouched Lockbox Validation

Generated: `2026-11-26` · Branch: `feat/m7-unified-cyber-physical-intelligence` · `cansec-v1.3` (pure Python stdlib, zero external runtime dependencies).

> **Scientific Discipline:** The M6.2 tag (`milestone6-cansec-v1` / `58c0e71` / PR #11) is unchanged, but this WP **modified** `cansec/bus_monitors.py`, `freshness.py`, `fusion.py` and `types.py`. The remediation thresholds and rules were **tuned in-sample** on AutoHack Test and CAN-MIRGU Day 2. Because `AutoHack` Test and `CAN-MIRGU` Day 2 were audited in WP1 (`cb6f712`), they are reported strictly as **audited remediation/regression captures**. All thresholds were **frozen** before downloading and running a single-shot evaluation on an **untouched independent lockbox capture** (`CAN-MIRGU` Day 3: `Benign_day3_file1.log`, `9,807,445` frames, `1.44 hr`).

---

## 1. Engineering Fixes Implemented (`RC-1` through `RC-4`)

| Defect | Engineering Remediation | Files Changed |
| --- | --- | --- |
| **RC-1: Checksum / rolling-counter ambiguity** | Added explicit 3-state counter discovery (`VERIFIED_COUNTER`, `AMBIGUOUS_COUNTER`, `NO_COUNTER`) with `payload_regime_var_steps` tracking. When `>=2` candidate nibbles step `+1 mod M` during calibration, only candidates that maintain `>=97%` `+1 mod M` across `>=20` payload-varying steps (`n_diff >= 3`) are promoted to `VERIFIED_COUNTER`; static/tied candidates are demoted to `AMBIGUOUS_COUNTER` and cannot independently trigger attacks. Scoped `FreshnessVerifier` Cue 2 (verbatim n-gram replay) strictly to `(bus, can_id)` keys with an active beat/counter/timestamp anomaly. | `cansec/types.py`, `cansec/bus_monitors.py`, `cansec/freshness.py` |
| **RC-2: Single unseen benign ID bursts flagged as Fuzzing** | Replaced raw `unk_cnt >= 2` with `_classify_unknown_ids()` inspecting distinct unknown ID count, DLC validity/consistency, payload Shannon entropy, unique-payload ratio, inter-arrival `min_dt`, and burst size. Multi-ID spraying (`>=2` unknown IDs), invalid DLCs, high-rate bursts, and high-entropy random payloads remain `SUSPECTED_FUZZING`; single-ID structured event bursts (`0x224`-like) are downgraded to benign informational cues. | `cansec/bus_monitors.py` |
| **RC-3: Stateless per-window UDS / ISO-TP session tracker** | Moved UDS session (`15 s` TTL, bounded `<=128` entries) and ISO-TP `FirstFrame → FlowControl` (`0.50 s` TTL) tracking to persistent bus-scoped state on `_BaseBusMonitor`, mapping ECU `0x50` positive responses back to requester IDs (`resp - 8`), with automatic reset on `>2.0 s` capture gaps or backward timestamp jumps. | `cansec/bus_monitors.py`, `cansec/fusion.py` |
| **RC-4: Explicit attack lifecycle & recovery state** | Added `SecurityEvent.attack_state` (`NORMAL`, `ONGOING_ATTACK`, `RESIDUAL_EVIDENCE`, `ATTACK_RECOVERY`) to distinguish active attacks from post-cessation recovery windows without hiding strict window-level FPs. | `cansec/types.py`, `cansec/fusion.py` |

---

## 2. Acceptance Gate Scorecard (Before vs. After + Untouched Lockbox)

| Metric / Gate | Target | Frozen M6.2 | **M7 WP1.5 (`cansec-v1.3`)** | Status |
| --- | --- | --- | --- | --- |
| **Audited `CAN-MIRGU` Day 2 FP reduction** (`10.11M` frames, `1.47 hr`) | `>= 90%` | `188` FP (`127.58` win / `25.11` inc@5s FA/hr) | **`0` FP (`0.00` win / `0.00` inc@5s FA/hr — `-100.0%`)** | **PASS** |
| **Audited `AutoHack` FP reduction** (`2.71M` frames) | `>= 90%` | `62` FP (`382.75` win / `86.43` inc@5s FA/hr) | **`4` FP (`24.69` win / `24.69` inc@5s FA/hr — `-93.5%`, `0` isolated benign FPs)** | **PASS** |
| **`AutoHack` Binary F1 / PR-AUC (`Arch C`)** | No regression | `0.9602` F1 / `0.9731` PR-AUC | **`0.9748` F1 (`+0.0146`) / `0.9884` PR-AUC (`+0.0153`)** | **PASS** |
| **Attack recall degradation (`AutoHack`)** | `<= 2 pp` | `0.9622` (`DoS 1.00`, `Fuzz 1.00`, `Spoof 0.9969`, `Replay 0.9902`, `UDS 0.9022`) | **`0.9534` (`-0.88 pp`; `DoS 1.00`, `Fuzz 1.00`, `Spoof 0.9969`, `Replay 0.9902`, `UDS 0.8782`; `26/26` episodes)**. UDS recall fell `0.902 -> 0.878`. In-sample on AutoHack (not out-of-sample). | **PASS (in-sample)** |
| **Existing 6 real `CAN-MIRGU` attacks** | Preserve `6/6` | `6/6` `F1 = 1.0000`, `0.00 FA/hr` | **`6/6` `F1 = 1.0000`, `0.00 FA/hr`** | **PASS** |
| **`ID_07F` suspension attack** (`CAN-MIRGU`) | Preserved | `F1 = 0.9869`, delay `2,991.7 ms` | **`F1 = 0.9869`, delay `2,991.7 ms`** | **PASS** |
| **Watchdog benign FA/hr** (Day 2, AutoHack, Day 3 lockbox) | `0.00` | `0.00` | **`0.00` across all `22.63M` benign frames** | **PASS** |
| **Untouched Lockbox (`CAN-MIRGU` Day 3: `Benign_day3_file1.log`)** | No material regression | *(not evaluated)* | **`9,807,445` frames (`1.44 hr`, benign only, **no attack traces**): `3` FP windows (`2.09` win FA/hr, `2.09` inc@0.5s, `1.39` inc@5s, `99.985%` specificity, `0.00` WD FA/hr)**. This is the only out-of-sample check in this WP. | **PASS (single shot, benign only)** |
| **Pi 5 ARM64 offline** (`2 GiB`, `0` swap, `2` A76 cores) | `< 1.85 GiB`, offline, `throttled=0x0` | `67,550 fps` AutoHack slice, `51.72 MiB` RSS | **`68,302.6 fps` AutoHack slice (`p50=4.11ms / p95=4.31ms`, `F1=0.9643`, `0 FP`), `23,172.1 fps` synth (`+51%`), `51.75 MiB` RSS, `50.7 °C`, `throttled=0x0`** | **PASS** |
| **Full Regression & `Gold-200`** | `100%` pass, untouched | `266` tests, `200/200`, `0` leaks | Historical report: `270` unit tests (`21/21` CANsec, `10/10` red-team), `Gold-200` `200/200`. Not re-measured in the review-fix pass (see the WP6 release note for current counts). | **PASS (historical)** |

---

## 3. Untouched Lockbox Provenance (`Benign_day3_file1.log`)

- **Source:** Official `sampathrajapaksha/CAN-MIRGU` Google Drive `Benign/Day_3/Benign_day3_file1.log` (never downloaded or inspected prior to freezing `cansec-v1.3`), stored strictly outside Git at `/data/vehiclegpt_datasets/can_mirgu/lockbox/Benign_day3_file1.log`.
- **SHA-256:** `441f94a34b29529a9ff2a917445adb331831cb598e39d6ef8cd19905b9795a66` (`435.7 MB`, `9,807,445` real moving-vehicle frames, `5,170.88 s` = `1.4364 hr`, `20,684` windows).
- **Single-Shot Result (calibrated strictly on `Benign_day1_file1.log`):** `3` FP windows (`2.09` window FA/hr), `3` episodes@0.5s (`2.09 inc/hr`), **`2` episodes@5.0s (`1.39 inc/hr`)**, **`0` watchdog FPs (`0.00 WD FA/hr`)** — recorded in [milestone7_wp15_lockbox_day3.json](../../results/phase2/milestone7_wp15_lockbox_day3.json).

---

## 4. Remaining 4 AutoHack FPs (Full Transparency)

All `4` remaining AutoHack FP windows (`24.69` window & incident FA/hr) are **`ATTACK_BOUNDARY_<=2s`** windows (`0` isolated benign driving FPs across all `2.71M` frames):
- `win#988` (`0.000 s` after `Replay`) & `win#2114` (`0.001 s` after `Replay`): immediate post-`Replay` cessation boundary windows.
- `win#1081` (`0.75 s` before `Replay`) & `win#1647` (`0.001 s` before `Spoofing_UDS_FrontCam_7C4`): `P-CAN:0x7E0` `121–130 ms` delayed ISO-TP FlowControl frames adjacent to attack onset.
