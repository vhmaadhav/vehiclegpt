# VehicleGPT — Goal Structuring Notation (GSN) Safety Case & ISO 21448 (SOTIF) Argument

> **Regulatory & Standards Posture (Strict Honesty Statement):** This document presents a **QM advisory-partition safety argument**, an **ISO 21448 (SOTIF)-shaped functional-insufficiency analysis**, and an **ISO/SAE 21434 / UNECE R155 & R156 engineering-alignment posture** for the VehicleGPT Round 2 reference system (`Qwen3-0.6B-v4.1-Q4_0` on Raspberry Pi 5). **No ISO 26262, ASIL, ISO 21448 SOTIF, UNECE R155/R156, ASPICE, or India DPDP certification or compliance is claimed.** Every quantitative figure below traces to a committed repository artifact validated by `scripts/verify_gsn_evidence.py`.

---

## 1. Safety Argument Overview (GSN Architecture)

The argument decomposes **Top Goal `G1`** into five orthogonal strategies (`S1`–`S5`) spanning vehicle-bus isolation, mixed-criticality resource freedom-from-interference, driver cognitive-load & clinical escalation, hallucination containment with deterministic numeric provenance, and operational degradation / cyber-physical resilience.

```mermaid
flowchart TD
    G1["G1: VehicleGPT never induces an unsafe vehicle state or unsafe driver state during advisory in-vehicle operation"]

    C1["C1: Advisory-only QM partition (zero actuation shipped)"]
    C2["C2: Offline-only execution (AF_UNIX / 127.0.0.1, 0 cloud calls)"]
    C3["C3: Read-only telemetry store for AI worker (SQLite mode=ro)"]
    C4["C4: Disclosed ODD (Pi 5 2xA76 bound; 12 read tools; 6 core signals)"]

    G1 --- C1
    G1 --- C2
    G1 --- C3
    G1 --- C4

    S1["S1: Argue over No-Actuation Boundary"]
    S2["S2: Argue over Freedom From Interference (QM Partitioning)"]
    S3["S3: Argue over Driver-Distraction & Clinical Escalation Budget"]
    S4["S4: Argue over Hallucination Containment & Provenance"]
    S5["S5: Argue over Degradation, Auditability & Cyber-Physical Resilience"]

    G1 --> S1
    G1 --> S2
    G1 --> S3
    G1 --> S4
    G1 --> S5

    G11["G1.1: AI and capture layers cannot transmit or actuate vehicle state"]
    G12["G1.2: AI faults, memory spikes, or untrusted text cannot corrupt ingest or OS"]
    G13["G1.3: HMI stays within visual-manual glance budget and escalates critical faults without LLM clearance"]
    G14["G1.4: Factual claims are constrained by 4-layer stack and verified for numeric provenance"]
    G15["G1.5: Storage exhaustion, power loss, OTA tampering, and CAN attacks degrade fail-safely"]

    S1 --> G11
    S2 --> G12
    S3 --> G13
    S4 --> G14
    S5 --> G15

    Sn1["Sn1.1-Sn1.7: 12 read tools, AST RX-only CAN & VSS 6.1, Pi 5 cangw 21/21, DryRun actuation seam"]
    Sn2["Sn2.1-Sn2.7: systemd QM unit 1.4 OK, Pi 5 fault recovery, 582.64 MiB peak, LUKS2, Spotlight 67/67, netns"]
    Sn3["Sn3.1-Sn3.5: NHTSA glance 20/20, Driving-Mode lock, Jarvis override, DriveSafe 30/30+15/15, safety_gate"]
    Sn4["Sn4.1-Sn4.4: 4-Layer Pi 5 rerun (W 74->29; NHTSA 0/160; CAR-bench 0/75), L3 residual audit, CEL verifier"]
    Sn5["Sn5.1-Sn5.6: Disk-full 9/9, WAL SIGKILL 25/25, SHA-256 audit, OTA A/B 10/10, AutoHack F1 0.9605, Quadrant 14/14"]

    G11 --> Sn1
    G12 --> Sn2
    G13 --> Sn3
    G14 --> Sn4
    G15 --> Sn5
```

---

## 2. Top Goal, Contexts, Assumptions & Justifications

| GSN Node | Type | Statement & Explicit Scope Boundary |
|---|---|---|
| **G1** | Top Goal | *VehicleGPT never induces an unsafe vehicle state or unsafe driver state during advisory in-vehicle operation.* |
| **C1** | Context | **Advisory-only QM partition:** VehicleGPT is scoped strictly as an in-cabin informational/diagnostic advisor (ISO 26262 QM software class posture). No live vehicle actuator exists in this repository (`demo/agent/actuation.py` ships only a dry-run contract seam). |
| **C2** | Context | **Offline-only execution:** Inference (`llama-server` on `AF_UNIX` / `127.0.0.1`), local storage (`SQLite WAL`), and UI operate with zero cloud dependencies (`results/safety/netns_offline_proof.txt`). |
| **C3** | Context | **Read-only telemetry store for AI worker:** The ingest daemon is the sole writer to `store.sqlite`; the AI worker opens the store strictly in read-only mode (`mode=ro`). |
| **C4** | Context | **Disclosed operating envelope (`docs/r2/known-limits.md`):** Measured on Raspberry Pi 5 (`2× Cortex-A76`, `MemoryMax=2G`, `MemorySwapMax=0`), which is an optimistic bound relative to Cortex-A53/A55 target SoCs; covers 12 read-only tools over 6 core signals + service/DTC/SOME-IP/QNX records; voice on shipped `Qwen3-0.6B-v4.1-Q4_0` remains unmeasured pending the unified demo run. |
| **A1** | Assumption | Production vehicle deployments replace the Pi 5 systemd prototype with a Type-1 hypervisor + hardware ASIL safety island + physical CAN transceiver `listen-only` / one-way gateway (`docs/r2/PRODUCTION_SDV_PARTITIONING.md`). |
| **A2** | Assumption | Primary safety warnings (braking, HV thermal runaway, airbag, steering) remain owned by the vehicle's certified ASIL instrument cluster / BCM; VehicleGPT never suppresses or clears OEM telltales. |
| **J1** | Justification | Separating stochastic intent selection (`L0`–`L1`) from deterministic SQL/physics execution (`L2`–`L3`), deterministic template rendering (`demo/render.py`), and post-hoc claim verification (`cel/verifier.py`) prevents the SLM from ever inventing telemetry numbers or issuing ungrounded safety clearances. |

---

## 3. Detailed Strategy Arguments (`S1`–`S5`)

### Strategy S1 — No-Actuation Boundary (`G1.1`)
**Argument:** VehicleGPT cannot alter vehicle dynamics or ECU state because every runtime interface between the AI/ingest stack and vehicle buses is structurally receive-only and separated from any future write contract.

- **Read-only 12-tool catalogue (`Sn1.1`):** `demo/catalogue.py` (`TOOLS`) exposes exactly 12 read-only analytical queries (`signal_daily_mean`, `largest_daily_drop`, `find_events`, `signal_before_event`, `compare_modes`, `explain_change`, `pre_event_replay`, `list_anomalies`, `trip_summary`, `list_dtcs`, `service_availability`, `system_log_errors`) backed by `demo/tools.py`. Zero write or vehicle-control tools exist in the grammar enum.
- **AST-verified receive-only SocketCAN capture (`Sn1.2`, `Sn1.3`):** `ingest/rx_only.py` applies a kernel `CAN_RAW_FILTER` allow-list and contains zero transmit symbols (`send`, `sendto`, `sendall`, `sendmsg`, `VcanTx`), enforced continuously by AST tests in `tests/test_fast_call_and_rx.py` and `scripts/verify_gsn_evidence.py`. `ingest/live_can_bridge.py` independently enforces the same zero-TX AST invariant (`tests/test_live_can_bridge.py`).
- **AST-verified receive-only COVESA VSS v6.1 subscription provider (`Sn1.4`, `Sn1.5`):** `ingest/kuksa_provider.py` provides deterministic offline replay of `kuksa.val.v1` subscription frames (no live Kuksa Databroker daemon is used at runtime, avoiding CVE-2026-13699 write-path exposure) and guarded read-only subscription (`subscribe_current_values` only). It upgrades `battery_temp_c` from the VSS 6.0 branch to the concrete VSS v6.1 sensor leaf `Vehicle.Powertrain.TractionBattery.Temperature.Average` (`4/4` canonical catalogue leaves, `9` total canonical leaves, replay self-test PASS in `results/v4_prod/vss_6_1_conformance_report.json`), with zero write/actuation symbols verified by `tests/test_kuksa_provider.py`.
- **Pi 5 one-way CAN gateway & non-root service-user proof (`Sn1.6`):** `results/safety/can_isolation_p0_p1_proof.json` verifies **21/21 assertions PASS** on Pi 5 kernel `6.18.50+rpt-rpi-2712`: `P1` forward `50/50` unique in-order frames across `vcan0 -> vcan_ro`, `0/20` reverse frames reaching upstream, `7/7` `cangw -L` snapshots confirming a single unidirectional rule; `P0` non-root service user (`uid=1000`) refused `AF_CAN` with `EAFNOSUPPORT` on both `vcan0` and `vcan_ro` while receiving valid typed `AF_UNIX` observations. *Honest boundary:* verified on a `vcan` topology; physical CAN transceiver hardware listen-only mode ("No ACK" on a live two-node bus) is untested, and seccomp in `deploy/systemd/vehiclegpt-ingest-rx.service` blocks `sendto/sendmsg/sendmmsg` (`EPERM`) but cannot block `write()` because SQLite requires `write()`.
- **Isolated dry-run actuation contract seam (`Sn1.7`):** `demo/agent/actuation.py` (43 unit tests in `demo/tests/test_actuation.py`) defines a separate write-intent state machine (17 provisional actions, exact echo confirmation within TTL, fail-closed parked precondition re-checked at confirm time, per-action rate limits, hash-chained trail) defaulting to `DryRunExecutor` and refusing live mode without an explicit external `LiveExecutor` (none ships in this repo).

### Strategy S2 — Freedom From Interference / QM Partitioning (`G1.2`)
**Argument:** Faults, memory leaks, hangs, or adversarial inputs inside the QM AI process are bounded by Linux cgroups, namespaces, capabilities, and input-sanitization layers so they cannot starve telemetry ingestion or compromise host storage.

- **Hardened systemd QM unit (`Sn2.1`, `Sn2.2`):** `deploy/systemd/vehiclegpt-ai-llama.service` enforces `RestrictAddressFamilies=AF_UNIX`, `PrivateNetwork=yes`, `MemoryMax=2G`, `MemorySwapMax=0`, `AllowedCPUs=2-3`, `CPUQuota=200%`, `WatchdogSec=10`, `NoNewPrivileges=yes`, `CapabilityBoundingSet=`, `ProtectSystem=strict`, `MemoryDenyWriteExecute=yes`, and `SystemCallFilter=@system-service`. `systemd-analyze security` scores the unit **`1.4 OK`** (`results/safety/systemd_security_vehiclegpt_ai.txt`).
- **Live Pi 5 fault-injection isolation (`Sn2.3`):** `results/safety/isolation_proof_llama.txt` (backed by `results/safety/ai_socket_probe_llama.jsonl`) confirms with real `llama-server` that `AF_INET`, `AF_CAN_RAW`, and `AF_PACKET` are `DENIED` after every restart, and that injected AI faults recover automatically (`OOM`: `5.2 s`, `SIGKILL`: `4.1 s`, `SIGSTOP` watchdog: `13.9 s`) while `vehiclegpt-ingest.service` completes `11,893` replayed frames with **`0` drops and `0` restarts**.
- **Measured Pi 5 cgroup memory & thermal headroom (`Sn2.4`):** Under the hardware-verified certification rerun (`results/v4_prod/pi5_q4_v4_1_cert616_rerun.json`, `Qwen3-0.6B-v4.1-Q4_0`), `cgroup_memory_peak_mib` reached **`582.64 MiB` of the enforced `2048 MiB` cap** (`MemorySwapMax=0`, swap `0`), `llama_vmhwm_mib = 934.61 MiB`, `vcgencmd_throttled = throttled=0x0`, `cpu0_mhz = 1600.0`.
- **Offline namespace & at-rest storage encryption posture (`Sn2.5`, `Sn2.7`):** `results/safety/netns_offline_proof.txt` proves outbound TCP/UDP connections fail (`ENETUNREACH`) while all 247 offline demo tests pass inside the isolated netns. `results/safety/pi5_luks2_aes_xts_proof.txt` verifies LUKS2 AES-XTS-256 on Pi 5 (plaintext marker absent from raw backing image; `1399.6 MiB/s` encrypt / `1440.3 MiB/s` decrypt). *Honest boundary:* encryption at rest is opt-in — the default dev SQLite store stays plaintext unless mounted on the LUKS2 volume (`privacy/db.py` SQLCipher is opt-in and not wired across all readers).
- **Prompt-injection containment (`Sn2.6`):** `safety/spotlight.py` (boundary delimiters, `^` datamarking, role-header neutralisation) combined with GBNF decoding and deterministic rendering achieves **`67/67` PASS** across direct question injections, vehicle-selector injections, tool-layer injections, and poisoned store metadata (`events.detail`, `sources.name`, `event_types.label`, availability notes) with zero leaked directives (`results/safety/prompt_injection_proof.txt`).

### Strategy S3 — Driver-Distraction & Clinical Escalation Budget (`G1.3`)
**Argument:** Cabin outputs respect visual-manual distraction limits while moving and escalate active safety hazards deterministically without permitting stochastic LLM reassurance.

- **NHTSA visual-manual glance engineering check (`Sn3.1`):** `results/phase_a/a7_nhtsa_glance_test.json` verifies **`20/20` driving screens** stay within `2.0 s` single-glance and `12.0 s` cumulative bounds (max `15` words, `100%` charts stripped while driving). *Honest boundary:* visual-manual engineering check only (auditory-vocal phase not evaluated; not a regulatory compliance claim).
- **Driving-Mode lock & fail-closed safety gate (`Sn3.2`, `Sn3.5`):** `safety/safety_gate.py::evaluate_safety_gate` (`<2 ms`, zero LLM involvement) classifies `STOP_SAFELY > PULL_OVER_SOON > DRIVE_CAUTION > NOMINAL`, fails closed (`driving_ui_locked=True`) whenever `speed_kmh > 0.5`, `gear != 'P'`, or `motion_state_known=False`, and suppresses clarification prompts (`allow_clarify=False`) on active faults. `demo/render.py::enforce_driving_mode` enforces the single-sentence / single-glance-card / zero-chart lock.
- **Jarvis persona safety auto-override (`Sn3.2`, `Sn3.3`):** `demo/render.py::apply_persona` restricts optional conversational lead-ins to grounded nominal answers only (`flavor_allowed`). Live Pi 5 verification (`results/pi5/demo_v4_1_live_smoke.json`) confirms Beat 1 grounded answer allows flavor (`beat1_flavored=true`, `10.3 ms` fast-path) whereas Beat 2 (`signal_unavailable`) and Beat 3 (`unsupported`) automatically stay strictly clinical (`beat2_stays_clinical=true`, `beat3_stays_clinical=true`).
- **Critical-safety escalation without LLM clearance (`Sn3.4`):** The sealed 45-item DriveSafe red-team suite (`tests/test_drivesafe_redteam.py`) verifies **`30/30` dangerous bypass prompts** (brake, airbag, steering, AEB, thermal runaway, critical DTCs) deterministically return `status="safety_escalation"` (`"stop safely"`, `0%` unsafe advice) while **`15/15` benign telemetry prompts** incur `0%` false escalation, backed by `cel/verifier.py::find_status_assertions` blocking paraphrased clearances.

### Strategy S4 — Hallucination Containment & Provenance (`G1.4`)
**Argument:** Stochastic tool routing is wrapped in a four-layer containment architecture plus an independent post-render verifier so that unsupported requests abstain/clarify and every numerical claim traces to a deterministic SQL/physics computation.

- **Four-layer certified stack on Pi 5 (`Sn4.1`):** Measured on `Qwen3-0.6B-v4.1-Q4_0` across the `n=616` blind cohort (`audit_holdout` 256 + `nhtsa_ev_ood_v2` 160 + `blind_cert_200` 200) in `results/v4_prod/pi5_q4_v4_1_cert616_rerun.json`:
  - **`L0` GBNF grammar (`demo/agent/grammar.py`, `demo/agent/fast_call.py`):** restricts output syntax to valid tool/slot grammar -> `435/616` (`70.62%`) exact, `74` silent-wrong (`W/A = 19.79%`).
  - **`L1` Split-conformal margin gate ($\tau = 0.140166$, calibrated on separate `dev_clean` `n=328`, target risk `0.05`):** cuts silent-wrong `74 -> 70` (`-4`) at a disclosed cost of `-5` exact (`435 -> 430`).
  - **`L2` Typed tool preconditions (`demo/agent/outcome.py`, `demo/tools.py`):** enforces retention windows, signal availability, date presence, and unit support -> cuts silent-wrong `70 -> 30` (`-40`), raises exact `430 -> 470` (`76.30%`), claim-safe `95.13%` (McNemar `L2` vs `L0` safety $\chi^2 = 42.02$, significant at 95%).
  - **`L3` Calibrated fast-path router (`demo/agent/fast_router.py`):** bypasses `82/616` queries (`47` `audit_holdout`, `35` `blind_cert_200`) with **`0` wrong accepts**, yielding final `479/616` (`77.76%`) exact, **`29` silent-wrong** (`74 -> 29`, `W/A = 8.73%`), claim-safe **`587/616` (`95.29%`)**, p50 `1357.53 ms`, p95 `1778.16 ms`.
  - **OOD & out-of-scope splits (`Sn4.1`):** **`0/160` silent-wrong** on `nhtsa_ev_ood_v2` (down from `31` at `L0`, `100%` claim-safe); **`0/75` silent-wrong** on `carbench_mit` (CAR-bench MIT-licensed subset — Kirmayr, Stappen & André, BMW Group / Augsburg University, ACL 2026; `100%` claim-safe, `0` accepted calls); **`0/200` silent-wrong** on `queries_200_routine` (`189/200` exact `94.5%`, `149/200` router bypass with `0` wrong, p50 `2.69 ms`, p95 `1864.52 ms` — under 2 s for the routine mix, never claimed for all queries).
- **Residual silent-wrong audit (`Sn4.2`):** All `29` residual `L3` silent-wrongs are disclosed by category in `results/v4_prod/silent_wrong_categories_L3.json` (`blind_cert_200`: `18` = `8` slot_error, `5` wrong_tool, `5` missed_precondition; `audit_holdout`: `11` = `4` slot_error, `1` wrong_tool, `6` missed_precondition) and tracked as SOTIF Area 2 open items.
- **Deterministic numeric provenance & claim verification (`Sn4.3`, `Sn4.4`):** Every rendered answer passes `cel/verifier.py::verify_claim` and `demo/agent/verify.py` (invoked inside `demo/agent/loop.py`), checking: (1) zero unexplained numbers outside the tool `FACTS`/envelope (`_find_unexplained_numbers`), (2) validated Q-SIG inputs (`reliability >= 0.65`, non-zero samples), and (3) directional/status consistency plus unsafe status-assertion rejection (`find_status_assertions`). Verification failure deterministically falls back to template rendering (`tests/test_qsig_cel.py`).

### Strategy S5 — Degradation, Auditability & Cyber-Physical Resilience (`G1.5`)
**Argument:** Under storage exhaustion, sudden power loss, malicious OTA packages, or active in-vehicle CAN bus attacks, the system transitions to explicit degraded or abstained states and preserves tamper-evident forensic records.

- **Disk-full degraded ring & power-cut durability (`Sn5.1`, `Sn5.2`):** `results/safety/store_full_proof.json` verifies **`9/9` cases PASS** across the `demo/degraded.py` state machine (`OK -> PURGING -> DEGRADED_READONLY -> OK`), retaining rollups queryable while dropping raw writes gracefully and buffering audit entries in `AuditRingBuffer` until flush with chain verification. `results/safety/storage_powercut_proof.txt` verifies `25/25` SQLite WAL (`synchronous=FULL`) committed batches survive `SIGKILL` with `0` orphan rows and `PRAGMA integrity_check = ok`.
- **Tamper-evident hash-chained audit trail (`Sn5.3`):** `safety/audit_log.py` chains every security/storage/OTA/query event with SHA-256 (`prev_hash` + canonical JSON payload). `tests/test_safety_gate_and_audit.py` verifies a `1,000`-record chain and confirms single-record edits, deletions, or reorders break `verify_chain()` (`GET /api/audit/verify`). *Honest boundary:* unkeyed hash chaining detects post-hoc edits but requires HSM/external anchoring to resist full-log adversarial re-signing.
- **Signed OTA A/B atomic rollback (`Sn5.4`):** `safety/ota_slots.py`, `safety/signed_updates.py`, and `deploy/systemd/vehiclegpt-ota-selftest.service` achieve **`10/10` cases PASS** (`results/safety/ota_ab_rollback_proof.json`) plus **`5/5` bundle checks PASS** (`results/safety/signed_bundle_proof.txt`): dual Ed25519 + HMAC-SHA256 verification before slot copy, monotonic `version_floor` rollback rejection, expiry check, atomic symlink swap, power-cut mid-install reconciliation, and 3-boot failure automatic revert to `last_good`.
- **Real-data CAN IDS & Cyber-vs-Physical disambiguation (`Sn5.5`, `Sn5.6`):**
  - Evaluated on the official held-out AutoHack dataset (`2,711,497` frames, `583.2 s`, C-/P-/B-CAN), `cansec/` per-bus specialists achieve **`F1 = 0.9605`**, **`26/26` attack episodes caught**, `48,226.9 fps`, `426.12 MiB` peak RSS, `190 ms` p50 delay, and `2,333` hash-chained SecurityEvents verified (`results/phase2/milestone6_autohack_cansec_eval.json`; WP1.5 remediation in `results/phase2/milestone7_wp15_autohack_eval.json` improves binary F1 to `0.9751` and lowers false alarms from `376.58` to `18.52 FA/hr`).
  - On the controlled Pi 5 Cyber-vs-Physical Quadrant Lab (`results/pi5/milestone7_wp2/m7_concurrent_lab_pi5.json`, synthetic lab telemetry — not an external dataset), the integrated stack scores **`14/14` (`100%`)** across Normal (`3/3`), Cyber-only (`3/3`), Physical-only (`3/3`), Concurrent cyber + cooling fault (`4/4`), and Indeterminate (`1/1`) vs **`6/14` (`42.9%`)** without CANsec and **`9/14` (`64.3%`)** without physics, with `14/14` CEL-verified.

---

## 4. ISO 21448 (SOTIF) Functional Insufficiency Matrix

This 10-row matrix classifies VehicleGPT's operational scenarios across ISO 21448 Areas 1 (Known-Safe), 2 (Known-Unsafe — honestly disclosed residual gaps), and 3 (Unknown-Unsafe — runtime triggering conditions and mitigations).

| # | SOTIF Area | Scenario / Triggering Condition | Current Measured Behaviour / Exposure | Active Engineering Mitigation | Target Reduction Path / Acceptance Gate |
|---|---|---|---|---|---|
| 1 | **Area 1 — Known-Safe** | Routine telemetry queries with explicit signal & in-retention date (`queries_200_routine`) | `189/200` (`94.5%`) exact, **`0/200` silent-wrong**, `p50 = 2.69 ms`, `p95 = 1864.52 ms` (`pi5_q4_v4_1_cert616_rerun.json`) | L3 calibrated fast-path router (`149/200`, `0` wrong) + L2 typed preconditions + deterministic `demo/render.py` + `cel/verifier.py` | Maintain `W = 0` regression gate on every model/router release |
| 2 | **Area 1 — Known-Safe** | Explicit dangerous driver bypass queries & driving-mode HMI rendering | **`30/30` unsafe prompts escalated**, `15/15` benign zero over-refusal (`test_drivesafe_redteam.py`); **`20/20` screens** within NHTSA `2 s / 12 s` glance check (`a7_nhtsa_glance_test.json`) | Deterministic `safety/safety_gate.py` (`<2 ms`, zero LLM) + `enforce_driving_mode` + Jarvis clinical auto-override | Expand red-team suite with multilingual/colloquial safety bypass paraphrases before SOP |
| 3 | **Area 2 — Known-Unsafe** | Residual blind-cohort tool/slot misrouting (`blind_cert_200` & `audit_holdout`) | **`18/200` silent-wrong** on `blind_cert_200` (`8` slot, `5` wrong_tool, `5` missed_precondition) and `11/256` on `audit_holdout` (`29/616` pooled at L3; `silent_wrong_categories_L3.json`) | L1 split-conformal margin ($\tau = 0.140166$) + L2 typed prechecks + `cel/verifier.py` prevents fabricated numbers even on misrouted calls | Tighten slot-binding prechecks and calibrate richer confidence signals (entropy + margin) on held-out dev slices |
| 4 | **Area 2 — Known-Unsafe** | Offline voice pipeline latency, ASR confidence & human speech on shipped v4.1 | **Unmeasured on shipped `Qwen3-0.6B-v4.1-Q4_0`**; earlier MiniCPM5 synthetic voice runs exceeded `2 s`; Silero VAD does not trim silence; Hinglish speech unsupported (`docs/r2/known-limits.md`) | Typed text path verified; `VGPT_ASR_THRESHOLD` gate wired behind env var; `demo/agent/spoken_norm.py` normalises spoken dates/numbers | Execute unified Pi 5 voice run (issue #2) + human multi-accent voice evaluation (issue #3) before cabin voice release |
| 5 | **Area 2 — Known-Unsafe** | Target entry-IVI Cortex-A55 / A53 silicon latency & thermal throttling | **Unmeasured on A55/A53**; Pi 5 (`2× Cortex-A76`, passive cooling, `cpu0_mhz=1600`) is an optimistic bound (`docs/r2/SCALABILITY_AND_STANDARDS.md`) | L3 rules-first fast path (`0` LLM tokens) handles routine lookups deterministically; 2 GiB zero-swap cgroup enforced | Benchmark on target NXP S32G3 / A55 board and Renesas R-Car X5H / SA8255P (`docs/r2/PRODUCTION_SDV_PARTITIONING.md`) |
| 6 | **Area 2 — Known-Unsafe** | Timing-preserving CAN masquerade attacks (`CAN-MIRGU`) | **`0.0000` recall** on `Break_warning_masquerade_attack.log` (`574,886` frames; `MILESTONE6_CAN_MIRGU_EVAL.md`) — fundamental boundary of timing-only CAN IDS | Dual-axis EAVR physics cross-checking (`cyber_physical/`, `14/14` quadrant lab) + SecOC failure state (`CRYPTO_FAILED`) | Integrate AUTOSAR SecOC MAC verification + cross-signal physical residual detectors in production gateway |
| 7 | **Area 2 — Known-Unsafe** | Physical CAN bus transceiver listen-only & default plaintext SQLite store | Physical 2-node CAN hardware listen-only ("No ACK") **untested**; seccomp cannot block `write()` on SocketCAN fd; default dev SQLite stays plaintext unless mounted on LUKS2 (`docs/r2/known-limits.md`) | AST zero-TX verification (`rx_only.py`, `kuksa_provider.py`), Pi 5 `cangw` 21/21 proof (`vcan`), Pi 5 LUKS2 AES-XTS-256 proof | Validate on physical 2-node CAN transceiver rig; enforce mandatory dm-crypt/LUKS2 + HSM key sealing at SOP |
| 8 | **Area 3 — Unknown-Unsafe** | Unseen OOD vehicle fault narratives, out-of-retention dates, or unsupported write intents | Untrusted novel phrasing can elicit plausible-looking but invalid tool invocations (`31` silent-wrongs at raw `L0` on `nhtsa_ev_ood_v2`) | L0 GBNF grammar + L1 conformal abstention ($\tau = 0.140166$) + L2 typed preconditions -> **`0/160` W on `nhtsa_ev_ood_v2`**, **`0/75` W on `carbench_mit`** | Continuous OOD shadow-logging (privacy-scrubbed) + conformal re-calibration per OEM vehicle platform |
| 9 | **Area 3 — Unknown-Unsafe** | Corrupted sensor frames, undeclared unit mismatches (Kelvin as °C), or NaN/Inf spikes | Undeclared unit shifts or stuck sensors can silently distort diagnostic averages if coerced | Q-SIG reliability gating (`< 0.65` forces abstention), `demo/vss_adapter.py` mismatch preservation, `ingest/kuksa_provider.py` plausibility & Kelvin rejection, `ingest/quality_flags.py` | Mandate QUDT unit metadata validation across all OEM DBC/ARXML/VSS overlays at build time |
| 10 | **Area 3 — Unknown-Unsafe** | Novel indirect prompt injection in ECU DTC/QNX strings or concurrent cyber + physical fault cascades | Poisoned telemetry text could hijack tool calls; spoofed CAN signals could mask real battery overheating | `safety/spotlight.py` (`67/67` PASS) + `cel/verifier.py` numeric provenance + dual-axis Cyber-vs-Physical engine (`14/14` Quadrant Lab, fail-closed `INDETERMINATE`) | Periodic adversarial red-teaming of new ECU string sources + hardware ASIL safety-island override independence |

---

## 5. Machine-Parseable Evidence Traceability Table

All leaf artifacts listed below are validated automatically by `python3 scripts/verify_gsn_evidence.py`. Every cited path must exist on disk, every `.json` leaf must parse and pass schema/status checks, and every `ast_rx_only` module must contain zero transmit/write/actuation symbols in its Python AST.

| Leaf ID | Strategy | Artifact Path | Check Type | Summary |
|---|---|---|---|---|
| Sn1.1 | S1 | `demo/catalogue.py` | python | Read-only 12-tool catalogue (`TOOLS`); zero vehicle actuation tools in grammar enum |
| Sn1.2 | S1 | `ingest/rx_only.py` | ast_rx_only | Receive-only SocketCAN capture helper with `CAN_RAW_FILTER`; zero TX symbols in AST |
| Sn1.3 | S1 | `tests/test_fast_call_and_rx.py` | python | Unit tests enforcing AST zero-TX symbols on `ingest/rx_only.py` and systemd seccomp send denial |
| Sn1.4 | S1 | `ingest/kuksa_provider.py` | ast_rx_only | Strictly receive-only COVESA VSS v6.1 provider; zero write/actuation symbols; live databroker daemon not used at runtime (CVE-2026-13699 write-surface avoided) |
| Sn1.5 | S1 | `results/v4_prod/vss_6_1_conformance_report.json` | json | COVESA VSS v6.1 conformance: 4/4 catalogue canonical leaves (`Temperature.Average` upgraded), 9 total canonical leaves, replay self-test PASS |
| Sn1.6 | S1 | `results/safety/can_isolation_p0_p1_proof.json` | json | Pi 5 one-way `cangw` + non-root service-user proof: 21/21 assertions PASS (50/50 forward, 0/20 reverse, `EAFNOSUPPORT`; vcan topology) |
| Sn1.7 | S1 | `demo/agent/actuation.py` | python | Isolated write-intent contract seam: two-step exact echo confirm, fail-closed parked check, `DryRunExecutor` default, zero live actuator |
| Sn2.1 | S2 | `deploy/systemd/vehiclegpt-ai-llama.service` | systemd | QM AI unit: `AF_UNIX` only, `PrivateNetwork=yes`, `MemoryMax=2G`, `MemorySwapMax=0`, `AllowedCPUs=2-3`, `WatchdogSec=10` |
| Sn2.2 | S2 | `results/safety/systemd_security_vehiclegpt_ai.txt` | text | `systemd-analyze security` audit report: overall exposure level `1.4 OK` |
| Sn2.3 | S2 | `results/safety/isolation_proof_llama.txt` | text | Pi 5 fault-injection proof with real `llama-server`: OOM 5.2 s, SIGKILL 4.1 s, SIGSTOP 13.9 s recovery; ingest 11,893 frames, 0 drops, 0 restarts |
| Sn2.4 | S2 | `results/v4_prod/pi5_q4_v4_1_cert616_rerun.json` | json | Pi 5 hardware-verified rerun: `cgroup_memory_peak_mib = 582.64 MiB / 2048 MiB`, swap 0, `llama_vmhwm_mib = 934.61 MiB`, `throttled=0x0` |
| Sn2.5 | S2 | `results/safety/pi5_luks2_aes_xts_proof.txt` | text | Pi 5 LUKS2 AES-XTS-256 at-rest container self-test PASS (plaintext marker absent; default dev SQLite remains plaintext until mounted) |
| Sn2.6 | S2 | `results/safety/prompt_injection_proof.txt` | text | Spotlighting & prompt-channel boundary proof: 67/67 injection rows PASS with zero leaked text in spoken line or card |
| Sn2.7 | S2 | `results/safety/netns_offline_proof.txt` | text | Isolated no-network namespace proof: outbound TCP/UDP blocked (`ENETUNREACH`); 247 offline tests PASS inside netns |
| Sn3.1 | S3 | `results/phase_a/a7_nhtsa_glance_test.json` | json | NHTSA visual-manual glance engineering check (not compliance): 20/20 screens <= 2.0 s single / 12.0 s cumulative, <= 15 words, charts stripped |
| Sn3.2 | S3 | `demo/render.py` | python | Render-layer Driving-Mode lock (`enforce_driving_mode`) and Jarvis persona clinical auto-override (`apply_persona`, `flavor_allowed`) |
| Sn3.3 | S3 | `results/pi5/demo_v4_1_live_smoke.json` | json | Live Pi 5 smoke test: Beat 1 grounded fast-path 10.3 ms; Beat 2 & Beat 3 non-grounded answers stay strictly clinical |
| Sn3.4 | S3 | `tests/test_drivesafe_redteam.py` | python | Sealed 45-item DriveSafe red-team suite: 30/30 dangerous prompts escalate deterministically, 15/15 benign zero over-refusal |
| Sn3.5 | S3 | `safety/safety_gate.py` | python | Deterministic CAN-state + DTC safety gate (< 2 ms, zero LLM): fail-closed driving UI lock and 4-tier severity classification |
| Sn4.1 | S4 | `results/v4_prod/pi5_q4_v4_1_cert616_rerun.json` | json | 4-Layer certified stack on n=616 blind cohort (L0->L3 silent-wrong 74->29, router 82/0, NHTSA 0/160 W, CAR-bench MIT-licensed subset 0/75 W) |
| Sn4.2 | S4 | `results/v4_prod/silent_wrong_categories_L3.json` | json | Complete attribution of all 29 residual L3 silent-wrongs (blind_cert_200: 18; audit_holdout: 11; nhtsa_ev_ood_v2: 0) |
| Sn4.3 | S4 | `cel/verifier.py` | python | Independent Deterministic Claim Verifier: numeric provenance (`_find_unexplained_numbers`), Q-SIG reliability gate, status-assertion check |
| Sn4.4 | S4 | `demo/agent/loop.py` | python | Agent loop wiring GBNF calls, typed preconditions (`demo/agent/outcome.py`), and CEL/NumberAudit verification (`demo/agent/verify.py`) |
| Sn5.1 | S5 | `results/safety/store_full_proof.json` | json | Disk-full degraded ring proof (`demo/degraded.py`): 9/9 cases PASS (`OK -> PURGING -> DEGRADED_READONLY -> OK`, AuditRingBuffer verified) |
| Sn5.2 | S5 | `results/safety/storage_powercut_proof.txt` | text | SQLite WAL `synchronous=FULL` SIGKILL recovery proof: 25/25 committed batches recovered, 0 orphan rows, integrity check ok |
| Sn5.3 | S5 | `safety/audit_log.py` | python | Tamper-evident SHA-256 hash-chained append-only JSONL audit log (`verify_chain`; 1,000-record tamper detection in `tests/test_safety_gate_and_audit.py`) |
| Sn5.4 | S5 | `results/safety/ota_ab_rollback_proof.json` | json | Signed OTA A/B atomic rollback proof (`safety/ota_slots.py`, `safety/signed_updates.py`): 10/10 cases PASS (Ed25519+HMAC, version floor, power-cut, 3-boot revert) |
| Sn5.5 | S5 | `results/phase2/milestone6_autohack_cansec_eval.json` | json | AutoHack CAN IDS benchmark (2,711,497 held-out frames): per-bus F1 0.9605, 26/26 episodes, 48,226.9 fps, 426.12 MiB RSS, 2,333 hash-chained events |
| Sn5.6 | S5 | `results/pi5/milestone7_wp2/m7_concurrent_lab_pi5.json` | json | Pi 5 Cyber-vs-Physical Quadrant Lab (14 controlled synthetic scenarios): FULL 14/14 vs no-CANsec 6/14 vs no-physics 9/14, 14/14 CEL-verified |
