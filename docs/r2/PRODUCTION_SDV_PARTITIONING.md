# VehicleGPT — Production SDV Hardware Partitioning & Tata Elxsi Ecosystem Integration Spec

> **Engineering & Measurement Honesty Statement:** All Raspberry Pi 5 figures in this specification are **measured on hardware** (`results/v4_prod/pi5_q4_v4_1_cert616_rerun.json`, `results/safety/isolation_proof_llama.txt`, `results/safety/can_isolation_p0_p1_proof.json`). All Renesas R-Car X5H, Qualcomm SA8255P, and NXP S32G3 throughput, memory, and latency figures are **architecture projections, unmeasured on target silicon**. This document defines an **engineering-alignment architecture and QM advisory partition posture**; **no ISO 26262, ASIL, ISO 21448, UNECE R155/R156, AUTOSAR, ASPICE, or India DPDP certification or compliance is claimed.**

---

## 1. Mixed-Criticality Partitioning Architecture (Prototype -> Production SDV)

VehicleGPT is architected as a strictly **advisory QM software workload** that never owns vehicle motion control, braking, HV contactor control, or primary telltale rendering. In production SDV E/E architectures (zonal or centralized cockpit HPC), the Raspberry Pi 5 `systemd` + `netns` + `cangw` prototype maps 1:1 onto a **Type-1 hypervisor + hardware ASIL safety-island split**.

```mermaid
flowchart TB
    subgraph SILAND["Hardware Safety Island (ASIL-D / ASIL-B Lockstep MCU — AUTOSAR Classic / SafeRTOS)"]
        CANHW["Physical CAN-FD / Ethernet Gateway (HW RX-only filter / LLCE / SecOC MAC check)"]
        SAFETY["Primary Vehicle Safety & Telltale Supervisor (Brake / HV Thermal / ADAS Takeover)"]
        HSM["Hardware Security Module (SoC HSM / HSE / TrustZone — Keys, Secure Boot, RXSWIN)"]
    end

    DIODE["Hardware-Enforced Unidirectional Data Diode (VirtIO-CAN RX / Read-Only Shared Ring / SOME-IP RX)"]

    subgraph HYP["Type-1 Hypervisor (Xen / Renesas RoX / QNX Hypervisor / Gunyah) — QM Cockpit Domain"]
        subgraph CAP["Partition A: Telemetry Capture & Cyber-IDS (QM, Dedicated Cores)"]
            RX["RX-Only Ingest (ingest/rx_only.py, ingest/kuksa_provider.py, ingest/someip.py, ingest/uds.py)"]
            IDS["CANsec Per-Bus IDS & Cyber-vs-Physical Disambiguator (cansec/, cyber_physical/)"]
            PRIV["Privacy Scrub & LUKS2 WAL Store (privacy/pseudonym.py, 7d raw / 8w rollups)"]
        end

        subgraph AI["Partition B: Offline AI Advisory Sandbox (QM, Zero Network, Zero CAN, MemoryMax=2G)"]
            LLM["Local SLM Runtime (AF_UNIX llama-server, Qwen3-0.6B-v4.1-Q4_0 or NPU Offload)"]
            STACK["4-Layer Certified Stack (L0 GBNF -> L1 Conformal -> L2 Typed Tools -> L3 Fast Router)"]
            CEL["CEL Claim Verifier & Driving-Mode Render (cel/verifier.py, demo/render.py, safety/safety_gate.py)"]
        end

        subgraph OPS["Partition C: Lifecycle, OTA & Health Supervision (AUTOSAR Adaptive EM / PHM / UCM)"]
            PHM["ara::phm Watchdog & Fault Recovery (replaces systemd WatchdogSec=10)"]
            OTA["eSync / TETHER Offline Model OTA Agent (safety/ota_slots.py, safety/signed_updates.py, UN R156 RXSWIN)"]
            AUD["Tamper-Evident Audit Relay (safety/audit_log.py -> HSM-anchored digest)"]
        end
    end

    CANHW --> DIODE
    SAFETY -. "Motion state & active DTCs (read-only)" .-> DIODE
    DIODE --> RX
    RX --> IDS
    IDS --> PRIV
    PRIV -- "SQLite mode=ro (read-only IPC)" --> STACK
    STACK <--> LLM
    STACK --> CEL
    PHM -. "Alive / deadline supervision" .-> AI
    PHM -. "Alive / deadline supervision" .-> CAP
    HSM -. "Ed25519 / HMAC trust root & dm-crypt key sealing" .-> OTA
    HSM -. "Device HMAC key" .-> PRIV
    OTA -- "Atomic A/B slot swap + 10-query self-test" --> AI
```

---

## 2. Prototype-to-Production SoC Partitioning Matrix

All target automotive SoC performance entries below are **architecture projections, unmeasured on target silicon** and are presented strictly alongside our **measured Raspberry Pi 5 QM prototype** baseline.

| Dimension | Measured Reference Prototype: **Raspberry Pi 5** | Target SoC 1: **Renesas R-Car X5H** *(Projection, unmeasured)* | Target SoC 2: **Qualcomm SA8255P** *(Projection, unmeasured)* | Target SoC 3: **NXP S32G3** *(Projection, unmeasured)* |
|---|---|---|---|---|
| **Measurement Status** | **Measured on hardware** (`pi5_q4_v4_1_cert616_rerun.json`) | **Architecture projection, unmeasured on target silicon** | **Architecture projection, unmeasured on target silicon** | **Architecture projection, unmeasured on target silicon** |
| **QM AI Compute Partition** | `2× Cortex-A76 @ 2.4 GHz` (recorded `1600 MHz` under load, `throttled=0x0`), CPU-only `llama.cpp` | `Arm Cortex-A720AE` QM Linux/AAOS container (`2–4` pinned cores) + optional Arm/Renesas NPU offload | `Kryo` QM guest (`2–4` pinned cores) + optional `Hexagon` NPU INT4 offload (QNN) | `Arm Cortex-A53` QM Linux guest (`2–4` pinned cores, entry-IVI `A5X` class floor) |
| **Safety Island / ASIL Partition** | None (single-OS QM prototype; `safety/safety_gate.py` runs in software) | **`6× Arm Cortex-R52` lockstep ASIL-D** safety island (AUTOSAR Classic / SafeRTOS) | **Dedicated ASIL-B safety island** (cluster/telltale supervision, CAN state validation) | **Lockstep `Arm Cortex-M7` ASIL-D** safety cores (AUTOSAR Classic + LLCE gateway) |
| **Hypervisor & Isolation Fabric** | Linux `systemd` cgroup v2 (`MemoryMax=2G`, `MemorySwapMax=0`, `AllowedCPUs=2-3`, `PrivateNetwork=yes`, `AF_UNIX` only; exposure `1.4 OK`) | **Xen / Renesas RoX** Type-1 hypervisor + SMMU stage-2 memory isolation + Arm MPAM cache partitioning | **QNX Hypervisor / Qualcomm Gunyah** Type-1 hypervisor + SMMU + hardware bus firewalls | **QNX Hypervisor** (or PikeOS) + XRDC2 hardware memory/peripheral access controller |
| **Bus Isolation Mechanism** | AST zero-TX `ingest/rx_only.py` + `cangw` one-way `vcan` proof **21/21 PASS** (`can_isolation_p0_p1_proof.json`); physical hardware listen-only untested | Safety-island CAN-FD controller + unidirectional VirtIO-CAN / shared-memory RX ring into QM capture VM | Safety-island CAN/Ethernet gateway + unidirectional IPC channel; QM VM has zero `AF_CAN` device pass-through | **NXP LLCE** (Low Latency Communication Engine) hardware RX-only CAN filter + read-only mailbox to A53 QM guest |
| **Memory Budget (QM AI Partition)** | **Measured:** `582.64 MiB` cgroup peak / `2048 MiB` cap (`swap=0`), `llama-server VmHWM = 934.61 MiB` | Projected `<= 1.0 GiB` static RAM reservation inside `2 GiB` QM AI guest (zero swap) | Projected `<= 1.0 GiB` static RAM reservation inside `2 GiB` QM AI guest (zero swap) | Projected `<= 900 MiB` static RAM reservation (`Q4_0` weights + compact KV cache, zero swap) |
| **Throughput / Latency Envelope** | **Measured (`Qwen3-0.6B-v4.1-Q4_0`):** `cert_616` L3 `p50 = 1357.5 ms`, `p95 = 1778.2 ms`; `queries_200_routine` L3 `p50 = 2.69 ms`, `p95 = 1864.5 ms` (`<2 s` for routine mix) | Projected `~30–45 t/s` CPU-only A720AE (`< 800 ms` LLM p95), `80–150+ t/s` with NPU offload *(unmeasured)* | Projected `~20–35 t/s` CPU-only Kryo (`< 1.0 s` LLM p95), `60–120+ t/s` with Hexagon NPU *(unmeasured)* | Projected `~4–8 t/s` CPU-only A53 (`~2.5–3.5 s` LLM call); L3 rules-first fast path `< 100 ms` *(unmeasured)* |
| **Key Custody & At-Rest Storage** | Pi 5 LUKS2 AES-XTS-256 verified (`pi5_luks2_aes_xts_proof.txt`), default dev SQLite stays plaintext unless mounted on LUKS2 | Hardware HSM / ICUMX secure boot + sealed LUKS2/dm-crypt key + hardware Ed25519 root | Qualcomm QSEE / TrustZone HSM + hardware-backed `dm-crypt` / inline crypto engine (ICE) | **NXP HSE** (Hardware Security Engine) for SecOC, Ed25519 OTA verification & AES-XTS storage key sealing |

---

## 3. Prototype-to-OEM Control Mapping (1:1 Equivalence Table)

Every safety and security mechanism verified on Raspberry Pi 5 has an explicit production equivalent requiring zero redesign of VehicleGPT's core 4-layer stack (`demo/agent/`, `cel/`, `cansec/`, `safety/`):

| Pi 5 Prototype Control (Verified in Repo) | Evidence Artifact | Production SDV Hardware / AUTOSAR Replacement |
|---|---|---|
| `MemoryMax=2G`, `MemorySwapMax=0`, `AllowedCPUs=2-3` | `deploy/systemd/vehiclegpt-ai-llama.service`, `pi5_q4_v4_1_cert616_rerun.json` | Hypervisor guest RAM cap + SMMU + CPU affinity pinning + Arm MPAM / cache QoS |
| `RestrictAddressFamilies=AF_UNIX`, `PrivateNetwork=yes` | `results/safety/isolation_proof_llama.txt`, `results/safety/netns_offline_proof.txt` | Hypervisor guest with zero vNIC and zero CAN PCIe/MMIO passthrough; IPC via VirtIO-vsock / QNX PPS |
| `cangw` one-way `vcan0 -> vcan_ro` + `ingest/rx_only.py` | `results/safety/can_isolation_p0_p1_proof.json` (21/21 PASS) | Physical CAN transceiver `listen-only` (once bench-verified) or Safety-Island / LLCE hardware unidirectional gateway |
| `WatchdogSec=10` (recovered `SIGSTOP` hang in `13.9 s`) | `results/safety/isolation_proof_llama.txt` | **AUTOSAR Adaptive `ara::phm`** alive/deadline supervision backed by SoC hardware watchdog timer |
| `safety/ota_slots.py` + `safety/signed_updates.py` (10/10 PASS) | `results/safety/ota_ab_rollback_proof.json` | **AUTOSAR Adaptive `ara::ucm`** + dual UFS/eMMC A/B partitions + SoC HSM Ed25519/ECDSA verification |
| `safety/audit_log.py` SHA-256 hash chain | `tests/test_safety_gate_and_audit.py` | `ara::log` + `ara::crypto` HSM-signed monotonic hash-chain checkpoints (resistant to full-log re-signing) |
| `privacy/pseudonym.py` + LUKS2 AES-XTS-256 script | `results/safety/pi5_luks2_aes_xts_proof.txt` | Mandatory boot-time HSM-sealed `dm-crypt` / inline crypto volume + `ara::crypto` device-bound VIN HMAC key |

---

## 4. Tata Elxsi SDV Ecosystem Integration (`AVENIR`, `TETHER`, `eSync`, `AUTOSAR Adaptive`)

### 4.1 Tata Elxsi **AVENIR** SDV Software Framework Alignment
VehicleGPT maps cleanly as an advisory AI microservice inside **AVENIR**'s mixed-criticality SDV cockpit and middleware stack:
1. **Virtualized Mixed-Criticality Packaging:** The AI runtime (`vehiclegpt-ai-llama`) and telemetry capture (`vehiclegpt-ingest-rx`) decouple cleanly across container/VM boundaries over a single read-only data boundary (`SQLite WAL mode=ro` or read-only IPC ring), matching AVENIR's hypervisor-hosted cockpit architecture.
2. **COVESA VSS 6.1 Signal Abstraction:** `ingest/kuksa_provider.py` and `demo/vss_adapter.py` normalise heterogeneous vehicle signals (CAN-FD DBC, SOME/IP, UDS, VHAL, QNX) onto canonical COVESA VSS v6.1 leaf paths with QUDT unit URIs (`results/v4_prod/vss_6_1_conformance_report.json`: `4/4` catalogue leaves, `9` total canonical leaves). All provider interfaces remain strictly receive-only, and no live Kuksa Databroker daemon is used at runtime (avoiding CVE-2026-13699 write/actuation surface exposure).
3. **Digital-Twin & Virtual-ECU Validation:** VehicleGPT's deterministic scenario engine (`scenarios/`, `ingest/replay.py`, `tests/`) plugs directly into AVENIR's cloud/SIL virtual validation loop so every new OEM vehicle variant verifies `W=0` on OOD/safety gates, AST zero-TX checks, and GSN evidence (`scripts/verify_gsn_evidence.py`) before target-hardware deployment.

### 4.2 Tata Elxsi **TETHER** Connected-Vehicle Platform & **eSync Alliance** Model-Weights OTA (UNECE R156 SUMS)
VehicleGPT preserves a **strict zero-cloud-inference boundary** during driving: driver queries, raw VINs, GPS coordinates, and camera pixels never leave the vehicle (`docs/r2/PRIVACY_DATAFLOW.md`). Instead, **TETHER** + **eSync Alliance** manage the **offline software lifecycle** of VehicleGPT's frozen artifacts under a **UNECE R156 SUMS** engineering posture:

| Lifecycle Artifact | Managed as UN R156 Software Unit | Packaging & Verification Mechanism | Rollback & Safety Gate |
|---|---|---|---|
| **Quantized SLM Weights (`model.gguf`) & LoRA Adapters** | Yes — pinned to **RXSWIN** (Regulation X Software Identification Number) + SHA-256 + monotonic `version_floor` | TETHER cloud signs bundle -> eSync Server/Agent delivers over parked/authorized maintenance window -> HSM verifies Ed25519 + HMAC-SHA256 manifest (`safety/signed_updates.py`, `safety/signed_bundle_proof.txt` 5/5 PASS) | Installed exclusively into inactive A/B slot (`slot_a` / `slot_b`) via `safety/ota_slots.py`; atomic symlink swap; `vehiclegpt-ota-selftest.service` runs GGUF check + golden safety/accuracy probes; **auto-reverts on test failure or 3 failed boots** (`ota_ab_rollback_proof.json` 10/10 PASS) |
| **Conformal & Fast-Path Router Thresholds ($\tau$, confidence bounds)** | Yes — co-versioned in signed release manifest | Bound cryptographically to the exact model hash so thresholds can never drift from calibrated weights | Rejected if model hash mismatches or manifest expired (`expires_utc`) |
| **OEM DBC / VSS 6.1 Overlays & Safety Gate DTC Tables** | Yes — immutable read-only bundle | Validated against QUDT bounds and `ingest/kuksa_provider.py` conformance schema before promotion | Previous known-good `last_good` slot protected (`LastGoodProtected`, never overwritten while pending) |
| **Fleet Diagnostic & Security Digests (Opt-In Uplink)** | Metadata-only (zero raw VIN, zero GPS, zero pixels) | Device-keyed HMAC pseudonym (`VEH-...`), compact hash-chained incident summaries (`safety/audit_log.py`) uploaded only when parked and consented | Driver/fleet runtime unaffected if TETHER uplink is permanently offline |

### 4.3 **AUTOSAR Adaptive** Platform Service Alignment

| AUTOSAR Adaptive Functional Cluster | VehicleGPT Prototype Counterpart | Production Integration Role |
|---|---|---|
| **`ara::com` (SOME/IP & SD)** | `ingest/someip.py` (`83,331/83,331` Figshare 30970450 headers verified, `results/phase_b/b1_someip_figshare_30970450.json`) | Read-only service discovery monitoring and telemetry subscription; detects DoS floods & spoofed `StopOffer` attacks |
| **`ara::diag` (UDS ISO 14229)** | `ingest/uds.py` (`5/5` `udsoncan` DTC & status-byte cross-check, `results/phase_b/b1_realdata_crosscheck.json`) | Passive read-only ingestion of confirmed/pending DTCs (`0x19 0x02`) and freeze frames (`0x19 0x04`) feeding `safety/safety_gate.py` |
| **`ara::phm` (Platform Health Management)** | `deploy/systemd/vehiclegpt-ai-llama.service` (`WatchdogSec=10`, `13.9 s` `SIGSTOP` recovery) | Alive, deadline, and logical checkpoint supervision of AI and ingest partitions; triggers clean QM partition restart without disturbing safety island |
| **`ara::em` (Execution Management)** | `deploy/systemd/` dependency graph (`After=vehiclegpt-ai-llama.service`) | Deterministic boot-state orchestration: `Ingest-RX -> Store-Ready -> OTA-SelfTest -> AI-Advisory` |
| **`ara::ucm` (Update & Configuration Management)** | `safety/ota_slots.py` + `safety/signed_updates.py` | Coordinates eSync/TETHER A/B model staging, activation, RXSWIN reporting, and atomic rollback |
| **`ara::crypto` (Cryptography / HSM)** | `privacy/keys.py` + `safety/setup_luks2_store.sh` (`0600` key files in prototype) | Migrates Ed25519 trust roots, HMAC VIN pseudonym keys, and LUKS2/dm-crypt volume keys into hardware HSM / HSE / TrustZone |

---

## 5. Prototype-to-SOP Engineering Verification Gates

To transition VehicleGPT from the measured Raspberry Pi 5 QM prototype to an OEM Start-of-Production (SOP) program (e.g., via Tata Elxsi AVENIR + TETHER), six explicit verification gates remain outside this repository's hardware scope and must be closed on target vehicle hardware:

1. **Physical 2-Node CAN Transceiver Bench Verification:** Verify physical controller `listen-only on` ("No ACK" on live 500 kbps CAN-FD bus) and target hardware gateway/LLCE one-way isolation (closing the `vcan`-only boundary in `results/safety/can_isolation_p0_p1_proof.json`).
2. **Target Silicon Profiling (`R-Car X5H`, `SA8255P`, `S32G3`):** Measure actual token throughput, p50/p95 end-to-end latency, NPU quantization parity, and sustained cabin thermal envelopes (replacing the unmeasured architecture projections in Section 2).
3. **Mandatory Boot-Time Encrypted Storage & HSM Key Custody:** Enforce hardware-sealed `dm-crypt`/LUKS2 on all production telemetry partitions (closing the default dev plaintext SQLite boundary) and migrate signing/pseudonym keys into `ara::crypto` HSM slots.
4. **Shipped-System Voice & Driver Human-Factors Evaluation:** Complete the unified v4.1 voice benchmark (ASR + VAD silence trimming + TTS latency) and real-driver multi-accent human-factors glance testing (NHTSA visual-manual + auditory-vocal phases).
5. **Timing-Preserving CAN Masquerade Mitigation:** Pair `cansec/` with AUTOSAR SecOC MAC validation and cross-signal physical residual checks on target vehicle DBCs to close the `0.0` masquerade recall boundary observed on `CAN-MIRGU`.
6. **Independent Formal Assessment (OEM / Accredited Assessor):** Conduct independent ISO 26262 Part 6/9 FFI confirmation review, ISO 21448 SOTIF safety-case audit, ISO/SAE 21434 penetration test, UNECE R155 CSMS / R156 SUMS type-approval audit, and ASPICE process assessment.
