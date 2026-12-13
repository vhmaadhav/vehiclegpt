# VehicleGPT — Edge-to-HPC Scalability, Standards & Honest Measurement Scope

This document separates **measured Raspberry Pi 5 results** (optimistic bound on Cortex-A76 cores) from **unmeasured projections** (`A5X` / `SA8255P` / `Orin`), lists exact provenance files for every number, and discloses every limitation explicitly.

> **Canonical 8 Dec Run Policy:** All earlier Pi 5 figures below are interim pre-freeze measurements and will be superseded by a single canonical Pi 5 run on the frozen **7 Dec** commit (`8 Dec` protocol: `R0`–`R3` × `n>=100`, fresh cgroups, 30-min sustained thermal log, one raw CSV + summary script).

---

## 1. Hardware Scalability Ladder (Pi 5 A76 Optimistic Bound vs. Projected Tiers)

Case Study 5 specifies `~2 GB RAM, ~2 ARM A5X Cores`. Our measured hardware is a **Raspberry Pi 5 (2× Cortex-A76 @ 2.4 GHz)**, which is an out-of-order core faster than in-order Cortex-A53/A55 (`A5X`) cores. **Pi 5 numbers are an optimistic bound for `A5X`; Tiers 0, 2, and 3 are unmeasured projections.**

| Tier | Status | Representative Silicon | CPU / Accelerator | Performance (Exact Scope) |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0 — Entry IVI / Gateway (`A5X` Floor)** | **Unmeasured projection** | NXP S32G3 / Entry IVI (`2× Cortex-A55/A53`, `2 GiB`) | In-order ARMv8.2 (NEON, optional `dotprod`) | Rules-path lookups (`R0`, `0` LLM tokens) projected `< 200 ms`; model-path `CALL` (~4–6 t/s est.) projected `~2.5–3.5 s`; `Q4_0` weights `629.3 MiB`. |
| **Tier 1 — Reference Board (Optimistic Bound)** | **Measured on Pi 5** | **Raspberry Pi 5** (`2× Cortex-A76 @ 2.4 GHz`, `MemoryMax=2G`, `MemorySwapMax=0`) | Out-of-order ARMv8.2 + `asimddp` (`SDOT`) | `llama-bench` `tg16`: **`18.87 t/s`** (`Q4_0`, `results/pi5/quant_r2/bench/Q4_0.md`) / **`20.49 t/s`** (`Q4_0_imat`, `Q4_0_imat.md`). Freeform `Q4_0` (`n=30`, median 8 tok): **`1,663.3 ms` p50 / `2,201.8 ms` p95** (p95 misses 2 s; `summary_Q4_0.json`). WP6 rules-routed ordinary (`R0`, `n=21`, `0` model calls): **`35.9 ms` p50 / `56.8 ms` p95**. WP6 `complex_incident_qa` (`n=2`, `n_predict=48`): **`5,699.9 ms` p50** (misses 2 s; `m7_wp6_acceptance_pi5_q4_0.json`). |
| **Tier 2 — Mid/High Cockpit HPC** | **Unmeasured projection** | Qualcomm **SA8255P / Snapdragon Ride Flex**, Renesas R-Car V4H | Cortex-A78AE + Hexagon NPU / DSP | Projected `15–25 t/s` CPU-only; `40–80+ t/s` with NPU/QNN offload. |
| **Tier 3 — Centralized Zonal / ADAS HPC** | **Unmeasured projection** | **NVIDIA DRIVE Orin / Thor** (Cortex-A78AE + GPU) | Multi-core AE CPU + CUDA `-ngl` | Projected `80–150+ t/s` with GPU offload; requires hardware measurement. |

### Reconciled Interim Pi 5 Memory Measurements (Exact Model, Load Mode & Provenance)
All runs enforced `MemoryMax=2G, MemorySwapMax=0, taskset -c 2,3` (`oom=0`). Differences reflect **model quantization** and **Linux page-cache load mode (`--load-mode dio` vs `mmap`)**:
* **`794.9 MiB` peak** (`results/pi5/milestone7_wp6/m7_wp6_acceptance_pi5_q4_0.json`): `MiniCPM5-1B-Q4_0` (`629.3 MiB`) with **`--load-mode dio`** (bypasses Linux page cache) + voice + SQLite + `unshare -r -n` (`90.7 s` short soak, `throttled=0x0`, `mem_growth = -0.4 MiB`).
* **`1,327.0 MiB` peak** (`results/pi5/milestone7_wp6/m7_wp6_acceptance_pi5.json`): earlier `MiniCPM5-1B-Q4_K_M` WP6 run (`--load-mode dio`, `90.9 s` soak).
* **`1,369.4 MiB` peak** (`results/pi5/coresidency_q4km_offline/`): warm-cache `MiniCPM5-1B-Q4_K_M` offline co-residency.
* **`1,993.2 MiB` peak** (`results/pi5/coresidency_q4km/coresidency_q4km.json:82`): conservative **cold page-cache non-dio** bound for `MiniCPM5-1B-Q4_K_M` (`54.8 MiB` headroom under `2,048 MiB`, `oom=0`).

---

## 2. Industry Context (Honest Comparison — No Parity Claimed)

* **Production analogues** (`Cerence CaLLM Edge` 3.8B 4-bit, `Cerence Chat Pro` hybrid, `Mercedes-Benz MBUX` hybrid, `Geotab Ace` cloud, `SoundHound OASYS Edge`) either rely on hybrid cloud paths or publish no latency/memory measurements.
* **VehicleGPT** uses a **smaller `1.08B` CPU-only model** (`MiniCPM5-1B-Q4_0`) with **no cloud dependency**. We do **not** claim general-language parity with 3.8B+ OEM assistants; our advantage is that every latency, memory, failure, and safety metric is **reproducibly measured on named hardware — including the misses** (such as `2.20 s` freeform p95, `5.70 s` complex QA p50, and rules-only Hinglish `40%` / units `100%` silent-wrong rates before SFT).

---

## 3. Standards Alignment & Explicit Non-Claims / Limitations

* **Vocabulary & Standards Path:** Designed around **SDV**, **cloud-agnostic**, **zonal / centralized** E/E concepts, **COVESA VSS 6.1** signal paths, **AUTOSAR Adaptive** (`SOME/IP` / `UDS`) service patterns, and **ISO/SAE 21434** / **UNECE WP.29 (R155/R156)** threat/update workflows. **We do NOT claim ISO 26262, ASIL, R155, ASPICE, or DPDP certification/compliance** (the systemd partition is a development stand-in; FFI is not formally assessed; DPDP alignment is design-only).
* **Isolation & CAN Scope:**
  * Verified on Pi 5 (`results/safety/isolation_proof_llama.txt` + `results/safety/ai_socket_probe_llama.jsonl`): `vehiclegpt-ai.service` runs real `llama-server` on `AF_UNIX` only (`AF_INET`/`AF_CAN_RAW`/`AF_PACKET` DENIED, `CapBnd=0`, `CapEff=0`, `NoNewPrivs=1`, `Seccomp=2`), recovering from OOM (`5.2 s`), `SIGKILL` (`4.1 s`), and `SIGSTOP` watchdog (`13.9 s`) while `vehiclegpt-ingest.service` replayed `11,893` frames with `0` drops and `0` restarts.
  * **Explicit limitation:** `vehiclegpt-ingest.service` currently runs a `vcan0` test replay simulator (`VcanTx`) that can transmit; [`ingest/rx_only.py`](../../ingest/rx_only.py) is a standalone RX-only SocketCAN helper not yet wired into a production capture unit, and physical CAN hardware `listen-only on` mode is untested.
* **Privacy & Encryption Scope:**
  * VIN pseudonymisation (HMAC-SHA256) and scrubbing are implemented (`+0.12 ms` read p50 on Pi 5); raw VIN was removed from `vehiclegpt-ingest.service` in favour of a `0600` `EnvironmentFile`; atomic 1-minute rollup retention (`privacy/retention.py`, 8-week rollup / 7-day raw) + systemd timer are implemented and unit-tested.
  * **Explicit limitation:** Production store paths currently use **plaintext SQLite** (`privacy/db.py` supports opt-in SQLCipher via `VEHICLEGPT_DB_ENCRYPT=1` when `sqlcipher3` is installed, not yet wired across all readers/writers). Pi 5 secure boot is intentionally **not** enabled (one-time OTP fuses).
* **Personas & Auth Scope:**
  * [`demo/web/index.html`](../../demo/web/index.html) enforces `Driving` mode lockout (voice-first, drawer closed) and exposes 4 persona tabs (*Driver, Service Engineer, Fleet Operator via `/api/fleet/summary`, Validation*).
  * **Explicit limitation:** The `role` parameter in `/api/ask` shapes the JSON response (stripping `envelope`/`path`/`sql` for `driver`) without authentication; multi-vehicle natural-language queries remain single-vehicle per query.
* **Data Sources Scope:**
  * Real Ford Mach-E CAN recordings are decoded via `opendbc` into `demo/store.py`; the 7-protocol ingest pipeline (`CAN-FD`, `SOME/IP`, `VHAL`, `QNX`, `ADAS`, `Camera`, `UDS`) currently runs on synthetic timelines over real decoders/wire formats (VHAL/QNX/Camera use simplified JSONL/text/metadata schemas).
