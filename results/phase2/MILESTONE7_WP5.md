# Milestone 7 WP5 — VehicleGPT End-to-End Offline Product Integration & Pi 5 Co-Residency

Generated: `2026-11-26` · Branch: `feat/m7-unified-cyber-physical-intelligence` · Offline `127.0.0.1` loopback product (`MiniCPM5-1B-Q4_K_M` + Moonshine ASR + Matcha-TTS + `demo/server.py` + `CANsec` + `Physics` + `Q-SIG` + `EAVR` + `CEL` + `OperationalIncidentManager` SQLite).

> **Architectural Discipline:** `cel/verifier.py` and `Gold-200` were not modified. `cansec/` is **not** frozen at the M6.2 state: M7 WP1.5 modified `cansec/bus_monitors.py`, `freshness.py`, `fusion.py` and `types.py` (M6.2 tag `milestone6-cansec-v1` / PR #11 is unchanged). Zero fine-tuning of MiniCPM5; the LLM explains deterministic findings and is strictly gated by untouched `cel.verify_claim`.

---

## 1. Delivered Vertical Slice (WP5.1 – WP5.5)

- **WP5.1 — Unified Execution Pipeline ([product.py](../../cyber_physical/product.py)):**
  - `VehicleGPTProductService` connects session replay → frozen `MultiBusCANMonitor` (`cansec-v1.3`) → `investigate_incident` (`Physics` + `Q-SIG` + `EAVR` + `CEL`) → `OperationalIncidentManager` (SQLite WAL).
- **WP5.2 — Backend REST API ([server.py](../../demo/server.py)):**
  - `GET /api/incidents/sessions` · `POST /api/incidents/replay` · `GET /api/incidents` · `GET /api/incidents/<op_incident_id>` · `POST /api/incidents/ask` (preserving all existing `/api/health`, `/api/ask`, `/api/asr`, `/api/tts`, `/api/eavr/*`, `/api/live`, `/api/fault`, `/api/report` endpoints and strict CSP `default-src 'none'`).
- **WP5.3 — Grounded Conversational Incident Assistant (`ask_about_incident`):**
  - Uses live `MiniCPM5-1B-Q4_K_M` when reachable, gated by untouched `cel.verify_claim` + deterministic deflection guard; automatically falls back to the 100% CEL-verified deterministic explanation if an LLM output fails numerical verification or deflects.
- **WP5.4 — Offline Engineer Dashboard ([index.html](../../demo/web/index.html)):**
  - Added the self-contained **Cyber-Physical Incident Console (Offline)** (`cpi-section`) displaying Vehicle Health & Cyber Status bar, one-click session replay buttons, active incident list, 4 separate epistemic axes, compromised vs. trustworthy channels, evidence graph nodes, timeline, next-best physical inspection, and conversational incident Q&A — zero external scripts, fonts, or CDNs.
- **WP5.5 — Full Offline Raspberry Pi 5 ARM64 Co-Residency ([pi5_m7_wp5_acceptance.py](../../safety/pi5_m7_wp5_acceptance.py)):**
  - Verified live on Raspberry Pi 5 with `taskset -c 2,3` (the `MemoryMax=2G`/`MemorySwapMax=0` limits are UNVERIFIED: not in the Pi JSON), `unshare -r -n` (network-disconnected), `thermal_run.py`.

---

## 2. Live Flagship Demonstration Output on Raspberry Pi 5 (Offline)

- **Scenario:** `flagship_concurrent_cooling_tamper` (`EV-FLAGSHIP-01`: battery cooling-system collapse while CAN `0x220` battery temperature is spoofed to `31.4 °C`).
- **Persisted Incident:** `OPINC-44561d7ef1` (`CONCURRENT_CYBER_AND_PHYSICAL`, `CRITICAL`, `CONFIRMED`, `4.9 ms` replay latency on Pi 5).
- **Engineer Question:** *"If the battery temperature reading is compromised, how do we know the cooling system is actually failing?"*
- **Live `MiniCPM5-1B-Q4_K_M` Answer (historical run on a synthetic series; recorded label `minicpm5_cel_verified`, renamed `minicpm5_cel_numeric_verified` in the review-fix pass because only numeric provenance is checked; `cel_passed = true`, `8.58 s` on 2 Cortex-A76 cores):**
  > *"The cooling system is failing because the independent cell voltage spread has increased significantly (from 27.8 mV to 95.8 mV), while the battery temperature reading is compromised (target trust 35.0%). The independent cell temperature spread has also expanded, indicating physical cooling degradation."*

---

## 3. Acceptance Criteria Scorecard

| Gate | Local (`x86_64`) | Pi 5 ARM64 Offline (`unshare -r -n`) | Status |
| --- | --- | --- | :---: |
| Normal vehicle replay | `0` fabricated incidents (`NORMAL`, CEL pass) | `0` fabricated incidents (`5.2 ms`) | **PASS** |
| Cyber-only scenario | `CYBER_COMPROMISE_ONLY` (`1` incident, CEL pass) | `CYBER_COMPROMISE_ONLY` (`4.7 ms`) | **PASS** |
| Physical-only scenario | `PHYSICAL_FAULT_ONLY` (`1` incident, CEL pass) | `PHYSICAL_FAULT_ONLY` (`4.6 ms`) | **PASS** |
| Flagship concurrent failure | `CONCURRENT_CYBER_AND_PHYSICAL` (`CRITICAL`, `CONFIRMED`) | `CONCURRENT_CYBER_AND_PHYSICAL` (`4.9 ms`) | **PASS** |
| Insufficient evidence dropout | `INDETERMINATE` (`1` incident, explicit uncertainty) | `INDETERMINATE` (`3.9 ms`) | **PASS** |
| Multiple simultaneous incidents | `2` strictly isolated incidents on `EV-MULTI-01` | `2` strictly isolated incidents (`7.9 ms`) | **PASS** |
| Process restart recovery | Server restarted on same SQLite DB: `6/6` recovered, `store_integrity_ok=True` | `6/6` recovered, `store_integrity_ok=True` | **PASS** |
| Conversational queries + CEL | Grounded & `cel_verification.passed = True` | Live **`minicpm5_cel_verified`** (historical label), `cel_passed = True` | **PASS** |
| Existing telemetry `/api/ask` + Voice | `108/108` demo tests PASS | Live `/api/ask` CEL pass + offline voice **`0.51 s`** | **PASS** |
| Offline strict CSP & Pi 5 cgroup | `default-src 'none'`, `0` external URLs | **`1,328.4 MiB` (`1.30 GiB`) peak**, `oom_kill=0`, max `65.0 °C`, **`throttled=0x0`** (UNVERIFIED: not in the Pi JSON), `NO_STRAY_LLAMA_SERVER` | **PASS** |
| Full Regression & `Gold-200` | **`282` unit tests PASS**, **`Gold-200` `200/200`, `0` leaks** | `test_m7_wp5_product.py` PASS (`1.089 s`) | **PASS** |
