# Raspberry Pi 5 Cold-Cache Offline EAVR Co-Residency Proof

## 1. Test Conditions (Zero-Cheat Acceptance Protocol)

- **Hardware:** Raspberry Pi 5 (ARM64, CPU-only), pinned to **2 cores** (`taskset -c 2,3`)
- **Memory & Swap Ceiling:** `systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0` (strict 2 GiB, zero swap)
- **Network Isolation:** `unshare -r -n` with `ip link set lo up` (`NET_IFACES=lo` — zero LAN/WAN possible)
- **True Cold-Cache Precondition:** Before entering the cgroup, `os.posix_fadvise(..., POSIX_FADV_DONTNEED)` evicted **373 files** (`MiniCPM5-1B-Q4_K_M.gguf`, `vehicle_demo.sqlite`, and all Moonshine/Matcha/Vocos ONNX files) from the Linux OS page cache.
- **Thermal Guardrail:** `~/rakshak-pi/thermal_run.py` (`pause=75 °C`, `kill=80 °C`), logging 1 Hz `vcgencmd` samples.
- **Co-Resident Subsystems Active Simultaneously:**
  1. `llama-server` (`MiniCPM5-1B-Q4_K_M.gguf`, `-lm dio -c 1024 -b 256 -ub 256 -t 2 -np 1 --jinja`)
  2. VehicleGPT HTTP server (`demo/server.py --eavr`, loopback `127.0.0.1`, strict CSP, zero external URLs)
  3. Complete EAVR Stack: Dual-Axis Q-SIG + Progressive Evidence Retrieval (PER) + Multi-Hypothesis Diagnostic Ranking + EIG Next-Best Evidence + Claim-Evidence Ledger (CEL) + 5 Hidden-Fault Investigation Scenes
  4. Offline Voice Engine: Moonshine Tiny INT8 ASR + Matcha-TTS + Vocos (`sherpa-onnx` CPU, 2 threads, `posix_fadvise(DONTNEED)` post-load)
  5. Live 1 Hz telemetry bus + thermal fault injection + offline HTML Service-Engineer report

## 2. Cold-Cache Memory Breakthrough (`1,993.2 MiB` -> `1,365.2 MiB`)

| Configuration | Cold-Cache `memory.peak` | Margin vs `1.85 GiB` Target | Margin vs `2.00 GiB` Ceiling | `oom_kill` / `max` |
| --- | ---: | ---: | ---: | --- |
| PR #4 Baseline (`mmap`, `-c 2048`) | `1,993.2 MiB` (`1.95 GiB`) | `-98.8 MiB` (over target) | `+54.8 MiB` | `0 / 0` |
| **Milestone 3 EAVR (`-lm dio`, `-c 1024`, `-b 256`, ONNX `fadvise`)** | **`1,365.2 MiB` (`1.33 GiB`)** | **`+529.2 MiB` under 1.85 GiB** | **`+682.8 MiB` under 2 GiB** | **`0 / 0`** |

- **`memory.stat` breakdown at live peak:** `anon = 1,346.0 MiB`, `file = 6.0 MiB`, `kernel = 2.1 MiB` (eliminated `~628 MiB` of duplicate GGUF + ONNX file page-cache double-counting with zero accuracy or latency penalty).
- **Thermal / Throttling:** Pre `50.5 °C` -> Max `70.5 °C` -> Post `63.7 °C`, `pauses = 0`, `throttled = 0x0`, `NO_STRAY_LLAMA_SERVER`.

## 3. Functional Verification Results

- **Live `/api/ask` (LLM + SQLite + Dual-Axis Q-SIG + PER + CEL):** **`5/5 PASS`** (`cel_passed: true` on all 5, cold LLM `3,752.4 ms`, warm LLM `2,679.8–3,198.5 ms`, `explain_change` `475.1 ms`).
- **Offline Voice E2E Round-Trip (`/api/tts` -> `/api/asr` -> `/api/ask` -> `/api/tts`):** **`4,247.6 ms`** (`477.7 ms` ASR, `1,174.6 ms` LLM+EAVR+CEL, `2,595.1 ms` TTS, `1,818.4 ms` TTFA, `cel_passed: true`).
- **5 Hidden-Fault Investigation Scenes (`/api/eavr/scenes` + `/api/eavr/diagnose`):** **`5/5 PASS`**, **`all_cel_passed: true`**, **`0.73–1.03 ms`** per diagnostic scene (`50.94 ms` live SQLite PER):
  - `beihang_isc_real` (*REAL OBSERVED TELEMETRY*): `HIGH_TRUST_FAULT` -> `cell_imbalance_internal_fault` (`0.98 ms`)
  - `tum_kelvin_corrupt` (*SEEDED CORRUPTION ON REAL TELEMETRY*): `LOW_TRUST_SENSOR_FAULT` -> `sensor_corruption` abstained (`0.93 ms`)
  - `thermal_hvac_multihyp` (*SEEDED REPLAY*): Step 0 `H = 1.9924 bits` -> Interactive Step-2 reveal -> **`cooling_system_abnormality` (`94.56%`, `H = 0.4122 bits`, 4.83× entropy reduction)**
  - `ev_diag_per_sqlite` (*LOCAL SQLITE TELEMETRY*): live PER + Dual-Axis + CEL (`50.94 ms`)
  - `sparse_open_set` (*SEEDED REPLAY*): `LOW_TRUST_SENSOR_FAULT` calibrated abstention (`0.73 ms`)
