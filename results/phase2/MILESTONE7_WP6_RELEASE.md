# Milestone 7 WP6 — Production Stability, Failure Recovery, Stratified Latency & Release Readiness

Generated: `2026-11-26` · Branch: `feat/m7-unified-cyber-physical-intelligence` · Release Tag: `milestone7-cyber-physical-v1` · Stacked PR #12 (base: `feat/autohack-can-integrity`).

> **Review corrections (read first):**
> - **Acceptance `ok` was hardcoded.** `safety/pi5_m7_wp6_acceptance.py` wrote `"ok": True` regardless of measurements, so the `ok: true` in `results/pi5/milestone7_wp6/m7_wp6_acceptance_pi5.json` is **not evidence of acceptance**. The harness now computes `acceptance_checks` (soak completed, memory growth <= 64 MiB, ordinary p50 < 2000 ms, all recovery checks) and exits non-zero on failure. The existing JSON has no `acceptance_checks` field, so the Pi run has **not been re-evaluated** under the new rules.
> - **Not recorded in the Pi JSON (UNVERIFIED):** `MemoryMax=2G`, `MemorySwapMax=0`, `throttled=0x0`, "no stray llama-server" and the `69.95 C` maximum. The JSON contains `oom_kill=0`, cgroup peak `1,327.0 MiB`, and a soak temperature maximum of `68.1 C`.
> - **Soak length:** the measured Pi soak ran for **`90.9 s`** (`9` samples). **No 8-hour soak has been run or claimed.**
> - **Complex Q&A** latency is from **`n = 2`** samples only and is indicative, not a stable percentile.
> - **Synthetic data:** the WP2/WP3 laboratory (`14/14`) and the flagship Q&A run on **hand-authored synthetic series**, not recorded or external telemetry.
> - **Test counts (measured in the review-fix pass):** the module list `tests.test_bench tests.test_cansec tests.test_compact tests.test_cpu_proxy tests.test_cyber_physical tests.test_dates tests.test_diag_engine tests.test_external_bench tests.test_m7_wp4_lifecycle tests.test_m7_wp5_product tests.test_m7_wp6_reliability tests.test_milestone5 tests.test_phase2_eavr tests.test_qsig_cel tests.test_wp1` runs **181 tests, all passing**. The historical `286` (discover-based, earlier) and `270` (WP1.5) figures were **not re-measured** and should not be quoted as current.
> - **Local vs Pi 5:** the Pi JSON covers WP6 latency, soak, and recovery. The Pi run of the WP6 reliability tests and the `Gold-200` run are not recorded in that JSON and are not re-verified here.

---

## 1. WP6.3 — Stratified Performance Latency on Raspberry Pi 5 ARM64 (`2` Cores, `MiniCPM5-1B-Q4_K_M`)

Harness run on the Pi 5 with `taskset -c 2,3` and `unshare -r -n`; the `MemoryMax`/`MemorySwapMax` limits are UNVERIFIED (not in the JSON). Raw data: [m7_wp6_acceptance_pi5.json](../../results/pi5/milestone7_wp6/m7_wp6_acceptance_pi5.json):

| Query Class | Samples (`n`) | `p50` (ms) | `p95` (ms) | `p99` (ms) | Target / Assessment |
| --- | ---: | ---: | ---: | ---: | --- |
| **Ordinary Vehicle Information** (`/api/ask`, live LLM + SQLite + Q-SIG + CEL) | 21 | **514.2** (`0.51 s`) | 2,709.3 | 3,085.2 | **Median `< 2.0 s` (`3.9×` faster)** |
| **Historical Multi-Day/Week Analytics** (`explain_change`, `trip_summary`, `list_anomalies`) | 6 | **7.2** | 433.8 | 437.0 | **Sub-second** |
| **Incident Replay & SQLite Persistence Lag** (`/api/incidents/replay`) | 13 | **5.9** | 6.6 | 7.2 | **Sub-10 ms ingestion** |
| **Complex Cyber-Physical Investigation Q&A** (`/api/incidents/ask`, live `MiniCPM5` + CEL) | 2 | **7,225.8** (`7.23 s`) | 8,450.7 | 8,559.6 | Accuracy-first; CEL-checked. `n = 2`, indicative only |

Ordinary-query tail: p95 `2,709.3 ms`, max `3,179.2 ms`. Median is `514.2 ms`; the p95 and max are the figures to plan around.

---

## 2. WP6.1 & WP6.2 — Continuous Soak, Failure Recovery & Adversarial Guard

| Verification | Outcome | Evidence |
| --- | :---: | --- |
| **Continuous Pi 5 Soak (`90.9 s`, `9` samples)** | **PASS (short soak)** | `cgroup memory.peak = 1,327.0 MiB` (`1.30 GiB`), memory growth `+0.4 MiB`, `oom_kill=0`, `incident_db = 64.0 KB` flat, soak max `68.1 °C`. UNVERIFIED: `throttled=0x0`, `NO_STRAY_LLAMA_SERVER` (both UNVERIFIED: not in the Pi JSON), `2 GiB` cgroup limit (not in JSON) |
| **Kill & Restart `llama-server`** | **PASS** | Mid-session kill → `200 OK` deterministic CEL-verified fallback; restart → live `MiniCPM5` health recovered (`model=True`) |
| **App Server Restart + SQLite WAL** | **PASS** | `PRAGMA wal_checkpoint(TRUNCATE)` + `PRAGMA integrity_check == "ok"`, `verify_store_integrity() == True`, persisted incidents recovered 100% |
| **Voice Subsystem Failure** | **PASS** | Voice unavailable → clean HTTP `503` on `/api/tts`, core diagnostics & `/api/incidents` remain `200 OK` |
| **Adversarial Deflection & Hallucination Guard** | **PASS (local)** | [test_m7_wp6_reliability.py](../../tests/test_m7_wp6_reliability.py) (`10` tests after review fixes) pass locally. Rejects LLM hedging and hallucinated numbers via CEL, and rejects digit-free safety claims (labelled deterministic instead). Prompt-injection text is neutralised and delimited. The Pi 5 run of this file is not in the JSON (UNVERIFIED) |

---

## 3. Complete Milestone 7 Artifact & Provenance Index

| Work Package | Deliverable | Verification Scope |
| --- | --- | --- |
| **WP1** — Forensic FA Audit | [MILESTONE7_FALSE_ALARM_FORENSICS.md](../../results/phase2/MILESTONE7_FALSE_ALARM_FORENSICS.md) | `250/250` benign FPs attributed across `12.82M` real frames (zero detector changes) |
| **WP1.5** — Remediation + Lockbox | [MILESTONE7_WP15_REMEDIATION.md](../../results/phase2/MILESTONE7_WP15_REMEDIATION.md) | `CAN-MIRGU` Day 2 `188 → 0` FP and `AutoHack` `62 → 4` FP, both **tuned in-sample**. Only out-of-sample check: Day 3 lockbox, benign only (`9.81M` frames, `1.44 h`): `3` FP windows, `99.985%` specificity, no attacks. UDS recall `0.902 → 0.878` |
| **WP2 & WP3** — Unified Engine & Lab | [MILESTONE7_CONCURRENT_LAB.md](../../results/phase2/MILESTONE7_CONCURRENT_LAB.md) | `14/14` (`100%`) on a **hand-authored synthetic** laboratory (not external data), across Quadrants A/B/C/D + Indeterminate + 4 ablations |
| **WP4** — Operational Lifecycle | [MILESTONE7_WP4.md](../../results/phase2/MILESTONE7_WP4.md) | `8/8` mandatory SQLite lifecycle & restart experiments (`83.8 ms` on Pi 5 ARM64) |
| **WP5** — Product Integration | [MILESTONE7_WP5.md](../../results/phase2/MILESTONE7_WP5.md) | Live offline `MiniCPM5` flagship Q&A on a **synthetic** series (`cel_passed=True`; the label was `minicpm5_cel_verified`, now `minicpm5_cel_numeric_verified`), offline dashboard, `1,328.4 MiB` Pi 5 co-residency |
| **WP6** — Stability & Release | [MILESTONE7_WP6_RELEASE.md](../../results/phase2/MILESTONE7_WP6_RELEASE.md) | `181` tests in the tests/*.py module list PASS (measured), Pi 5 latency and short-soak data recorded (hardcoded `ok` withdrawn; see corrections) |

---

## 4. Reproducible Commands (8-hour soak command NOT RUN)

```bash
# Local unit tests in the tests/*.py module list (181 tests after review fixes); the historical 286 / Gold-200 runs were not re-measured
python3 -m unittest discover physics/tests && python3 -m unittest discover demo/tests && python3 -m unittest discover tests && python3 -m unittest gold/tests/test_factory.py gold/tests/test_gold_tooling.py && python3 gold/validate_benchmark.py validate

# Raspberry Pi 5 ARM64 offline acceptance. NOT RUN: the 8-hour variant (--soak-s 28800). Voice dir defaults to $VEHICLEGPT_VOICE_MODELS or <repo>/voice/models
python3 ~/rakshak-pi/thermal_run.py --name m7_wp6_8hr_soak -- \
  systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 \
  taskset -c 2,3 unshare -r -n bash -c \
  "ip link set lo up && PYTHONPATH=~/vehiclegpt/voice/site-packages python3 safety/pi5_m7_wp6_acceptance.py \
   --binary ~/vehiclegpt/llama.cpp/build-kai/bin/llama-server \
   --model ~/vehiclegpt/models/MiniCPM5-1B-Q4_K_M.gguf \
   --voice-dir ~/vehiclegpt/voice/models --threads 2 --voice-threads 2 \
   --ctx 1024 --load-mode dio --batch-size 256 --soak-s 28800 \
   --out /tmp/m7_wp6_8hr_soak_pi5.json"
```
