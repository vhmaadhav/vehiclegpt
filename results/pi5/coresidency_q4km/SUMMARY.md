# Raspberry Pi 5 Full Co-Residency & `MiniCPM5-1B-Q4_K_M` Deployment Summary

**Target Hardware:** Raspberry Pi 5 (ARM64 Cortex-A76), CPU-only, strict cgroup cap (`systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0`, `taskset -c 2,3`, thermal wrapper `thermal_run.py`).

## Locked Deployment Decisions

1. **Primary Deployment Model — `MiniCPM5-1B-Q4_K_M.gguf`:**
   - `Q4_K_M` scores **199 / 200 (99.5%)** on the 200-question Arm G v2 benchmark and **100 / 100 (100.0%)** on the unseen `stress_100` suite while cutting LLM-only peak memory in half (`1035.1 MiB` vs `~2.00 GiB` for `Q8_0`), enabling the **entire offline voice + LLM + SQLite + Q-SIG + CEL stack** to run co-resident inside 2 GiB with zero swap.
   - `MiniCPM5-1B-Q8_0.gguf` (**200 / 200**, **100 / 100**) is retained as the **accuracy reference** model.
2. **Conservative Memory Margin Retained (`1,993.2 MiB` cold-cache bound):**
   - Cold-cache full-stack co-residency peaked at **`1,993.2 MiB`** against the `2,048 MiB` ceiling (**`54.8 MiB` headroom**, `low=high=max=oom=oom_kill=0`).
   - Subsequent warm-cache offline (`unshare -r -n`, `lo`-only) co-residency peaked at **`1,369.4 MiB`** (**`678.6 MiB` headroom**, `low=high=max=oom=oom_kill=0`).
   - We explicitly retain the **`1,993.2 MiB` (`54.8 MiB` margin)** cold-cache figure as the conservative deployment measurement so memory pressure on cold boot is never understated.

## Summary Comparison (`MiniCPM5-1B-Q8_0` vs `MiniCPM5-1B-Q4_K_M` on Pi 5)

| Metric (Pi 5 ARM64, 2 GiB / 2-core, `MemorySwapMax=0`) | `MiniCPM5-1B-Q8_0` (Accuracy Ref) | `MiniCPM5-1B-Q4_K_M` (Primary Deployment) |
|---|---|---|
| **Bench 200q (Arm G v2)** | **200 / 200 (100.0%)** | **199 / 200 (99.5%)** (`signal_before_event-037` flip) |
| **Unseen `stress_100` (v2)** | **100 / 100 (100.0%)** | **100 / 100 (100.0%)** (`80/80` ans, `20/20` TRR, `0/80` FRR, `100/100` NumberAudit) |
| **Bench 200q Model p50 / p95** | `1399.2 ms` / `~2.4 s` | `1979.3 ms` / `3965.8 ms` |
| **`stress_100` Total p50 / p95** | `421.7 ms` | `560.0 ms` / `4011.0 ms` |
| **LLM-only Cgroup Peak** | `~2048 MiB` | **`1035.1 MiB`** (200q) / **`888.4 MiB`** (`stress_100`) |
| **Full Offline Stack Co-Residency** | Does not fit in 2 GiB | **PASS** (`1993.2 MiB` cold-cache / `1369.4 MiB` warm offline `unshare -r -n`) |
| **Live Voice-to-Voice E2E (LLM loaded)** | N/A | **`4.25 s`** (`498.9 ms` ASR → `1162.9 ms` Ask+Q-SIG+CEL → `1816.2 ms` TTS TTFA) |
| **Peak SoC Temp / Throttling** | `69.4 °C` / `0x0` | `67.8–71.6 °C` / **`0x0`** (`pauses=0`) |

## Artifacts

- Cold-cache co-residency (`1993.2 MiB` peak): `results/pi5/coresidency_q4km/coresidency_q4km.json`
- Offline `unshare -r -n` (`lo`-only) co-residency (`1369.4 MiB` peak): `results/pi5/coresidency_q4km_offline/coresidency_q4km_offline.json`
- `Q4_K_M` 200q Arm G v2 (`199/200`, `1035.1 MiB` peak): `results/pi5/round2_arm_g_1b_q4km/agreement_arm_g_1b_q4km.json`
- `Q4_K_M` `stress_100` v1 (`98/100`, caught WP1 router fallback regression): `results/pi5/round2_arm_g_1b_q4km/stress_100_arm_g_1b_q4km.json`
- `Q4_K_M` `stress_100` v2 (`100/100`, post-WP1 fix): `results/pi5/round2_arm_g_1b_q4km/stress_100_arm_g_1b_q4km_v2.json`
