# Day 1d: VehicleGPT arm F on Raspberry Pi 5 at 1.5 GHz

Status: both runs completed (200 questions each, `SCOPE_RC=0`, no OOM kill, no pauses). The clock stayed at 1.5 GHz for the whole of both runs (section 1), so the results below are "fixed 1.5 GHz".

## 0. Code change: arm F

Arm F = arm E, with one change: `signal_before_event` is one `/completion` call instead of two.

- `bench/compact.py`: `EVENT_SIGNAL_PAIR_GRAMMAR` generates ` "EVENT", "signal": "SIGNAL"`. `scaffold_f()` returns the head `{"tool": "signal_before_event", "arguments": {"event_type":` and the tail `, "day": "D", "minutes_before": M}}`. Other families delegate to `scaffold()` (E's path).
- `bench/run_eval.py`: `arm_scaffold_f()` (a copy of `arm_scaffold`; `n_predict` 40 for the pair, 24 otherwise). `ARMS["F"]="scaffold_f"` added. Arms C, D and E are unchanged.
- Argument order differs from C (`event_type, signal, day, minutes_before`). `canon()` sorts keys, so scoring is order-independent (checked in a unit test).
- Tests: laptop `python3 -m unittest discover -s tests` gives **77 tests, all OK** (69 before, plus 8 new arm F tests). The same suite also passes on the Pi (`OK`). Repo rsynced to `~/vehiclegpt/repo`.

## 1. Clock and thermal

Gates (laptop `sensors | grep Tctl`: Tctl +42.4 C, below 85 C).

Pi state before the run (14:22 IST): `scaling_governor=performance`, `scaling_max_freq=1500000`, `measure_clock arm` 1.5 GHz, 44.4 C, `get_throttled` 0x0. Driver pre-run gate: run 1 46.1 C / 0x0; run 2 63.1 C / 0x0 (both below 75 C).

**What `rakshak_thermald` does** (read-only, `~/rakshak-pi/rakshak_thermald.py`): it samples `thermal_zone0`, and its 3-sample mean drives `scaling_max_freq` in 100 MHz steps. Mean >= 68 C steps the cap down, mean >= 73 C drops it to the 1500 MHz floor, and mean <= 60 C for 10 s steps it back up, to `--ceiling` (the service runs with `--ceiling 2400 --floor 1500`). So it restores the cap to 2400 MHz (the ceiling) after cooling. Its internal state at the start was `cap 2400, at ceiling`, while sysfs held 1500000 (set by hand). The daemon writes only on transitions, so a rise above 1.5 GHz would need a 68 C mean first (its first step would write 2300 MHz).

Neither run reached that threshold. Thermal CSV (`raw/thermal/`):

| Run | Samples | Temp min / max C | cap MHz (values) | freq MHz min / max | Share at 1500 MHz | throttled |
|---|---|---|---|---|---|---|
| 1B Q8_0, arm F | 453 | 44.1 / 65.0 | 1500 only | 1500 / 1500 | 100% | 0x0 only |
| 2B Q4_K_M, arm F | 1326 | 52.4 / 65.0 | 1500 only | 1500 / 1500 | 100% | 0x0 only |

Post-run: run 1 60.9 C, 0x0, 1.5 GHz; run 2 61.5 C, 0x0, 1.5 GHz. Final `scaling_max_freq` 1500000.

## 2. Run 1: MiniCPM5-1B Q8_0, arm F, 200 questions (fixed 1.5 GHz)

| Metric | Value |
|---|---|
| Correct | 83.0% (166/200) |
| Valid | 100.0%; errors 0; fallbacks 0 |
| Latency p50 / p95 / max | 1.976 s / 3.480 s / 4.795 s |
| Driver wall time | 470 s |
| memory.peak | 1,297,645,568 B (1.21 GiB), under the 2 GiB scope |
| Median prompt_n / predicted_n | 58 / 9 (sums over that question's completion calls) |
| Median prompt_ms / predicted_ms | 1195.8 / 898.9 |

Per family (p50 / p95 s, n=40 each):

| Family | Calls | p50 | p95 |
|---|---|---|---|
| compare_modes | 1 | 1.938 | 2.211 |
| find_events | 1 | 2.263 | 2.498 |
| largest_daily_drop | 1 | 1.889 | 1.994 |
| signal_before_event | 1 (was 2 in E) | 3.341 | 3.567 |
| signal_daily_mean | 1 | 1.862 | 2.198 |

**Q8 arm F against the 2 s target: p50 1.976 s is under 2 s, but p95 3.480 s is not.** The tail is still `signal_before_event`: its p50 is 3.34 s with one call, against 3.44 s with two calls in E. The cause of the remaining gap was not measured.

Disagreements (1B Q8, against the existing E and C records in `pi_day1c/raw/run1/MiniCPM5-1B-Q8_0.jsonl`):

- **F vs E:** predictions differ in 1 of 200 (`signal_before_event-037`). F is right (`soc_pct`) and E is wrong (`speed_kmh`). F is never wrong where E is right. Both are wrong in 34 questions.
- **F vs C:** predictions differ in 3 of 200. F is never right where C is wrong (0). C is right and F is wrong in 1 (`signal_before_event-036`, F picks `speed_kmh`, gold `battery_temp_c`). Both wrong in 33.
- Up to 5 examples of the F vs C differences (each is the only one of its kind):
  - `signal_before_event-036`: gold battery_temp_c; F speed_kmh (wrong); C battery_temp_c (right).
  - `compare_modes-016`: gold soc_pct; F speed_kmh (wrong); C battery_temp_c (wrong).
  - `compare_modes-020`: gold soc_pct; F speed_kmh (wrong); C battery_temp_c (wrong).
  - F vs E: `signal_before_event-037`: gold soc_pct; F soc_pct (right); E speed_kmh (wrong).

## 3. Run 2: MiniCPM5-2B Q4_K_M, arm F, 200 questions (fixed 1.5 GHz)

The model loaded and ran in the 2 GiB scope. Not OOM-killed, but the peak is at the cap.

| Metric | Value |
|---|---|
| Correct | 93.5% (187/200) |
| Valid | 100.0%; errors 0; fallbacks 0 |
| Latency p50 / p95 / max | 6.242 s / 8.684 s / 28.227 s |
| Driver wall time | 1374 s; server load 41.1 s |
| memory.peak | **2,147,729,408 B (2.00 GiB, at the MemoryMax of the scope)**, no OOM |
| Median prompt_n / predicted_n | 58 / 9 |
| Median prompt_ms / predicted_ms | 4886.8 / 1475.7 |

Per family (p50 / p95 s, n=40 each): compare_modes 5.980 / 6.896; find_events 6.537 / 7.255; largest_daily_drop 6.058 / 6.453; signal_before_event 8.567 / 8.799; signal_daily_mean 5.931 / 6.816.

There is no CPU C or E reference for 2B, so no disagreement count is given. The brief's reference, 2B arm C at 94.5% on 200 questions on GPU, is a different device; 93.5% here is 1.0 point below it and is not directly comparable.

## 4. Raw data

- `raw/run1/MiniCPM5-1B-Q8_0.jsonl`, `raw/run1/logs/` (server log)
- `raw/run2/MiniCPM5-2B-Q4_K_M.jsonl`, `raw/run2/logs/` (server log)
- `raw/thermal/day1b-MiniCPM5-1B-Q8_0-20261121-142245.csv` and `.log`; `raw/thermal/day1b-MiniCPM5-2B-Q4_K_M-20261121-143035.csv` and `.log`
- `raw/driver_logs/run1.driver.log`, `run2.driver.log` (pre/post temp, throttled, clock, MEMORY_PEAK_BYTES)

Run commands (Pi): `ARMS=F ~/vehiclegpt/repo/bench/pi_run_day1b.sh MiniCPM5-1B-Q8_0 ~/vehiclegpt/results/day1d/run1 0`, then the same with `MiniCPM5-2B-Q4_K_M` and `results/day1d/run2`, chained under `setsid`. Runs were sequential on cores 2,3 (`taskset`), 2 threads, ctx 2048, `-ngl 0`, port 8090, via `thermal_run.py` with the 2 GiB no-swap scope.

## 5. Caveats

- The run uses the existing `pi_run_day1b.sh` driver, so the thermal CSV names still carry the `day1b-` prefix.
- The clock result depends on thermald's 68 C threshold not being crossed. Max temperature was 65.0 C in both runs, so the 1.5 GHz cap was never changed; this is a fact of the runs, not a guarantee.
- The 2B max latency is 28.2 s, a single outlier whose cause was not investigated; p95 is 8.7 s.
