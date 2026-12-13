# Day 1c: VehicleGPT on Raspberry Pi 5 at a fixed 2.0 GHz (PARTIAL)

Status: run 1 (MiniCPM5-1B Q8_0, arms C and E, 200 questions) completed. Run 2 (MiniCPM5-2B Q4_K_M, arm E) was NOT run, because the CPU clock was not held at 2.0 GHz (section 1). The run 1 numbers below are therefore not at a fixed clock and must not be read as fixed-2.0 GHz results.

## 1. Clock verification

| Check | Time (IST) | governor | scaling_max_freq | Result |
|---|---|---|---|---|
| Before run 1 | 13:32 | performance | 2000000 kHz | pass; temp 49.9 C, throttled 0x0, arm 2000 MHz |
| After run 1 | 13:59 | performance | 1500000 kHz (driver post-check showed 1500 MHz) | fail |
| Before run 2 (check) | about 14:01 | performance | 1700000 kHz | fail; run 2 not started |

Cause: `~/rakshak-pi/rakshak_thermald.py` steps `scaling_max_freq` down with temperature, and the CSV `cap` column shows the cap moving between 1500 and 2300 MHz during run 1. Maadhav's 13:32 fix (performance / 2000000) did not hold for the duration of the run. I did not touch the rakshak service, as instructed.

Run 1 thermal CSV (`raw/thermal/day1b-MiniCPM5-1B-Q8_0-20261121-133244.csv`, 1548 samples): actual clock 1500 MHz in 1188 samples (77%), 1600 MHz in 243, 2000 MHz in 83, and 1700 to 2300 MHz in the rest. Throttled 0x0 in every sample.

## 2. Run 1: MiniCPM5-1B Q8_0, arms C and E, 200 questions

Latency is wall time per question. For E, token counts and times are sums over that question's completion calls (1 call for four families, 2 calls for signal_before_event).

| Arm | Correct % | Valid % | p50 s | p95 s | max s | median prompt_n | median predicted_n | median prompt_ms | median predicted_ms |
|---|---|---|---|---|---|---|---|---|---|
| C | 83.5 | 100.0 | 5.709 | 6.615 | 7.458 | 44 | 47 | 883.1 | 4855.3 |
| E | 82.5 | 100.0 | 1.970 | 3.565 | 3.688 | 60 | 9 | 1201.6 | 901.6 |

Errors 0, fallbacks 0 in both arms.

Answer to the brief's question: Q8 arm E has p50 under 2 s (1.970 s, barely), but p95 is 3.565 s, not under 2 s. This was measured at a mostly 1500 MHz clock, not 2.0 GHz.

## 3. Arm E per-family breakdown (run 1)

| Family | Calls | n | p50 s | p95 s |
|---|---|---|---|---|
| compare_modes | 1 | 40 | 1.933 | 2.204 |
| find_events | 1 | 40 | 2.251 | 2.491 |
| largest_daily_drop | 1 | 40 | 1.885 | 1.981 |
| signal_before_event | 2 | 40 | 3.440 | 3.671 |
| signal_daily_mean | 1 | 40 | 1.830 | 2.189 |

The tail is the two-call family. signal_before_event is about 1.8x the p50 of the one-call families, and all 10 slowest questions are in it.

Slowest 10 questions, arm E:

| # | Question id | Family | Calls | Latency s | prompt_n | predicted_n | Correct |
|---|---|---|---|---|---|---|---|
| 1 | signal_before_event-018 | signal_before_event | 2 | 3.688 | 91 | 21 | yes |
| 2 | signal_before_event-032 | signal_before_event | 2 | 3.681 | 81 | 19 | yes |
| 3 | signal_before_event-039 | signal_before_event | 2 | 3.670 | 82 | 19 | yes |
| 4 | signal_before_event-008 | signal_before_event | 2 | 3.647 | 80 | 19 | yes |
| 5 | signal_before_event-029 | signal_before_event | 2 | 3.642 | 82 | 19 | no |
| 6 | signal_before_event-003 | signal_before_event | 2 | 3.639 | 82 | 19 | no |
| 7 | signal_before_event-009 | signal_before_event | 2 | 3.625 | 81 | 19 | no |
| 8 | signal_before_event-002 | signal_before_event | 2 | 3.613 | 80 | 19 | yes |
| 9 | signal_before_event-013 | signal_before_event | 2 | 3.599 | 79 | 19 | yes |
| 10 | signal_before_event-034 | signal_before_event | 2 | 3.567 | 82 | 18 | yes |

## 4. E vs C disagreements (run 1)

The assembled prediction differs in 4 of 200 questions.

- C right, E wrong: 2 (signal_before_event-037 and signal_before_event-036; E picks speed_kmh).
- E right, C wrong: 0.
- Both wrong: 2 (compare_modes-016 and compare_modes-020; gold soc_pct, C picks battery_temp_c, E picks speed_kmh).

## 5. Memory and temperature (run 1)

- memory.peak (scope, end of run): 1,056,129,024 bytes (about 1007 MiB), under the 2 GiB cap, no OOM.
- Temperature during run: 49.6 to 71.6 C (thermal_run max_temp_c 71.6). No pauses, no kills.
- Clock during run: 1500 to 2300 MHz (see section 1).
- Throttled: 0x0 in every sample.
- Driver wall time 1609.2 s.

## 6. Run 2: not run

MiniCPM5-2B-Q4_K_M download is complete and verified: 1,561,318,368 bytes, sha256 `ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd` (matches). The model is at `~/vehiclegpt/models/MiniCPM5-2B-Q4_K_M.gguf`. Run 2 is blocked only by the clock check. Once `scaling_max_freq` is back at 2000000 with performance governor, run 2 can start with the same driver:

```
ARMS=E ~/vehiclegpt/repo/bench/pi_run_day1b.sh MiniCPM5-2B-Q4_K_M ~/vehiclegpt/results/day1c/run2 0
```

Its accuracy, p50, p95 and memory.peak are not available.

## 7. Commands

Laptop CPU check: `sensors | grep Tctl` gave Tctl +44.6 C.

Pi, before run 1 (13:32): `cat /sys/devices/system/cpu/cpufreq/policy0/{scaling_governor,scaling_max_freq}` gave performance / 2000000; `vcgencmd measure_temp; vcgencmd get_throttled; vcgencmd measure_clock arm` gave 49.9 C, 0x0, 2000 MHz.

Run 1 (driver started in background; completion awaited with `tail --pid`):
```
ARMS=C,E nohup ~/vehiclegpt/repo/bench/pi_run_day1b.sh MiniCPM5-1B-Q8_0 ~/vehiclegpt/results/day1c/run1 0 > ~/vehiclegpt/results/day1c/run1/driver.log 2>&1 &
tail --pid=28560 -f /dev/null
```
The driver runs `thermal_run.py --run-dir ~/vehiclegpt/results/thermal` around `systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0` with `taskset -c 2,3`, `llama-server` from `build-kai`, `--threads 2 --ngl 0 --ctx 2048`.

Code check: sha256 of `bench/run_eval.py` and `bench/compact.py` matched the laptop branch `pi/request-path`.

## 8. Raw data

- `raw/run1/MiniCPM5-1B-Q8_0.jsonl` (200 C and 200 E records, plus summary)
- `raw/run1/driver.log`
- `raw/run1/logs/MiniCPM5-1B-Q8_0__pi5-cpu2.server.log`
- `raw/thermal/day1b-MiniCPM5-1B-Q8_0-20261121-133244.csv` and `.log`
