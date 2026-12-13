# VehicleGPT Round 2: handoff (22 Nov 2026)

Tata Elxsi TELIPORT Season 4, Case Study 5. Team "Highest in the Room" (KPRIET).

**Round 2 deadline: 13 Dec 2026.** Deliverables:
- 10-slide PPT with an implementation roadmap;
- demo video;
- prototype.

**Roadmap and checklist:** issue #2 (https://github.com/Sachin0496/vehicle-information-slm/issues/2).

## Where everything is

| What | Where |
|---|---|
| Code and results | branch `pi/request-path` (commit `f03bf28`); `main` has PR #1 merged |
| Plan, research digests | `docs/teliport/round2/` (PLAN.md, RESEARCH*.md, MACH_E_DECODE_REPORT.md) |
| Round 1 submission | `docs/teliport/round1/` |
| Pi 5 results | `results/pi5/day1` (llama-bench), `day1b` (arms C/D/E), `day1c` (clock problem), `day1d` (arm F at 1.5 GHz, 2B run), `day1e` (2B diagnosis) |
| Benchmark arms | `bench/run_eval.py` (arms A–F), `bench/compact.py` (slot extraction, scaffolds, grammars) |
| Demo v1 | `demo/` (store, tools, pipeline, render, server, tests); status in `results/demo_v1/STATUS.md` |
| Mach-E decoder and data | `tools/mach_e/`, `data/mach_e/` |
| Large local files (not in git) | `~/Documents/Development/teliport-s4/round2/`: `models/` (MiniCPM5-1B Q8_0), `quant/` (2B F16 + 2B Q4_0), `llamacpp-laptop/`, `mach_e/data/` |

## Key results (measured)

| Setup | Correct (200 q) | p50 | p95 | Peak memory |
|---|---|---|---|---|
| Pi 5, 1B Q8_0, arm C (full JSON), clock 1.5–2.4 GHz | 83.5% | 5.26 s | 6.16 s | – |
| **Pi 5, 1B Q8_0, arm F (single-call scaffold), fixed 1.5 GHz** | **83.0%** | **1.98 s** | 3.48 s | ~1.0 GiB |
| Pi 5, 2B Q4_K_M, arm F, fixed 1.5 GHz | 93.5% | 6.24 s | 8.68 s | 2.00 GiB (cap) |

- **Decoding is deterministic across devices.** Pi arm C reproduced the GPU accuracies exactly.
- **The arm-F tail is `signal_before_event`** (p50 3.34 s): more output tokens, because event names are long.
- **2B slowness is not memory thrashing:** capped and uncapped speeds are the same, at about 15 tok/s prefill and 6.7 tok/s decode. The Q4_K_M kernel path is the suspect; the Q4_0 test is pending.
- **Grammar overhead is negligible** (+0.2% per token).

## Gotchas (each cost us a run)

1. **Keep the `<s>` text from `/apply-template`.** Stripping it dropped accuracy from 80% to 37.5%.
2. **Call `/apply-template` with `chat_template_kwargs: {"enable_thinking": false}`**, exactly as arm C does.
3. **End the scaffold head at the colon** (`"signal":`). The grammar supplies ` "value"`. Ending at an opening quote breaks the token boundary and the model picks the first enum value.
4. **Use the pinned llama.cpp commit `184862801a8747ca9fc0a84501419581aa9d37aa`.** The demo regression (138/200 vs 166/200, falling back to `speed_kmh`) appeared when the demo used another binary (`~/.cache/axiom-llama/.../llama-b11998`) and its own prompt code. Not yet fixed.
5. **Bench questions spell out ISO dates and minutes.** Regex extraction is 100% on this set. Real users need a relative-date resolver.
6. **Pack current in the Mach-E data is stuck at −750 A** (DBC minimum). Do not integrate energy from it.

## Raspberry Pi 5 access and rules

- **SSH:** `ssh -i ~/.ssh/pi5 -o IdentitiesOnly=yes -o HostKeyAlias=pi5.local hermoine@192.168.29.39`. `pi5.local` stopped resolving, so use the IP with the alias; host keys and the MAC were verified.
- **Hardware:** 4 GB board, no cooler (a household fan helps), USB power, 4× Cortex-A76 (dotprod, no i8mm). The kernel is stock PREEMPT, not RT. The memory cgroup is enabled (`cgroup_enable=memory`).
- **The board is shared with rakshak-edge.** Never touch `~/rakshak-pi`, `~/rakshak-bench` or the rakshak services.
  - `rakshak_thermald` lowers `scaling_max_freq` at ≥68 °C. That is why we fix the clock at 1.5 GHz.
  - Wrap heavy jobs in `python3 ~/rakshak-pi/thermal_run.py --run-dir ~/vehiclegpt/results/thermal --name X -- <cmd>` (pause 75 °C, kill 80 °C).
- **Before benchmarks (Maadhav runs it; it resets on reboot):**
  ```
  ssh -t -i ~/.ssh/pi5 -o HostKeyAlias=pi5.local hermoine@192.168.29.39 'echo 1500000 | sudo tee /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq && echo performance | sudo tee /sys/devices/system/cpu/cpufreq/policy0/scaling_governor'
  ```
- **Run setup:**
  - `systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0`, plus `taskset -c 2,3`, llama-server `build-kai`, `-t 2`.
  - Read `memory.peak` inside the scope.
  - Script: `bench/pi_run_day1b.sh` with `ARMS=...`.
- **Pi Wi-Fi downloads are slow (~0.5 MB/s).** Download on the laptop and scp over the LAN.
- **On the Pi:**
  - `~/vehiclegpt/llama.cpp`: build-kai and build-ref at the pinned commit;
  - `~/vehiclegpt/models`: MiniCPM5-1B Q4_K_M and Q8_0, MiniCPM5-2B Q4_K_M;
  - `~/vehiclegpt/repo`: rsync of the branch.

## Working rules (Maadhav)

- **Never poll.** No sleep/until loops or repeated status checks. One blocking command per step.
- **Commits:** commit very rarely (batched); agents never commit. No posts outside our own repos.
- **Laptop temperature:** check `sensors | grep Tctl` before heavy laptop work; stop at ≥85 °C.
- **Numbers:** never invent numbers. Label estimates.
- **Status updates:** always give an ETA in IST.
- **Cheap models:** Haiku does the build work, Opus orchestrates.

## What can be built now without the Pi (priority order)

| # | Task | Done when |
|---|---|---|
| 1 | **Fix the demo accuracy regression.** Make `demo/` import bench arm-F prompt/scaffold/grammar functions (single source of truth). Run with the pinned llama.cpp built on the laptop. | Demo predictions agree with Pi arm F on ≥195/200; a prompt byte-equality test is added. |
| 2 | **Event type from code** for `signal_before_event` and `find_events` (keywords: overheat/temperature warning → BATTERY_OVERHEAT_WARN; ADAS/disengage/takeover → ADAS_DISENGAGE), with the model as fallback. | Accuracy at least equal to arm F on 200 questions (laptop). Fewer predicted tokens; Pi latency checked later. |
| 3 | **Relative-date resolver** ("yesterday", "last two weeks", "since Monday"), against an explicit reference time and timezone, with refusal on ambiguity. | A test table of ≥30 phrasings; a new paraphrased question set beyond ISO dates. |
| 4 | **"Why did range drop?"** Extend the synthetic generator with known causes (ambient temperature, HVAC load, speed profile) and add a `explain_change` tool that decomposes the change (regression on rollups) into an envelope; render a cause chart in the parked card. | It recovers the injected coefficients within a stated tolerance; 20 new questions with gold answers. |
| 5 | **Trip segmentation and anomaly detection.** Speed-only highway-like/urban-like/unknown labels; thresholds with hysteresis plus residual CUSUM for drift; detected events stored with detector version. | It flags injected step and drift at the right times; false alarms measured on clean trips. |
| 6 | **Pre-event buffer replay:** full-rate frames N s before each warning; a "what happened before" card with a mini chart. | Replay for the overheat events in the synthetic data. |
| 7 | **Voice on the laptop.** Push-to-talk ASR (Moonshine Tiny vs Vosk small) and Matcha-TTS (Sherpa-ONNX), speaking only rendered text; a mic button in the UI. | WER and latency on 30 recorded commands; first-audio latency measured. |
| 8 | **Safety and security proofs (laptop or VM):** netns no-network run, a vcan replay with listen-only capture, a signed-bundle manifest and corrupt-bundle rejection, a prompt-injection test with vehicle strings. | Each has a script and a captured output for the slides. |
| 9 | **Gold-set tooling:** a form or CSV template for 150–250 human-written questions with two reviewers, plus a kappa script. Humans write the questions; agents must not invent them. | Template and scorer ready. |
| 10 | **Slides v0:** a 10-slide outline from `RESEARCH.md` §7 with the measured numbers above, and the architecture diagram. | A draft deck with every number traced to `results/`. |

## Waiting on the Pi
- **2B Q4_0:** scp `teliport-s4/round2/quant/MiniCPM5-2B-Q4_0.gguf` (sha256 `52829c7474aef65d0aa4e6580e383849fe2e30b5f61f725aca2202a8d759a762`) to the Pi, run llama-bench (kai/ref, capped) and arm F on 200 questions.
- **Re-measure arm F** after task 2 (event type from code).
- **Full demo** on the Pi (offline acceptance test).
