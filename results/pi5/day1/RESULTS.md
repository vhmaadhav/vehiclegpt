# VehicleGPT Pi 5 (4 GB) raw llama.cpp speed and memory, day 1

Model: openbmb MiniCPM5-1B, GGUF Q4_K_M and Q8_0. Runs: 2026-11-20, Pi at 192.168.29.39 (HostKeyAlias pi5.local, pi5.local itself does not resolve).

## Summary (within 2 GiB cap, all 4 runs OOM-free)

| Build | Quant | pp45 tok/s | tg47 tok/s | pp45+tg47 tok/s | Estimate A (45/pp + 47/tg, s) | Estimate B (45/pp + 15/tg, s) |
|---|---|---|---|---|---|---|
| build-kai | Q4_K_M | 67.54 | 20.31 | 30.48 | 2.981 | 1.405 |
| build-ref | Q4_K_M | 61.14 | 20.27 | 26.84 | 3.054 | 1.476 |
| build-kai | Q8_0 | 130.65 | 14.11 | 25.70 | 3.676 | 1.408 |
| build-ref | Q8_0 | 82.88 | 13.53 | 20.38 | 4.016 | 1.652 |

Best for latency within 2 GiB: build-kai Q4_K_M (lowest A and B times, peak 650 MiB). Note the KleidiAI advantage on Q4_K_M is small and only partial (see Anomalies), and build-kai Q8_0 ties Q4 on B.

## Environment freeze

- Pi: Raspberry Pi 5 Model B Rev 1.1, 4 GB RAM, Cortex-A76 x4, Debian 13.
- Kernel: 6.18.50+rpt-rpi-2712.
- gcc 14.2.0 (Debian 14.2.0-19), cmake 3.31.6, git 2.47.3.
- llama.cpp: `git clone --depth 1 https://github.com/ggml-org/llama.cpp`, HEAD `184862801a8747ca9fc0a84501419581aa9d37aa` (commit 2026-11-20, "gemma4: Optimized prompt processing for multi-seq queries (#32342)"). Build string in llama-cli: `b1-1848628`.
- Configure flags:
  - build-kai: `cmake -S . -B build-kai -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_CPU_KLEIDIAI=ON`
  - build-ref: `cmake -S . -B build-ref -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_CPU_KLEIDIAI=OFF`
  - Build: `cmake --build <dir> -j2 --target llama-bench llama-server llama-cli`
  - Option names were accepted as written (configure exited 0). The clone's CMakeLists.txt marks `LLAMA_CURL` as deprecated (`llama_option_depr(WARNING LLAMA_CURL)`); the flag was still passed, as briefed.
  - CMakeCache confirms `GGML_CPU_KLEIDIAI:BOOL=ON` (kai) and `OFF` (ref).
- Model sha256 (local, matched to HF LFS oid):
  - MiniCPM5-1B-Q4_K_M.gguf: 688,065,920 bytes, sha256 `81b64d05a23b17b34c475f42b3e72fbde62d4b92cc34541f7a8031d0752deafa` (LFS oid match)
  - MiniCPM5-1B-Q8_0.gguf: 1,153,529,216 bytes, sha256 `0dc7638539067268774c275a14a6ec9c7e01f7eeb2cff606c8590361fa527e4c` (LFS oid match)
- Run settings: `taskset -c 2,3`, `llama-bench -t 2 -p 45 -n 47 -pg 45,47 -r 5 -o json`, inside `systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0`, `MemorySwapMax=0`.

## Results

Numbers are llama-bench averages over 5 repetitions. sd is stddev in tok/s. Times are per the `pg 45,47` row (avg_ns). Peak is `memory.peak` of the scope cgroup. OOM events from `memory.events` were all 0 (`low 0, high 0, max 0, oom 0, oom_kill 0, oom_group_kill 0`).

| Build | Quant | pp45 tok/s (sd) | tg47 tok/s (sd) | pp45+tg47 tok/s (sd) | pg total time s | memory.peak MiB (bytes) | OOM | Temp pre/post C | Throttle flags | arm clock post GHz |
|---|---|---|---|---|---|---|---|---|---|---|
| build-kai | Q4_K_M | 67.54 (0.10) | 20.31 (0.05) | 30.48 (0.25) | 3.018 | 650 (681279488) | 0 | 43.3/65.3 | 0x0 | 2.40 |
| build-ref | Q4_K_M | 61.14 (0.04) | 20.27 (0.40) | 26.84 (0.99) | 3.432 | 600 (628670464) | 0 | 57.6/67.5 | 0x0 | 2.00 |
| build-kai | Q8_0 | 130.65 (6.34) | 14.11 (0.96) | 25.70 (0.06) | 3.579 | 919 (963608576) | 0 | 46.1/65.9 | 0x0 | 2.40 |
| build-ref | Q8_0 | 82.88 (1.55) | 13.53 (0.23) | 20.38 (0.66) | 4.517 | 986 (1033699328) | 0 | 61.5/65.9 | 0x0 | 2.00 |

Per-run temperature and clock records are in the thermal guard CSVs (`thermal_run/`). Max guard temps: kai Q4 66.65 C, ref Q4 70.5 C, kai Q8 66.1 C, ref Q8 69.95 C.

KleidiAI kernel selection (from `llama-cli -v` load logs, `raw/*.verbose.txt`):

| Build | Quant | CPU_KLEIDIAI buffer | CPU_REPACK buffer | Other |
|---|---|---|---|---|
| build-kai | Q8_0 | 891.70 MiB | 0 | `kleidiai: no compatible q4_k kernels`, `no compatible f32 kernels` |
| build-kai | Q4_K_M | 278.49 MiB | 316.41 MiB | same kleidiai messages; `done_getting_tensors` falls back to CPU for some q4_K tensors |
| build-ref | Q8_0 | 0 | 891.70 MiB | no KleidiAI |
| build-ref | Q4_K_M | 0 | 543.43 MiB | no KleidiAI |

## Estimates (arithmetic from llama-bench, not request-path measurements)

| Build | Quant | A: 45/pp + 47/tg (s) | B: 45/pp + 15/tg (s) |
|---|---|---|---|
| build-kai | Q4_K_M | 2.981 | 1.405 |
| build-ref | Q4_K_M | 3.054 | 1.476 |
| build-kai | Q8_0 | 3.676 | 1.408 |
| build-ref | Q8_0 | 4.016 | 1.652 |

These are estimates. They ignore prompt-template overhead, tokenizer/startup, sampler cost, and any server HTTP overhead. Real request latency needs a request-path measurement, which was not done.

## Anomalies

- Network outage during step 2: the first Q8_0 curl (exit 255) stopped at 204,343,661 bytes. The coordinator restarted it with `nohup curl -L -C - ...` (pid 16472, log `results/dl-q8.log`). That download ran at the same time as the Q4 KleidiAI and Q4 reference benchmarks (approved by the coordinator). It did not cause any guard pause; its effect on the Q4 numbers is not measured.
- The Q8 download completed (1,153,529,216 bytes) before the Q8 benchmarks, and its sha256 matched the LFS oid.
- Thermal guard: no pauses, no kills, all exit codes 0. The thermal guard wrapped `run_bench.sh`, which in turn runs `systemd-run`; the wrapper was used instead of wrapping `systemd-run` directly.
- Governor clock: after the reference runs the arm clock read 2.00 GHz while `get_throttled` stayed 0x0. This is the rakshak governor (>=68 C rule) at work, not firmware throttling. The kai Q8 post reading was 2.40 GHz. Clock is recorded per run above.
- KleidiAI on Q4_K_M is partial: 278.49 MiB of KleidiAI buffer, the rest REPACK or CPU. The `no compatible q4_k kernels` message is for the q4_K type, so the build-kai Q4_K_M win is not a clean KleidiAI q4 kernel result. The Q8_0 win is a full KleidiAI buffer (891.70 MiB).
- Q8 kai prefill was noisy: stddev 6.34 tok/s (samples 120.8 to 135.5).
- Small tooling issues, not affecting results: `bc` is missing on the Pi (gate rewritten with awk); `llama-cli -no-cnv` is not valid in this build (used `--single-turn`); systemd-run prints a harmless warning about environment variable expansion.
- llama-bench json bench rows: `pg 45,47` is reported as a separate row, used for the pp45+tg47 column.

## Commands (in order, abbreviated)

1. Laptop: `sensors | grep Tctl` (42.2 C, OK).
2. Pi: `vcgencmd measure_temp; get_throttled; measure_clock arm; free -m; uname -r; gcc --version; cmake --version; git --version`.
3. Pi: `mkdir -p ~/vehiclegpt/models ~/vehiclegpt/results`; `git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/vehiclegpt/llama.cpp`; `git rev-parse HEAD`.
4. Pi: `python3 ~/rakshak-pi/thermal_run.py --run-dir ~/vehiclegpt/results/thermal --name build-kai -- sh -c "cmake -S . -B build-kai -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_CPU_KLEIDIAI=ON && cmake --build build-kai -j2 --target llama-bench llama-server llama-cli"` (first call; run in the background by the harness, exit 0).
5. Pi: same for build-ref with `-DGGML_CPU_KLEIDIAI=OFF` (exit 0).
6. Laptop: `curl -s https://huggingface.co/api/models/openbmb/MiniCPM5-1B-GGUF?blobs=true` (LFS oids).
7. Pi: `curl -sL -o ~/vehiclegpt/models/MiniCPM5-1B-Q4_K_M.gguf <URL>` (completed), and `curl -sL -o ~/vehiclegpt/models/MiniCPM5-1B-Q8_0.gguf <URL>` (failed at 204 MB, network outage).
8. Pi: `nohup curl -L -C - -o ~/vehiclegpt/models/MiniCPM5-1B-Q8_0.gguf <URL> > ~/vehiclegpt/results/dl-q8.log &` (pid 16472, background).
9. Pi: `python3 ~/rakshak-pi/thermal_run.py --run-dir ~/vehiclegpt/results/thermal --name bench-kai-q4 -- ~/vehiclegpt/run_bench.sh build-kai Q4_K_M` (exit 0, max 66.65 C).
10. Pi: same with `bench-ref-q4 ... build-ref Q4_K_M` (exit 0, max 70.5 C).
11. Pi: `timeout 540 tail --pid=16472 -f /dev/null` (wait for the Q8 curl to exit; it finished with size 1,153,529,216 bytes).
12. Pi: `sha256sum ~/vehiclegpt/models/MiniCPM5-1B-Q8_0.gguf` (matches LFS oid).
13. Pi: `python3 ~/rakshak-pi/thermal_run.py ... --name bench-kai-q8 -- ~/vehiclegpt/run_bench.sh build-kai Q8_0` (exit 0, max 66.1 C); then `bench-ref-q8 ... build-ref Q8_0` (exit 0, max 69.95 C). Both gated on temp < 75 C before each job.
14. Pi: `taskset -c 2,3 llama-cli ... --single-turn -v` verbose load runs for all four builds/quants (kernel selection evidence).
15. Laptop: scp of raw JSON, stderr logs, verbose logs, cfg logs and thermal logs into `raw/` and `thermal_run/`.

`run_bench.sh` (copied to `raw/run_bench.sh`) contains the llama-bench command from the brief, with the same flags, the taskset pinning, and the memory.peak read.
