# Day 1e: why 2B is slow on the Pi 5, and a Q4_0 build (PARTIAL, Pi paused)

Status: the Pi was paused by the coordinator after step 1 was partly done. Step 1 is incomplete (build-ref capped not run). Steps 3 and 4 were NOT run. Step 2 (laptop Q4_0) is in progress; see section 3.

Pi state at the start of step 1: `measure_temp` 43.9 C, `get_throttled` 0x0, `measure_clock arm` 1.5 GHz, `scaling_max_freq` 1500000, governor performance.
Laptop: Tctl +42.6 C before the download; +41.1 C at the start of the quantize step.

## 1. Diagnosis (Pi, llama-bench, `-t 2 -p 58 -n 9 -r 3 -o json`, `taskset -c 2,3`)

Commands: `~/vehiclegpt/day1e/diag.sh <label> <bindir> <model> <outdir> <capped>`; the capped run uses `systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0`. The per-process rusage was read with `~/vehiclegpt/day1e/rusage.py`.

| Run | Binary | Cap | pp58 tok/s (stddev) | tg9 tok/s (stddev) | memory.peak | memory.stat file / anon | cgroup pgmajfault | process majflt / minflt / maxrss | memory.events |
|---|---|---|---|---|---|---|---|---|---|
| kai_capped | build-kai | 2 GiB, no swap | 15.113 (0.075) | 6.727 (0.018) | 2,020,835,328 B | 444,661,760 / 557,056 | 3,656 | 593 / 145,299 / 3,047,328 KB | max 0, oom 0, oom_kill 0 |
| kai_uncapped | build-kai | none (taskset only) | 15.177 (0.005) | 6.737 (0.013) | not meaningful (see note) | not meaningful | not meaningful | 0 / 138,556 / 3,060,016 KB | not meaningful |
| build-ref capped | build-ref | 2 GiB | NOT RUN | NOT RUN | | | | | |

Raw: `~/vehiclegpt/day1e/diag_kai_capped/` and `~/vehiclegpt/day1e/diag_kai_uncapped/` on the Pi (json, stderr log, memory.stat, memory.events). These were not copied to the laptop, so the raw files are on the Pi only.

Notes:
- The uncapped run shows `MEMPEAK=1600126976`. That is the cgroup of the calling session, not of the benchmark, because no scope was created. Ignore it.
- The stderr grep for `KleidiAI|REPACK` matched nothing. The buffer-type lines were not identified in this step, so the KleidiAI/REPACK buffer question is still open.

Reading so far:
- Capping made no measurable difference. Capped and uncapped pp58 are 15.11 vs 15.18 tok/s and tg9 6.73 vs 6.74 tok/s, within about 0.5%.
- Under the cap the cgroup had 3,656 major faults and the process 593, against 0 in the uncapped process. That is not heavy thrashing, and the cap did not slow the bench. Hypothesis (a) is not supported by these numbers.
- The cap is also not the explanation for the in-server numbers. The server medians are prompt_ms 4887 for 58 tokens (about 12 tok/s, against 15.1 here), and predicted 9 tokens in 1476 ms (about 6.1 tok/s, against 6.7). The gap between server and bench was not diagnosed.
- Hypothesis (b), the Q4_K_M kernel path, was not tested in this step. It needs the Q4_0 benchmark, which is paused.

## 2. Q4_0 (pending)

Pending the laptop download, verification and quantize. See section 3 once written.

## 3. Laptop Q4_0 provenance (done)

Working dir: `/home/maadhav/Documents/Development/teliport-s4/round2/quant/`
- F16: `MiniCPM5-2B-F16.gguf` from `https://huggingface.co/openbmb/MiniCPM5-2B-GGUF/resolve/main/MiniCPM5-2B-F16.gguf`. Size 5,039,006,688 bytes (matches). sha256 `0ffba3682a853295566b98bc38c0ab755d6b2d91b994bc031ed727a08cfcdf25` (matches). Kept on disk (not deleted).
- llama.cpp: commit `184862801a8747ca9fc0a84501419581aa9d37aa`, shallow fetch into `quant/llama.cpp-src`. Built `llama-quantize` only, CPU-only (`GGML_NATIVE=ON`, CUDA/Vulkan/HIP off, server/examples/tests off), `cmake --build build --target llama-quantize -j4`.
- Quantize command: `./llama.cpp-src/build/bin/llama-quantize MiniCPM5-2B-F16.gguf MiniCPM5-2B-Q4_0.gguf Q4_0`. Output: quant size 1416.41 MiB (4.72 BPW), 381 tensors, quantize time 8.9 s, exit 0.
- Q4_0 output: `quant/MiniCPM5-2B-Q4_0.gguf`, 1,490,355,168 bytes, sha256 `52829c7474aef65d0aa4e6580e383849fe2e30b5f61f725aca2202a8d759a762`.
- Pi-side verification of the Q4_0 file (scp to `~/vehiclegpt/models/`, sha256 check) NOT done, because the Pi was paused.
- Laptop Tctl: +42.6 C before the download, +41.1 C at build start, +53.5 C during the download, 47 C before quantize, +50.1 C after.

## 4. Full benchmark, Q4_0 llama-bench, raw comparison (NOT RUN)

Not run. The Pi was paused before steps 3 and 4.

## 5. Commands

Pi (run from the laptop via ssh with `-i ~/.ssh/pi5 -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 -o HostKeyAlias=pi5.local hermoine@192.168.29.39`):
- `~/vehiclegpt/day1e/diag.sh kai_capped ~/vehiclegpt/llama.cpp/build-kai/bin ~/vehiclegpt/models/MiniCPM5-2B-Q4_K_M.gguf ~/vehiclegpt/day1e/diag_kai_capped 1`
- `~/vehiclegpt/day1e/diag.sh kai_uncapped ~/vehiclegpt/llama.cpp/build-kai/bin ~/vehiclegpt/models/MiniCPM5-2B-Q4_K_M.gguf ~/vehiclegpt/day1e/diag_kai_uncapped 0`
