# Pi 5 retune: flash-attention/KV grid, v4 0.6B check, per-stage voice timing

Date: 2026-12-06 (IST). Host: Pi 5, 4 GB, passive (no cooler). Cap: `systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p AllowedCPUs=2-3`, `-t 2`, repack on. llama.cpp build-ref (commit 1848628), `llama-server` sha256 90cce4e7…. Results: `results/pi5/retune/`, `results/pi5/voice_stages/` (each with `.run-manifest.json`). Harness now: `bench/pi5_experiments.py` (`grid`, `v4` and `bench` subcommands; `--dry-run` prints the server command lines) on `bench/pi5_ops.py`. It replaces the per-experiment scripts and shell drivers that produced the results below. The voice stage-timing runner was removed; its committed results in `results/pi5/voice_stages/` stand.

## Step 4a: shipped MiniCPM5-1B-fastcall-v2-Q4_0 (sha 306fed4e…), 300 dev items, same order, 2 warm-ups discarded

| cell | p50 ms | p95 ms | p99 ms | exact call | gold mismatches |
|---|---|---|---|---|---|
| fa on, q8_0 KV (shipped) | 1399.6 | 2236.3 | 2443.7 | 300/300 | 0 |
| fa on, f16 KV | 1408.8 | 2390.4 | 2640.0 | 300/300 | 0 |
| fa off, f16 KV | 1498.4 | 2167.7 | 2373.2 | 300/300 | 0 |
| fa off, q8_0 KV | infeasible: server exits (quantized V cache needs flash attention) | | | | |

All feasible cells give byte-identical raw outputs. Memory peak (cgroup) about 780-790 MiB. The grid run saw clock dips to 1000 MHz and throttle flags (0x80008, 0xe0008), so cell timings carry thermal noise. The shipped cell is the best measured.

## Step 4b: llama-bench (-t 2, pp256, tg16, r3)

| model | fa | pp256 t/s | tg16 t/s |
|---|---|---|---|
| MiniCPM5-1B-fastcall-v2-Q4_0 | off | 46.9 | 14.3 |
| MiniCPM5-1B-fastcall-v2-Q4_0 | on | 69.6 | 16.2 |
| Qwen3-0.6B v3 fastcall Q4_0 | off | 53.7 | 17.8 |
| Qwen3-0.6B v3 fastcall Q4_0 | on | 95.1 | 23.0 |
| Qwen3-0.6B v4 postrlvr Q4_0 | off | 53.7 | 18.0 |
| Qwen3-0.6B v4 postrlvr Q4_0 | on | 95.4 | 23.3 |

## Stream A addition: v4 Qwen3-0.6B champion, -fa on vs off

Prompt format from `bench/eval_v4_pi5_q4.py` (enable_thinking=False, stop on `<|im_end|>`/newline, greedy, n_predict 24), `n_probs=0`, default f16 KV for both settings. 256 audit items, 2 warm-ups discarded. GGUF sha256 b8c7585c… verified on the Pi.

| fa | p50 ms | p95 ms | p99 ms | exact |
|---|---|---|---|---|
| on | 1458.6 | 1854.9 | 1941.1 | 225/256 |
| off | 1800.9 | 2255.9 | 2554.1 | 226/256 |

Answer: v4 0.6B does not reach p50 < 1.0 s on this Pi with either fa setting. Its best p50 is 1.46 s (fa on). Clock held at 1500 MHz. The two fa arms differ on 2 of 256 predictions, and exact counts differ by one.

## Step 5: per-stage voice timing (n=40, Matcha clean audio, shipped LLM, no model changes)

| stage | p50 ms | p95 ms |
|---|---|---|
| audio end -> VAD end-of-speech | 3.3 | 3.7 |
| ASR final (Zipformer, catalogue hotwords) | 378.1 | 593.5 |
| LLM tool call (fast_call) + parse | 1092.4 | 1453.5 |
| tool + render | 1.2 | 3.4 |
| TTS first audio (Matcha first clause, n=39) | 642.7 | 1239.4 |
| cumulative to first audio (n=40) | 2237.8 | 2777.5 |

VAD found a segment in 40/40 utterances. Tool call matched gold on 72.5% of ASR transcripts (ASR errors). One utterance had no date slot after ASR and was counted as a failed call, not a crash. Memory peak 1401.6 MiB, clock 1500 MHz throughout. The cumulative p50 is about 2.2 s, so the 2 s budget is missed at the median, mainly by LLM plus TTS.

## Conclusions

- Keep `-fa on` with q8_0 KV. The "-fa off gives +90% token generation" claim does not reproduce on this build: fa off is slower on pp and tg for all three models.
- fa off plus q8_0 KV is not a valid cell in this build.
- v4 0.6B is not sub-second on the Pi (p50 1.46 s, fa on).
- Voice cumulative first-audio p50 is 2.24 s, dominated by LLM and TTS.
