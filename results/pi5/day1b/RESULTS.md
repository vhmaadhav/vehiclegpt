# Day 1b: request path on Raspberry Pi 5 (MiniCPM5-1B, arms C, D, E)

## Summary

- Arm C (routed + full per-tool JSON schema, the control, unchanged) on the 200-question set: Q8_0 83.5% at p50 5.26 s; Q4_K_M 77.5% at p50 5.36 s.
- Arm D (compact: regex fills dates/minutes, model fills enum fields under a GBNF grammar, bare enum) is fast but poor: Q8_0 42.0% at p50 1.30 s; Q4_K_M 37.0% at p50 1.90 s.
- Arm E (final: templated prompt, fixed JSON prefix, `/completion` with prompt cache, grammar over the enum value) reaches Q8_0 82.5% at p50 1.78 s and Q4_K_M 78.0% at p50 2.44 s.
- Against the brief's criterion ("p50 under 2 s with accuracy >= C"): not met on either model. Q8_0 E is under 2 s but 1.0 point below C (82.5 vs 83.5). Q4_K_M E is 0.5 points above C but p50 is 2.44 s.
- Grammar overhead is negligible: 96.5 ms/token without a grammar, 96.7 ms/token with one (+0.2%).

## 1. Environment freeze

| Item | Value |
|---|---|
| llama.cpp commit | `184862801a8747ca9fc0a84501419581aa9d37aa` (server reports build 1, commit 1848628) |
| Server binary | `~/vehiclegpt/llama.cpp/build-kai/bin/llama-server` (KleidiAI on) |
| Q8_0 model sha256 | `0dc7638539067268774c275a14a6ec9c7e01f7eeb2cff606c8590361fa527e4c` |
| Q4_K_M model sha256 | `81b64d05a23b17b34c475f42b3e72fbde62d4b92cc34541f7a8031d0752deafa` |
| Dataset | `make_dataset.py --out data --seed 42`, 200 questions. `queries.jsonl` sha256 `9644e314b675b8b786c2abe3dcf280f6c876840cc2a3d92e9228eb9dbda9adb3`, identical on laptop and Pi. The SQLite file bytes differ, but row-level hashes of `samples` and `events` match (`3a80b2be45c0866d`). |
| Server flags | `-m <model> --host 127.0.0.1 --port <p> -c 2048 -ngl 0 -t 2 --jinja -np 1` (from `run_eval.start_server`). No flags changed. Prompt caching is on by default. |
| Isolation | `thermal_run.py` (pause 75 C, kill 80 C), wrapping `systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0` and `taskset -c 2,3`. Memory peak read from the scope's `memory.peak`. |
| Python | 3.13 on the Pi, stdlib only |
| Repo | `vehicle-information-slm`, branch `pi/request-path` from `main` (1b76c9d). No commits. |

Branch diff summary (uncommitted):
- `bench/run_eval.py` (+118/-4): `LLM.chat` accepts `grammar` and records `last_timings`; `LLM.apply_template` and `LLM.complete` added; `arm_compact` (D) and `arm_scaffold` (E) added; `main` wires D and E. Arms A, B, C, R are unchanged in logic.
- `bench/compact.py` (new): regex extraction, grammars, scaffold and assembly for D and E.
- `bench/grammar_overhead.py` (new): grammar overhead measurement.
- `bench/check_template.py` (new): template kwargs check.
- `bench/pi_run_day1b.sh` (new): Pi-side driver with the temperature gate and scope.
- `tests/test_compact.py` (new). Laptop: `python3 -m unittest discover -s tests -v`, 69 tests, all OK. The seed-42 check confirms the regexes recover gold dates and minutes for 100% of the 200 questions.

## 2. Results on 200 questions (per model and arm)

Latency is the HTTP wall time per question. For E it is the sum of the `/apply-template` and `/completion` calls. Token counts and times are medians per question, from server `timings`. For E they are sums over that question's completion calls. Clock and temperature come from the thermal CSVs of the same run.

| Model | Arm | n | Valid % | Correct tool % | Correct args % | Correct answer % | p50 s | p95 s | prompt_n | predicted_n | prompt_ms | predicted_ms | Fallback | memory.peak (MiB) | Temp C | Clock MHz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Q8_0 | C | 200 | 100.0 | 95.5 | 83.5 | 83.5 | 5.26 | 6.17 | 44 | 47 | 790.0 | 4486.1 | 0 | 1019.3 | 47.4 to 69.4 | 1500 to 2400 |
| Q8_0 | D | 200 | 100.0 | 95.5 | 42.0 | 42.0 | 1.30 | 2.56 | 50 | 5 | 813.3 | 449.5 | 0 | 1019.3 | 47.4 to 69.4 | 1500 to 2400 |
| Q8_0 | E | 200 | 100.0 | 95.5 | 82.5 | 82.5 | 1.78 | 3.22 | 60 | 9 | 1091.4 | 781.3 | 0 | 1009.9 | 57.9 to 69.4 | 1700 to 1900 |
| Q4_K_M | C | 200 | 100.0 | 95.5 | 77.5 | 77.5 | 5.36 | 6.14 | 44 | 49 | 1545.2 | 3845.4 | 0 | 765.5 | 59.0 to 68.3 | 1500 |
| Q4_K_M | D | 200 | 100.0 | 95.5 | 37.0 | 37.0 | 1.90 | 2.89 | 50 | 5 | 1496.7 | 314.0 | 0 | 765.5 | 59.0 to 68.3 | 1500 |
| Q4_K_M | E | 200 | 100.0 | 95.5 | 78.0 | 78.0 | 2.44 | 4.03 | 60 | 9 | 1856.0 | 659.3 | 0 | 756.0 | 63.4 to 69.4 | 1600 to 1700 |

Memory peak is the scope's `memory.peak` at the end of each run (driver logs). Q8 C/D run: 1,068,793,856 B. Q8 E run: 1,058,930,688 B. Q4 C/D run: 802,635,776 B. Q4 E run: 792,772,608 B.

Clock caveat: the Q8 C/D run varied from 1500 to 2400 MHz, so its latencies are not at one clock. The Q4 C/D run was pinned at 1500 MHz. The E runs were at 1700 to 1900 MHz (Q8) and 1600 to 1700 MHz (Q4). Throttled was 0x0 in every sample of every run. Latency comparisons between arms are therefore affected by clock.

Tool-routing accuracy is 95.5% for every arm because the same rule router chooses the family. The 9 misrouted questions cannot be correct in any arm.

## 3. Ablation: why the first arm E failed

The first E run scored 41.0% (Q8_0, p50 1.66 s). Four changes were tested on the first 40 questions of Q8_0 (C on the same 40: 82.5%, p50 4.79 s). The final configuration is E5.

| Variant | Template kwargs | `<s>` text in prompt | Head boundary | n | Correct % | p50 s |
|---|---|---|---|---|---|---|
| E v1 (first run, 200 questions) | no | stripped | `"signal": "` (opening quote in head) | 200 | 41.0 | 1.66 |
| E2 | yes | stripped | `"signal": "` | 40 | 35.0 | 1.39 |
| E3 | yes | kept | `"signal": ` (space) | 40 | 40.0 | 1.55 |
| E4 | yes | stripped | `"signal":` (colon) | 40 | 37.5 | 1.71 |
| E5 (final config) | yes | kept | `"signal":` (colon) | 40 | 80.0 | 1.59 |
| E final, 200 questions | yes | kept | `"signal":` (colon) | 200 | 82.5 | 1.78 |

Causes, as shown by the ablation:
1. Template mismatch: the plain `/apply-template` output ends `<|im_start|>assistant\n<think>\n` (thinking open). The output with `chat_template_kwargs {"enable_thinking": false}` ends `<think>\n\n</think>\n\n`, which is what arm C's chat request uses (confirmed by `bench/check_template.py`). The final E sends the same kwargs.
2. Token boundary: a head ending `"signal": ` with a standalone opening quote made the model choose off-distribution values. A diagnostic on 5 questions showed the free continuation after the colon head matched the grammar output. Ending the head at the colon and letting the grammar accept the space and quote as the model's own opening token fixed it.
3. Stripping `<s>` from the templated prompt hurt badly (E4 37.5% against E5 80.0%). I did not check the model's `add_bos_token` metadata directly. Keeping the `<s>` text, which the tokenizer turns into one BOS, is what E5 does. The final runs keep the text.

## 4. Grammar overhead (Q8_0, 20 questions, max_tokens 64)

Same arm C chat prompt, with no grammar and with the grammar that arm C's routed schema compiles to.

| Mode | Generated tokens | Decode ms (sum) | ms per token |
|---|---|---|---|
| No grammar | 919 | 88682.9 | 96.50 |
| Grammar (C schema) | 949 | 91755.5 | 96.69 |

Overhead is +0.2%. Decode is about 10.4 tok/s in this run, at a fixed 1600 MHz (cap and frequency both 1600 MHz, temperature 59.5 to 68.8 C). Day-1 `llama-bench` reported tg 14.1 tok/s, and its clock was not recorded. The gap is probably clock, but I have not measured that.

## 5. Comparison with x86 (Ryzen AI 7 350, 2 cores, 50 questions, ctx 4096)

| Setup | Model | Arm | Correct % | Median s | p95 s |
|---|---|---|---|---|---|
| x86 (`results/ryzen-comparison.md`) | MiniCPM5-1B Q8_0 | C | 82.0 | 1.737 | 2.288 |
| Pi 5 (this run, 200 questions) | MiniCPM5-1B Q8_0 | C | 83.5 | 5.26 | 6.17 |
| Pi 5 (this run, 200 questions) | MiniCPM5-1B Q8_0 | E | 82.5 | 1.78 | 3.22 |

Accuracy is close to x86, but the Pi's arm C is about 3 times slower. The x86 set is 50 questions and the Pi set 200, so the accuracy figures are not directly comparable. The latency gap is expected from the Pi's decode speed (about 10 tok/s here against a much faster x86 core).

## 6. Per-question disagreements with C

Counts are over the 200 questions. "Pred differs" is the number of questions where the arm's assembled object differs from C's.

| Model | Arm | C right, other wrong | Other right, C wrong | Both wrong | Pred differs |
|---|---|---|---|---|---|
| Q8_0 | D | 93 (signal 89, event_type 15 fields differ) | 10 | 23 | 124 |
| Q8_0 | E | 2 | 0 | 33 | 4 |
| Q4_K_M | D | 84 (signal 75, event_type 19 fields differ) | 3 | 42 | 115 |
| Q4_K_M | E | 1 | 2 | 43 | 4 |

Examples for E (all 4 prediction differences on Q8_0; the Q4_K_M ones follow):

Q8_0:
- `compare_modes-016` (gold signal soc_pct): C battery_temp_c (wrong), E speed_kmh (wrong).
- `signal_before_event-037` (gold soc_pct): C correct, E speed_kmh (wrong).
- `signal_before_event-036` (gold battery_temp_c): C correct, E speed_kmh (wrong).
- `compare_modes-020` (gold soc_pct): C battery_temp_c (wrong), E speed_kmh (wrong).

Q4_K_M:
- `compare_modes-016`: C battery_temp_c (wrong), E speed_kmh (wrong), gold soc_pct.
- `signal_before_event-018` (gold energy_kwh_100km): C correct, E speed_kmh (wrong).
- `signal_before_event-021` (gold range_km): C speed_kmh (wrong), E range_km (correct).
- `compare_modes-031` (gold soc_pct): C speed_kmh (wrong), E soc_pct (correct).

For E on Q8_0, the field where the 2 C-right/E-wrong cases fail is the signal in the signal_before_event questions. The model's signal choice remains the main source of error in both arms.

## 7. Commands

Laptop:
```
cd /home/maadhav/Documents/Development/vehicle-information-slm
python3 -m unittest discover -s tests -v
```

Pi (after `rsync -a --exclude .git --exclude results/raw ./ hermoine@192.168.29.39:vehiclegpt/repo/`):
```
cd ~/vehiclegpt/repo && python3 bench/make_dataset.py --out data --seed 42
# arms C,D (first run, 200 questions, both models)
./bench/pi_run_day1b.sh MiniCPM5-1B-Q8_0 ~/vehiclegpt/results/day1b 0
./bench/pi_run_day1b.sh MiniCPM5-1B-Q4_K_M ~/vehiclegpt/results/day1b 0
# arm E, final configuration (200 questions, both models; BOS_TEXT unset)
ARMS=E ./bench/pi_run_day1b.sh MiniCPM5-1B-Q8_0 ~/vehiclegpt/results/day1b_E_final 0
ARMS=E ./bench/pi_run_day1b.sh MiniCPM5-1B-Q4_K_M ~/vehiclegpt/results/day1b_E_final 0
# grammar overhead, template check
python3 ~/rakshak-pi/thermal_run.py --name grammar-overhead-Q8_0 --run-dir ~/vehiclegpt/results/thermal -- systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 sh -c "taskset -c 2,3 python3 bench/grammar_overhead.py --model ~/vehiclegpt/models/MiniCPM5-1B-Q8_0.gguf --binary ~/vehiclegpt/llama.cpp/build-kai/bin/llama-server --label MiniCPM5-1B-Q8_0 --out ~/vehiclegpt/results/day1b_E/grammar_overhead_Q8_0.json --n 20 --threads 2 --ctx 2048"
```

Ablation runs used `ARMS=E ./bench/pi_run_day1b.sh ... 40` with `BOS_TEXT="<s>"` (E2 and E4 with the old and colon boundaries, respectively) or with `BOS_TEXT` unset (E3, E5). The first E run (E v1) used `BOS_TEXT="<s>"` and the pre-fix template.

Raw data (copied to the laptop under this folder's `raw/`):
- `raw/C_D/` (C and D, both models), `raw/E_final/` (final E, both models), `raw/E_ablation/` (E v1 and E2 to E5), `raw/driver_logs/`, `raw/csv_ranges.json` (per-run temperature and clock ranges from the thermal CSVs), `raw/final_stats.json`.

## 8. Notes and deviations

- Arms C and D were not changed in logic. The shared `LLM.chat` gained a `grammar` argument that C does not use, and `last_timings` is now recorded for every arm.
- The smoke runs (3 to 5 questions) are excluded from every table.
- Fallbacks to arm C were 0 in every run: every question had a usable date and minute.
- Latency comparisons across arms are confounded by clock (section 2). A fixed-clock comparison was not run.
- Arm E's `latency_s` includes the `/apply-template` call, which is about a few milliseconds per question.
- The E ablation uses the first 40 questions, not the full set. Only the final configuration was run on all 200 questions.
