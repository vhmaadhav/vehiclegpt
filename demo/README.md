# VehicleGPT demo (v1 vertical slice)

One question goes through the whole chain: data store, router, a grammar-constrained small model,
a typed query, a rendered answer, and a local web page. It runs on a laptop with no network.

```
question -> L3 fast-path router (demo/agent/fast_router.py, CPU, no LLM on a bypass)
         -> L0 grammar CALL from Qwen3-0.6B-v4.1-Q4_0 (non-thinking, six ABSTAIN/CLARIFY lines)
         -> L1 conformal margin gate (tau 0.140166) -> L2 typed preconditions (before any SQL)
         -> tools.run (read-only SQLite, budgets) -> typed envelope
         -> render.py (verified template answer + evidence card) -> web UI
```

The shipped model is **`Qwen3-0.6B-v4.1-Q4_0.gguf`** (the only default in `pipeline.py`, `server.py`,
`render.py`). The four layers are described under "The shipped model and its 4-layer safety stack" below.
The rules route still builds the evidence card, and it answers only when the model path is off
(`VGPT_MODE=rules`) or the server is down.

## Run

```bash
# 1. build the store (synthetic 21-day fleet from bench/make_dataset.py seed 42, plus Mach-E recordings)
python3 -m demo.store --out demo/data/vehicle_demo.sqlite

# 2. tests (offline; the live model test is skipped unless two variables are set)
python3 -m unittest discover -s demo/tests -t . -v

# 3. the page, with a llama-server running on 8081 (rules-only if it is not reachable)
# The shipped model. The demo builds the Qwen3 non-thinking prompt itself (demo/agent/chat_template.py),
# so llama-server needs no chat template flag. Thread count matches the Pi 5 certification (2 cores).
# Launch flags are not re-verified on a Pi 5 in this checkout.
mkdir -p /tmp/vgpt-slots
llama-server -m Qwen3-0.6B-v4.1-Q4_0.gguf --host 127.0.0.1 --port 8081 \
  -c 512 -ngl 0 -t 2 -np 1 --poll 100 --cache-reuse 32 -b 64 -ub 64 \
  --slot-save-path /tmp/vgpt-slots
python3 -m demo.server --db demo/data/vehicle_demo.sqlite --llm http://127.0.0.1:8081
# a different model label (the prompt follows the name; a Qwen3 name selects the Qwen3 prompt):
#   python3 -m demo.server ... --model Qwen3-0.6B-v4.1-Q4_0.gguf      (the default; VGPT_MODEL_NAME also sets it)
# open http://127.0.0.1:8770
```

## The shipped model and its 4-layer safety stack

The shipped stack is the one certified on live Pi 5 hardware by `bench/eval_v4_1_cert_pi5.py`, measured
in `results/v4_prod/pi5_q4_v4_1_cert616.json` (pooled `cert_616`: `audit_holdout` 256, `nhtsa_ev_ood_v2`
160, `blind_cert_200` 200). Its numbers are quoted from that JSON and are not re-measured here.

| Layer | What it does | Where | Shipped setting |
|---|---|---|---|
| L0 | Grammar-constrained CALL over the full catalogue, plus the six ABSTAIN/CLARIFY lines, greedy, top-2 logprobs | `agent/fast_call.py` (`build_fast_gbnf(abstain=True)`), `agent/loop.py` | `VGPT_FAST_CALL=1`, `VGPT_ABSTAIN_LINES=1` |
| L1 | Split-conformal margin gate: an answer whose minimum top1-top2 logprob margin is below tau becomes a clarification | `agent/fast_router.py` (`min_token_margin`, `conformal_tau`) | `VGPT_CLARIFY_MARGIN=0.140166` (`0` turns it off) |
| L2 | Typed preconditions before any SQL: VIN, unsupported unit, missing window, unparseable CALL, outside the logged days, arguments that fail validation | `agent/fast_router.py` (`typed_precondition`), `agent/outcome.py` | always on with L0 |
| L3 | Calibrated CPU fast path: a routine question is answered by the router's call without the LLM | `agent/fast_router.py` (`FastRouter`, `l3_bypass`) wrapping `bench/calibrated_fast_router.py` | `VGPT_FAST_ROUTER=1` (`0` disables); thresholds `0.35 / 0.05 / 0.15` |

The Qwen3 prompt is the non-thinking form the certification used: ChatML turns, then
`<|im_start|>assistant\n<think>\n\n</think>\n\n` (`agent/chat_template.py`, byte-identical to
`bench.eval_v4_pi5_q4.format_chat_prompt(..., family="qwen3")`). The request is greedy (top-k 1) with
ChatML stop strings and top-2 logprobs.

Each model-path answer reports which layer produced it:

- `layer`: `"L3_fast_path"` (the router bypassed the LLM), `"L0_L2_llm"` (the LLM ran), or `"rules"`.
- `safety_status`: `{"kind": "grounded" | "clarify" | "abstain", "reason": str | None}`.
- `router`: the L3 decision (`RouterDecision.to_dict()`), or `null` when the router was not consulted.
- `timings.router_ms`: the router's decision time in milliseconds, or `null`.

Certified figures from the JSON (pooled `cert_616`, `n = 616`), so the layers can be compared:

| Layer | Exact | Silent wrong `W` | Accepted `A` |
|---|---:|---:|---:|
| L0 (GBNF + abstain lines) | 435 / 616 (70.62%) | 74 | 374 |
| L1 (+ conformal gate) | 430 / 616 (69.81%) | 70 | 364 |
| L2 (+ typed preconditions) | 470 / 616 (76.30%) | 30 | 324 |
| L3 (+ calibrated fast path) | 478 / 616 (77.60%) | 30 | 332 |

On the 200 routine telemetry queries (`queries_200_routine`) the certified L3 stack bypassed the LLM on
149 of 200 (0 wrong bypasses), exact 189 / 200, with latency `p50 = 2.88 ms` and `p95 = 2000.56 ms` over
the whole mixture of bypassed and LLM-answered rows.

Where the demo deliberately differs from the certification harness:

- **Follow-up turns.** A follow-up question with no date inherits the previous turn's window, and the rules
  route can supply a window. The certification never had those inputs. A question with no window and no
  inherited or rules window gets `CLARIFY date_window`, as certified.
- **Follow-up prompt.** A follow-up turn adds the previous CALL line to the prompt (`prev=...`).
- **Rules override.** The CALL guard (`VGPT_CALL_GUARD`) defaults to off on the shipped stack. The
  certified stack has no rules override.
- **Narrowing.** The rules route's tool hint and the router top-k narrowing are off on the shipped stack
  (`VGPT_FAST_NARROW=1` turns them on). The certified grammar is the full catalogue.
- **Margin gate scope.** L1 is applied to every emitted answer, safety intents included, as certified. The
  clarify module's rule that its ASR gate never fires on safety intents is unchanged.

Environment switches (each restores the previous behaviour when set to the old value):

| Variable | Default | Effect |
|---|---|---|
| `VGPT_MODE` | `model` | `rules` keeps the rules-only pipeline |
| `VGPT_FAST_CALL` | `1` | `0` restores the JSON CALL loop |
| `VGPT_ABSTAIN_LINES` | `1` | `0` removes the six ABSTAIN/CLARIFY lines from the grammar |
| `VGPT_CLARIFY_MARGIN` | `0.140166` | the L1 tau; `0` disables the margin gate |
| `VGPT_N_PROBS` | `2` while the gate is on | token probabilities requested from llama-server |
| `VGPT_FAST_ROUTER` | `1` | `0` disables the L3 fast path |
| `VGPT_CALL_GUARD` | `off` on the stack, `on` otherwise | the rules CALL guard |
| `VGPT_MODEL_NAME` / `--model` | `Qwen3-0.6B-v4.1-Q4_0.gguf` | model label; a Qwen3 name selects the Qwen3 prompt |

### Historical: adopted Pi 5 latency settings for MiniCPM5-1B (superseded)

These measurements were taken on the pre-v4.1 shipped model `MiniCPM5-1B-fastcall-v2-Q4_0`. They are kept
for the record and do not describe the current default.

### Historical Pi 5 latency settings (1.5 GHz cap, `MemoryMax=2G / MemorySwapMax=0 / AllowedCPUs=2-3`)

Measured in a single-harness interleaved ABBA (`n = 120` `dev_v2` queries, `results/pi5/phase_b/latency_ab_optimization_capped.json`, `canonical_cap_verified = true`, `peak = 779.1 MiB`, every arm locked at `1500.0 MHz`, `throttled = 0x0`, plus extended gate `results/pi5/phase_b/q8kv_extended_gate_capped.json`):

| Mode | p50 | p95 | p99 | max | % < 2 s (Wilson 95% CI) | Cold 1st query | Byte-identity gate |
|---|---:|---:|---:|---:|---|---:|---|
| Before (`-c 2048 -lm dio -fa on`, full decode) | `1,616.8 ms` | `2,228.2 ms` | `2,376.1 ms` | `2,537.0 ms` | `85.0%` (`102/120`, `[77.5%, 90.3%]`) | `5,177.9 ms` | baseline |
| **After (adopted flags + C++ stop-strings + keep-alive + template cache + `--slot-save-path`)** | **`1,247.5 ms`** | **`1,827.8 ms`** | **`1,999.1 ms`** | **`2,067.5 ms`** | **`99.2%` (`119/120`, `[95.4%, 99.9%]`)** | **`1,256.6 ms`** (`2.4 ms` boot restore) | **`537/537` (`dev` 300 + `aug_dev` 177 + `robust` 60)** |

> **Systemd coordination:** `deploy/systemd/*` is owned by the resilience/OTA branch (PR #35); the adopted flags above (`-c 512 -lm dio -fa on --poll 100 --cache-reuse 32 -b 64 -ub 64 -ctk q8_0 -ctv q8_0 --slot-save-path <dir>`) are coordinated in the PR description rather than editing `deploy/systemd/*` directly.

`--no-llm` forces the rules-only path. The server binds to 127.0.0.1 only.

Live smoke test (starts one llama-server, runs 10 bench questions, stops it):

```bash
python3 -m demo.smoke_live --binary /path/to/llama-server --model /path/to/Qwen3-0.6B-v4.1-Q4_0.gguf --out result.json
```

## Layout

| File | What it does |
|---|---|
| `store.py` | Schema, loaders, writer (WAL, `synchronous=FULL`), read-only `Reader` with row and time budgets |
| `catalogue.py` | Signal and event catalogue, vehicle selector, store clock |
| `tools.py` | The five query families, each returns a typed envelope; argument validation |
| `llm.py` | llama-server client (`/apply-template`, `/completion`, the certified `complete_cert`) and grammar scaffolds |
| `pipeline.py` | Question to answer: refusals, routing, slots, model or rules, tool, render |
| `agent/fast_router.py` | The shipped 4-layer stack: L3 router wrapper, L1 margin, L2 typed preconditions |
| `agent/chat_template.py` | The Qwen3 non-thinking prompt, byte-identical to the certification's |
| `agent/loop.py` | The model-first loop: router, CALL (L0), margin gate (L1), preconditions (L2), tool, render |
| `render.py` | The only text the user sees: one formatter, spoken lines, refusals, evidence card |
| `server.py` | stdlib `http.server`; one HTML page at `web/index.html`, no external resources |
| `smoke_live.py` | Live 10-question smoke test with gold scoring |
| `tests/` | 65 offline tests plus one gated live test |

## Envelope

Every tool returns: `status`, `value`, `unit`, `signal_id`, `aggregation`, `requested` and `covered`
intervals, `coverage` (fraction of the requested interval inside the declared logged periods),
`count` and `count_kind` (samples or events), `sources` (id, kind `recorded` or `synthetic`,
licence, revision, sha256, decoder, declared logging period), `notes`, and `sql_template`.

Status is one of `ok`, `partial_coverage`, `no_data_in_window`, `outside_retention`,
`signal_unavailable`, `unsupported`, `ambiguous`. The rules are in the `tools.py` docstring.

## Real data and synthetic data

| Source | Kind | Licence | Provenance |
|---|---|---|---|
| Synthetic fleet, 21 days, logged 1-21 Oct 2026 | `synthetic` | project-generated | `bench/make_dataset.py`, seed 42, row sha256 in `sources` |
| Mach-E drive A, 61 s | `recorded` | MIT | commaCarSegments `edb6480d`, rlog sha256 `7c67e94a...`, decoder `mach_e/src` with opendbc DBC `79ddcc7` |
| Mach-E drive B, 62 s | `recorded` | MIT | same dataset revision, rlog sha256 `3a87b17d...` |

Mach-E signals: state of charge, battery temperature, displayed range, speed, compressor power
(labelled compressor power, never HVAC), and cruise state changes as events.

The Mach-E drives have no wall-clock time in the source. They are anchored at 00:00 on 1 Oct
(drive A) and 2 Oct (drive B). The card says so.

Not used from the decode: pack current (stuck at -750 A, so energy is not integrated, and
`energy_kwh_100km` is reported as unavailable for Mach-E); ACC warning; drive C (an F-150).

## Design choices

- **The model never writes numbers.** It fills enum slots under a grammar: a signal, an event
  type, or an event and signal pair. Dates and minutes come from the bench's deterministic
  extractor. Code builds the arguments, validates them against the catalogue, and runs the tool.
- **Coverage is declared, not inferred from density.** The synthetic store records driving
  minutes only, so sample density would wrongly look partial. Coverage is the overlap of the
  requested window with each source's declared logging period.
- **Parameterised SQL only.** Column names come from the catalogue. Values are bound. The reader
  is `mode=ro` with `query_only`, a row budget (200 000) and a time budget (500 ms).
- **Rules-only fallback** when the server is down. On the shipped stack an invalid or out-of-policy CALL
  is an ABSTAIN or CLARIFY (L2), not a rules answer. The rules answer is the fallback only on the legacy
  JSON path, or when the verifier rejects a model ANSWER. The card and `layer` say which path answered.
- **Compressor and cruise questions skip the model.** A question that names a signal or event type
  outside the bench prompt (compressor power, cruise state changes) goes to the rules path through
  `beyond_bench_prompt` in `pipeline.py`. A cruise question that names no signal is refused with
  "Name a signal". This routing rule is not in the bench.
- **Numbers in text** come from one formatter (`render.fmt_num`) with precision by unit. The test
  `NumberAuditTests` checks every digit run in the spoken line and card against the result object.

## Historical measurements (MiniCPM5-1B Q8_0, llama-b11998, -t 2, CPU; superseded)

These were measured on the pre-v4.1 shipped model. They are kept as the record of that stage. The
Qwen3-0.6B-v4.1-Q4_0 numbers are in the certification JSON cited above.

- Live smoke, 10 bench questions (two per family): 10/10 answers correct; model median 1.13 s, max 2.97 s (first call); query median 1.5 ms.
- All 200 bench questions through the full pipeline, model path, pinned llama.cpp 184862801 on the laptop (CPU, 8 threads), `python3 -m demo.agreement`: 167/200 answers correct, 197/200 model outputs identical to the Pi 5 arm-F run (`results/pi5/day1d`). The model path answered all 200 questions. The prompt, scaffold and grammar are the bench's arm F (`bench/run_eval.py` `arm_f_messages`, `bench/compact.py` `scaffold_f`), and a test checks the demo's /completion calls equal arm F's byte for byte on all 200 questions. The 3 non-identical outputs are signal choices (`battery_temp_c` in the demo, `speed_kmh` in the Pi run) on compare_modes-016, compare_modes-020 and signal_before_event-036; two of them are wrong in both runs. The demo has no event-keyword override: the family is the router's, and the prompt sees every question. Median model latency 0.52 s. These are dev numbers on the bench set.
- For reference, the bench's arm C on the same model reached 167/200 on GPU and 41/50 on the 2-thread CPU proxy.

## Known limits

- Synthetic daily averages use driving minutes only (the generator emits trips). Partial and
  whole-day coverage refer to the declared logging period, not to driving time.
- Mach-E is about two minutes of data in total. Every window on it is partial, and the answer
  says so. It proves decoding and provenance, not trends.
- Dates must be ISO (`YYYY-MM-DD`). Natural dates such as "3 Oct" are not parsed.
- Mach-E has no city or highway label, so `compare_modes` is `unsupported` there.
- The router is the bench's keyword router, with no override. Its misroutes stay in place: an event
  named without an event keyword (for example "cruise state changes") routes to `signal_daily_mean`
  and is refused for lack of a signal.
- Parked-mode card and driving-mode sentence are chosen in the browser. The server returns both.
- No voice, no Pi 5 numbers, no power-cut test, no encryption of the store. These are later items
  in `PLAN.md`.
- The demo DB is rebuilt by `python3 -m demo.store`. `demo/data/` is not meant to be committed.
