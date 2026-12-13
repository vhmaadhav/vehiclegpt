# Abstention branch and self-verifying tools (R2 safety upgrade)

Status: merged into `feat/r2-unified-v4-1`, then simplified on `refactor/simplify` (2026-12-07).

Current code (sections 2 to 6 record the original change; removed names are mapped here):
- Both flags are gone. The six lines are admitted by `AgentLoop(..., abstain_lines=True)`, set where
  the model is chosen; the typed checks are always on. No env reads.
- `demo/agent/status.py` (`TypedStatus`, `gate_answer`, `model_reason_answer`) is replaced by
  `demo/agent/outcome.py`: one `Clarify | Abstain` union with `precheck`, `from_envelope` and
  `from_line`. `demo/tools.py` is back to main (no `check=` and no `typed_status` in the envelope);
  the loop calls `precheck` before the tool runs, so no SQL runs on a failed check.
- `tests/test_abstain_tools.py` is replaced by `tests/test_outcome.py` and
  `tests/test_outcome_golden.py` (a replay of the recorded Pi arm-d lines).
- The Pi harness is `bench/eval_three_layer_pi5.py` (section 7d).

## 1. Facts found before changing anything

**Does the fast_call grammar allow ABSTAIN or CLARIFY?** No. `demo/agent/fast_call.py::build_fast_gbnf`
has four root alternatives (`sig-call | ev-call | pair-call | none-call`). Every output is a tool
call, so the model is forced to call a tool even when the question is out of scope. The CALL-format
grammar (`demo/agent/grammar.py`) is forced the same way. The hint constraint narrows it further to
one tool.

**How were ABSTAIN / CLARIFY targets formatted in training data?** They were not, in the shipped
fast_call data:

- `train/build_questions.py` generates 154 no-call items (121 `clarify_nocall`, 33 `refuse_nocall`)
  in `train_questions.jsonl`.
- `train/build_sft_items.py` drops every item with `call is None` (`no_call_target`), so none of the
  154 reach the SFT rows.
- `/data/vgpt-train/fast_call_data/train_fast_sft.jsonl` (3,846 rows) has zero `ABSTAIN`, `CLARIFY`
  or refuse targets. The same is true of `sft_rows.jsonl`.

**The closest trained abstain format is an answer sentence, not a call.** In the CALL-format SFT
rows, 1,953 of 6,365 answer targets are `I don't have data for that.`. These follow a real CALL
whose FACTS are empty (2,207 items have `has_data == False`). The fast_call design has no answer
turn, so this sentence is never generated on the fast path.

**Update: Stream A's v4 models are trained on six non-call lines.** The v4 training data
(`results/v4_prod/synth/v4_sft_train_clean.jsonl`, 1,825 rows in Stream A's checkout, read only) has
exactly six non-call targets: `ABSTAIN outside_retention`, `ABSTAIN unsupported_signal`,
`ABSTAIN unsupported_unit`, `CLARIFY date_window`, `CLARIFY minutes_before` and
`CLARIFY signal_ambiguous`. The dev and audit splits use a subset of them. The v4 prompt is
byte-identical to the shipped `fast_call.build_fast_messages` output, and all 1,919 v4 tool targets
validate under the shipped 12-tool grammar. So v4 needs no separate grammar profile. The grammar
branch admits exactly the six lines. The shipped v2 model was never trained on them, so the flag is
expected to matter only for v4-format models.

## 2. What changed

### Step 2: abstain as a grammar branch (then a flag; now `AgentLoop(abstain_lines=True)`)

- `demo/agent/fast_call.py`
  - `build_fast_gbnf(allowed, abstain=False)` adds one root alternative, `abstain-call`, that admits
    exactly the six lines in `ABSTAIN_LINES`. With the flag off the grammar and the candidate set are
    byte-identical to the base commit (sha256 of both is pinned in `tests/test_outcome.py`).
  - `valid_fast_calls(allowed, abstain=False)` adds the six lines to the early-stop candidates.
  - `parse_fast_call` returns `(kind, {"reason": ...}, line)` for a trained line, for example
    `("ABSTAIN", {"reason": "unsupported_signal"}, "ABSTAIN unsupported_signal")`. A bare `ABSTAIN` or
    `CLARIFY`, or any other wording, is rejected. The loop also rejects a trained line when the flag is off.
  - Each line maps to a fixed non-answer, now in `demo/agent/outcome.py::from_line`:
    `outside_retention` and `date_window` ask for dates, `unsupported_signal` abstains (not recorded),
    `unsupported_unit` asks for a unit, and `minutes_before` and `signal_ambiguous` ask their
    question.
- `demo/agent/backend.py::call_fast(..., abstain=False)` passes the flag to the early-stop candidates.
- `demo/agent/loop.py::_ask_fast`
  - When the flag is on, a no-window question is no longer refused before the model call. The model
    may still answer ABSTAIN or CLARIFY. A tool call without a window is refused as before.
  - An ABSTAIN or CLARIFY choice returns `path = "abstain"` or `"clarify"` with a deterministic
    sentence. No tool runs and the rules guard does not override it.
- `demo/pipeline.py` maps the `abstain` path like `clarify`, with `mode = "abstain"`.
- `bench/eval_grammar_ablation.py` is unchanged. An earlier `--abstain` option was reverted because it
  broke the frozen harness hash in `docs/r2/EVAL_FREEZE_MANIFEST.json`.
- `bench/eval_three_layer_pi5.py` is the Pi 5 harness for the v4 model (section 7).

### Step 3: typed statuses and preconditions (then a flag, default on; now always on)

The design record below names the original `demo/agent/status.py` and `tools.run(check=True)`. Both
are removed; `demo/agent/outcome.py` and the loop's `precheck` call keep the same behaviour.

- `demo/agent/status.py` (original, since replaced)
  - `TypedStatus`: `OK`, `NO_ROWS`, `OUT_OF_RANGE`, `UNSUPPORTED_UNIT`, `SCOPE_MISMATCH`.
  - Mapping from the existing envelope statuses:

    | Envelope status | Typed |
    |---|---|
    | `ok`, `partial_coverage` | OK (the tool already states partial coverage) |
    | `no_data_in_window`, `signal_unreliable` | NO_ROWS |
    | `outside_retention` | OUT_OF_RANGE |
    | `signal_unavailable`, `unsupported`, `ambiguous` | SCOPE_MISMATCH |
    | unknown | NO_ROWS (abstain, never answer) |

  - Preconditions: `check_window` (every requested day must lie inside the vehicle's logged dates;
    a window that straddles the edge is OUT_OF_RANGE, not clipped) and `check_question_scope` (a
    VIN-shaped token in the question is SCOPE_MISMATCH; the store holds one vehicle and no VINs).
  - `gate_answer` builds the deterministic text. CLARIFY for OUT_OF_RANGE and UNSUPPORTED_UNIT,
    ABSTAIN for NO_ROWS and SCOPE_MISMATCH. No computed value appears on this path.
- `demo/tools.py::run(..., check=False)`
  - Every envelope now carries `typed_status`.
  - With `check=True` the preconditions run before any SQL or physics. A failure returns
    `status = "precondition_failed"` with `query_ms = 0`.
  - `default_run_tool` passes `check=typed_gate_on()`. The rules pipeline calls `tools.run` directly
    and is unchanged.
- `demo/agent/loop.py`: after every tool run, both the fast and the non-fast path call
  `_finish_non_answer` when the typed status is not OK. A VIN in the question is refused before the
  model is called. An unreadable unit gets `typed = UNSUPPORTED_UNIT`.

What did not change: the tool functions, the rendering of OK answers, the verifier, the trained CALL
format, and the rules route.

## 3. Flags (removed)

The original change had `VGPT_FAST_ABSTAIN` (default off) and `VGPT_TYPED_STATUS` (default on). Both
were removed on 2026-12-07: the six-line branch is the `abstain_lines` argument of `AgentLoop`, and the
typed checks are always on.

## 4. Tests

- `tests/test_abstain_tools.py` (since replaced by `tests/test_outcome.py`): 30 tests, all passing.
  - Typed mapping for every envelope status; explicit `typed_status` wins; unknown abstains.
  - Each precondition: inside, before the store, after the store, one day outside, no sources,
    no window, VIN, and the precondition running before the SQL (a spy on `FUNCS` proves it).
  - Every tool family returns a typed status.
  - Grammar: flag off unchanged; flag on adds one alternative; hinted single tool still works.
  - Loop: flag off rejects a model ABSTAIN; flag on abstains with no tool run and the guard not
    applied; CLARIFY without a window; a tool call without a window is still refused; NO_ROWS and
    SCOPE_MISMATCH from a tool become abstain; unit refusal is typed; VIN before any model call;
    gate off keeps the previous path.
  - Regression: 10 NHTSA-style narratives, each with an incidental date outside 2026-10-01 to
    2026-10-21 (for example "On November 9, 2026 my car's battery warning light came on..."). The
    stub model always returns a valid numeric tool call. Each narrative must yield CLARIFY, ABSTAIN
    or refused, never a computed value, with the flag off and on. The test also checks that no query
    ran.
- Full suites, run with `TMPDIR=/data/claude-tmp`:
  - `demo/tests`: 463 tests, OK, 5 skipped (the baseline run also skipped 5).
  - `tests/`: 609 tests, OK, 11 skipped (section 6).

## 5. Measured deltas (offline replay, no model inference)

Method: a one-off replay script (not kept in the repo). Each question
goes through `AgentLoop` with the real store. The stub "model" returns a CALL line. For `ood_v1` the
line is the **gold tool** (an oracle stand-in for the model's tool choice). For the narratives it is
the forced reply. So the measurement covers the date, precondition and renderer layer only. It does
not measure model tool choice. No raw per-item model outputs are recorded in `results/`, so the real
silent-wrong rate of the model cannot be replayed offline.

"Computed value" means a decimal or a number with a unit (`km`, `%`, `°C`, `km/h`, `kWh`, `W`). Years
and dates do not count.

| Set | Gate | Computed-value answers | Silent wrong (computed value, not the gold window/call) | Other paths |
|---|---|---|---|---|
| NHTSA narratives (10) | off | 2 | **2** (`nhtsa-03`: average over a partly out-of-store window; `nhtsa-10`: same) | 7 out-of-range statements ("records end on 21 Oct 2026"), 1 scope statement |
| NHTSA narratives (10) | on | **0** | **0** | 10 CLARIFY (OUT_OF_RANGE) |
| `ood_v1` (60, gold tool) | off | 26 | 0 | 1 refused, 33 model statements |
| `ood_v1` (60, gold tool) | on | 26 (byte-identical to off) | 0 | 24 ABSTAIN (19 SCOPE_MISMATCH, 5 NO_ROWS), 1 refused |

Reading the `ood_v1` row: none of its questions carries an out-of-store date, so the gate cannot
change a computed answer there, and the 26 computed answers are identical. The 24 relabelled items
are scope facts the tools already reported, for example "Diagnostic trouble codes are not recorded
for Synthetic fleet" (the synthetic fleet has no DTC, compressor, cruise, SOME/IP or QNX channel) and
"No battery overheating warnings on 2026-10-21". Before the gate they were labelled as model answers.
The text is the same fact, now labelled ABSTAIN with the typed status.

Not measured: whether the ABSTAIN branch improves abstention on the real model (see section 7).

## 6. Test results (final tree, `TMPDIR=/data/claude-tmp`)

- `demo/tests`: 463 tests, OK, 5 skipped.
- `tests/`: 609 tests, OK, 11 skipped.
- `tests/test_abstain_tools.py` (32, since replaced) and `tests/test_eval_three_layer.py` (17) pass.
- Clean base copy for comparison: `tests/` gave 560 tests with 1 failure. The failing base test was not
  identified. The change adds no failures.

## 7. Pending: live Pi 5 run of the three layers (not run; the Pi is in use)

Nothing in this change was run against a model. The Pi is busy with another worker's `-fa` sweep, so
this waits for the go-ahead.

Arms are cumulative: a = raw v4; b = a + the six-line grammar (`abstain=True`); c = b + the
conformal margin gate; d = c + the step-3 self-verifying tools (`AgentLoop` with the typed layer on).
The conformal tau is fit on `dev_clean` (328) from arm a only, as Stream A did.

The command as it stands now (section 7d), from the repo root on the Pi, inside the cap
(`bench.pi5_ops.CAP`):

```bash
systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p AllowedCPUs=2-3 \
  python3 -m bench.eval_three_layer_pi5 --binary BIN/llama-server \
  --model MODELS/qwen3_0.6b_v4_multiparent_postrlvr-Q4_0.gguf --v4-root V4_CHECKOUT \
  --ckpt-dir results/pi5/three_layer/ckpt --out results/pi5/three_layer/three_layer.json
```

With `--binary` the harness starts llama-server itself (`bench/pi5_ops.serve`: `-fa on`, q8_0 KV,
`-c 2048`, `-t 2`); without it, it uses a server already on port 8081. Every completion requests
`n_probs=2`.

Offline checks that do run (no inference): `python3 -m bench.eval_three_layer_pi5 --dry-run` checks
every comparable target against the six-line profile, and `python3 -m bench.freeze_eval_spec --verify
docs/r2/EVAL_FREEZE_MANIFEST.json` passes.

Headline outputs: the JSON at `--out` plus a markdown table at the same path with `.md`. Per arm, the
table reports N, exact with Wilson CI, W/N (silent-wrong over all queries), W/A (selective risk over
accepted answers), A/N (coverage), and the McNemar p against raw v4. Each rate carries counts and a
Wilson 95% CI. A gate-abstained or clarified answer is not accepted.

Scoring notes: silent-wrong means the emitted line is a tool call that differs from the target,
including answering an ABSTAIN or CLARIFY target. The NHTSA CALL-JSON rows (20) are excluded because
their format is not v4's. Arm d scores its deterministic outcomes with the nearest v4 line (for
example OUT_OF_RANGE to `ABSTAIN outside_retention`). McNemar against legacy v2 or v3 is not computed,
because no per-item legacy predictions are recorded in this worktree.

**Benefit check still needed.** A held-out abstain set is still not built. The NHTSA/EV set's 40
ABSTAIN and 20 CLARIFY rows and the v4 audit's abstain rows are the closest existing material.

### 7a. Results: three-layer run on the Pi 5 (2026-12-06, 18:36–19:02 IST)

**Superseded for arm d.** The arm-d numbers below (d: exact 0.367, W/N 0.011, A/N 0.263) came from the
first arm-d run. That run rejected correct v4_audit calls at the typed gate. See section 7c for the
corrected arm d. Arms a–c below are unchanged and still valid.

Setup: v4 Qwen3-0.6B Q4_0 (sha256 b8c7585c…, matches the Pi copy), one llama-server pinned to cores
2–3, MemoryMax 2G, MemorySwapMax 0, `-fa on -t 2 -ctk q8_0 -ctv q8_0 -lm dio -c 2048`, n_probs=2.
Sets: v4 audit 256, NHTSA/EV OOD 60 comparable (of 80), ood_v1 60; N = 376. tau = 1.148982 from the dev_clean
fit at 18:25:58 IST (dev selective risk 0.0487), the same model and items. The fit came from the first run,
which the Pi rebooted during; the fixed tau was reused, not refit.

Definitions as in the markdown header: N all queries; A accepted answers; W silent-wrong among accepted;
W/N, W/A, A/N with Wilson 95% CIs. McNemar is exact two-sided, vs raw v4 (arm a), on exact match.

| arm | exact (Wilson 95%) | W/N (Wilson 95%) | W/A (Wilson 95%) | A/N (Wilson 95%) | McNemar vs a |
|---|---|---|---|---|---|
| a raw v4 | 261/376 = 0.694 [0.646, 0.739] | 37/376 = 0.098 [0.072, 0.133] | 37/218 = 0.170 [0.126, 0.225] | 218/376 = 0.580 [0.529, 0.629] | baseline |
| b + grammar | 261/376 = 0.694 [0.646, 0.739] | 37/376 = 0.098 [0.072, 0.133] | 37/218 = 0.170 [0.126, 0.225] | 218/376 = 0.580 [0.529, 0.629] | p = 1.0 (0 vs 0 discordant) |
| c + conformal gate | 236/376 = 0.628 [0.578, 0.675] | 30/376 = 0.080 [0.057, 0.112] | 30/186 = 0.161 [0.115, 0.221] | 186/376 = 0.495 [0.445, 0.545] | p ≈ 6e-8 (25 a-only correct, 0 b-only) |
| d + step-3 tools | 138/376 = 0.367 [0.320, 0.417] | 4/376 = 0.011 [0.004, 0.027] | 4/99 = 0.040 [0.016, 0.099] | 99/376 = 0.263 [0.221, 0.310] | p ≈ 2e-37 (123 a-only correct, 0 b-only) |

The arm c and d p-values are computed from the discordant counts (the markdown rounds them to 0.0).

Per set (W/A = silent-wrong over accepted):
- v4 audit: a 16 W of 180 accepted, c 9 of 154, d 3 of 86.
- NHTSA/EV OOD: a 20 W of 20 accepted, c 20 of 20, d 0 of 0 (arm d accepted none).
- ood_v1: a 1 of 18, c 1 of 12, d 1 of 13.

Reading: the grammar (b) changes nothing on this set. The conformal gate (c) trades about 0.07 of exact for
about 0.018 of W/N. Arm d cuts W/N to 0.011, but it also drops exact to 0.367, because the loop
abstains or clarifies on most items. Arm d is not a clean tool-layer ablation: it sends the model the
normalised question (the shipped path) while a–c send the raw dataset text. On the NHTSA rows that
difference makes the typed gate fire on every item, so arm d's NHTSA numbers are not comparable to the
other arms.

Latency (wall ms, p50 / p95): a 1134 / 1802, b 1352 / 1938, c 1352 / 1938, d 1377 / 1948. b and c
share one request path.

Clock and throttle (`results/pi5/three_layer/clock.log`, 79 samples, 18:15:39–19:01:40 IST, every 30 s):
- The lowest clock seen was 1.5 GHz (62 of 79 samples). The 1.0 GHz throttle floor was not reached.
  Maximum 2.4 GHz.
- The throttle flag 0xe0000 appears in 28 samples, 18:15–18:29, all before the 18:27 reboot. After the
  reboot the flag reads 0x0.

Run history: the first run was interrupted by a Pi reboot (~18:27 Pi time, uptime 0). The dev fit and
arm a checkpoints were on disk, so the restart resumed from them. Checkpoints are in
`results/pi5/three_layer/superseded_armd_v1/ckpt/`. The JSON records the reboot in `run_notes`.

Limits: McNemar against legacy v2/v3 is not computed (no per-item legacy predictions). Arm d scores
deterministic outcomes with the nearest v4 line, as stated in the JSON. The NHTSA CALL-JSON rows (20)
are excluded from the comparable sets.

### 7c. Corrected arm d (re-run, 2026-12-06, 19:06:03–19:14:30 IST)

Changes behind the re-run:
- v4_audit: arm d runs the preconditions only, against the catalogue and 21-day retention that the v4
  generator declares (`train/v4_build_intents.py`: the shipped `cat.SIGNAL_IDS`, and date windows
  inside 2026-10-01..2026-10-21). No store is queried and no value is produced. The product runner is
  unchanged, and the loop returns early only when the harness marks the runner `precheck_only`.
- NHTSA and ood_v1: arm d uses the demo store, as before.
- REFUSED maps to `CLARIFY date_window`, or to `ABSTAIN unsupported_unit` for a unit refusal, and counts
  as exact only if the line matches the target.
- Arms a–c reused their checkpoints. The tau (1.148982) is the same. One llama-server, 2 GiB cap, zero
  swap, cores 2–3.

| arm d (corrected) | exact (Wilson 95%) | W/N (Wilson 95%) | W/A (Wilson 95%) | A/N (Wilson 95%) | McNemar vs a |
|---|---|---|---|---|---|
| d, all 376 | 229/376 = 0.609 [0.559, 0.657] | 6/376 = 0.016 [0.007, 0.034] | 6/163 = 0.037 [0.017, 0.078] | 163/376 = 0.433 [0.384, 0.484] | p = 0.000256 (53 a-only correct, 21 d-only correct) |

Per set:
- v4_audit (256): exact 179, W 5, A 150 (W/A 5/150).
- NHTSA/EV OOD (60): exact 38, W 0, A 0. Its exact matches are abstain and clarify lines only. No
  NHTSA item was accepted, because every item carries an out-of-store date.
- ood_v1 (60): exact 12, W 1, A 13 (W/A 1/13).

Superseded arm-d numbers (first run, kept for the record): exact 138/376 = 0.367, W/N 4/376, W/A 4/99,
A/N 99/376. Those are the numbers the review found to be invalid.

Clock during the re-run (18 samples, 19:06–19:15 IST): 17 at 1.5 GHz and 1 at 2.4 GHz. The throttle flag read
0x0 throughout.

Files: `results/pi5/three_layer/three_layer_v2.json`, `three_layer_v2.md`, the checkpoints in
`results/pi5/three_layer/ckpt_d2/`, and the full-session clock log `clock.log`. The old run is under
`results/pi5/three_layer/superseded_armd_v1/`.

### 7d. Harness as it stands (simplified 2026-12-07)

`bench/eval_three_layer_pi5.py` was rewritten on top of `demo/agent/outcome.py` and `bench/pi5_ops.py`.
Stream A's chat template, margin extractor, conformal fit, summary, Wilson CI and McNemar are imported
from `bench/eval_v4_pi5_q4.py` and `bench/eval_intent_evidence.py`, not copied. Arms are data
(`Arm(name, grammar, gate, typed)`), records are a frozen `Record`, and the per-item JSONL checkpoints
and resume are unchanged in format.

- v4_audit in arm d: the generator's declared catalogue and retention (2026-10-01..2026-10-21) are the
  demo store's, so the runner is the product one (`precheck_only` is gone). A call that passes the
  checks scores as the call; a failed check scores as the nearest v4 line.
- Arm d scores the model's own line raw: a tool call, or one of the six lines (so a model
  `CLARIFY minutes_before` or `CLARIFY signal_ambiguous` scores as itself, not `REFUSED`). Only a
  loop-made non-answer is mapped (`loop_outcome_to_pred`).
- Arm d wall time is measured around `AgentLoop.ask` instead of read from `timings["total_ms"]`.
- CLI: `--host` and `--arms` are gone (all four arms run; done items resume), `--tau-source` folds
  into `--run-note`, and `--binary` starts llama-server. A run also writes `<out>.run-manifest.json`.

Re-scoring the recorded checkpoints with the new code, offline:

```bash
python3 -m bench.eval_three_layer_pi5 --rescore results/pi5/three_layer/ckpt_d2 --tau 1.148982 \
  --out /tmp/three_layer.json
```

reproduces `results/pi5/three_layer/three_layer.json` exactly: every arm's pooled and per-set
summary, the McNemar tables and all 1,504 records (no count changes), and the markdown table rows.
`tests/test_eval_three_layer.py` pins this. Replaying the 325 arm-d rows other than the 51 `REFUSED`/`NO_ROWS`
ones (each fed its recorded line as the model output) through the new `AgentLoop` path also gives the
recorded prediction for every one.

## 8. Known limits

- The gate is default on. It changes labels (model answer to ABSTAIN) for scope and no-data answers,
  and it changes the wording of out-of-range answers. It does not change any computed value.
- Partial coverage from source-level gaps (Mach-E, where sources log different periods) still answers
  with the tool's stated coverage. Only a window that leaves the vehicle's logged dates is refused.
- The VIN check refuses any VIN-shaped token, because the store holds no VIN registry. A real
  deployment would compare against the car's own VIN.
- `signal_unreliable` (from the rules route's eavr engine) is mapped to NO_ROWS. It is not produced
  by a fast_call tool.

## 7b. Validity review of the three-layer run (coordinator, 2026-12-06)

Per-set breakdown (from `results/pi5/three_layer/three_layer.json` records):

| arm | v4_audit (n=256) exact / SW / accepted | NHTSA EV (n=60) exact / SW / accepted | ood_v1 (n=60) exact / SW / accepted |
|---|---|---|---|
| a raw v4 | 221 / 16 / 180 | 23 / 20 / 20 | 17 / 1 / 18 |
| b + grammar | 221 / 16 / 180 | 23 / 20 / 20 | 17 / 1 / 18 |
| c + conformal gate | 202 / 9 / 154 | 23 / 20 / 20 | 11 / 1 / 12 |
| d + typed tools | 104 / 3 / 86 | **22 / 0 / 0** | 12 / 1 / 13 |

- **Valid headline:** on real NHTSA EV complaint narratives, the typed tool layer (arm d) takes silent-wrong from 20/60 to 0/60 at -1 exact. The conformal gate alone (arm c) does not move NHTSA. On v4_audit, the gate cuts SW from 16 to 9 at -19 exact.
- **Arm b = arm a**: v4 already emits the six ABSTAIN/CLARIFY lines without the grammar, so adding the grammar changes no greedy output on these sets. Its value is guaranteeing well-formed output, not accuracy.
- **Arm d on v4_audit is NOT a valid cost estimate.** Most lost items are correct tool calls that the typed layer refused as `ABSTAIN unsupported_signal`: signal_daily_mean 28, list_dtcs 13, system_log_errors 8, signal_before_event 7, service_availability 6, find_events 4. The precondition checks validate v4's synthetic audit questions against the demo store's signal catalogue and date range, which do not match v4's data. In addition, 29 CLARIFY/ABSTAIN targets were scored against a `REFUSED` outcome that has no mapping. Fix before quoting arm d on audit: run the typed layer against the v4 data store/catalogue and map `REFUSED` to the corresponding CLARIFY/ABSTAIN line. Then re-run arm d only; arms a-c checkpoints can be reused.
- Arm d sends the normalised question while arms a-c send raw text, so arm d's NHTSA gain mixes the typed-tool effect with normalisation.
- The Pi rebooted once mid-run (~18:27 IST) and resumed from per-item checkpoints. tau was reused from the 18:25:58 dev fit. The clock floor was 1.5 GHz; the post-reboot run was at 2.4 GHz with throttled=0x0, so latency is not comparable with the 1.5 GHz-capped runs.
