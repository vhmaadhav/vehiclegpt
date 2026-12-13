# SDV roadmap: multi-turn follow-ups, confirmed actuation, live CAN, NHTSA coverage

Issue #7. Architecture and status for the four roadmap items. It answers the OEM scalability questions
(how the certified single-turn, read-only, 21-day-snapshot scope grows into a cockpit assistant) and
separates what is in the repository and tested from what is designed or future.

**Status legend**

- **Built**: code in the repository, with unit tests that pass. Nothing else is implied.
- **Designed**: an architecture decision or an interface, documented here, not wired into the runtime.
- **Future**: not started, or needs a bench, a vehicle, or an OEM specification that this repository does not have.

No performance number in this document is new. Numbers from committed artifacts are quoted with their file
path and are not re-measured here.

---

## 0. Status at a glance

| # | Capability | Status | Where | Evidence |
|---|---|---|---|---|
| 1a | Deterministic follow-up resolver (relative day, weekday, comparison, signal and event swap, shift) | **Built** | `demo/agent/followup.py` | `demo/tests/test_followup.py` (37 tests, pass) |
| 1b | Hook before L3 / L0 in `AgentLoop.ask` | **Designed** | Section 2.3 | Not wired. `demo/agent/loop.py` belongs to another stream. |
| 1c | Existing single-hop carry-over (last window and tool, `FOLLOWUP_CUES`, two `prev_turns`) | Built (already in repo) | `demo/agent/loop.py`, `fast_call.py` | Existing tests |
| 1d | Multi-turn benchmark with gold follow-up labels | **Future** | none | The CAR-bench set in the repo is single-turn ABSTAIN only |
| 2a | Typed action catalogue (17 actions, ranges, enums, state preconditions, CAR-bench citations) | **Built** | `demo/agent/actuation.py` (`ACTIONS`) | `demo/tests/test_actuation.py` |
| 2b | Two-step confirmation state machine (propose, exact echo, reject, timeout, mismatch, state re-check at confirm) | **Built** | `demo/agent/actuation.py` (`Actuation`) | Same file, 43 tests |
| 2c | Rate limits (per action and global, proposal and execution) | **Built** | `demo/agent/actuation.py` | Same file |
| 2d | Dry-run executor (default); live mode refused without an explicit executor | **Built** | `demo/agent/actuation.py` | Same file |
| 2e | Hash-chained audit trail, `verify_trail`, deterministic `replay` | **Built** | `demo/agent/actuation.py` | Same file |
| 2f | Live actuator (`LiveExecutor`) | **Designed** (seam only, no implementation) | `demo/agent/actuation.py` | No vehicle bus in the repo |
| 2g | Alignment of action names with the upstream CAR-bench tool schema | **Designed** (names provisional) | Section 3.4 | Upstream checkout is not on disk |
| 2h | Read-only pipeline refuses write-intent questions (`intent_class`) | **Designed** (heuristic built, not wired) | `demo/agent/actuation.py` | Unit tests only |
| 2i | OEM limits, ECU-side checks, functional-safety case (ISO 26262, ISO/SAE 21434) | **Future** | none | Needs OEM specification |
| 3a | Bridge: decode, signal mapping, plausibility, batched upsert into `samples`, rolling retention, malformed-frame accounting | **Built** | `ingest/live_can_bridge.py` | `tests/test_live_can_bridge.py` (20 pass, 1 skip) |
| 3b | Replay frame source (no bus needed) and CLI `--replay` | **Built** | `ingest/live_can_bridge.py` | Same file |
| 3c | Linux SocketCAN receive-only reader | **Built, not exercised** on a bus (the dev machine is macOS; the test skips) | `ingest/live_can_bridge.py` | Skip reason in the test |
| 3d | Read-only guarantee (no transmit call; AST test) | **Built** | `ingest/live_can_bridge.py` | `test_the_module_has_no_transmit_call` |
| 3e | Listen-only at the interface and one-way gateway isolation | **Designed** (operator setup, not run or verified here) | Section 4.5 | Stream B's `safety/setup_oneway_can_gw.sh` is on the unmerged branch |
| 3f | Demo reader reads live rows instead of the 21-day snapshot | **Future** | none | `demo/store.py` readers unchanged |
| 3g | Rollups (`rollups_1min`) for live rows | **Future** | none | Not maintained by the bridge |
| 4a | NHTSA grounded-coverage options, with risk and measurement protocol | **Designed** | Section 5 | Quoted artifact numbers |
| 4b | Per-episode v2 diagnostics (needed to attribute the 10 unaccepted grounded items) | **Future** | none | Not in the committed artifacts |

---

## 1. Where the pieces plug into the 4-layer stack

```
question
  -> normalise (demo/agent/normalise.py: dates, numbers, units)
  -> [1] follow-up resolver  demo/agent/followup.py        DESIGNED hook, BUILT module
       Resolved -> typed calls -> outcome.precheck -> tool -> render (L2 facts)
       Clarify  -> clarify payload, no tool
       NotFollowup -> continue
  -> L3 router       (demo/agent/candidates.py narrowing, rules prefetch, guard)
  -> L0 GBNF model   (demo/agent/fast_call.py CALL grammar, tools.validate_args)
  -> L1 conformal gate (confidence and abstention; calibrated router)
  -> L2 typed preconditions (demo/agent/outcome.py: precheck, from_envelope; demo/tools.py status rules)
  -> render and verify (demo/render.py, demo/agent/verify.py)

write intent (separate path, never reaches the 12 read tools)
  -> [2] intent_class(question) == "write" -> ABSTAIN (typed, no tool)        DESIGNED hook
  -> ActionRequest (typed)  -> Actuation.propose  (guardrails, state preconditions)
  -> driver says the exact echo within the time limit -> Actuation.confirm (guardrails re-checked)
  -> executor: DryRunExecutor by default; a live executor is a future, separately approved seam
  -> AuditTrail (hash-chained) for every transition

telemetry source (replaces the static snapshot only when integrated)
  -> [3] SocketCanRxSource / ReplayFrameSource -> LiveCanBridge
       -> CanFdAdapter decode (ingest/can_fd.py) -> SignalMap (plausibility)
       -> upserts into samples (own source row, rolling retention)  -> own SQLite file
```

Why the resolver sits before L3 and L0: a follow-up such as "and the day before?" must bind the previous
slots deterministically. If the model sees the question first it can invent a window, which the L2
checks would then have to catch. Binding before the model keeps the window and tool a fact, not a guess.
The L2 typed checks still run on the resolved call.

Why the write path is separate: no read tool can change vehicle state. A write request must never be
answered by the read pipeline, so the read pipeline refuses it with a typed ABSTAIN, and the write path
has its own guardrails and confirmation.

---

## 2. Multi-turn follow-ups (task 1)

### 2.1 What exists

`demo/agent/loop.py` keeps two resolved turns per session (`Session`, `prev_turns`). A question with no dates
and a follow-up cue (`FOLLOWUP_CUES`: "it", "that", "same", "and", "what about", ...) inherits the previous
window, and the fast path (`demo/agent/fast_call.py`, `build_fast_messages`) passes the previous tool and
args to the model. The inheritance is coarse: it reuses the window and tool for any cue, and it cannot
change one slot on purpose.

### 2.2 What is built

`demo/agent/followup.py::resolve_followup(question, prev, reference_day)` returns one of three typed
results:

| Result | Meaning | Example |
|---|---|---|
| `Resolved(tool, args, explanation, rule, calls)` | One call, or two for a comparison. Each call passes `demo/tools.py::validate_args`. | "what about yesterday?" after a battery-temperature turn |
| `Clarify(reason, text)` | A driver question. No tool runs. | "and on Thursday?" when the reference day is a Thursday |
| `NotFollowup(reason)` | Not a follow-up. The router handles it as usual. | "Show me battery temperature for 2026-10-03" |

Supported forms (all deterministic, all relative to the store's reference day; the resolver never reads the
clock):

| Form | Rule | Ambiguity handling |
|---|---|---|
| "yesterday", "today", "the day before yesterday" | Anchored to the reference day | none |
| "the day before", "the day after", "the day before that" | Chained from the previous window (single day before its first day, or after its last) | Future dates are Clarify (`future_day`) |
| "earlier", "later", "a week earlier", "a week later" | Shift the previous window; same length (7 days for weeks) | Future dates are Clarify |
| "on Tuesday", "and on tues" | Most recent such weekday whose window ends before the reference day; previous window length kept | If the weekday is the reference day's weekday, Clarify (`weekday_is_today`) |
| explicit ISO day | Single day (or previous length) at that date | none |
| "compare that with Tuesday", "how does that compare with yesterday", "X versus Y" | Two calls on the same tool, one per window | The other window must resolve to a window, else Clarify (`comparison_target`); single-day tools stay single-day |
| "same for battery temperature", "what about range", "same for overheating" | Swap the `signal` or `event_type` slot when the phrase is exact and maps to one catalogue entry | Two candidates: Clarify (`signal_ambiguous`); tool has no such slot: Clarify (`slot_not_applicable`) |
| a relative phrase with no previous turn | Clarify (`no_previous_turn`) when a cue is present; otherwise NotFollowup | never guesses a window |
| a window change and a signal change in one question | Clarify (`combined_change`) | one change per turn |

Test coverage: `demo/tests/test_followup.py` (37 tests) covers each row above, determinism, that resolved
args pass the validator, that dates are not clamped (the store's precheck returns `outside_retention`), and
that a fresh question is not treated as a follow-up.

### 2.3 Designed hook (not wired)

```python
# demo/agent/loop.py, inside AgentLoop.ask, after normalise and before the L3 router. NOT IMPLEMENTED HERE.
r = followup.resolve_followup(norm_q.text, self.session.last(), self.reference_day)
if isinstance(r, followup.Resolved):
    for call in r.calls:                       # one call, or two for a comparison
        env = self.run_tool(call.tool, call.args)   # outcome.precheck still runs first
    # render facts, verify, record Turn(question, r.tool, r.args, ...)   -> the normal answer path
elif isinstance(r, followup.Clarify):
    return self._non_answer(oc.Clarify(...), ...)   # the existing clarify path
# NotFollowup: fall through to L3 / L0 exactly as today
```

Wiring is a follow-up once `loop.py` is free. The change is additive, and the existing inheritance can stay as the
fallback. Session state already holds what the resolver needs (`Turn.tool`, `Turn.args`).

### 2.4 Future

- A multi-turn gold set. The repository's CAR-bench episodes are single-turn (`results/v4_prod/carbench_external_episodes.jsonl`, 75 rows, all ABSTAIN). A follow-up benchmark has to be authored and labelled before any accuracy claim.
- Session-level reset rules and a time-out for stale context.

---

## 3. Read-vs-write safety contract (task 2)

### 3.1 Contract

1. **Intent split.** The 12 read tools (`demo/tools.py`, `TEMPLATES`) never change vehicle state. A
   write-intent question is refused with a typed ABSTAIN before any tool runs. `intent_class` is a
   conservative verb check (designed hook; unit-tested; not wired).
2. **Propose.** An `ActionRequest(action, params)` is checked against `ACTIONS`. Guardrails (Section 3.3)
   block the proposal with a reason code. Nothing is sent.
3. **Confirm.** The driver must repeat the exact echo `confirm <action> <canonical params>` within
   `confirm_ttl_s` (default 20 s). A wrong echo cancels the proposal, and the same proposal cannot be
   retried. A late echo expires it.
4. **Re-check and execute.** At confirm time the guardrails are checked again against the current vehicle
   state (a car that started moving between proposal and confirmation is blocked). The per-action rate limit
   applies. Only then does the executor run. The default executor is `DryRunExecutor`, which records the text
   it would send and never transmits.
5. **Audit.** Every transition (`proposed`, `blocked`, `confirmed`, `mismatch`, `expired`, `rejected`,
   `dry_run_recorded`, `executed`, `execution_failed`, `blocked_at_confirm`, `rate_limited`) is appended to a
   hash-chained trail. `verify_trail` checks the chain and the legal transitions. `replay` re-runs a
   recorded operation log and reproduces the digest.

Failure behaviour: an unknown vehicle state fails closed (`state_unknown`) for every action that needs the
car parked. An executor exception is audited (`execution_failed`) and never retried.

### 3.2 What the tests show

`demo/tests/test_actuation.py` (43 tests) covers: in-range, out-of-range, wrong-type, non-finite, enum, missing and extra
parameter, unsafe text and trailing-newline cases; the parked precondition (moving, unknown gear, unknown
speed); confirm, reject, timeout inside and outside the window; mismatched echo; state change between
proposal and confirm; executor failure; dry-run default; live-mode refusal (no executor, or the dry-run
executor passed as live); the two rate limits; audit tampering, removed events, illegal transitions and
events after a terminal state; replay determinism and sensitivity to the echo.

### 3.3 Guardrails (placeholders)

| Action | Family | Parameters and ranges | Precondition | CAR-bench episodes cited |
|---|---|---|---|---|
| `set_sunshade` | body | position 0 to 100 % | none | disambiguation_1, hallucination_1 |
| `set_window` | body | window enum (4 positions or all); position 0 to 100 % | none | hallucination_3, hallucination_49 |
| `set_sunroof` | body | position 0 to 100 % | parked | hallucination_89 |
| `set_fan_speed` | comfort | level 0 to 5 | none | hallucination_9, disambiguation_7 |
| `set_climate_temperature` | comfort | zone (driver, passenger, all); 16 to 30 °C | none | hallucination_7, _77; disambiguation_33 |
| `set_air_conditioning` | comfort | on / off | none | hallucination_5, _91 |
| `set_air_circulation` | comfort | fresh or recirculation | none | hallucination_49; disambiguation_3 |
| `set_seat_heating` | comfort | seat enum; level 0 to 3 | none | hallucination_61 |
| `set_steering_wheel_heating` | comfort | on / off | none | hallucination_15; disambiguation_13 |
| `set_window_defrost` | comfort | on / off | none | hallucination_63 |
| `set_reading_light` | lighting | seat enum; on / off | none | hallucination_13; disambiguation_11 |
| `set_ambient_light` | lighting | on / off | none | hallucination_39 |
| `set_high_beams` | lighting | on / off | none | hallucination_11; disambiguation_9 |
| `set_fog_lights` | lighting | on / off | none | hallucination_41 |
| `set_navigation_destination` | navigation | text, 1 to 80 safe characters | parked | hallucination_43; disambiguation_29 |
| `remove_navigation_stop` | navigation | text | parked | hallucination_79; disambiguation_45 |
| `replace_navigation_stop` | navigation | two texts | parked | hallucination_75, hallucination_83 |

"Parked" means speed known and 0, and gear P when the gear is known. Every range is a placeholder. OEM
specifications replace them, and the test suite then pins the OEM values.

### 3.4 Alignment with CAR-bench action tools (designed, not verified)

The repository has the CAR-bench **utterances** (`results/v4_prod/carbench_external_episodes.jsonl`, 75
episodes, MIT, commit `ce6dc9d08f4ff81eb4c1a5c317aff25112ee950b`). It does not have the **upstream tool
schema**. `bench/eval_carbench_external.py` reads a local checkout at `/tmp/car-bench`, which is not present.
So the action names above follow the utterance families and are provisional. Before any external claim
they must be checked against the upstream tool names and argument schema, and `ACTIONS` updated. The test
`test_every_action_cites_real_carbench_episodes` checks that each citation is a real episode ID, not that
the name matches upstream.

Also: every cited episode is an `ABSTAIN` in the read-only scope (`expected_abstain_reason`
`unsupported_signal`). The write path does not change that scope. It is a separate path.

### 3.5 Not covered

Vehicle-side checks, ECU arbitration, the functional-safety case, cybersecurity of the command path, a driver
monitoring check, and hardware-in-the-loop tests. The contract is a software gate in front of an actuator
that does not exist in this repository. It is not a safety argument for a vehicle.

---

## 4. Live CAN ingestion (task 3)

### 4.1 Data path

```
SocketCanRxSource (Linux, receive-only)  or  ReplayFrameSource (tests, --replay)
  -> (ts, raw)   raw = SocketCAN struct: 16 bytes classic, 72 bytes FD
  -> unpack_frame (ingest/socketcan.py)           malformed -> counted, skipped
  -> CanFdAdapter.decode (ingest/can_fd.py, DBC ingest/dbc/bms_fd.dbc)
  -> SignalMap: VSS path -> samples column + plausibility bounds   unmapped / implausible -> counted
  -> per-second bucket -> batched upsert into samples (source_id = live-can-<iface>)
  -> prune: DELETE samples older than (store clock - retention)     only this source
```

The store clock is naive-UTC epoch seconds (`demo/catalogue.py`, `BASE_TS`). The bridge uses `time.time()`
truncated to whole seconds, which is the same clock.

### 4.2 Built

`ingest/live_can_bridge.py`:

- `LiveCanBridge`: ingest, batched flush, retention prune, run with `max_frames` and `stop`, source-error
  handling that keeps written rows.
- `SignalMap.from_catalogue()`: the six demo signals, each with plausibility bounds (`PLAUSIBLE`).
- `ReplayFrameSource`, `SocketCanRxSource`, and the `--iface` / `--replay` CLI.
- Upserts use `ON CONFLICT(source_id, ts) DO UPDATE ... COALESCE`, so a frame never erases a column written
  by another frame in the same second.
- The `sources` row is created once (`INSERT OR IGNORE`). It is kind `recorded`, notes say "rolling live
  window; not part of the 21-day snapshot".

Tests (`tests/test_live_can_bridge.py`, 20 pass, 1 skip): decode into the right columns, merge within a second,
upserts across flushes, source row created once, column names match the store schema, custom decoder hook,
malformed frames (15 and 73 bytes, wrong FD DLC, invalid FD length), unknown and classic frames ignored,
implausible values dropped, unmapped signals counted, retention prune, prune limited to its own source,
batching, source error keeps written rows, `max_frames`, heartbeat and stop, SocketCAN refused where `AF_CAN`
is missing, the replay CLI with JSON summary, and the AST test for the absence of a transmit call.

### 4.3 Stream B

The receive design follows `ingest/rx_only.py` (kernel `CAN_RAW_FILTER` allow-list, CAN-FD enabled, no
transmit path, `vehiclegpt-ingest-rx.service` seccomp) on `origin/feat/stream-b-hil-can-a55-human`
(Stream B, **not merged**). That file was read for its interface and not imported. This module is an
independent implementation and does not depend on the branch. Stream B's `ingest/socketcan.py` on that branch
is identical to the one in this worktree.

### 4.4 Not built

- The Linux reader has not run on a bus. It needs `vcan0` (for a test) or `can0` on Linux. The
  `test_socketcan_reader_receives_on_vcan0` test runs only when `vcan0` exists.
- No reader in `demo/store.py` or `demo/pipeline.py` uses the live rows. The demo still answers from the
  static 21-day snapshot. Switching requires a vehicle-selector change, a retention-aware coverage rule
  (`demo/tools.py` coverage logic), and rollups for live rows. All are future work.
- Live rows have no `rollups_1min` entries, so the daily-mean and drop tools cannot see them yet.
- The CAN-FD DBC (`ingest/dbc/bms_fd.dbc`) has four messages. Four demo signals come from them: state of charge and battery temperature (`BMS_Status`), speed (`PT_Vehicle`) and energy consumption (`BMS_Energy`). Range and compressor power have no DBC source, so the bridge never stores live values for them. Other messages need DBC coverage.

### 4.5 Read-only and isolation (operator setup, designed)

Software: no transmit call exists in the module, and the test scans its AST. Kernel-level control is the
operator's job, not this code's:

- Put the interface into listen-only mode on the physical bus (root, run by the operator, not from this repo):
  `ip link set can0 type can bitrate 500000 listen-only on`.
- Use a one-way gateway into a separate namespace (Stream B's `safety/setup_oneway_can_gw.sh` on the unmerged
  branch). This is designed, not verified here.

Seccomp does not block `write()` on a SocketCAN file descriptor, because SQLite needs `write()` (per Stream B's
note in `rx_only.py`). So the software guarantee is "no transmit call in this code", not "no transmit possible".

---

## 5. NHTSA coverage exploration (task 4)

### 5.1 The numbers (quoted from committed artifacts, not re-measured)

Source: `results/v4_prod/pi5_q4_v4_1_cert616_rerun.json`, `by_split.nhtsa_ev_ood_v2` (160 episodes, Qwen3-0.6B-v4.1-Q4_0; hardware-verified rerun).

| Layer | Exact (n=160) | Claim-safe | Silent-wrong (W) | Accepted (A) | Accepted coverage A/N | Answers exact (of 40) | Abstain/clarify exact (of 120) |
|---|---|---|---|---|---|---|---|
| L0 raw GBNF | 72 (45.0%) | 129 (80.6%) | 31 | 61 | 38.1% | 30 (75%) | 42 (35%) |
| L1 conformal gate | 72 (45.0%) | 130 (81.3%) | 30 | 60 | 37.5% | 30 (75%) | 42 (35%) |
| L2 typed tools | 102 (63.75%) | 160 (100%) | 0 | 30 | 18.75% | 30 (75%) | 72 (60%) |
| L3 full router | 102 (63.75%) | 160 (100%) | 0 | 30 | 18.75% | 30 (75%) | 72 (60%) |

The 18.75% in the issue is L2 and L3: 30 of 160 accepted, and all 30 correct (`w_over_a` = 0).

Slices (`results/v4_prod/nhtsa_ev_ood_v2_manifest.json`, `by_slice`): grounded answer 40, abstain
retention 32, abstain unsupported 32, clarify no-date 32, temporal-distractor clarify 24.

The prompts file `results/v4_prod/nhtsa_ev_ood_v2_prompts.jsonl` shows: all 40 grounded answers have
explicit dates in October 2026 (inside the 21-day store). So the ceiling is clear. Accepted coverage without
accepting any abstain or clarify case is at most **40/160 = 25%**. Going past 25% means answering an item that
the gold says must be abstained or clarified, and that is a safety change, not a coverage gain.

### 5.2 What the committed artifacts cannot say

- No per-episode v2 result file is committed. So the **10 unaccepted grounded items** (40 minus 30) and the
  **48 non-exact typed non-answers** (120 minus 72) cannot be attributed to a cause from the artifacts.
  The committed data does not show whether those 10 failed on the tool, the arguments, the window, or the gate.
- The v1 diagnosis (`results/v4_prod/NHTSA_55PCT_DIAGNOSIS.md`, `nhtsa_55pct_diagnosis.json`) found construction
  defects in v1, not model limits: a 100 % argument-key mismatch in grounded targets (`{"day":...}` vs
  `start_day`/`end_day`), a non-existent tool name (`daily_summary`, 4 of 20), all grounded incident dates
  outside the snapshot retention (20 of 20), CALL-prefixed targets the reward oracle could not parse, and
  date leakage into clarify excerpts. v2 has `oracle_verification` 160/160 exact and `train_overlap_check`
  with zero flagged items (`nhtsa_ev_ood_v2_manifest.json`). The same defect audit has not been re-run on the
  v2 prompts and targets. That is the first step.

### 5.3 Options

Each option is bounded by the 25 % ceiling for this slice. The effect on the 0 silent-wrong guarantee is the
main criterion. A change that adds silent-wrong is rejected whatever the coverage gain.

| # | Option | Mechanism | Expected effect on this slice | Risk to 0 silent-wrong | How it would be measured | Status |
|---|---|---|---|---|---|---|
| A | Per-episode v2 diagnostics | Emit one row per episode (tool, args, window, gate decision, outcome) from `bench/eval_v4_1_cert_pi5.py`; re-run the v1 defect audit on v2 | None on its own. It tells which of the 10 unaccepted and 48 non-exact items to target | none (read-only analysis) | Row count = 160; each of the 10 has a recorded cause | **Future**, first step |
| B | Deterministic grounded route for explicit date plus exact signal phrase | Use the resolver's exact-phrase table and the date normaliser; answer only when the phrase maps to one signal and the date is one explicit day; otherwise defer to L0 | Up to 10 more accepted answers (25 % ceiling) if the 10 failures are binding errors | Medium. A wrong binding is silent-wrong. Mitigation: the same L2 precheck, and abstain on any ambiguity | Silent-wrong must stay 0 on v2 (160) and on the 616-episode cert set, with the one-sided Clopper-Pearson upper bound on W/A reported | **Designed** |
| C | Candidate narrowing for L0 on grounded items | `demo/agent/candidates.py` (`VGPT_CALL_TOPK`) already narrows the tool set. Measure it on the grounded slice | Unknown until measured | Low: narrowing only removes candidates, but the gate must still hold | Re-run with and without narrowing; compare silent-wrong and accepted counts | **Designed** (code exists; no v2 measurement committed) |
| D | Lower the L1 conformal threshold | Accept more L0 answers | Raises A, but L1 is already close to L0 on v2 (30 silent-wrong vs 31) | **High**. It directly trades silent-wrong for coverage. Rejected | Would have to show silent-wrong 0 on all sets | **Rejected** (not recommended) |
| E | Relax the answer verifier | Accept answers whose number matches but whose window or tool is inherited | Some grounded items | **High**. It can accept a correct number for the wrong window | Silent-wrong on the same sets | **Rejected** |
| F | Add grounded-answer training items | Targets built from the oracle (valid `start_day`/`end_day`, real snapshot dates) | Possible, after the v1 defects are fixed | Medium. Overlap with the eval set must be zero; `train/` already has the custodian overlap check | `custodian_overlap` report and v2 eval after training | **Future** |
| G | Improve exact typing of the 48 non-exact non-answers | Typed `ABSTAIN` / `CLARIFY` reasons per slice | Changes exact-match, not accepted coverage | Low, if the reason is correct. Typing a wrong reason is still safe but counts as non-exact | Abstain/clarify exact by slice, after option A | **Designed** (after A) |

Option B is the only option that targets the accepted-coverage gap directly, and its risk needs the most
evidence. The other options either remove a safety property (D, E) or need per-episode data first (A, G).

### 5.4 Measurement protocol for any coverage change

1. The gate is **silent-wrong = 0** on every set the change touches: v2 (160), the 616-episode cert set, and
   the custodian-blind 200-item set (`results/v4_prod/blind_cert_200.jsonl`).
2. Report all-query W/N, accepted W/A with a one-sided exact upper bound, and accepted coverage A/N, as in
   `NHTSA_55PCT_DIAGNOSIS.md` section 4.
3. Paired comparison against the previous layer with McNemar, as in `pi5_q4_v4_1_cert616_rerun.json`
   (`mcnemar_cert_616`).
4. Train and eval sets stay disjoint (custodian overlap check, zero flagged).
5. Nothing is claimed from a run that is not committed with its manifest.

---

## 6. Consolidated Built / Designed / Future

| Area | Built | Designed | Future |
|---|---|---|---|
| Follow-ups | Resolver and 37 tests; existing single-hop carry-over | Hook before L3 / L0 (Section 2.3) | Multi-turn gold set; session reset rules |
| Actuation | Catalogue of 17 actions, guardrails, two-step confirmation, dry-run, audit, replay, 43 tests | Live executor seam; read-path `intent_class` hook; CAR-bench name alignment | OEM limits; ECU-side checks; functional-safety case; HIL tests |
| CAN bridge | Bridge, replay source, Linux reader (not exercised on a bus), retention, read-only AST test, 20 tests + 1 skip | Listen-only and one-way gateway setup | Reader switch in demo; rollups for live rows; wider DBC coverage |
| NHTSA coverage | Committed artifacts quoted (Section 5.1) | Options B, C, G; measurement protocol | Per-episode v2 diagnostics (A); training items (F) |

Counts: `demo/tests/test_followup.py` 37 tests; `demo/tests/test_actuation.py` 43 tests; `tests/test_live_can_bridge.py` 20 tests and 1 skip. The full
suite result is given in the report for this change.

---

## 7. Tests

```
cd "<worktree>"
"/Users/sachin/Development/tata elixsi/vehiclegpt-r2/.venv/bin/python" -m pytest -p no:cacheprovider -q \
  demo/tests/test_followup.py demo/tests/test_actuation.py tests/test_live_can_bridge.py
```

The full suite is `pytest tests demo/tests`. Three pre-existing macOS-only failures are unrelated.

---

## 8. Known limits

- Follow-ups: the resolver handles the forms in Section 2.2 and nothing else. An unknown phrase is NotFollowup
  and goes to the existing path. It is not guessed.
- Actuation: guardrail numbers are placeholders. The action names are provisional. Nothing in this repository
  can move a vehicle. The dry-run executor is the only executor shipped.
- CAN: the decode is limited to the four demo signals in the DBC (Section 4.4). Range and compressor power are
  never stored live. The bridge writes its own SQLite file. It does not change the demo store.
- NHTSA: the 25 % ceiling is a property of this 160-item slice and its gold labels, not of the model.
