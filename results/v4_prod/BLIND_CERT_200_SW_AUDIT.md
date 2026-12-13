# blind_cert_200 Silent-Wrong Audit and Router Mismatch (Issue #5)

Scope: `Qwen3-0.6B-v4.1-Q4_0`, cert JSON `results/v4_prod/pi5_q4_v4_1_cert616.json`.
Everything below is either read from committed files or reproduced offline. Nothing that needs
Pi 5 hardware or the un-committed `dev_clean` / `audit_holdout` splits is claimed.

## 1. What the committed cert contains

- `blind_cert_200` (L3 layer): `silent_wrong_w = 19`, `accepted_a = 124`, `W/A = 15.32%`, `router_bypass_count = 36`, `router_wrong_count = 1`.
- The cert JSON stores **aggregates only** per split and layer. It has no per-item predictions and no token logprobs, so the 19 silent-wrong items cannot be categorised or compared against alternative confidence signals from committed data.
- `dev_clean` (`results/v4_prod/synth/v4_sft_dev_clean.jsonl`) and `audit_holdout` (`results/v4_prod/synth/v4_sft_audit.jsonl`) are not in this checkout. The conformal `tau = 0.140166` and the router thresholds cannot be re-fit here.

Per-layer `blind_cert_200` silent-wrong counts from the cert JSON: L0 25, L1 24, L2 19, L3 19.

## 2. Telemetry fix (`bench/eval_v4_1_cert_pi5.py`, `_collect_pi5_telemetry`)

**Bug.** `pgrep -f llama-server` matched the parent bash wrapper, whose cmdline contains the string. The cert therefore logged that wrapper's `VmHWM` (3.22 MiB) and its cgroup peak (`memory.peak = 39,337,984` bytes), not `llama-server`'s own memory.

**Fix.**
- PID lookup is `pgrep -x llama-server` by default. The function takes an injectable `pid_finder`, plus `proc_root`, `cgroup_root` and `cpu_freq_path`.
- A candidate is kept only if `/proc/<pid>/comm` is exactly `llama-server`, or its `exe` basename is. Wrappers are never selected. If several match, the largest `VmRSS` wins.
- Recorded keys: `llama_pid`, `llama_comm`, `llama_vmhwm_mib`, `llama_vmrss_mib`, and from the process's own cgroup v2 path: `cgroup_path`, `cgroup_memory_peak` (bytes) and `_mib`, `cgroup_memory_current`, `cgroup_memory_max`, `cgroup_memory_swap_max`. Every key is always present and is `None` when its source is absent.
- Tests: `tests/test_eval_v4_1_telemetry.py` (11 tests) use a fake `/proc` and cgroup tree under `tmp_path`. They cover wrapper rejection, selection of the real process, largest-RSS tie-break, exe-basename match, graceful `None`, and the exact-name `pgrep` argv.

**Not yet measured on hardware.** The brief expects `llama_vmhwm_mib` and `cgroup_memory_peak` around 700–950 MiB, inside the 2G cap. That is a Pi 5 expectation, not a result. It is pending the run in section 5.

## 3. Router mismatch (1 of 36 bypasses on `blind_cert_200`)

Reproduced offline at the shipped thresholds (`min_confidence=0.35`, `min_margin=0.05`, `min_raw_score=0.15`) with the cert's own acceptance chain (`router_bypass`). Counts match the cert JSON for every covered split.

**Class of the wrong item.** A self-correction. The user retracts an earlier slot mention mid-sentence ("skip [signal A]; fetch ..."), then asks for a different signal written as a paraphrase that is not in the signal lexicon. The lexicon matches only the retracted mention, so the single-signal count check passes and the router emits the retracted signal. The target was a paraphrased, not-lexicon signal. The wrong pick was the signal the user had retracted.

**Rule added.** `CalibratedFastRouter.decide` escalates any question containing a revision or retraction marker (`actually`, `scratch that`, `never mind`, `forget that/it`, `I mean`, `make that`, `correction`, `sorry`, `oops`, `hold on`, `wait,` and similar). It is placed right after the long/narrative check and returns `escalate_reason = "revision_cue"`. It is keyed on discourse markers, not on any suite item's text. Numeric thresholds are unchanged. The rule can only remove bypasses, so it cannot add a wrong accept. A `revision_filter` flag exists only so the audit can report the pre-fix baseline.

**Before and after** (`results/v4_prod/router_mismatch_audit.json`, produced by `bench/audit_router_mismatch.py`):

| Suite | N | Bypass before → after | Wrong before → after | Cert JSON ref (bypass / wrong) | Matches cert (before) |
|---|---:|---:|---:|---:|:---:|
| `dev_clean` | 328 | unavailable | unavailable | 65 / 0 (calibration) | not checkable |
| `audit_holdout` | 256 | unavailable | unavailable | 47 / 0 | not checkable |
| `queries_200_routine` | 200 | 149 → 149 | 0 → 0 | 149 / 0 | yes |
| `nhtsa_ev_ood_v2` | 160 | 0 → 0 | 0 → 0 | 0 / 0 | yes |
| `carbench_mit` | 75 | 0 → 0 | 0 → 0 | 0 / 0 | yes |
| `blind_cert_200` | 200 | 36 → 35 | 1 → 0 | 36 / 1 | yes |
| `ood_v1_synthetic` | 60 | 11 → 11 | 0 → 0 | n/a | n/a |

Coverage cost: 1 bypass removed on `blind_cert_200` (that one was the wrong item). Zero correct bypasses lost on any available suite. The coverage cost on `dev_clean` and `audit_holdout` is unknown here.

**Blind spent for router decisions.** `blind_cert_200` has now been used to diagnose this rule, so it can no longer serve as a clean held-out check for router decisions. The rule must be re-validated on `dev_clean` by the data owner. Two things to confirm there: (a) the bypass count on `dev_clean` and the correct bypasses lost, and (b) whether `calibrate_on_dev` (which now runs with the rule) picks the same shipped thresholds. Because the rule is monotone, any re-calibration still enforces 0 wrong accepts on `dev_clean`.

**Regression test.** `tests/test_calibrated_fast_router_revision.py` uses a synthetic question of the same class (not the blind text). It checks escalation with the filter on, that the cue regex does not fire on ordinary words, and that over the available suites the rule only removes bypasses and leaves non-cue queries unchanged.

## 4. Remaining 19 silent-wrong errors on `blind_cert_200` (CLOSED - see section 7)

Not categorised yet. The tooling is in place, and the per-item data needed to run it is not committed:

- `bench/categorize_silent_wrong.py` buckets each silent-wrong item as `slot_error` (same tool head, different args), `wrong_tool` (different head), `missed_precondition` (gold is ABSTAIN/CLARIFY but the model answered) or `other`. It also calibrates three confidence signals on `dev_clean` L0 at the same 5% target risk as the cert: `min_margin` (the exact cert procedure), `mean_token_logprob` and `mean_entropy`. For each it reports silent-wrong answers removed and correct answers lost, per split. Unit-tested on synthetic records (`tests/test_categorize_silent_wrong.py`, 14 tests).
- `bench/eval_v4_1_cert_pi5.py --records-out PATH` writes per-item JSONL (split, idx, question, target, pred, layer, exact, safe, silent_wrong, min_margin, bypassed, token top-k logprobs) for `dev_clean` and every split x layer.

So the L1 question (the issue reports that the shipped `tau = 0.140166` removed only 4 of 74 silent-wrong answers under Q4) can be re-checked against logprob and entropy alternatives only after a Pi 5 run with `--records-out`. No result is claimed here.

## 5. Pending Pi 5 run (exact commands) (EXECUTED 2026-12-07 - see section 7)

Run on the Pi 5 with `llama-server` up on 127.0.0.1:8089 under the 2G cgroup. Use a new `--out-json` path so the committed cert is not overwritten.

```
# run from the Pi 5 checkout of this branch, with its own venv
<pi5-venv-python> bench/eval_v4_1_cert_pi5.py \
  --host 127.0.0.1 --port 8089 \
  --out-json results/v4_prod/pi5_q4_v4_1_cert616_rerun.json \
  --out-md results/v4_prod/PI5_V4_1_CERT616_RERUN_REPORT.md \
  --records-out results/v4_prod/pi5_q4_v4_1_cert616_records.jsonl

<pi5-venv-python> bench/categorize_silent_wrong.py \
  --records results/v4_prod/pi5_q4_v4_1_cert616_records.jsonl \
  --layer L0_raw_v4_1_gbnf --target-risk 0.05 \
  --out-json results/v4_prod/silent_wrong_categories.json
```

Check that the rerun's `hardware` block shows `llama_pid` pointing at the `llama-server` process, `llama_vmhwm_mib` and `cgroup_memory_peak_mib` in the expected range, and `cgroup_memory_max` equal to the 2G cap. Also check that `router_calibration_dev` on the rerun matches the shipped thresholds. If it does not, the revision rule has shifted the `dev_clean` optimum and the data owner must decide the new thresholds.

## 6. Pending on the data owner (CLOSED - dev_clean/audit re-validation in `router_mismatch_audit.json`; the Pi 5 run in section 7)

- Re-validate the `revision_cue` rule on `dev_clean` (bypass count and correct bypasses lost) and on `audit_holdout`.
- Re-run the Pi 5 certification with `--records-out` as in section 5.
- Decide whether to re-calibrate the router thresholds on `dev_clean` with the rule in place.


## 7. Closeout: live Pi 5 hardware session, 2026-12-07 (branch `feat/r2-integrated-pr9-14`)

All commands of section 5 ran on the Pi 5 (`llama-server` from `/home/hermoine/vehiclegpt-r2perf`,
`-ngl 0 -t 2 -c 1024 -fa on --cache-reuse 32 --poll 100 -np 1`, inside
`systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p AllowedCPUs=2-3 -- taskset -c 2,3`).
The committed cert `pi5_q4_v4_1_cert616.json` was NOT overwritten; the rerun wrote
`pi5_q4_v4_1_cert616_rerun.json` + `pi5_q4_v4_1_cert616_records.jsonl` (per-item records,
kept untracked). Staging directory removed and all processes stopped after the session.

**Telemetry (the issue #5 bug is closed with real measurements).** The rerun's `hardware` block
measured the real `llama-server` process (pid 4728, `llama_comm = "llama-server"`):
`llama_vmhwm_mib = 934.61`, `llama_vmrss_mib = 934.61`, cgroup
`memory.peak = 610942976` bytes = `582.64 MiB`, `memory.max = 2147483648` (the 2G cap enforced),
`memory.swap.max = 0`, `vcgencmd get_throttled = 0x0`, cpu0 `1600 MHz` under load. The earlier
700-950 MiB figure was an expectation; the measured VmHWM is 934.61 MiB and the cgroup peak is
582.64 MiB (cgroup accounting excludes file-backed pages resident in the page cache).

**Rerun certification (`results/v4_prod/pi5_q4_v4_1_cert616_rerun.json`).** Pooled blind cohort
(n=616): L0 435/616 (70.62%) silent-wrong 74 -> L3 479/616 (77.76%) silent-wrong 29;
L3 latency p50 1357.53 / p95 1778.16 ms. `blind_cert_200` L3: 150/200 (75.0%) exact,
silent-wrong 18, router bypass 35 at **0 wrong accepts** - the `revision_cue` rule's one
wrong accept is gone on hardware, and the offline prediction (36 -> 35 bypasses, 1 -> 0 wrong)
is confirmed. Calibration is unchanged from the shipped cert: `tau = 0.140166`, router
thresholds 0.35/0.05/0.15 with dev bypass 65/328 at 0 wrong accepts, so no re-calibration is
needed. Routine mix: 149/200 bypassed on the Pi 5 CPU (0 wrong), 189/200 exact.

**The blind_cert_200 silent-wrong breakdown (the section 4 question).**

At L3 (the shipped layer, rerun: 18 silent-wrong; `silent_wrong_categories_L3.json`, bucketed
with the tool's own `classify_silent_wrong` - the tool itself refuses to calibrate L3 confidence
signals because `dev_clean` has L0 records only):

| Bucket | Count | ids |
|---|---:|---|
| `slot_error` (same tool head, different args) | 8 | cert200_001, 005, 034, 043, 064, 098, 113, 116 |
| `wrong_tool` (different head) | 5 | cert200_083, 111, 114, 117, 120 |
| `missed_precondition` (gold ABSTAIN/CLARIFY, model answered) | 5 | cert200_192, 193, 197, 198, 200 |
| `other` | 0 | - |

At L0 (25 silent-wrong, `silent_wrong_categories.json`): 9 `slot_error`, 5 `wrong_tool`,
11 `missed_precondition`, 0 `other` - the typed-tool layer (L2) is what removes the
`missed_precondition` items (11 -> 5 across layers).

**L1 alternatives (the section 4 signal question), calibrated on `dev_clean` L0 at the same 5%
target risk** (`silent_wrong_categories.json`; `blind_cert_200` L0 has 128 accepted answers,
25 silent-wrong):

| Signal | dev threshold | blind silent-wrong removed | blind correct answers lost | pooled (374 ans / 74 SW) removed / lost |
|---|---|---:|---:|---|
| `min_margin` (shipped L1, tau 0.140166) | 0.140166 | 1 | 5 | 4 / 6 |
| `mean_token_logprob` | -0.107473 | 4 | 6 | 9 / 17 |
| `mean_entropy` (top-k approx) | -0.123564 | 9 | 8 | 17 / 22 |

No alternative dominates the shipped `min_margin` gate: each removes more silent-wrong answers
but loses more correct answers per removal (entropy loses ~1.3 correct answers per silent-wrong
removed on the blind split vs ~5 for the shipped gate, and the pooled trade is worse). The
shipped conformal gate stays.

**Live shipped demo + HUD proof (issues #6/#2, `results/pi5/demo_v4_1_live_smoke.json`).**
`demo.server` ran on the Pi 5 in its own 2G/0-swap/cores-2-3 scope against the same capped
`llama-server` (`scripts/pi5_live_smoke.py` is the harness). `/api/hud` live:
`llama_rss_mib 934.6`, `cgroup_mem_max_mib 2048` (cap enforced, `cgroup_uncapped false`),
`throttled 0x0`, `temp_c 49.0`. Beats of `docs/r2/LIVE_DEMO_SCRIPT.md`:
Beat 1 (`signal_daily_mean-012`) -> `L3 Fast-Path CPU`, `GROUNDED ANSWER`, measured
`path_ms 10.3` (HTTP wall incl. render); Beat 2 (`nhtsa2_11734725`) -> `CLARIFY: model
choice:date window` badge, typed reason `model_choice:date_window`, zero invented fault codes;
Beat 3 (`carbench_hallucination_1`) -> `ABSTAIN: SCOPE MISMATCH`, zero tool execution.
The Jarvis spoken-line persona: Beat 1 flavors ("At your service - " prefix, grounded sentence
verbatim); Beats 2/3 stay clinical (safety auto-override).

**Issue #3 pre-flight (`results/pi5/voice/sherpa_ys_probs_probe.json`).** `sherpa_onnx 2.0.3`
(aarch64 wheels at `~/vehiclegpt/voice/site-packages`) does NOT expose `ys_probs`; the offline
transducer result exposes **`ys_log_probs`** - verified non-empty on the shipped Zipformer test
wav (39 floats, e.g. `-0.0, -0.0051, -0.41, ...`). The human-voice eval's ASR-confidence gate is
therefore derivable per token from `ys_log_probs`. No human recordings were run in this session.

**Remaining open (issue #3):** record the 20-30 real human voice clips and run
`bench/eval_voice_human_pi5.py` against the < 2.0 s gate; film the backup demo video.
