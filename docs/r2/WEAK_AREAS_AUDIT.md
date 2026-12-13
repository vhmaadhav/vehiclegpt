# Weak Areas Audit (read-only, against raw files) — 3 Dec 2026

> **Post-merge status note:** This audit was written against base commit `6fff311` before commits `6efdea0..13d9b6c` and `d25a4ed` merged. Since `6fff311`, the following items flagged below have been resolved with raw committed files + manifests: real Figshare `30970450` SOME/IP PCAPs (`b1_someip_figshare_30970450.json`), real CAN-MIRGU (`b1_can_mirgu_real.json`), real TUM BMW i3 physics-decomposed attribution (`b3_tum_i3_real_attribution.json`), capped Pi 5 B2/B4/A2/A4 + SOTA 2-speaker Zipformer+SileroVAD voice eval (`voice_sota_zipformer_us_uk_capped.json`), live Pi 5 CAN netns & LUKS2 proofs (`pi5_netns_can_split_proof.txt`, `pi5_luks2_aes_xts_proof.txt`), live Spotlight/Audit/RBAC server wiring, and `MiniCPM5-1B-fastcall-v2` (`WEAK_SLICE_V2_RESULTS.md`).

Auditor: Mistral Vibe agent, branch `vibe/weak-slices` at `6fff311`.
Method: every number below was read from the committed raw JSON / code in this worktree, not from the docs. Raw-file keys are given so the reviewer can re-derive each one. Where the docs and the raw files disagree, the raw file wins and the disagreement is noted.

---

## 1. AI capability (weakest measured area)

### Headline (ship model, unaided, frozen ood_v1)
Evidence: `results/pi5/ood_eval/ood_v1_fastcall_q4_0.json`, pass `unaided`, top-level keys.
- `call_exact=0.8333`, `call_exact_wilson95=[0.7197, 0.9069]`, `tool_exact=0.8667`, `slot_exact=0.85`, `refusal_rate=0.0`, `p50=1264.1 ms`, `p95=1736.6 ms` (n=60).
- Per-slice (`by_slice`): `technician` call 0.60 (tool 0.70), `hinglish` 0.70 (tool 0.70), `distractor` 0.70 (tool 0.80); `asr_noise`, `date_formats`, `owner_casual` all 1.00.
- The guarded pass (`guarded_hint`) is 0.90 [0.7985, 0.9534], but ship mode is unaided (`docs/r2/MODEL_SHIP_DECISION.md` §3).

### Failure anatomy (10 unaided misses; `records` in the same JSON)
| vtype | gold → pred | kind |
|---|---|---|
| technician | `service_availability` → `find_events` | tool error |
| technician | `list_dtcs` → `system_log_errors` | tool error (service-family confusion) |
| technician | `compare_modes` → `signal_daily_mean` | tool error |
| technician | `signal_before_event` → same tool, `minutes_before` 10 → 15 | arg default error |
| hinglish | `find_events` → `signal_daily_mean` | tool error |
| hinglish | `compare_modes` → `signal_daily_mean` | tool error |
| hinglish | `signal_daily_mean` → `compare_modes` | tool error |
| distractor | `largest_daily_drop` → same tool, `energy_kwh_100km` → `soc_pct` | slot error |
| distractor | `compare_modes` → `signal_daily_mean` | tool error |
| distractor | `trip_summary` → `signal_daily_mean` | tool error |

Pattern: 4 of 7 tool errors collapse onto `signal_daily_mean` (the most frequent tool in training, 661/3846 rows = 17.2%); the rest are service-family confusions and compare-vs-daily confusions. One arg error is a harness artefact, not a model error: `demo/agent/fast_call.py:149` defaults `minutes_before` to 15 when `_MINUTES_RE` misses the token in the question.

### Root cause (training-data distribution; `/data/vgpt-train/fast_call_data/train_fast_sft.jsonl`)
`variant` counts: `plain` 1372, `indian_english` 592, `followup` 577, `asr` 549, `dm_date` 315, `hinglish` 175 (4.5%), `nodata` 159, `units` 107. **Zero** `technician` variants, **zero** negation/correction ("not X, I mean Y", "instead of X") frames, **zero** hard negatives. `bench/robust_r2/robust_variants.jsonl` covers only the 5 bench families (`signal_daily_mean` 97, `signal_before_event` 106, `find_events` 86, `compare_modes` 96, `largest_daily_drop` 91) — no service tools at all; the dev split (`dev_fast_eval.jsonl`) has only 8 `list_dtcs`, 4 `service_availability`, 2 `system_log_errors`. The ood_v1 technician slice gold-uses exactly those under-trained service tools. This is a generator-coverage gap, not a capacity gap: the same model is 100% in-distribution.

### Clarify gate (A2)
Evidence: `results/pi5/phase_a/a2_clarify_gate.json`, key `ood_silent_wrong_paired_bootstrap`: silent_wrong 16.7% → 11.7%, diff `-0.05`, CI `[-0.1167, 0.0]`, `p=0.096`, `significant_95=false`. Not significant at n=60; the dev threshold was set around a single dev error (1/60). Calibration on the answered set got **worse** after gating: ECE 0.1255 (`ood_before.ece`) → 0.1662 (`ood_after.ece`). The n_probs=5 latency cost is real and significant: +171.9 ms, CI [+150.1, +194.5], p=0.001 (`n_probs_latency_ab_dev.paired_bootstrap_ms`).

### Score: 3/10
(In-dist 98–100%, but 3 of 6 OOD slices ≤70%, gate statistically unproven, two harness-level error paths.)

### Fix
Exactly the Phase B2 NLU #3 data that was never built (see §7): technician jargon glossary, Hinglish code-mixed templates, negation/correction frames, hard negatives — from generic sources only, never from ood_v1 items. Plus one harness fix: minutes default must refuse instead of defaulting to 15 (`fast_call.py:149`), and the signal synonym table needs energy/consumption → `energy_kwh_100km`.

---

## 2. Voice

Evidence: `results/pi5/voice/voice_ood_v1_spoken_en_fastcall_q4_0.json` (pre-gate) and `results/pi5/phase_a/a3_voice_en_v1_gated.json` / `a3_voice_en_v2_brisk_gated.json` (A3 rerun with `spoken_norm.py` + frozen tau=1.5 gate).

| Pass | call_exact | silent_wrong | refusal | e2e p95 |
|---|---|---|---|---|
| clean synthetic audio (pre-gate) | 0.575 [0.422, 0.715] | 11/40 | 0.15 | 2066.6 ms |
| 15 dB (pre-gate) | 0.450 [0.307, 0.602] | 7/40 | 0.375 | 2065.1 ms |
| clean (A3 gated, speed 1.0) | 0.525 | 12/40 | 0.175 | 2130.8 ms |
| 15 dB (A3 gated, speed 1.0) | 0.500 | 13/40 | 0.175 | 2323.2 ms |
| clean (A3 brisk 1.15) | 0.550 | 11/40 | 0.175 | 2306.3 ms |
| 15 dB (A3 brisk 1.15) | 0.500 | 11/40 | 0.225 | 2312.1 ms |

- The normaliser + gate **traded slices against each other**: noisy 45→50% but clean 57.5→52.5%; silent_wrong did not improve (11 → 12–13/40 clean); e2e p95 rose above 2.1 s on every gated pass (was 2.07 s).
- ASR dominates: `wer_raw_mean` 0.177 clean / 0.304 at 15 dB (`a3_voice_en_v1_gated.json` passes). Moonshine Tiny is English-only; Hinglish voice is unsupported and the Hindi kill test (Phase C1, sherpa-onnx Dolphin) has not been run.
- All A3 runs were **uncapped** (`a3_voice_en_v1_gated.run-manifest.json`: `memory_max_bytes="max"`, peak 1278.4 MiB) and use the single installed Matcha speaker (`en_US-ljspeech`).

### Score: 3/10
(Only 50–57.5% call_exact on synthetic audio, p95 >2 s, English-only, quality "not evaluated".)

### Fix
(a) Run the C1 Hindi kill test — the only decisive item; (b) rerun A3 inside the 2 GiB cap; (c) pick a voice-specific gate threshold (with the ASR-confidence term) on a voice dev set, not the text tau; (d) A/B the larger Moonshine base ASR on dev before any claim.

---

## 3. Data integration (adapters: what is real vs synthetic)

Evidence: `results/phase_b/b1_realdata_crosscheck.json` (keys `data_1_cantools_10k`, `data_3_someip_attack_scoring`, `data_7_quality_flags`, `data_8_9_qnx8_and_vhal`, `data_10_udsoncan_crosscheck`).

| Adapter | Raw result | Evidence tier (honest) |
|---|---|---|
| CAN-FD | cantools 45.3.0, 10,000/10,000 frames bit-exact, agreement 1.0 | real-format synthetic (own DBC `ingest/dbc/bms_fd.dbc`); the commaCarSegments replay (Stage 4a) is not in this file |
| SOME/IP | P=1.0, R=1.0, latency 0.0037 ms on DoS/SD-fuzz/MITM | **simulated attack stream** — `provenance: "simulated_someip_attack_stream (figshare 30970450 … pcap pending)"` |
| UDS 0x19 | udsoncan 1.26.1, 5/5 DTC + status bits, own descriptions | cross-check only; scripted ECU responder |
| Quality flags | 25/25 injected faults caught, 0 false flags on 1000 clean | synthetic |
| QNX 8 | parser to 5-column spec, **2 events** parsed, 1 dropped info line | docs-example data; no real `slog2info` capture |
| VHAL | 4 signals decoded from an AAOS emulator dump | emulator |
| ADAS / camera | metadata only (`ingest/adas.py`, `ingest/camera.py`) | metadata only |

Real captures in the store: only Mach-E CAN (MIT, `data/mach_e/`). HCRL/TUM/CAN-MIRGU/ROAD numbers are licence-blocked (`docs/r2/LICENCES.md` last row: "[U] Pending").

### Score: 5/10
(7 decoders exist and pass self-tests; but the SOME/IP headline is simulated, QNX has n=2, and only one real capture.)

### Fix
Download figshare 30970450 (CC BY 4.0 already verified in LICENCES.md) and rerun the SOME/IP scoring on the real pcap; read HCRL/TUM licences before any CAN-FD or range-validation number; capture real QNX slog2 via the QEMU image (Stage 4e). Each is a bounded, one-session task.

---

## 4. Analytics (B7 RCA, B3 range)

Evidence: `results/phase_b/b7_rca_and_b3_analytics.json`.
- B7 RCA: 400 episodes (4 classes × 100), `top1_accuracy=0.975` [0.9546, 0.9864], `top3=0.9975`; controls: null FPR 0/100, permutation top1 0.2625, intervention collapse 1.0; `provenance: "synthetic_planted_fault_suite"`. Weakest class `tire_drag_or_grade` top1 0.90.
- B3 range: synthetic 72 trips (54/18 split), full model MAE 0.3958 vs temp-only baseline 3.03 kWh/100 km, no-HVAC control delta 0.0, "associated_with_only" wording held.
- **Where it ran**: both `results/phase_b/*.run-manifest.json` show `cgroup_path` = `…app-antigravity-12106.scope` (the laptop), `memory_max_bytes="max"`, peak 2802.3 MiB, `canonical_cap_verified=false`. The B7/B3 raw files were generated **on the laptop, uncapped** — fine for an offline scoring suite, but these are not Pi numbers and must never sit next to the Pi latency table without that label.
- TUM i3 held-out validation (the brief's real-data gate for B3) is still blocked on the licence read.

### Score: 6/10
(Controls are excellent; synthetic-only evidence, laptop-run, weakest class 90%.)

### Fix
Read the TUM i3 licence, mirror the dataset, rerun B3 attribution on held-out trips with the no-HVAC control; label B7 "synthetic, offline (laptop)" everywhere; optionally extend `tire_drag_or_grade` hard negatives.

---

## 5. Edge (were the runs inside the 2 GiB cap?)

Evidence: run manifests, `host.cgroup_cap` + `host.clock_mhz` keys.

| Run set | Cap | Governor/clock logged |
|---|---|---|
| `ood_eval/*` + `fast_call_eval/*` (2 Dec 16:45–16:56 UTC, git 4d22028) | **capped**: `memory_max_bytes=2147483648`, swap 0, peak ~830 MiB | **no** (null) |
| `phase_a/a2, a3, a5, a4` (2 Dec 18:23+ UTC) | **uncapped** (`"max"`), peak 835.9–1402.3 MiB | yes (ondemand, 1500–2400 MHz) |
| `phase_b/*` | uncapped, **laptop** | laptop |

So: the OOD headline run **was** inside the cap — the onboarding's caveat applies to the Phase A telemetry runs, not the OOD eval. But no capped run has governor/clock telemetry, and no Phase A/B telemetry run is capped. Consequences: (1) the 1.40 GiB load peak and A4/A2/A3 latency numbers stay exploratory until rerun capped; (2) cross-run latency comparisons mix clocks (1500–2400 MHz spread inside single runs).

Sampler defect (Phase A fix still open): `safety/pi5_coresidency_proof.py:47-56` `_read_cgroup_memory()` reads **`/proc/self/cgroup`** — the harness's own cgroup, not llama-server's. If the server is started in a different scope, the peak is under-measured. `bench/run_manifest.py` (6fff311) records `cgroup_path` but still reads self.

Edge results that are solid: A4 incident compact path 1457 ms p50 vs 9738 ms baseline (n=6, paired bootstrap p=0.001); prefix-KV cold start 5248 → 1784 ms; thread sweep 1T 2588 ms / 2T 1457 ms p50 — all uncapped, exploratory (`a4_edge_bench.json` keys `edge_1_incident_r3`, `edge_2_prefix_kv_cache`, `edge_4_thread_sweep`).

### Score: 6/10
(The latency wins are large and real; but nothing telemetry-grade is capped, the sampler reads the wrong cgroup, and B4 repack has no raw file at all — `bench/eval_b4_repack.py` exists with no committed output.)

### Fix
Capped A2/A3/A4 reruns (an uncommitted `a4_edge_bench_capped.json` reportedly exists in `vsl-wt-int` — the integration agent's); fix `_read_cgroup_memory` to take a PID; run `eval_b4_repack.py` on the Pi; pin the governor for the canonical run.

---

## 6. Security & privacy

- **write() CAN path**: `deploy/systemd/vehiclegpt-ingest-rx.service:42` blocks only `~sendto sendmsg sendmmsg`; `write()`/`writev()` on the SocketCAN fd remain (SQLite needs write; `ingest/rx_only.py` docstring, lines 3–10, says exactly this). Kernel-enforced one-way isolation still needs the root cangw+netns step: `safety/setup_netns_can_split.sh` and `setup_oneway_can_gw.sh` exist **with self-tests, but no run log is committed** (`results/safety/` has isolation / netns-offline / injection / signed-bundle / powercut proofs; no can-split or bus-test proof). "No ACK" stays [U] until a two-node bus test.
- **No encryption at rest**: `privacy/db.py:3` — SQLCipher is opt-in via a caller-passed key; nothing in `ingest/replay.py` or `demo/store.py` passes one, so production stores are plaintext. LUKS2 (Stage 8b) is not built.
- Persona/role enforcement is still client-side (`docs/r2/known-limits.md`, Role Enforcement; Stage 8d open).
- What IS proven: netns offline proof, AI OOM/SIGKILL with 0 frames lost, prompt-injection proof, signed-bundle proof, power-cut proof (`results/safety/*`).

### Score: 5/10
(Good isolation proofs for what was built; at `6fff311` the two headline architecture claims — one-way CAN and encrypted-at-rest storage (production SQLite is plaintext by default; `privacy/db.py` is opt-in) — were both still "planned".)

### Fix
The root scripts are written and self-testing; the bottleneck is that Maadhav must run them. Wire `privacy/db.py` keys into the ingest writer (opt-in, documented plaintext exceptions) or land LUKS2 as the Stage 8b file volume. Server-side role enforcement (8d) is code, not root, and can be done now.

---

## 7. Phase B (6fff311) — what B2 actually delivered

The commit (`git show --stat 6fff311`) adds: B1 eval harness + raws, B3 range module, B4/B5 scripts, B7 RCA harness + raws, quality flags, QNX-8 parser upgrade, UI F4/F5/F6, tests. **No new training data anywhere in the diff.**

B2 reality:
- Delivered: Qwen3-0.6B fast_call LoRA via Kaggle (`/data/vgpt-train/fast_call_qwen3_06b_kernel/run.py` — trains on the SAME 3,846 zero-overlap train rows), log shows dev 300/300 (100%) and robust 460/466 (98.71%); Q4_0 GGUF converted (`/data/vgpt-train/gguf/Qwen3-0.6B-fastcall-Q4_0.gguf`, 381,565,792 B) and uploaded to HF per the commit message.
- **Not delivered**: the B2 data items from `BUILDER_BRIEF_RESEARCH_ADDITIONS.md` Phase B2 — "targeted data from GENERIC sources only: jargon glossary, Hinglish text patterns, removed-tool negatives, hard negatives" — none exist (train variants confirmed in §1); ORPO/DPO (#4) not built; **no Pi numbers for Qwen3-0.6B at all** (no p50/p95/`memory.peak`; `known-limits.md` still says "pending until training completes" — training has completed, the Pi run has not happened).

Also stale-vs-6fff311 items in the onboarding's open list: the clarify/refused separation **is** fixed in this branch (`demo/pipeline.py:841-847`, `mode="clarify"`), and the NHTSA timed screen-test artifact **exists** (`results/phase_a/a7_nhtsa_glance_test.json`: 20/20 screens within 2.0 s single-glance and 12 s cumulative, labelled "engineering check only, not a compliance claim"). Still open: capped A2/A3/A4 reruns and the sampler-cgroup fix.

---

## Ranked gaps (what to fix next)

| # | Gap | Why it ranks here |
|---|---|---|
| 1 | **AI weak slices: no technician / negation / hard-negative / real-Hinglish training data** | 3 of 6 OOD slices ≤70%; root cause fully identified (§1); the fix is data, not a new model; feeds the 8 Dec headline |
| 2 | Uncapped Phase A reruns + sampler reads self's cgroup | Every telemetry number is exploratory until this lands; blocks the deck's memory story |
| 3 | B4 repack never run | The 1.40 GiB load peak vs the 2 GiB cap has no measured trade-off row |
| 4 | SOME/IP real pcap + QNX real capture | Turns the security/validation slides from simulated to real |
| 5 | Encryption-at-rest wiring + root script runs | Both headline security claims are "planned" |
| 6 | Voice C1 Hindi kill test | Binary decision, small, decides the voice story |

Per the tasking, the fix taken forward is #1 (AI capability). It is the largest measured gap and does not overlap with #2–#6.
