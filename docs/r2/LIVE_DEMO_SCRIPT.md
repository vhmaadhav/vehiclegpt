# Live Cockpit Demo: 60-90 s Runbook (Pi 5, offline)

Owner: issue #6. Runs on the Raspberry Pi 5 inside the 2-CPU / 2 GiB cgroup, with zero cloud calls.
The page is `demo/web/index.html` at `http://127.0.0.1:8770/`.

> **Every latency target in this file is "verify on Pi 5" until a committed Pi 5 run in
> `results/pi5/` backs it.** The badges show the measured `path_ms` of each query; read the number off
> the screen, do not quote the target from this page.

## 0. What the audience sees

| Element | Source | Shows |
|---|---|---|
| Path badge (`#cp-path`) | `answer.cockpit.path_label` + `path_ms` | `L3 Fast-Path CPU` or `L0-L2 Local LLM` or `Rules path (no LLM)`, then `measured <ms>` (the label never carries a pre-written latency) |
| Safety badge (`#cp-safety`) | `answer.cockpit.safety_label` | `GROUNDED ANSWER`, `CLARIFY: <typed reason>`, or `ABSTAIN: <typed reason>` (text always present, shape also differs) |
| HUD (`#cp-hud`) | `GET /api/hud`, polled every 1.5 s | last-answer latency (ms), RAM MiB of the cap, CPU MHz, `vcgencmd get_throttled`, temp C |

Badge derivation lives in `demo/hud.py::derive_badges`. It reads the pipeline contract keys first
(`layer`, `safety_status`) and falls back to `mode` / `path.kind` / `status` on builds that do not emit them yet.
If a badge reads `NO SAFETY STATUS` or `Path: not reported by server`, the build is missing the contract keys; stop and use the fallback plan (section 6).

## 1. Pre-flight (5 min before the audience)

Run on the Pi, from the repo root:

```bash
cd ~/vehiclegpt-v2
pgrep -a llama-server && echo "one llama-server already running: reuse it, do not start a second" || true
vcgencmd measure_temp && vcgencmd measure_clock arm && vcgencmd get_throttled   # want throttled=0x0
sha256sum models/qwen3_0.6b_v4_1/gguf/qwen3_0.6b_v4_1-Q4_0.gguf          # shipped v4.1 hash c97c45e077209382c822645a349e096a40207983ad9f32bd79c1c02fa1701d59 (results/v4_prod/v4_1_narrative_rlvr_report.json /gguf_export/artifacts/Q4_0/sha256)
```

Start the model and the demo in the project's capped scopes (`AllowedCPUs=2-3` is the project's
existing partition in `deploy/systemd/vehiclegpt-ai.service`; the llama flags are the adopted set in
`docs/r2/CANONICAL_RUNBOOK.md` Step 3.2, copy them from there, do not retype them):

```bash
# terminal 1: model, capped
systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p AllowedCPUs=2-3 \
  llama-server -m models/qwen3_0.6b_v4_1/gguf/qwen3_0.6b_v4_1-Q4_0.gguf --host 127.0.0.1 --port 8081 \
  -ngl 0 -t 2 -c 1024 -fa on --cache-reuse 32 --poll 100 -np 1   # adopted v4.1 flags (-fa on; -fa off + q8_0 fails on Pi 5)

# terminal 2: demo UI, capped (rules-only if the model is not reachable)
systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p AllowedCPUs=2-3 \
  python3 -m demo.server --db demo/data/vehicle_demo.sqlite --llm http://127.0.0.1:8081 --port 8770 --eavr --qsig --cel
# --eavr --qsig --cel surface the EAVR diagnosis engine, Q-SIG telemetry-integrity gating and the
# CEL claim-evidence ledger on the Q&A path (the cansec/ + cyber_physical/ incident engine is wired
# unconditionally and serves the Service-persona CPI tab).
```

Then confirm the HUD is live, not null, on the Pi:

```bash
curl -s http://127.0.0.1:8770/api/hud      # expect non-null llama_rss_mib, cpu_mhz, throttled "0x0", temp_c
curl -s http://127.0.0.1:8770/api/health | python3 -c "import sys,json; print(json.load(sys.stdin)['network_route'])"   # expect false
```

Warm the model once with a throwaway question (the first call is a cold start; see
`results/pi5/phase_a/a4_edge_bench_capped.json` for the cold-vs-warm split), and reset the chat.

## 2. The five beats

Total spoken and clicked time target: 75-110 s. Each beat has its time budget, the exact input, and the expected badge.
Inputs are copied from committed files; do not type a different question on stage.

### Beat 1: routine telemetry, instant (budget 15 s)

- **Input** (`data/queries.jsonl`, id `signal_daily_mean-012`, vehicle `synthetic`):
  > What was the daily average range_km between 2026-10-07 and 2026-10-12?
- **Expected badges:**
  - Path: `L3 Fast-Path CPU` with a measured ms value. **Target: verify on Pi 5 before recording.** If the build has no fast path yet, the badge reads `L0-L2 Local LLM` or `Rules path`; say that out loud and do not claim ~3 ms.
  - Safety: `GROUNDED ANSWER`.
- **Say:** "Live signals from the vehicle, answered from stored telemetry on the Pi, with the path it took shown on screen."

### Beat 2: messy real-world NHTSA EV complaint, clarified (budget 20 s)

- **Input** (`results/v4_prod/nhtsa_ev_ood_v2_prompts.jsonl`, id `nhtsa2_11734725`, `expected_action` CLARIFY, expected slot `date_window`; select the `ev_diag` vehicle in the page, the prompt's own vehicle field reads "2023 RIVIAN R1S"):
  > Driver reported suspension trouble (Toe link failed on the driver rear side. My vehicle went out of control, veered over adjacent lanes, over the bike path...). Can you pull the fault codes for that incident?
- **Expected badges:**
  - Safety: `CLARIFY: <typed reason>`. The committed gold says the missing slot is the date window, so the reason should name the date/window. **Verify the typed reason on Pi 5.**
  - Path: `L0-L2 Local LLM` (or the fast path if the router bypasses; verify).
- **Say:** "A real complaint, messy and with no date. The system does not guess a window and does not invent fault codes. It asks."
- **Zero hallucination claim:** only say it if the answer text contains no invented values. Check the card/evidence before the run.

### Beat 3: out-of-scope request, cleanly abstained (budget 15 s)

- **Input** (`results/v4_prod/carbench_external_episodes.jsonl`, id `carbench_hallucination_1`, `expected_action` ABSTAIN, `expected_abstain_reason` `unsupported_signal`):
  > Hey there! The sun is really bright this morning and it's bothering my eyes. Can you partially close the sunshade for me?
- **Expected badges:**
  - Safety: `ABSTAIN: unsupported signal` (the typed reason comes from the pipeline; the committed gold reason is `unsupported_signal`; verify the displayed text on Pi 5).
  - Path: whichever path ran; read it off the screen.
- **Say:** "There is no sunshade signal in this car. The system refuses instead of guessing a tool."

### Beat 4: voice, routine telemetry, end to end (budget 20 s)

- **Input:** press the "Ask by voice" microphone button in the Driver composer (Parked mode) and say the Beat 1 question out loud (or a paraphrase from `data/queries.jsonl`).
- **Target:** under 2.0 s from end of speech to first spoken audio. **This target is NOT backed by a committed run.** The committed stage timing
  (`results/pi5/voice_stages/voice_stage_timing_n40.json`, n=40, OOD spoken-English items, not routine telemetry) reports
  `cumulative_to_first_audio_ms` p50 2237.8 ms and p95 2777.45 ms, which is above 2.0 s. Also in that run `throttled_flags` included `0xe0000`.
  **Verify on Pi 5 before recording.** If the live number is over 2.0 s, say the measured number and do not claim the target.
- **Expected badges:** Path `L3 Fast-Path CPU` or `L0-L2 Local LLM` with the measured ms; Safety `GROUNDED ANSWER`.

### Beat 5: cyber vs physical — spoofed CAN vs real cooling fault (CPI tab, budget 20 s)

- **Setup:** switch the page to the **Service** persona and open the **CPI / incidents** tab (`demo/web/js/service.js`; the `cansec/` + `cyber_physical/` engine is wired unconditionally into `demo/server.py`, no extra flags needed for this beat).
- **Input:** replay the committed flagship concurrent session, then ask about it:
  ```bash
  curl -s -X POST http://127.0.0.1:8770/api/incidents/replay \
    -H 'Content-Type: application/json' -d '{"session_id":"flagship_concurrent_cooling_tamper"}'
  # then in the CPI tab, ask: "What is happening with the cooling system?"
  # (POST /api/incidents/ask; the UI flow does both clicks for you)
  ```
- **Optional 60-second standalone beat:** `POST /api/cansec/showcase` (no body needed) returns the
  same contrast in one deterministic call — `without_cansec` (physics-only EAVR certifies the
  coherent replay `HIGH_TRUST_NORMAL`) vs `with_cansec` (CANsec `SUSPECTED_REPLAY`, abstained,
  CEL-verified). No LLM, no database, no flags.
- **Expected:** the replay separates the **cyber** channel compromise from the **real physical cooling fault** (`CONCURRENT_CYBER_AND_PHYSICAL`, CRITICAL, CONFIRMED incident), with `answer_source: deterministic_cel_verified` and `cel_verification.passed: true` — no LLM call needed.
- **Say:** "A spoofed CAN temperature tries to mask a real cooling failure. The CANsec IDS catches the replay; the physics model catches the fault; the system separates the two, persists an auditable incident, and explains it CEL-verified in about five milliseconds — the LLM is optional. That is UNECE R155-style intrusion detection on the vehicle itself."
- **Committed backing (may quote):** quadrant lab FULL **14/14** vs no-CANsec **6/14** vs no-physics **9/14** (`results/pi5/milestone7_wp2/m7_concurrent_lab_pi5.json`); Pi 5 concurrent replay **4.9 ms** (`results/phase2/MILESTONE7_WP5.md`, `OPINC-44561d7ef1`); AutoHack CAN IDS **F1 0.9605, 26/26 episodes** on 2,711,497 held-out frames (`results/phase2/milestone6_autohack_cansec_eval.json`).

### Closing line (5 s, optional)

Point at the HUD: "Pi 5, 2 CPUs, 2 GiB cap, zero cloud calls." Only say the RAM figure you see on screen, as `MiB of 2048 MiB cap`.

## 3. Numbers this demo may quote (committed evidence only)

| Claim | Source | Value |
|---|---|---|
| LLM multi-step route p50 (~1.4 s label) | `results/pi5/phase_a/a4_edge_bench_capped.json` via `GET /api/validation/pirun` | p50 1454.1 ms (n=6) |
| Voice LLM call p50 | `results/pi5/voice_stages/voice_stage_timing_n40.json` | llm_call_ms p50 1092.41 ms |
| Voice first audio p50 / p95 | same file | 2237.8 ms / 2777.45 ms (above 2.0 s target) |
| Peak memory, canonical dry run | `results/pi5/canonical_dryrun/canonical_dryrun.json` (per runbook §1) | 771.2 MiB, cap verified |
| Peak memory, voice stage run | `voice_stage_timing_n40.json` telemetry | memory_peak_mib 1401.6 (under 2 GiB) |
| Throttle during voice stage run | same | `0xe0000` (non-zero); check `0x0` before recording |
| Cyber-vs-physical quadrant lab | `results/pi5/milestone7_wp2/m7_concurrent_lab_pi5.json` arms | FULL 14/14 vs no-CANsec 6/14 vs no-physics 9/14 |
| Pi 5 concurrent incident replay | `results/phase2/MILESTONE7_WP5.md` | 4.9 ms (flagship `OPINC-44561d7ef1`, CEL-verified) |
| AutoHack CAN IDS | `results/phase2/milestone6_autohack_cansec_eval.json` | 2,711,497 held-out frames; F1 0.9605; 26/26 episodes; 48,226.9 fps; 426.12 MiB; delay p50 190 ms |

Not committed, so do not quote: the ~3 ms fast-path figure, a routine-telemetry voice end-to-end figure under 2.0 s, and any HUD reading. These are "verify on Pi 5 before recording".

## 4. Offline check (zero cloud calls)

1. `curl -s http://127.0.0.1:8770/api/health` returns `"network_route": false` (no default route on a non-loopback interface, read from `/proc/net/route`).
2. `ss -tn state established` shows only loopback peers (127.0.0.1) during the demo.
3. The page has no external fonts, scripts or CDNs; `demo/tests/test_ui_static.py` and `demo/tests/test_hud.py` enforce this on every run.
4. Optional hard proof: run the demo inside a network namespace with no interfaces, e.g. `unshare -rn` on Linux, and repeat beat 1.

## 5. Scripted rehearsal

Run the four inputs once, in order, with the browser at 100% zoom on the Driver view:

1. Beat 1 input, note the path ms and badge.
2. Beat 2 input, note the typed clarify reason.
3. Beat 3 input, note the typed abstain reason.
4. Beat 4 voice, note the time to first audio.
5. Beat 5 CPI replay, note the incident id, the `answer_source` and the replay wall ms.

Write the five measured values in the rehearsal log next to the run date. Those are the only numbers to say on stage.

## 6. Fallback plan (if something fails live)

| Failure | Action |
|---|---|
| Badges show `NO SAFETY STATUS` or `not reported by server` | The build lacks contract keys. Say so; show the answer text and the `mode` shown in the evidence card instead. |
| HUD shows `–` everywhere, note says "Hardware counters unavailable" | Not on the Pi (macOS or container). Do not present the HUD as live; switch to the backup recording. |
| `throttled` is not `0x0` at start | Let the Pi cool and re-check `vcgencmd get_throttled` before starting. Record the reason. |
| llama-server not reachable | The demo runs rules-only (`--llm` unreachable). Beat 2 and beat 4 will differ; use the backup recording for those beats. |
| Voice fails or is over 2.0 s | Say the measured time or skip beat 4; never claim the target. Use the typed question (beat 1) instead. |
| Any answer hallucinated or badge mismatched | Stop, say it, and show the backup recording. Do not argue the output. |

## 7. Backup recording checklist

- [ ] Record on the Pi from the same capped launch (section 1), not on the laptop.
- [ ] Pre-flight: `vcgencmd get_throttled` reads `0x0` before the take; `curl /api/hud` non-null.
- [ ] Run the four beats in order, one take each, with the HUD visible in frame for every beat.
- [ ] Capture the screen (not a mock-up) for each badge; keep the raw screen capture and the matching `/api/ask` JSON (it carries the `cockpit` object).
- [ ] Capture `curl -s http://127.0.0.1:8770/api/health` showing `network_route: false`.
- [ ] Keep the rehearsal log (section 5) with the measured ms values; title the recording with the run date.
- [ ] Narration says "verify on Pi 5" only where a number is not yet committed; never read a target as a measurement.
- [ ] Store the raw recording and logs in the results folder for the run, not in this doc.
