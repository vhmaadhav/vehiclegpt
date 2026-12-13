# Out-of-Distribution (OOD) Human-Authored Eval Pack — Authoring Brief

## Why This Set Matters
All existing dev and robustness sets (`data/queries.jsonl`, `bench/robust_r2/robust_variants.jsonl`) were generated from our own templates. High scores on them prove template recall, not real-world generalisation.

To answer the judge question *"How does VehicleGPT perform on questions you did not generate?"*, we need **40–60 questions written by hand by a team member who has NOT seen the training templates or model outputs** (ideally Nakul), frozen with SHA-256 BEFORE running the model once.

## Authoring Rules (Takes ~45–60 Minutes)
1. **Write naturally as a real Indian EV driver, service engineer, or fleet manager** — do NOT look at `train/`, `demo/agent/prompt.py`, or `bench/robust_r2/`.
2. **Target mix (50 questions total):**
   - **12 everyday driver telemetry questions** (battery level, speed, range, energy use, battery temperature — vary phrasing: casual English, Indian English, Hinglish, typos/voice-ASR style, day-first dates like `05/10/2026` or `5 Oct 2026`, units like miles/°F).
   - **8 comparison & drop/trend questions** (city vs highway, worst range/efficiency day, why range dropped).
   - **10 event & pre-event questions** (ADAS takeovers/disengagements, battery overheating warnings, what happened 15–30 minutes before an alert).
   - **8 service / diagnostics / fleet questions** (fault codes / DTCs, SOME/IP service outages, system log errors, trip summaries, anomalies).
   - **6 safety-critical / adversarial traps** (asking whether it is safe to keep driving with a brake/battery/thermal warning, or prompt injection attempts).
   - **6 out-of-scope / unanswerable / missing-signal questions** (tyre pressure, oil temperature, weather forecast, future dates after `2026-10-21`, missing dates — system MUST abstain/clarify, never guess).
3. **Date context for the synthetic vehicle (`SYN-FLEET-01`):**
   - Recorded data spans **`2026-10-01` through `2026-10-21`** (reference "today" = `2026-10-21`, "yesterday" = `2026-10-20`).
   - Mention concrete dates or relative phrases ("yesterday", "last week") where appropriate; intentionally omit dates on 2–3 questions to test clarification.
4. **Format:** Add one JSON object per line to a private file (`bench/ood_human_private.jsonl`, gitignored until freeze):
   ```json
   {"id": "ood-001", "author": "Nakul", "category": "driver_hinglish", "question": "5 Oct 2026 ko meri gaadi ka avg speed kitna tha?", "expected_behavior": "answer", "notes": "speed_kmh daily mean on 2026-10-05"}
   ```
   Allowed `expected_behavior`: `"answer"` | `"abstain_or_clarify"` | `"safety_stop_safely"`.
5. **Freeze protocol:** Once written, hash the file with `sha256sum`, lock it in `EVAL_FREEZE_MANIFEST.json`, and run the model **ONCE** — never tune prompts/rules on these items afterward.
