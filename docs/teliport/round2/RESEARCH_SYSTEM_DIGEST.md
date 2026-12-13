# System deep research (prompt 2): digest and decisions (20 Nov 2026)

Source: the external deep-research report on prompt 2 (pasted 20 Nov 2026). Spot-checked:
- commaCarSegments is MIT-licensed on Hugging Face (last modified 16 Jan 2026).
- opendbc is MIT-licensed. The Ford DBC at commit 79ddcc7 defines these signals:
  - `BattTracSoc2_Pc_Actl` (%);
  - `BattTrac_Te_Actl` (°C);
  - `VehElRnge_L_Dsply` (km; not sent on the HPCM variant);
  - `ElCmpr_Pw_Actl` (W);
  - `Veh_V_ActlBrk` (km/h).

Other figures are as the report cites them. The report's own capture audit (frame counts, decoded values) has not been re-run by us.

## Decisions

1. **Real data, not only synthetic.**
   - **Source:** decode real Ford Mustang Mach-E / F-150 Lightning recordings from commaCarSegments (MIT) with the pinned opendbc Ford DBC (MIT).
   - **Signals:** state of charge, battery temperature, displayed range, compressor power, speed, cruise state, ACC warning.
   - **Labelling:**
     - compressor power is labelled as compressor power, never "HVAC";
     - pack current read a constant −750 A in the report's audit, so we do not integrate energy from it;
     - each segment is about a minute, so real data proves decoding and realism, and weeks of history come from labelled synthetic or CARLA data.
   - **On every answer:** source, decoder revision, time window, coverage.
2. **Typed result envelope.**
   - SQL returns value, unit, signal ID, aggregation, actual interval, sample count, validity, coverage and provenance.
   - The text, the speech and the parked "evidence card" are all rendered from that one result. The model never writes numbers.
3. **Refusals that depend on the data:** unsupported, ambiguous, signal unavailable, outside retention, partial coverage, stale. Example: "Battery temperature records start on 3 November. I can summarise 3–7 Nov."
4. **Storage.**
   - SQLite in WAL mode, one writer, `synchronous=FULL`, wide rows at 1 per second, 1-minute rollups, an event table.
   - About 35 MB for 28 days at 4 driving hours a day (estimate).
   - Gates (targets): 1× ingest with no drops, indexed query p95 < 100 ms, rollup query p95 < 250 ms.
   - Run a power-cut recovery test on spare media.
5. **Analytics.**
   - Threshold with hysteresis and debounce for sudden faults; residual CUSUM for slow drift.
   - Trips labelled from speed only: "highway-like", "urban-like" or "unknown". Speed alone cannot name the road class.
6. **Voice.**
   - English push-to-talk with a typed fallback. Compare Moonshine Tiny (MIT) against Vosk small (Apache-2.0); whisper.cpp tiny is the multilingual option.
   - Hindi or Tamil is a stretch goal.
   - Do not use openWakeWord's pretrained models (non-commercial licence).
7. **Driver interaction.**
   - While moving: one spoken fact plus its key limitation, about 4–8 s.
   - Charts and detail wait until parked. OEM chimes interrupt the assistant.
   - The basis is NHTSA's visual-manual guidelines and the EU Statement of Principles.
8. **Security.**
   - Vehicle-sourced strings (DTC text, media, Bluetooth names) never reach the prompt; the router gets only allowlisted codes.
   - Signed manifest for the model, schema and signal map; one corrupt-bundle rejection test.
   - The production story: dm-verity, Pi 5 OTP secure boot (design only, irreversible), UNECE R156 updates owned by the OEM, and an ISO/SAE 21434 analysis of this component.
9. **Evaluation.**
   - 150–250 human-written prompts across about 30 scenarios.
   - Two reviewers; report Cohen's kappa on intent and status.
   - Hold-out split by scenario and phrasing.
   - Score correct answers, correct refusals and false refusals, with paired examples.
10. **Scaling.** The same tool schema and test set carry over to Qualcomm SA8775P (AI Hub), NVIDIA DRIVE Thor (TensorRT Edge-LLM), Renesas R-Car and TI TDA4 as design notes. For AAOS, the assistant is a narrowly permissioned OEM service; for AUTOSAR it is an Adaptive Application.

## Top 10 by judging value per hour (from the report)

| # | Item | Hours |
|---|---|---|
| 1 | Typed result presentation (units, timestamps, coverage) | 2–4 |
| 2 | Missing-data, stale and out-of-scope states | 2–4 |
| 3 | Decode one pinned Mach-E segment | 2–4 |
| 4 | Offline 2 GiB / 2-core acceptance test | 3–5 |
| 5 | Moving/parked policy and audio priority | 2–4 |
| 6 | Held-out scorecard with gold answers from code | 5–10 |
| 7 | Simulator fixture with two event stories | 6–10 |
| 8 | SQLite retention and power-cut recovery | 4–8 |
| 9 | English push-to-talk voice and a noisy utterance set | 4–8 |
| 10 | Read-only boundary and signed-bundle check | 3–6 |
