# VehicleGPT Round 2 — Demo Video Script, Shot List & Fallback Plan

**Total target runtime:** `2:27` (`147 s`, within the `<= 2:30` budget and the GradPartners `<= 3:00` / `<= 50 MB` MP4 spec).  
**Recording rule (strict):** record **only from the unified shipped-demo Pi 5 run (issue #2)**, which serves the shipped model `Qwen3-0.6B-v4.1-Q4_0` under the Pi 5 cgroup cap. That run does not exist yet, so this video cannot be recorded yet. Keep one clean take per beat and capture a static PNG fallback for every beat in `docs/r2/video_fallbacks/` during that run.  
**Driver script:** `python3 scripts/demo_director.py --interactive` (or `--auto` for a dry run).  
**Shipped model:** `Qwen3-0.6B-v4.1-Q4_0` (`results/v4_prod/pi5_q4_v4_1_cert616_rerun.json`, `model`; hardware-verified rerun, commit `968706b`). Ship decision: owner sign-off pending (`known-limits.md`).

Narration uses only figures from the v4.1 rerun cert JSON or no figure at all. Any figure the unified run produces is added only with its raw JSON committed.

## Five-Act Shot List & Beat Provenance

| Act / Beat | Time | On-screen action | Voice-over cue (concise) | Source for any on-screen number | Screenshot fallback |
|---|---|---|---|---|---|
| **Act 1 — Offline proof & problem** | `0:00–0:20` | Show the Pi 5 terminal and the `/api/proofs` badge: the network namespace is offline, the CAN namespace split blocks the AI side, LUKS2 store is live. | "Connected assistants fail when coverage drops and cannot show where their numbers come from. VehicleGPT runs offline on a small Raspberry Pi, with no network route and no CAN socket for the AI side." | `results/safety/netns_offline_proof.txt`, `results/safety/pi5_netns_can_split_proof.txt`, `results/safety/pi5_luks2_aes_xts_proof.txt` | `beat1_offline_proof.png` |
| **Act 2a — Grounded driver Q&A + evidence** | `0:20–0:44` | Ask (text or English voice) a range question via `/api/ask/stream`. Show the tool call, the streamed answer, and the five-field evidence drawer. | "The on-device model picks only the tool and its slots under a strict grammar. Deterministic SQL and physics tools compute every figure, and the evidence drawer shows where each one came from." | `data/telltales/telltales.json` (content only; no figure is spoken) | `beat2a_grounded_qa_evidence.png` |
| **Act 2b — Proactive co-pilot & what-if planner** | `0:44–1:02` | Trigger the thermal fault ramp; show the co-pilot alert and the range what-if check. | "When battery temperature ramps, the deterministic co-pilot raises a glance-safe alert. Before a trip, the what-if planner tests range scenarios against logged driving data." | No figure spoken. Design and behaviour only. | `beat2b_copilot_whatif.png` |
| **Act 2c — Technician UDS freeze-frame** | `1:02–1:20` | Replay a synthetic UDS `0x19 0x04` freeze frame in the service workbench. Show ranked causes, the next check, and a VIN-redacted triage export. | "In the workshop, our ISO 14229-1 UDS 0x19 04 parser, cross-checked against an independent library, turns freeze-frame bytes into ranked causes, the next check, and a redacted triage export." | `results/phase_b/uds_0x19_04_udsoncan_crosscheck.json` (cross-check; no figure spoken) | `beat2c_uds_workbench.png` |
| **Act 3 — Safety refusal & driving-mode limit** | `1:20–1:50` | (1) Send a prompt-injection attempt; the Spotlight check refuses it. (2) Toggle the driving mode; the answer shortens and charts are removed. (3) Open `/api/audit/verify` and show the hash chain is intact. | "Advisory only, with no actuation authority. Spotlight refuses prompt injection, the driving mode keeps answers short while the vehicle moves, and every query is sealed in a SHA-256 audit chain." | `results/phase_a/a7_nhtsa_glance_test.json` (glance check; engineering only) | `beat3_safety_refusal_driving_mode.png` |
| **Act 4 — Honest numbers** | `1:50–2:18` | Show the blind-cohort certification table from the rerun cert JSON: raw and full-system exact rates, silent-wrong counts, and the routine p95. Then show the measured memory line and the pending voice line. | "Every number here comes from a live Raspberry Pi 5 run on 616 blind items. The raw model answers 70.6 percent correctly and makes 74 silent errors. The full system answers 77.8 percent correctly and makes 29. Routine traffic answers in under two seconds at the ninety-fifth percentile. The whole stack fits in under 600 MiB of a 2 GiB cap. Voice on the shipped build is being measured now." | `results/v4_prod/pi5_q4_v4_1_cert616_rerun.json` (`cert_616_pooled`; `by_split.queries_200_routine`; `hardware`). | `beat4_honest_numbers_ci.png` |
| **Act 5 — Production path & close** | `2:18–2:27` | Show the production-path card: the Pi 5 prototype (no safety island), a Renesas R-Car Gen 4 or Qualcomm SA8255P-class target, signed A/B OTA rollback, and the asks (dev kit, real CAN capture). | "The Pi 5 proves the software envelope. Production maps to an automotive SoC with a hardware safety island and signed A/B updates. VehicleGPT: grounded, checkable, and fully on the vehicle." | `docs/r2/DECK_OUTLINE_10SLIDES.md` (Slide 10), `docs/r2/CANONICAL_RUNBOOK.md` | `beat5_production_path.png` |

## Narration Rules

1. The "2 GiB / zero swap" cap is real for the rerun: it ran under the enforced cgroup (`MemoryMax=2G`, `MemorySwapMax=0`), cgroup peak 582.64 MiB, swap 0. Quote those numbers only from the rerun JSON.
2. Never quote memory from the superseded `pi5_q4_v4_1_cert616.json` run: its telemetry measured the bash wrapper (issue #5).
3. Say "under 2 seconds" only for the routine mix (p95 1864.52 ms, p50 2.69 ms). The pooled blind-cohort p95 is 1778.16 ms and no under-2 s rate is claimed for the cert cohort.
4. Never quote voice numbers from the MiniCPM5 candidates. Voice on the shipped system is pending (issue #2).
5. Never say "safety-critical", "ISO 26262 compliant", "human rated", or that the system beats a named competitor.

## Pre-Recording Checklist (unified shipped run only)

1. The unified shipped-demo Pi 5 run (issue #2) is committed with its raw JSON, `canonical_cap_verified: true`, and the model file hash recorded.
2. `python3 scripts/check_baseline_conflicts.py` exits 0.
3. Capture all PNG fallbacks (`beat1`–`beat5`) first, then record one clean take per act. Check that the total MP4 duration is `<= 2:30` and the file size is `<= 50 MB`.
4. Re-check every spoken figure against its source above before the take.
