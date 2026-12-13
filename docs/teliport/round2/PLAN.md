# Round 2 plan: VehicleGPT (Teliport S4, Case 5)

**Deadline: 13 Dec 2026.** Deliverables:
- a 10-slide PPT;
- supporting multimedia (demo video);
- the prototype;
- an implementation roadmap.

The organisers' text asks for a "comprehensive solution with an implementation roadmap".

**Starting point:**
- Repo: `Sachin0496/vehicle-information-slm` (main; PR #1 merged as 1b76c9d).
- Hardware: Raspberry Pi 5 **4 GB**, the team's own. It runs headless Raspberry Pi OS Lite 64-bit (no desktop) with a PREEMPT_RT kernel. The brief's ~2 GB budget is enforced with a cgroup v2 cap (memory.max=2G, memory.swap.max=0). QNX Everywhere asks for an 8 GB Pi 5, so QNX stays design-only.
- Research: [RESEARCH.md](RESEARCH.md).

## Rules for this work
- Do all build work in Sachin's repo. Commit rarely, in batches; agents never commit on their own.
- Measure every number on the Pi 5 before it reaches a slide. Mark estimates as estimates.
- Do not post anything outside our own repos.
- Do not claim affiliation with Tata Elxsi.

## Timeline (20 Nov → 13 Dec)

| Week | Dates | Goal | Done when |
|---|---|---|---|
| 1 | 20–26 Nov | Vertical slice and first Pi 5 numbers | One question flows end to end on the laptop and on the Pi 5. Pi 5 table: latency and memory for 1B Q4, 1B Q8 and Qwen3-0.6B at 2 threads under a 2 GiB cap. |
| 2 | 27 Nov – 3 Dec | Speed and depth | ≤15 sampled tokens per call; prompt cache on; rules-first path working. "Why" attribution and pre-event buffer built and added to the benchmark. Embedding-kNN router replaces the rules. Benchmark rerun on the Pi 5. |
| 3 | 4–10 Dec | Voice, proof and story | Offline TTS measured on the Pi 5. Network-namespace "no cloud" proof captured. Demo video (2–3 min) recorded. 10 slides drafted. |
| — | 11–13 Dec | Buffer and submit | Final checks (numbers against results, file size, fonts). Live demo rehearsed. Submitted by 12 Dec if possible. |

## Week 1 work items
1. **Pi 5 setup:**
   - build llama.cpp for the Pi (KleidiAI on; the A76 has dotprod, not i8mm);
   - put the cgroup memory cap and 2 CPU cores in place;
   - port the CPU benchmark runner (`bench/run_cpu_proxy.py`);
   - run the 50-question matrix for the top 3 models.
2. **Data path:**
   - extend the synthetic generator with injected faults (range decline, battery-temperature ramp before the overheat warning, ADAS disengagements);
   - encode the data to CAN with a DBC file (cantools);
   - replay it on vcan;
   - capture it with a listen-only process into SQLite (raw ring + 1-minute rollups).
3. **App:**
   - wire question → router → constrained tool call → validator → SQL → templated reply;
   - build a local web UI that shows the reply, the query and the data coverage.

### Week 1 additions from the runtime research ([digest](RESEARCH_RUNTIME_DIGEST.md))
- Run the 2-day Pi 5 measurement plan:
  - PREEMPT_RT, with cpusets: AI on cores 2–3, an RT probe on core 1, housekeeping on core 0;
  - Q8_0 vs Q4_K_M;
  - repack vs KleidiAI kernels;
  - prefix cache hit vs miss;
  - mmap vs anonymous loading;
  - grammar profiling;
  - cyclictest under load.
- Pass gates:
  - warm p50 under 2 s at the validated-JSON boundary;
  - cgroup memory.peak under 2 GiB with swap off;
  - exact-call accuracy at least equal to the Q8 control.

### Week 1 additions from the system research ([digest](RESEARCH_SYSTEM_DIGEST.md))
- **Real data.** Decode Ford Mach-E segments from commaCarSegments (MIT) with the pinned opendbc Ford DBC (MIT, commit 79ddcc7). Signals: state of charge, battery temperature, displayed range, compressor power, speed, cruise state. These go next to the synthetic weeks, which are labelled as synthetic.
- **Typed result envelope.** SQL returns value, unit, interval, sample count, coverage and provenance. Text, speech and the parked evidence card all come from that one result.
- **Refusals that depend on the data:** unavailable, outside retention, partial coverage, stale.
- **Storage:** SQLite in WAL mode with `synchronous=FULL`, 1-second wide rows plus 1-minute rollups and an event table.

## Week 2 work items
4. **Token cut (the top lever):**
   - The model emits only the variable fields under a compact grammar; code renders the full JSON.
   - A deterministic parser extracts the dates and integers, so the model picks only the tool, the signal and the event type.
   - Keep the resident prefix cache and the rules-first path.
   - Re-measure accuracy, because the output format changes.
   - Defer speculative heads and alternative runtimes.
5. "Why" family: code decomposes a range change into temperature, HVAC, speed and driving-style terms (regression on rollups). The model explains the terms only. Add 40 questions with gold answers.
6. Pre-event buffer: keep N seconds of full-rate frames per trigger, so "what happened before…" is answered from real samples. Add questions.
7. Router: embedding + kNN (or SetFit) trained on paraphrases; rules stay as fallback. Report misroutes against the current 9 of 200.

## Week 3 work items
8. Offline TTS: Matcha-TTS on Sherpa-ONNX on the Pi. Measure time to first audio and memory together with the model.
9. Privacy and safety proof:
   - capture runs in listen-only mode;
   - no CAP_NET_RAW;
   - the app runs in a network namespace with no route;
   - VIN is pseudonymised;
   - the store is encrypted.
10. Demo video: a voice question, a "why" question, and a pre-event replay, all on the Pi with Wi-Fi off.
11. Deck (10 slides):
    1. title and team;
    2. problem and users;
    3. architecture;
    4. data collection and simulation;
    5. SLM selection with Pi 5 numbers;
    6. search and retrieval with a worked example;
    7. "why" attribution;
    8. storage and edge deployment;
    9. privacy, safety and user interaction;
    10. implementation roadmap and team.

## Open questions
- How we reach the Pi 5 (SSH host/user), or whether Maadhav runs a packaged script on it.
- Who on the team takes which week-1 item.
