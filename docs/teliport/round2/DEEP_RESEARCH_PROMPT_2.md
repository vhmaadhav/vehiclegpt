# Deep research prompt 2: the parts we have not researched yet (scoped 2026-11-20)

Prompt 1 covers the model runtime (RTOS, quantisation, KV, decoding, runtime choice). RESEARCH.md covers demo scope, datasets, cause attribution, standards and competitors. This prompt covers what neither touches, mapped to the brief's criteria.

## Gaps found

| # | Gap | Brief criterion | Scoping lead |
|---|---|---|---|
| 1 | Real signal definitions: we have no real DBC for EV signals | Data integration | commaai/opendbc is MIT-licensed and holds per-car DBC files; check whether its EV files carry SoC, battery temperature or range |
| 2 | Protocols beyond CAN: SOME/IP capture, Android VHAL, QNX slog2, diagnostics (UDS/DoIP, OBD-II), camera event clips | Data integration | An AAOS car build exists for the Pi 5 (community `aosp_rpi5_car`, Android 14); cuttlefish and the VHAL emulator are not checked |
| 3 | Time-series storage on a Pi: engine choice, compression, retention, flash wear on microSD/eMMC, power-loss safety | Historical storage | Not researched |
| 4 | Anomaly and trend detection in code (changepoints, CUSUM, seasonal baselines), trip segmentation | Search and analytics | Only cause attribution was researched |
| 5 | Voice input (speech-to-text), Indian languages, noisy cabin audio | User interaction | Moonshine claims ~0.8 s on a Pi 5 (vendor); Whisper Small is too slow; Vosk streams |
| 6 | Saying "I don't know": out-of-scope and missing-data questions, faithfulness of the explanation text | AI capability (accuracy) | Not researched |
| 7 | Security of the AI itself: prompt injection through vehicle strings, model and DB integrity, secure boot and keys on a Pi (no TPM), signed model OTA (R156) | Privacy and security | Only standards were covered |
| 8 | Thermal, power and cold start in a car: Pi 5 throttling at cabin temperatures, ignition-on to first answer, model load time | Edge performance | Not researched |
| 9 | Scaling to real automotive SoCs (Qualcomm SA8295P/SA8775P, NVIDIA DRIVE Orin/Thor, Renesas R-Car, TI TDA4) and AUTOSAR Adaptive / AAOS integration | Edge performance (scalability) | Not researched |
| 10 | Driver distraction rules for spoken/visual answers (NHTSA visual-manual guidelines, EU Statement of Principles, ISO 15005) | User interaction, practicality | Not researched |
| 11 | Production cost, model update and fleet value: BOM delta, OTA model updates, service-engineer time saved | Innovation and practicality | Not researched |
| 12 | Evaluation design: realistic question sets, paraphrase robustness, held-out phrasing, inter-rater gold answers | AI capability | Our set is synthetic and templated |

## Prompt (paste this)

```text
Research question: what does a production-credible, fully offline in-vehicle assistant need beyond the model itself? Context: it answers natural-language questions about the car's own logged data (range, energy, battery temperature, ADAS disengagements, warnings), runs on ~2 GB RAM and 2 ARM cores (a Raspberry Pi 5 for our demo), has no cloud, and keeps safety functions isolated. Use 2024–2026 sources. Cite a URL and date for every claim, and label vendor claims and unverified figures.

Our pipeline: a rule router plus a ≤1B model fills a grammar-constrained JSON tool call; deterministic SQL produces every number; a validator checks each call. Model runtime choices are researched separately. Do not cover quantisation, KV cache or decoding.

Answer:

1. Real signal definitions and test data.
   a. Which commaai/opendbc (MIT) DBC files carry EV signals: state of charge, battery temperature, range, speed, HVAC power, ADAS state? List car, file and signal names.
   b. Which recorded open CAN logs (with licence) can be decoded with them?
   c. How should a CARLA → DBC → vcan replay be built so the data looks realistic (rates, noise, bus load)?

2. Protocols beyond CAN, read-only, on a Pi or a VM.
   a. SOME/IP passive capture (vsomeip, Wireshark dissectors, SOME/IP-SD). Can it stay passive?
   b. Android Automotive VHAL: Pi 5 AAOS builds, cuttlefish, the VHAL emulator; property access permissions.
   c. QNX slog2 log extraction.
   d. UDS/DoIP/OBD-II without sending requests.
   e. Camera feeds: store event clips or metadata only, and at what size?

3. Storage for weeks of history on flash.
   a. SQLite (WAL) vs DuckDB vs a time-series engine (QuestDB, TimescaleDB, TDengine, InfluxDB IOx) on ARM: insert rate, query latency, compression (Gorilla/delta), memory footprint.
   b. microSD/eMMC write endurance under continuous logging, and power-loss safety on ignition-off.
   c. Retention and rollup policy, with byte arithmetic.

4. On-device analytics in code.
   a. Changepoint and anomaly detection for slow drifts versus sudden faults (CUSUM, BOCPD, seasonal baselines, isolation forest) with CPU cost on ARM.
   b. Trip segmentation (city vs highway) from speed alone.
   c. Which methods are used in production vehicle health monitoring?

5. Voice in and voice out.
   a. Offline ASR on a Pi 5 for short commands in a noisy cabin: Moonshine, whisper.cpp tiny/base, Vosk, sherpa-onnx streaming models. Give word error rate, latency, memory and licence.
   b. Indian-language options (Hindi, Tamil) for both ASR and TTS.
   c. Wake word, and push-to-talk vs always-listening.

6. Accuracy and honesty.
   a. How do small-model assistants refuse out-of-scope or missing-data questions ("no battery data before 3 Nov")?
   b. How is the explanation text checked against the numbers (faithfulness checkers, numeric grounding)?
   c. How to build a realistic evaluation set: paraphrase generation, held-out phrasing, gold answers from code, inter-rater checks.

7. Security of the assistant itself.
   a. Prompt injection through vehicle-sourced strings (DTC text, media metadata, Bluetooth names).
   b. Model and database integrity (signing, dm-verity).
   c. Key storage and secure boot on a Pi 5 without a TPM.
   d. Signed OTA model updates under UNECE R156.
   e. Threat model per ISO/SAE 21434 (TARA) for this component.

8. In-car operation.
   a. Pi 5 thermal throttling at 50–85 °C cabin temperatures, with and without a heatsink and fan.
   b. Power draw and ignition-on to first-answer time (boot plus model load).
   c. What automotive-grade boards fix.

9. Scaling path.
   a. Running the same pipeline on Qualcomm SA8295P/SA8775P, NVIDIA DRIVE Orin/Thor, Renesas R-Car Gen4/Gen5, TI TDA4: NPU support for small LLMs, toolchains (QNN/QAIRT, TensorRT-LLM, TIDL).
   b. Integration as an AAOS app/service or an AUTOSAR Adaptive application.

10. Driver interaction rules.
    a. NHTSA visual-manual distraction guidelines, the EU Statement of Principles on HMI, ISO 15005/15008: what they mean for answer length, glance time and when to defer detail to a parked state.
    b. What do production assistants do?

11. Practical value.
    a. Published figures on service-engineer diagnostic time, fleet telematics savings, or customer range-anxiety questions that such an assistant addresses.
    b. Incremental hardware cost on a cockpit SoC versus a separate module.
    c. Model update cadence.

Output:
(1) For each area: the recommended choice for a 3-week student prototype, the production-grade equivalent, and one sentence a judge would accept as evidence.
(2) A ranked list of the 10 items that add the most judging value per hour of work.
(3) A gap table: what we can demonstrate on the Pi 5, what we can only design, and what is out of scope.
```
