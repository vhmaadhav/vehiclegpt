# Offline text-to-speech for the vehicle assistant: research

Date: 2026-10-23. Scope: whether an offline TTS output layer fits the vehicle assistant's constraints (offline, ~2 GB RAM, 2 ARM cores, answers under 2 s). This is research only. No TTS code has been written.

## 1. Verdict

**Viable as an optional output layer, with three conditions.**

1. **Pick a permissively licensed path, or get legal sign-off.** Piper's runtime (`piper1-gpl`) is GPL-3.0. eSpeak NG is GPL-3.0-or-later. Linking either into a shipped vehicle binary brings copyleft obligations. Matcha-TTS (MIT) and Sherpa-ONNX (Apache) avoid that, and they run the same class of model.
2. **Do not use Kokoro on two cores.** It is the most natural-sounding option, but on a Raspberry Pi 4 with two threads its real-time factor is about 3.9. That is roughly 4 s of compute per second of speech, and its model file is 327–330 MB.
3. **Latency and memory decide the model size.** Speech adds about one second before the first audio. With our current models, that pushes time-to-first-audio above the 2 s target unless the model is the 1B Q4. Piper or Matcha fits inside 2 GB only with the 1B Q4 model.

Your proposal's core idea holds: show the text immediately, start TTS asynchronously, and measure time-to-first-audio separately from text latency.

## 2. Corrections to the brief

- **1.74 s median for MiniCPM5 1B Q8 is not in our data.** On the 2-thread CPU proxy, arm C's median is **2.14 s** (p50 2.12 s, 50 questions). The median across all arms is 2.02 s. The 1.74 s figure appears only as Bonsai 1.7B's mean latency. On this proxy the 1B Q8 model is already over budget before any speech.
- **The example "battery temperature rose rapidly before the warning" is false for our data.** The synthetic temperature jumps from 30.8 °C to 56.2 °C in one minute at 18:25 on 2026-10-19, with no precursor. A spoken answer that describes a rise would describe something the data does not contain. The 18:25 time is correct. Fix the generator before any demo uses precursor narratives.
- **TELIPORT Season 4 could not be verified.** A news search returned no results. I have no source for its rules, dates or format, so the case for the demo rests on the PDF brief alone.
- **The PDF lists no speech requirement.** It lists user interaction design and understandable explanations. TTS supports those, but it is not required.

## 3. Engine comparison

| Engine | Licence | Real-time factor on Raspberry Pi 4, 2 threads | Model size | Verdict |
|---|---|---|---|---|
| Piper `en_US-lessac-medium` (VITS) | Runtime GPL-3.0; voice card MIT | **0.48** | 61 MB (63.2 MB ONNX) | Good quality, fast. GPL runtime is the issue. |
| Piper `en_US-glados` | as above | 0.48 | 61 MB | Same speed, different voice |
| Piper `libritts_r-medium` | as above | 0.49 | 75 MB | Multi-speaker option |
| Matcha `ljspeech` | MIT | **0.56** | 71 MB | Permissive; slightly slower; needs a vocoder that ships with the model |
| Matcha `zh-baker` | MIT | 0.54 | 73 MB | Chinese, not relevant |
| VITS `ljspeech` | not checked for this model | 3.52 | 109 MB | Too slow |
| Kokoro `en-v0_19` | Weights Apache-2.0; phonemiser espeak-ng (GPL) | **3.87** | 330 MB | Too slow and too large for 2 GB |
| Kokoro `multi-lang-v1_1` | as above | 4.47 | 311 MB | Too slow |
| eSpeak NG | GPL-3.0-or-later | not in the table | a few MB | Smallest and fastest, robotic voice. Fallback only. |

RTF is processing time divided by audio duration, so below 1.0 means faster than real time. Numbers are from the Sherpa-ONNX benchmark table on a Raspberry Pi 4 Model B Rev 1.5 ([RTF table](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/rtf.html)).

The Raspberry Pi 4 is a Cortex-A72. The target board has ~2 cores in the ARM A5x class, which is probably slower. Expect the real RTF on the target to be higher than these numbers.

## 4. Latency budget with speech

Assumptions: the tool call is the only LLM decode, because the answer text is templated. Times are estimates unless marked measured.

| Stage | 1B Q4 | 1B Q8 | 2B Q2_0 (ternary) |
|---|---|---|---|
| Tool-call decode, 2-thread proxy, p50 (measured) | 1.34 s | 2.12 s | 2.65 s |
| Query execution (SQLite, estimate) | < 0.05 s | < 0.05 s | < 0.05 s |
| Text on screen | ~1.4 s | ~2.2 s | ~2.7 s |
| First audio, Piper streaming by sentence (estimate: 1 s of audio ≈ 0.5 s compute) | +~0.7–1.0 s | +~0.7–1.0 s | +~0.7–1.0 s |
| **Time to first audio** | **~2.1–2.4 s** | **~2.9–3.2 s** | **~3.4–3.7 s** |

Reading the table:

- The text answer stays under 2 s only for 1B Q4 (1.34 s on the proxy, with the 2 s budget for text alone).
- Speech adds about one second. Even 1B Q4 goes over 2 s to first audio.
- Stream speech by sentence, so the first sentence starts early.
- The proxy is an x86 laptop with two threads, not the ARM board. The numbers are a planning estimate, not a result.

## 5. Memory budget (2 GB, estimate)

| Component | Estimate |
|---|---|
| OS and services | 0.5–0.8 GB |
| Data layer (SQLite, ingest) | 0.1–0.3 GB |
| SLM 1B Q4 weights + KV cache | 0.69 GB + 0.1–0.2 GB |
| SLM 1B Q8 weights + KV cache | 1.15 GB + 0.1–0.2 GB |
| Piper voice + ONNX runtime | ~0.1–0.15 GB (estimate; not measured) |
| Matcha voice + vocoder | ~0.1–0.15 GB (estimate; not measured) |
| Kokoro-82M weights | 0.33 GB file, roughly 0.5 GB RSS (estimate) |

- **1B Q4 + Piper or Matcha:** about 1.5–2.2 GB. Fits at the lower end. Measure before claiming it.
- **1B Q8 + TTS:** about 2.0–2.6 GB. Does not fit.
- **Kokoro:** does not fit with any SLM above 1B Q4.

## 6. Recommendation

1. **Launch the TTS layer with Matcha-TTS (MIT) on Sherpa-ONNX (Apache).** This avoids copyleft in the shipped product. Confirm the licence of the voice model and its vocoder before use.
2. **If Piper's quality is needed, get legal sign-off on GPL-3.0 first.** Do not ship it silently.
3. **Use eSpeak NG only as the emergency fallback**, and only after the same licence check.
4. **Keep the SLM at 1B Q4** if speech is included. Q8 does not fit with any TTS option.
5. **Speak only verified, templated text.** Never speak free SLM output.
6. **Measure, don't assume:** time to first audio and time to finish speaking, separately from text latency, on the target board, with 2 threads and 4 threads.

## 7. Open items

- The predator box was offline (last seen nine hours earlier), so none of these RTF or memory numbers were measured on our hardware. They come from the Sherpa-ONNX table. Rerun the benchmark once predator is back.
- Listening quality and naturalness were not tested. Run a short MOS-style test with the team before picking a voice.
- Speaker routing (Android Automotive audio, QNX audio service) is out of scope here and needs its own check.
- Fix the synthetic data so the precursor claim is either true or removed.

## 8. Sources

- Piper archive notice: [rhasspy/piper](https://github.com/rhasspy/piper) ("Development has moved").
- Piper runtime, GPL-3.0 (COPYING file): [OHF-Voice/piper1-gpl](https://github.com/OHF-Voice/piper1-gpl).
- Piper voices, licence MIT on the card, lessac medium 63.2 MB: [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices).
- eSpeak NG, GPL v3 or later, a few MB: [espeak-ng/espeak-ng](https://github.com/espeak-ng/espeak-ng).
- Kokoro-82M, Apache-2.0, 327 MB model file, espeak-ng install in the usage notes: [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M).
- Sherpa-ONNX, Apache licence: [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). Piper page: [sherpa Piper](https://k2-fsa.github.io/sherpa/onnx/tts/piper.html). RTF table: [RTF of pre-trained models](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/rtf.html).
- Matcha-TTS, MIT: [shivammehta25/Matcha-TTS](https://github.com/shivammehta25/Matcha-TTS).
- Our benchmark data: [results/METRICS.md](../results/METRICS.md), [results/per_question.csv](../results/per_question.csv).
