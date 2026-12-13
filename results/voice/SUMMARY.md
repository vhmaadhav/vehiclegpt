# Offline Voice Benchmark (2 threads, CPU)

- **Engines:** ASR `moonshine-tiny-en-int8 (MIT)`, TTS `matcha-icefall-en_US-ljspeech (MIT)`
- **Commands:** 30 across all 9 tool families
- **Peak RSS:** 664.5 MB
- **ASR (clean):** spoken-form WER 26.1% (raw ISO string WER 35.1%), p50 170.4 ms, p95 233.9 ms, RTF 0.022, intent match 28/30, E2E answer match 22/30
- **ASR (15 dB cabin noise):** spoken-form WER 23.8% (raw ISO string WER 36.4%), p50 164.8 ms, p95 211.6 ms, intent match 27/30, E2E answer match 22/30
- **Matcha-TTS (verified spoken text):** TTFA p50 678.0 ms, p95 2060.8 ms, total p50 1049.2 ms, RTF 0.076
