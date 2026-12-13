# Offline Voice Benchmark (2 threads, CPU)

- **Engines:** ASR `moonshine-tiny-en-int8 (MIT)`, TTS `matcha-icefall-en_US-ljspeech (MIT)`
- **Commands:** 30 across all 9 tool families
- **Peak RSS:** 668.6 MB
- **ASR (clean):** spoken-form WER 24.4% (raw ISO string WER 33.7%), p50 442.3 ms, p95 584.4 ms, RTF 0.055, intent match 28/30, E2E answer match 23/30
- **ASR (15 dB cabin noise):** spoken-form WER 21.0% (raw ISO string WER 38.9%), p50 428.0 ms, p95 592.5 ms, intent match 27/30, E2E answer match 20/30
- **Matcha-TTS (verified spoken text):** TTFA p50 1698.9 ms, p95 5267.5 ms, total p50 2536.3 ms, RTF 0.18
