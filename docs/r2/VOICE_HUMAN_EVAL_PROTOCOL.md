# Human-voice evaluation protocol (issue #3)

Status, stated plainly: **no human recordings have been made, and the Pi 5 run has not happened.** Every voice
number in the repository today comes from synthetic Matcha-TTS audio. This document says how to produce the real
evaluation. Until a result file from a live run exists (section 7), the "zero human evaluation" caveat stands.
No latency or accuracy figure for human speech is claimed anywhere in this document or in the code.

## 1. What is measured

For each recorded utterance the harness `bench/eval_voice_human_pi5.py` runs the voice path as the car does:

1. ASR: `demo/voice.py` `VoiceEngine` (Zipformer + hotwords, Silero VAD) on the WAV. It returns the transcript,
   `asr_confidence` (only when the recognizer exposes token log-probabilities, otherwise null) and `asr_parseable`.
2. The pipeline with `input_mode="voice"` and those fields. A transcript whose confidence is below
   `VGPT_ASR_THRESHOLD` is asked back before any router or model call. Otherwise the L3 CPU router answers routine
   queries without the LLM; the rest goes through L0 (grammar CALL), L1 (margin gate) and L2 (typed preconditions).
3. TTS: the first clause of the spoken answer (`VoiceEngine.stream_tts_clauses`, Matcha).

Recorded per row: `asr_wall_ms`, `pipeline_wall_ms`, `router_ms`, `llm_call_ms`, `tts_first_audio_ms`,
`cumulative_to_first_audio_ms` (= ASR + pipeline + first TTS clause), `layer`, `mode`, transcript WER against the
reference, and exact match of the answer's CALL (or ABSTAIN/CLARIFY line) against `gold_call`.

Summary: median and p95 cumulative first-audio, overall and for routine queries; share under 2.0 s with a Wilson 95%
interval; exact match; silent-wrong answers (an answer that does not match gold); clarify and abstain rates; and
breakdowns by accent, noise condition and category.

Issue targets to be checked on the device: median cumulative first-audio **under 2.0 s on routine queries**. The
figure 2.24 s (p50, synthetic audio, LLM always called, `docs/r2/PI_RETUNE.md` Step 5) is the baseline it must beat.
The target is not met or claimed until the Pi 5 run says so.

## 2. Speakers, accents and noise

- 24 utterances (the protocol range is 20 to 30). At least 4 speakers, each recording 4 to 8 utterances.
- Accents: at least 2 Indian English speakers (one may speak Hinglish, such as "kal ka range kitna tha"), and at least
  1 US or UK English speaker. Record each speaker's accent as a label, never a name.
- Noise conditions, 8 utterances each:
  - `quiet`: engine off, windows up, no fan.
  - `road`: car moving on a city or highway road, phone on the dashboard mount, not a bluetooth headset.
  - `hvac`: engine off or running, cabin fan at a medium setting (state the level in the notes).
- Speak at normal volume, at the distance the driver would, without reading the prompt aloud from a loud speaker.

## 3. Prompt sheet

Draw the prompts from committed sources, so the reference text and gold line are reproducible:

- 16 routine queries from `data/queries.jsonl` (the `question` field, each row has `gold.tool` and `gold.arguments`).
  Pick them with a fixed seed, for example `random.Random(20261207).sample(rows, 16)` over the file in order.
- 4 NHTSA-style questions from `results/v4_prod/nhtsa_ev_ood_v2_prompts.jsonl`.
- 4 out-of-scope or unsupported questions. Write them by hand (for example a forecast or a unit the store does not
  hold). Their gold line is one of the six non-answers (`ABSTAIN ...` or `CLARIFY ...`) the L2 layer emits.

`gold_call` is `CALL {"tool": ..., "args": {...}}` for a routine query (the gold tool and arguments from
`data/queries.jsonl`), or the expected ABSTAIN/CLARIFY line for an unsupported one. Only the arguments listed in
gold must match; the harness allows extra arguments (the same rule as `eval_fast_call_accuracy._slot_match`).

The reference transcript is the prompt text as the speaker was asked to say it (not the ASR output).

## 4. Recording

- Format: WAV, 16 kHz, mono, 16-bit PCM. Record at 16 kHz if the device allows it. Otherwise resample with a tool
  such as `ffmpeg -i in.wav -ac 1 -ar 16000 -sample_fmt s16 out.wav`, and keep the original.
- Naming: `hv-NNN.wav` (`NNN` is the utterance number, zero padded). The file name matches `utterance_id`.
- Speaker ids are pseudonyms: `spk-A`, `spk-B`, and so on. The key from pseudonym to person is kept outside the
  repository.
- Consent: each speaker gives written consent before recording, for storing the recording and for this evaluation.
  Consent is recorded outside the repository. Set `"consent": true` on a row only when that speaker's consent is on
  file. The live run refuses rows without it.
- Trim to the utterance, with about 0.3 s of silence at each end. Do not denoise, normalise or filter: the noise is
  part of the test.

## 5. Where the files live and hashing

- Audio: `data/voice_human/hv-NNN.wav`. This folder is for audio only. It is git-ignored (`data/voice_human/*.wav`),
  and raw audio is not committed.
- Manifest: `data/voice_human/manifest.jsonl`, one JSON object per line:

  ```json
  {"wav": "hv-001.wav", "utterance_id": "hv-001", "speaker_id": "spk-A", "accent": "indian_english",
   "noise_condition": "road", "category": "routine", "reference_transcript": "...", "gold_call": "CALL {...}",
   "consent": true, "wav_sha256": "<64 hex>"}
  ```

  `category` is `routine`, `nhtsa` or `oos`. `wav_sha256` is optional, and when it is present the live run checks the
  file against it and refuses a mismatch.
- Hash every WAV once, after recording, and put the value in the manifest:
  `sha256sum data/voice_human/hv-*.wav`. The harness also records the SHA-256 of each file in its output, so the
  result can be checked against the manifest later.
- The manifest holds no personal data (pseudonymous speaker ids, text prompts). It may be committed with the code,
  but the audio never is.

## 6. The Pi 5 run

Preconditions: the 2 GiB cap, no swap, and cores 2 to 3, as in the other Pi results. The demo database and the voice
models must be on the Pi. The sherpa-onnx package must be installed on the Pi (it is not installed on the development
machine, so nothing here has been run).

1. Build the store: `python3 -m demo.store --out demo/data/vehicle_demo.sqlite` (as `demo/README.md` says).
2. Start `llama-server` for the shipped model with the flags the v4.1 certification used. Print the exact command with
   `python3 bench/pi5_experiments.py v4 --binary <llama-server> --model <gguf> --out /tmp/x.json --dry-run`
   and start it under the same cap, in a second terminal.
3. Run the harness under the cap (the `systemd-run` scope is the same one the other Pi harnesses use):

   ```bash
   systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p AllowedCPUs=2-3 \
     python3 bench/eval_voice_human_pi5.py \
       --manifest data/voice_human/manifest.jsonl \
       --db demo/data/vehicle_demo.sqlite \
       --llm-url http://127.0.0.1:8081 \
       --gguf <path to Qwen3-0.6B-v4.1-Q4_0.gguf> \
       --llama-server <path to llama-server> \
       --voice-dir voice/models --threads 2
   ```

   The gate threshold is left unset by default (the gate is off), so the run measures the L3 bypass alone. Set
   `--asr-threshold` only after a calibration on recorded data exists. None does now, so the gate is not calibrated
   and not enabled by this protocol.
4. Output: `results/pi5/voice/human_eval_<UTC timestamp>.json` and `human_eval_<UTC timestamp>.run-manifest.json`
   (written by `bench/run_manifest.py`, with the host, cgroup and manifest hashes).

The harness refuses a live run when a WAV is missing, when `consent` is not true, or when a declared hash does not
match. It warns (`n_within_protocol_20_30: false`) when the row count is outside 20 to 30.

## 7. How the result replaces the caveat

The caveat is replaced only by a live result that meets all of these:

- `dry_run` is `false` and the `.run-manifest.json` shows the capped Pi 5 (cgroup, governor, clock, throttle flags).
- Every row has `consent: true` in the manifest, and `manifest.n_rows` is between 20 and 30.
- Each row's `wav_sha256` in the output matches the manifest.
- The summary is reported as measured, with the Wilson intervals. The routine-only median cumulative first-audio is
  compared to the 2.0 s target as it is, whether it passes or not.

A dry run (`--dry-run`) writes `"dry_run": true` and the stub timings are not measurements. A dry-run output is never
placed under `results/pi5/voice/` (the harness refuses that folder for a dry run), and it does not replace the caveat.
