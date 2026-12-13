# VehicleGPT model-first contract (R2 redesign)

This is the single source of truth shared by the runtime pipeline (`demo/agent/`) and the fine-tuning data (`train/`).
Change it only by editing this file, and update both sides when you do.

## 1. Roles

- **The SLM is the brain.** For every question, the SLM chooses the tool call(s) and writes the answer.
- **Tools are the facts.** Deterministic code produces every number from the store.
- **Rules are helpers, never the answer path:**
  - a *prefetch hint*: rules guess the tool, start it and show the evidence card early;
  - a *fallback*: the template answer is used only when the model's output fails verification or the model is unavailable.
- **Verification is mandatory.** Every number and date in the model's answer must appear in the FACTS block. Units are normalised (km/mi, °C/°F, kWh/100 km), and rounding tolerance is per field. Otherwise the template answer is shown and the event is logged. Reuse NumberAudit and CEL.

## 2. Turn format (chat template of the model; the prompt is byte-stable up to the first variable byte)

```
[system]  STATIC: role + rules + compact tool catalogue (name, one-line purpose, args with types/enums). Cached in KV and warmed at start.
[user]    <q>{question}</q>  (+ up to 2 previous turns as <prev q="..." tool="..." args="..."/> for follow-ups)
[assistant] CALL {"tool":"<name>","args":{...}}            # GBNF-constrained from the tool schemas; 1 call (max 2 for compare-style)
[tool]    FACTS
          F1 <key>=<value> <unit> [<window>]
          F2 ...
          EVID <n> rows (<protocols>)                     # deterministic render, ≤ 120 tokens, the same order every time
[assistant] ANSWER <≤ 3 sentences, ≤ 70 tokens; driver register; cite only FACTS; say "I don't have data for that" when FACTS are empty>
```

- The question text appears ONLY inside `<q>…</q>`. Keep the existing prompt-injection channel separation (test_prompt_channels must keep passing).
- Vehicle-sourced strings (QNX messages, DTC text) appear only inside FACTS as quoted, attributed data.
- Dates in FACTS are absolute (`2026-10-21`). The reference "now" is given once as `F0 now=<iso>`.

## 3. Tools exposed to the model (names fixed)

`signal_daily_mean, largest_daily_drop, find_events, signal_before_event, compare_modes, explain_change, pre_event_replay, list_anomalies, trip_summary, list_dtcs, service_availability, system_log_errors`
(These are the executable names in demo/tools.py; demo/agent/catalogue.py is the source of truth.) (The args come from demo/registry.py. Keep the catalogue line per tool ≤ 25 tokens.)

## 4. Latency budget (Pi 5, 2 cores, Q4_0)

| Stage | Target |
|---|---|
| Evidence card from rule prefetch | < 150 ms |
| CALL (prefill ~25 new tokens + ~15 tokens decode) | ≤ 1.0 s |
| Tool execution | ≤ 50 ms |
| ANSWER first token (prefill FACTS ≤ 120 tokens) | ≤ 1.8 s after the question |
| Full ANSWER | ≤ 4.5 s |

All of these are reported per query category: p50 and p95 for TTFT, card time and full-answer time.

## 5. Training data rules (`train/`)

- NEVER use held-out text (bench/heldout_r2, the A1 private data). Check n-gram overlap against held-out questions before training and report it.
- Sources: public bench + Gold-generator templates + scenario-engine vehicles (brief5, range_drop, …) + robustness variant generators (paraphrase, Indian English, Hinglish, ASR noise, units, follow-ups).
- CALL targets come from known gold tool calls. FACTS come from running the real tools. ANSWER targets come from a teacher model and are kept only if they pass the same verifier as the runtime.
