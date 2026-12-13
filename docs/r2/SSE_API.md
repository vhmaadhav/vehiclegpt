# VehicleGPT demo server: stream and JSON API (contract for the UI)

Status: STABLE for the UI rebuild. Event names and payload fields below must not change without
editing this file first. Additive fields (new keys) are allowed; removing or renaming one is not.
Server: `python3 -m demo.server --db ... --llm http://127.0.0.1:8081` (binds 127.0.0.1 only).

## 1. The question stream: `POST /api/ask/stream`

Request body (JSON, max 4 KB, `question` max 500 characters):

```json
{"question": "Why has my driving range reduced over the last two weeks?",
 "vehicle": "brief5",
 "reference_time": "2026-10-21T23:59:00+00:00"}
```
`vehicle` is one of the keys from `GET /api/health` (`synthetic`, `mach_e`, `ev_diag`, `brief5`).
`reference_time` is optional (ISO 8601); the store's own now is used when it is omitted.

Response: `Content-Type: text/event-stream`. Each event is two lines and a blank line:

```
event: <name>
data: <one JSON object on one line>

```

Events arrive in this order on the model path: `card`, `call`, `facts`, `token` (one or more),
`final`. Other paths send only `final` (for example a refused question, or the server down). A
mid-stream failure sends `error` and then ends the stream. Any event may be followed by `final`
only once, and `final` is always the last event on success.

| event | when | data (JSON object) |
|---|---|---|
| `card` | first, from the rules prefetch (not the answer) | `{"card": [{"k": "Query", "v": "explain_change(...)"}, ...]}` |
| `call` | the model's CALL is accepted (after the guard) | `{"call": "CALL {\"tool\":\"explain_change\",\"args\":{...}}"}` |
| `facts` | the tool ran; FACTS rendered | `{"facts": "FACTS\nF0 now=2026-10-21T23:59\nF1 tool=explain_change status=ok window=2026-10-07..2026-10-21 ..."}` |
| `token` | each streamed ANSWER piece | `{"text": "The mean "}` (concatenate in order) |
| `fallback` | the model path was not used (reason in text) | `{"reason": "verifier: number 99.9 is not in FACTS"}` |
| `refused` | a clarifying question instead of an answer | `{"reason": "Which dates should I use? For example 2026-10-08 to 2026-10-10."}` |
| `final` | always, last (success) | the full result object, section 2 |
| `error` | an internal fault after the headers were sent | `{"error": "internal error", "type": "ValueError", "detail": "..."}` |

Bad requests are JSON errors before the stream starts (section 4).

### 2. The `final` object

```json
{
  "question": "Why has my driving range reduced over the last two weeks?",
  "family": "explain_change",
  "vehicle": "SYN-...",
  "args": {"signal": "range_km", "start_day": "2026-10-07", "end_day": "2026-10-21"},
  "status": "ok",
  "mode": "model",
  "answer": "The mean range fell ... (window 2026-10-07 to 2026-10-21)",
  "spoken": "same text as answer",
  "path_taken": [
    "rules prefetch: evidence card (prefetch only, not the answer)",
    "window from the question: 2026-10-07 to 2026-10-21",
    "model CALL: explain_change (grammar hint)",
    "guard: the model CALL agrees with the rules route",
    "tool run on the store",
    "model ANSWER streamed (14 pieces); verifier passed"
  ],
  "model_call": "CALL {\"tool\": \"explain_change\", \"args\": {...}}",
  "model_raw": "CALL {...the model's own reply, before the guard...}",
  "model_reason": "",
  "guard": {"mode": "on", "agree": true, "applied": false, "rule_call": "CALL {...}", "model_call": "CALL {...}"},
  "normalised": "Why has my driving range reduced over the 2026-10-07 to 2026-10-21?",
  "card": [{"k": "Answer path", "v": "model: CALL by the model, answer streamed and checked by the verifier"}],
  "chart": null,
  "envelope": {"...": "the tool envelope (status, value, requested, covered, sources, chain)"},
  "path": {"kind": "model", "tool": "explain_change", "call": "CALL {...}", "facts": "FACTS ...",
           "normalised": "...", "changes": ["window ... -> ..."], "verifier": "pass", "window_stated": true},
  "timings": {"card_ms": 12.2, "call_ms": 5.3, "ttft_ms": 0.0, "answer_ms": 900.0, "model_ms": 24.3,
              "query_ms": 2.6, "total_ms": 24.7},
  "model_timings": {"card_ms": 12.2, "call_ms": 5.3, "ttft_ms": 0.0, "answer_ms": 900.0},
  "trace": {"intent": "explain_change", "status": "ok"},
  "protocols": ["can_fd", "vhal"]
}
```

Fields the Engineer view needs:
- `mode`: `model` (CALL by the model, answer streamed and verified), `rules_fallback` (the rules
  template answered; `path.model_fallback` and `model_reason` say why), or `refused` (a clarifying
  question; `model_reason` says why).
- `path_taken`: the steps in order, exactly what ran. Show it as a list.
- `guard`: `{}` when the guard was off (`VGPT_CALL_GUARD=off`) or the rules route was not confident;
  otherwise `agree`, `applied` (true when the rules CALL replaced the model's), and both CALL texts.
- `model_raw` versus `model_call`: the model's own reply, and the CALL the answer was built on.
- `card`: the evidence card; its "Answer path" row names the real path of this answer.
- `protocols`: bus or service tags of the sources (`can_fd`, `uds`, `someip`, `vhal`, `qnx`, `adas`, `camera`).

`status` is one of `ok`, `partial_coverage`, `unsupported`, `ambiguous`, `no_data_in_window`,
`outside_retention`, `signal_unavailable`, `signal_unreliable`.

## 3. Other endpoints the page uses

All JSON unless noted. `GET` needs no body. Errors: `{"error": "..."}` with 400, 404, 413, 500 or 503.

| method and path | purpose | request | response |
|---|---|---|---|
| `GET /` | the page (HTML; no external scripts, fonts or CDNs) | | HTML |
| `GET /api/health` | status and the vehicle list | | `{"model": bool, "db": "brief5_demo.sqlite", "vehicles": [{"key": "brief5", "label": "Brief 5 demo (...)"}], "voice": {"asr": bool, "tts": bool}, "live": bool, "eavr": bool, "incidents": bool}` |
| `POST /api/ask` | the same question without the stream | as section 1 | the `final` object (200), or 500 `{"error": "internal error", ...}` |
| `POST /api/ask/stream` | the stream | as section 1 | section 1 |
| `GET /api/timeline` | events, DTCs and outages in a window | `?vehicle=brief5&start=2026-10-20&end=2026-10-21` | `{"vehicle", "start", "end", "events": [{"ts": "2026-10-20 10:20:00", "end": null, "count": 1, "type": "ADAS_DISENGAGE", "protocol": "adas", "text": "..."}]}` (max 200 items; bursts of the same type within 60 s are one item with a count) |
| `GET /api/report` | the engineer report (self-contained HTML, offline) | `?vehicle=ev_diag` | HTML (attachment-free, opens in a new tab) |
| `GET /api/live` | live 1 Hz telemetry snapshot (when started with live) | | `{"enabled": bool, ...snapshot}` |
| `GET /api/stream` | live snapshots, server-sent (one `data:` line per second, 300 at most) | | `data: {...snapshot}` |
| `POST /api/fault` | inject or reset a live fault | `{"action": "overheat_ramp"}` or `{"action": "reset"}` | the live snapshot |
| `POST /api/asr` | offline speech to text (WAV body, max 2.5 MB) | raw `audio/wav` | `{"text": "...", ...}` (503 when the ASR model is absent) |
| `POST /api/tts` | offline text to speech (max 600 characters) | `{"text": "..."}` | `audio/wav`, headers `X-TTS-TTFA-Ms`, `X-TTS-Total-Ms`, `X-TTS-RTF` (503 when absent) |
| `GET /api/incidents` | incident overview | `?vehicle_id=...` | the incident overview object (503 when the incident service is off) |
| `GET /api/incidents/sessions` | the replay sessions | | `{"sessions": [...]}` |
| `GET /api/incidents/<op_incident_id>` | one incident's detail | | the detail object (404 when unknown) |
| `POST /api/incidents/replay` | replay a session | `{"session_id": "..."}` | the replay result |
| `POST /api/incidents/ask` | ask about one incident (1..500 characters) | `{"op_incident_id": "...", "question": "..."}` | the answer object with `cel_verification` when present |
| `GET /api/eavr/scenes` | EAVR scenes (only with `--eavr`) | | `{"scenes": [...]}` (503 otherwise) |
| `POST /api/eavr/diagnose` | EAVR diagnosis (only with `--eavr`) | `{"scene_id": "..."}` or `{"vehicle", "signal", "start_day", "end_day"}` | the diagnosis object |

## 4. Refusals before the stream starts

Sent as JSON (not a stream), with the status code shown:
- 400 `{"error": "unknown vehicle", "vehicles": [...]}`; `question must be a string of at most 500 characters`;
  `invalid reference_time`; `bad json`.
- 413 `{"error": "body too large"}`.

## 5. Privacy and channel rules the UI must keep

- A VIN typed in a question is pseudonymised before anything else (`VEH-...`); the raw VIN is never
  returned, logged or shown.
- The question text is the user's; FACTS and the answer are the system's. Vehicle strings inside
  FACTS are quoted data.
- The page makes no external requests: no CDN, no font service, no analytics.
