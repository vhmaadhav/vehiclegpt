# VehicleGPT demo v1: status (21 Nov 2026)

Repo: vehicle-information-slm, branch pi/request-path, new folder `demo/` (uncommitted, nothing committed or pushed). Existing uncommitted bench work untouched.

## What works
- Store: SQLite WAL, synchronous=FULL, read-only reader with row (200k) and time (500 ms) budgets. Synthetic 21-day fleet (bench seed 42, 2,280 samples, 14 events) plus Mach-E drives A and B (recorded, MIT, rlog sha256 and dataset revision in `sources`).
- Five tool families return a typed envelope. Synthetic store reproduces all 200 bench gold results exactly.
- Refusals triggered on real data: outside_retention, partial_coverage, signal_unavailable (Mach-E energy), unsupported (Mach-E city/highway), no_data_in_window, ambiguous (pipeline), unsupported (questions outside the five families).
- Model path: MiniCPM5-1B Q8_0 via the existing llama-b11998 build, grammar-constrained enum slots. Rules-only path when the server is down.
- UI: stdlib http.server on 127.0.0.1:8770, one offline page, driving/parked toggle, latency split. Browser-checked once (Mach-E question, parked card rendered).

## Tests
- Bench suite: 77 tests, all pass (unchanged).
- Demo suite: 64 offline tests pass, 1 live test skipped by default (runs with VEHICLEGPT_LLAMA_BIN and VEHICLEGPT_MODEL set).

## Live numbers (CPU, 2 threads)
- Smoke, 10 bench questions: 10/10 correct. Model median 1.13 s (max 2.97 s, first call). Query median 1.5 ms.
- 200 bench questions, model path: 138/200 (bench arm-F prompt, default); 148/200 with catalogue synonyms (option, not default). Tool choice 198/200 both. Dev-set numbers.
- Found and fixed: stripping the template BOS dropped the smoke set from 10/10 to 3/10; the bench keeps it, so the demo keeps it.

## Open issues
- Paraphrase misses: "state of charge" and "energy" phrasings sometimes map to speed_kmh with the default prompt. The synonym option recovers some.
- Router misroutes (bench keyword router). One override added: event named, no signal, goes to find_events.
- Mach-E is about two minutes of data, anchored at 00:00 on 1 and 2 Oct (no wall-clock time in source). Every window is partial.
- ISO dates only. No voice, no Pi 5 measurements, no power-cut test, store not encrypted.
- Screenshots not saved; the UI is described in `demo/README.md`.
- Processes still running: the llama-server (PID 76491, port 8081) and the demo server was already stopped. A kill request was denied by the auto-mode classifier, so the llama-server could not be stopped from here. Stop it with `kill 76491`.

Files: `demo/` (README.md, store.py, catalogue.py, tools.py, llm.py, pipeline.py, render.py, server.py, smoke_live.py, web/index.html, tests/). Raw: `round2/demo_v1/smoke_raw.json`, `round2/demo_v1/eval200_raw.json`.
