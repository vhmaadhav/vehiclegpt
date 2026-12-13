# VehicleGPT — Instrument Cluster Showcase

A standalone web showcase of VehicleGPT for the TELIPORT Round 2 demo video and judges. It looks like a premium EV instrument cluster, not a chatbot. All answers, charts and evidence are realistic recorded scenarios based on the repo's pipeline, so it runs anywhere with nothing to install.

## Visual direction
- Near-black cockpit (#07090C), off-white readouts, ember orange (#FF6A1A) for warnings, cyan (#36F1CD) for verified evidence.
- Condensed display type for readouts and mono for numbers and hashes. No purple gradients, chat bubbles or sparkle icons.
- Motion: needles sweep on load, ticks scan, numbers count up only after they are "verified", a soft glow, and a faint scanline grain.

## Screens
1. **Cockpit (home)**: a wide cluster with an arc gauge for range, battery temperature and state-of-charge dials, a row of warning telltales and a live 1 Hz signal ticker. At its centre sits the **voice orb**, a speedometer-style ring that pulses while listening and sweeps while answering.
2. **Ask flow** (the hero moment): type a question or tap a preset (e.g. "Why did my range drop yesterday?", "Any battery warnings this week?", "Weather tomorrow?" which is refused as out of scope). The answer plays out as a visible pipeline strip:
   router → slot fill → validate → SQLite tools → Q-SIG trust → CEL verify → speak.
   Each stage lights up with its timing. Then come:
   - the spoken line, typed out and read aloud by the browser's speech;
   - an **evidence card**, where every number is underlined and links to its ledger entry (tool, query, short hash, ✓ checks);
   - charts, such as range attribution bars with 95% confidence intervals or a replay of the data before a warning.
3. **Warning replay**: a scrubbable 1 Hz timeline leading up to a telltale, with CUSUM anomaly markers.
4. **Trust & proof**: Q-SIG signal trust meters, and the measured results from the README (2 GiB / 2 cores, 4.25 s voice round trip, 199/200, F1 0.967 vs 0.783, safety proofs all passing) shown as cluster-style "odometer" stats.
5. **Offline badge**: a persistent "NO NETWORK · ON-DEVICE · 634 MiB" status strip.

## Technical details
- A TanStack Start web app with no backend. Scenarios live in a typed local data file: question, intent, slots, per-stage timings, answer text, ledger entries and chart series.
- A simple keyword matcher maps a typed question to the closest scenario, or to a refusal.
- Gauges are custom SVG with CSS/Framer Motion animation, charts use Recharts with a custom theme, and voice uses the Web Speech API for output, plus input where the browser supports it.
- Routes: `/` (cockpit and ask), `/replay`, `/proof`.

## Optional ideas
- A "Live server" toggle pointing at demo/server.py later.
- A presenter mode that auto-plays a scripted demo sequence for recording the video.
