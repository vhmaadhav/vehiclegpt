# VehicleGPT Round 2 — Demo Video Script (2 min 45 sec)

Target runtime: **2:45** (under 3:00). Offline run (`nmcli radio wifi off` or NetNS no-route proof), 100% local data + models.

---

## Pre-recording setup (off-camera)

1. Start local `llama-server` (pinned commit `184862801a`, 2 threads / 2 GiB cap on Pi 5, or `--threads 4` on laptop):
   ```bash
   ./llama-server -m MiniCPM5-1B-Q8_0.gguf --host 127.0.0.1 --port 8081 -c 2048 -ngl 0 -t 2 --jinja -np 1
   ```
2. Start VehicleGPT server (with offline Moonshine Tiny ASR + Matcha-TTS):
   ```bash
   /path/to/voice/.venv/bin/python -m demo.server --db demo/data/vehicle_demo.sqlite --llm http://127.0.0.1:8081 --port 8770
   ```
3. Open `http://127.0.0.1:8770` in Chromium/Firefox (grant microphone permission beforehand).

---

## Beat-by-beat script

### 0:00 – 0:25 | Cold Open & Problem Statement
- **Visual:** Terminal showing Wi-Fi off / `netns_offline_proof.txt` (`RESULT PASS: all outbound probes blocked`), then switch to `http://127.0.0.1:8770` in **Driving** mode.
- **Narration:**
  > "Drivers and service engineers don't need a chatty cloud LLM guessing numbers off the internet — they need fast, auditable answers from the vehicle's own telemetry, completely offline inside a 2-gigabyte budget. This is VehicleGPT: every number in text and speech comes straight from SQLite — the model never writes a digit."

### 0:25 – 0:55 | Driving Mode: Push-to-Talk Voice + OEM Safety Chime Interrupt
- **Action:**
  1. Keep mode set to **Driving**, vehicle **EV diagnostics fleet (28 days)**.
  2. Click **Mic**, say: *"What was the daily average battery temperature last week?"* -> click **Stop**.
  3. Show instant transcription (Moonshine Tiny, ~185 ms), spoken card (`30.x °C`, `Synthetic data: figures use logged driving samples only.`), and Matcha-TTS speaking the verified line (~0.7 s TTFA).
  4. Mid-sentence (or right after), click **Chime**.
- **Narration:**
  > "In Driving mode, the screen locks to a single spoken fact plus its data limitation — no charts or clutter, following NHTSA visual-manual guidelines. When an OEM safety chime fires, assistant speech yields immediately."

### 0:55 – 1:35 | Parked Mode: "Why Did My Range Drop?" (OLS Attribution SVG)
- **Action:**
  1. Switch toggle to **Parked**.
  2. Click chip: *"Why did my range drop between 2026-10-01 and 2026-10-28?"*
  3. Point to the inline **Range Attribution bar chart**, `OLS R² 100%`, exact factor breakdown (`Ambient temperature (cold) -30.2 km`, `Cabin HVAC load -29.9 km`, `Battery efficiency drift -10.1 km`, `Driving speed -8.8 km`), SQL template (`trip_attribution_ols`), and provenance badge (`SYNTHETIC`).
- **Narration:**
  > "Once parked, the evidence card unlocks. For 'why' questions, our code runs ordinary least squares regression across 84 trip rollups to separate cold ambient weather, HVAC load, driving speed, and gradual battery efficiency drift — the model never invents arithmetic."

### 1:35 – 2:10 | 1 Hz Pre-Event Thermal Replay & CUSUM Anomaly Detection
- **Action:**
  1. Click chip: *"What happened in the 180 seconds before the battery overheating warning on 2026-10-06?"* -> point to the 1 Hz SVG thermal ramp (`38.0 °C` → `55.4 °C`) crossing the dashed `55.0 °C` threshold line.
  2. Click chip: *"Show detected anomalies from 2026-10-01 to 2026-10-28."* -> highlight `3` hysteresis thermal faults + `1` residual CUSUM efficiency drift alert.
- **Narration:**
  > "Before an overheating warning, a 1-hertz pre-event ring buffer captures the exact thermal ramp. Alongside it, hysteresis thresholding debounces sudden spikes while residual CUSUM catches multi-day efficiency drift with zero false alarms on clean trips."

### 2:10 – 2:45 | Real Ford Mach-E CAN Honest Refusal & Wrap
- **Action:**
  1. Select **Mach-E (recorded)** and click chip: *"Show the energy consumption from 2026-10-01 to 2026-10-02."*
  2. Point to `signal unavailable`, `RECORDED` badge, MIT `commaCarSegments` + `opendbc` SHA-256 provenance, and exact note: *"Pack current reads a constant -750 A in these drives, so energy cannot be integrated."*
- **Narration:**
  > "When we switch to real Ford Mustang Mach-E CAN logs decoded with opendbc, pack current is stuck at the DBC minimum of minus 750 amps. Instead of hallucinating energy, VehicleGPT refuses honestly with full CAN provenance. Sub-2-second median on a Raspberry Pi 5, zero cloud, zero hallucinated numbers."
