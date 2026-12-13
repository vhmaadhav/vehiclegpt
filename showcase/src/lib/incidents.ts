/** Sample replays modelled on the repo's six cyber_physical/product.py sessions. Synthetic, not live findings. */
export type Channel = { id: string; label: string; source: "CAN" | "physical"; value: string; state: "ok" | "abnormal" | "compromised" };
export type Verdict = "NORMAL" | "CYBER_ONLY" | "PHYSICAL_ONLY" | "CONCURRENT" | "INDETERMINATE" | "MULTIPLE";
export type Session = { id: string; title: string; verdict: Verdict; summary: string; state: string; channels: Channel[]; timeline: string[] };

const ch = (id: string, label: string, source: Channel["source"], value: string, state: Channel["state"] = "ok"): Channel => ({ id, label, source, value, state });

export const SESSIONS: Session[] = [
  { id: "normal", title: "Normal operation", verdict: "NORMAL", state: "NORMAL",
    summary: "All channels agree. Nothing to investigate.",
    channels: [ch("temp", "Reported pack temp", "CAN", "29 °C"), ch("vspread", "Cell voltage spread", "physical", "12 mV"), ch("tspread", "Cell temp spread", "physical", "1.8 °C"), ch("comp", "Cooling compressor", "physical", "2.1 kW"), ch("flow", "Coolant flow", "physical", "9.4 L/min"), ch("derate", "Power derating", "physical", "none")],
    timeline: ["Watcher sampling at 10 Hz", "No anomaly accumulated"] },
  { id: "cyber", title: "Spoofed temperature only", verdict: "CYBER_ONLY", state: "OPEN",
    summary: "Temperature frames arrive with a broken timing signature, but the physical cooling evidence is healthy. Flagged as a cyber incident, not a battery fault.",
    channels: [ch("temp", "Reported pack temp", "CAN", "22 °C", "compromised"), ch("vspread", "Cell voltage spread", "physical", "13 mV"), ch("tspread", "Cell temp spread", "physical", "2.0 °C"), ch("comp", "Cooling compressor", "physical", "2.0 kW"), ch("flow", "Coolant flow", "physical", "9.2 L/min"), ch("derate", "Power derating", "physical", "none")],
    timeline: ["Inter-frame timing deviates on 0x3B2", "Channel marked compromised", "Physical channels consistent → no fault"] },
  { id: "physical", title: "Cooling degradation", verdict: "PHYSICAL_ONLY", state: "INVESTIGATING",
    summary: "Coolant flow collapses and cell temperatures spread. A genuine thermal fault, with trustworthy measurements.",
    channels: [ch("temp", "Reported pack temp", "CAN", "44 °C", "abnormal"), ch("vspread", "Cell voltage spread", "physical", "38 mV", "abnormal"), ch("tspread", "Cell temp spread", "physical", "6.4 °C", "abnormal"), ch("comp", "Cooling compressor", "physical", "2.2 kW"), ch("flow", "Coolant flow", "physical", "1.1 L/min", "abnormal"), ch("derate", "Power derating", "physical", "active", "abnormal")],
    timeline: ["CUSUM on coolant flow crosses threshold", "WATCH → INVESTIGATE", "Corroborated by cell spread → SUSPECTED_FAULT"] },
  { id: "concurrent", title: "Fault hidden by spoofing", verdict: "CONCURRENT", state: "CONFIRMED",
    summary: "An attacker reports a cool 22 °C while the cooling loop is failing. VehicleGPT ignores the compromised channel and still confirms the fault from independent evidence.",
    channels: [ch("temp", "Reported pack temp", "CAN", "22 °C", "compromised"), ch("vspread", "Cell voltage spread", "physical", "41 mV", "abnormal"), ch("tspread", "Cell temp spread", "physical", "7.1 °C", "abnormal"), ch("comp", "Cooling compressor", "physical", "0.2 kW", "abnormal"), ch("flow", "Coolant flow", "physical", "0.8 L/min", "abnormal"), ch("derate", "Power derating", "physical", "active", "abnormal")],
    timeline: ["Temperature channel marked compromised", "Excluded from the fault assessment", "Four independent channels corroborate", "Incident CONFIRMED · pull over soon"] },
  { id: "insufficient", title: "Insufficient evidence", verdict: "INDETERMINATE", state: "INDETERMINATE",
    summary: "One odd reading, no corroboration and a missing coolant sensor. VehicleGPT says it doesn’t know rather than guessing.",
    channels: [ch("temp", "Reported pack temp", "CAN", "39 °C", "abnormal"), ch("vspread", "Cell voltage spread", "physical", "14 mV"), ch("tspread", "Cell temp spread", "physical", "2.2 °C"), ch("comp", "Cooling compressor", "physical", "2.0 kW"), ch("flow", "Coolant flow", "physical", "no data", "compromised"), ch("derate", "Power derating", "physical", "none")],
    timeline: ["Single spike, no persistence", "Prerequisite signal missing", "Forced INDETERMINATE"] },
  { id: "multiple", title: "Two unrelated incidents", verdict: "MULTIPLE", state: "OPEN ×2",
    summary: "A spoofed speed frame and a separate tyre leak are tracked as two incidents with their own timelines, not merged into one story.",
    channels: [ch("temp", "Reported pack temp", "CAN", "30 °C"), ch("speed", "Reported speed", "CAN", "0 km/h", "compromised"), ch("wheel", "Wheel-speed sensors", "physical", "64 km/h"), ch("tyre", "Rear-left tyre", "physical", "176 kPa", "abnormal"), ch("flow", "Coolant flow", "physical", "9.1 L/min"), ch("derate", "Power derating", "physical", "none")],
    timeline: ["Speed frame disagrees with wheel sensors → INC-1", "Rear-left pressure trend → INC-2", "Separate lifecycles in incident store"] },
];
