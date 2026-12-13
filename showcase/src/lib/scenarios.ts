export type Stage = { key: string; label: string; ms: number; detail: string };
export type Ledger = { id: string; value: string; tool: string; query: string; hash: string };
export type Chart =
  | { kind: "attribution"; title: string; bars: { label: string; km: number; lo: number; hi: number }[] }
  | { kind: "series"; title: string; unit: string; points: { t: string; v: number }[]; threshold?: number };

export type Scenario = {
  id: string;
  question: string;
  keywords: string[];
  intent: string;
  family: "Battery" | "Trips" | "Events" | "Limits";
  slots: Record<string, string>;
  refused?: boolean;
  /** Answer text; {L1} tokens are replaced by ledger values. */
  answer: string;
  ledger: Ledger[];
  chart?: Chart;
  stages: Stage[];
};

const baseStages = (intent: string, tool: string, trust: string): Stage[] => [
  { key: "router", label: "Intent router", ms: 4, detail: `TF-IDF + ridge → ${intent}` },
  { key: "slots", label: "Slot fill", ms: 410, detail: "MiniCPM5-1B · grammar-constrained enums" },
  { key: "validate", label: "Validate", ms: 2, detail: "Signal catalogue · date in range" },
  { key: "tools", label: "SQLite tools", ms: 38, detail: tool },
  { key: "qsig", label: "Q-SIG trust", ms: 11, detail: trust },
  { key: "cel", label: "CEL verify", ms: 6, detail: "3/3 checks · every number traced" },
  { key: "speak", label: "Speak", ms: 690, detail: "Offline TTS · verified text only" },
];

export const SCENARIOS: Scenario[] = [
  {
    id: "range-drop",
    question: "Why did my range drop yesterday?",
    keywords: ["range", "drop", "why", "less", "km"],
    intent: "range_attribution",
    family: "Trips",
    slots: { signal: "est_range_km", window: "yesterday", mode: "why" },
    answer:
      "Yesterday your range fell by {L1} compared with your weekly average. The biggest factor was cabin heating at {L2}, then highway speed at {L3}. Cold battery accounted for {L4}.",
    ledger: [
      { id: "L1", value: "38 km", tool: "range_delta", query: "AVG(est_range_km) 7d vs 2026-12-05", hash: "a91f3c" },
      { id: "L2", value: "17 km", tool: "ols_attribution", query: "hvac_kw coef × Δ, 95% CI", hash: "4be207" },
      { id: "L3", value: "12 km", tool: "ols_attribution", query: "speed_kmh>90 share coef", hash: "4be207" },
      { id: "L4", value: "6 km", tool: "ols_attribution", query: "batt_temp_c coef × Δ", hash: "4be207" },
    ],
    chart: {
      kind: "attribution",
      title: "Range loss attribution · OLS, 95% CI",
      bars: [
        { label: "Cabin heat", km: 17, lo: 13, hi: 21 },
        { label: "Highway speed", km: 12, lo: 9, hi: 15 },
        { label: "Cold battery", km: 6, lo: 3, hi: 9 },
        { label: "Residual", km: 3, lo: 0, hi: 6 },
      ],
    },
    stages: baseStages("range_attribution", "range_delta + ols_attribution", "hvac_kw 0.97 · speed 0.99 · batt_temp 0.91"),
  },
  {
    id: "battery-warn",
    question: "Any battery warnings this week?",
    keywords: ["battery", "warning", "warnings", "alert", "temperature", "hot"],
    intent: "warning_lookup",
    family: "Battery",
    slots: { system: "battery", window: "this_week" },
    answer:
      "One battery warning this week: pack temperature reached {L1} on Tuesday at {L2} during DC fast charging. It cleared after {L3}, and no cell imbalance was detected.",
    ledger: [
      { id: "L1", value: "47.8 °C", tool: "warning_events", query: "MAX(batt_temp_c) WHERE code=BT_HI", hash: "c03d9e" },
      { id: "L2", value: "18:42", tool: "warning_events", query: "ts WHERE code=BT_HI", hash: "c03d9e" },
      { id: "L3", value: "6 min 20 s", tool: "warning_events", query: "cleared_ts − ts", hash: "c03d9e" },
    ],
    chart: {
      kind: "series",
      title: "Pack temperature · 1 Hz replay before BT_HI",
      unit: "°C",
      threshold: 45,
      points: Array.from({ length: 48 }, (_, i) => ({
        t: `${-47 + i}s`,
        v: Math.round((38 + i * 0.19 + Math.sin(i / 3) * 0.6) * 10) / 10,
      })),
    },
    stages: baseStages("warning_lookup", "warning_events + replay_1hz", "batt_temp_c 0.98 · cusum flag @ −21 s"),
  },
  {
    id: "trip",
    question: "How efficient was my last trip?",
    keywords: ["trip", "efficient", "efficiency", "consumption", "last", "drive"],
    intent: "trip_summary",
    family: "Trips",
    slots: { trip: "last", metric: "wh_per_km" },
    answer:
      "Your last trip covered {L1} in {L2} and used {L3}, which is {L4}, about {L5} better than your average. It's labelled a mixed city commute.",
    ledger: [
      { id: "L1", value: "23.4 km", tool: "trip_stats", query: "SUM(dist_km) trip_id=last", hash: "77e1a0" },
      { id: "L2", value: "41 min", tool: "trip_stats", query: "end_ts − start_ts", hash: "77e1a0" },
      { id: "L3", value: "3.2 kWh", tool: "trip_stats", query: "∫ pack_kw dt", hash: "77e1a0" },
      { id: "L4", value: "137 Wh/km", tool: "trip_stats", query: "L3 / L1", hash: "77e1a0" },
      { id: "L5", value: "9%", tool: "trip_stats", query: "1 − L4 / fleet_mean_wh_km", hash: "77e1a0" },
    ],
    chart: {
      kind: "series",
      title: "Consumption along trip",
      unit: "Wh/km",
      points: Array.from({ length: 41 }, (_, i) => ({
        t: `${i}m`,
        v: Math.round(130 + Math.sin(i / 4) * 22 + (i > 28 ? 14 : 0)),
      })),
    },
    stages: baseStages("trip_summary", "trip_stats + trip_label", "dist 1.00 · pack_kw 0.99"),
  },
  {
    id: "daily-temp",
    question: "What was the daily average battery temperature last week?",
    keywords: ["daily", "average", "battery", "temperature", "week"],
    intent: "signal_daily_mean",
    family: "Battery",
    slots: { signal: "battery_temp_c", window: "last_week", aggregation: "daily_mean" },
    answer: "The daily average pack temperature last week was {L1}, computed from {L2} logged samples. Requested-window coverage was {L3}.",
    ledger: [
      { id: "L1", value: "30.8 °C", tool: "signal_daily_mean", query: "AVG(battery_temp_c) GROUP BY day", hash: "d41a82" },
      { id: "L2", value: "4,288", tool: "signal_daily_mean", query: "COUNT(samples) last_week", hash: "d41a82" },
      { id: "L3", value: "100%", tool: "coverage_check", query: "covered_interval / requested_interval", hash: "d41a82" },
    ],
    chart: { kind: "series", title: "Daily mean pack temperature", unit: "°C", points: [
      { t: "Mon", v: 30.2 }, { t: "Tue", v: 30.7 }, { t: "Wed", v: 31.1 }, { t: "Thu", v: 30.6 }, { t: "Fri", v: 30.9 }, { t: "Sat", v: 31.3 }, { t: "Sun", v: 30.8 },
    ] },
    stages: baseStages("signal_daily_mean", "signal_daily_mean + coverage", "battery_temp_c 0.98 · full coverage"),
  },
  {
    id: "compare-modes",
    question: "How did city and highway energy use compare last week?",
    keywords: ["city", "highway", "energy", "compare", "urban"],
    intent: "compare_modes",
    family: "Trips",
    slots: { signal: "energy_kwh_100km", window: "last_week", modes: "urban_vs_highway" },
    answer: "City driving averaged {L1}; highway driving averaged {L2}. Highway trips used {L3} more energy in this logged window.",
    ledger: [
      { id: "L1", value: "15.9 kWh/100 km", tool: "compare_modes", query: "AVG(energy) WHERE mode=urban", hash: "b79c20" },
      { id: "L2", value: "18.7 kWh/100 km", tool: "compare_modes", query: "AVG(energy) WHERE mode=highway", hash: "b79c20" },
      { id: "L3", value: "2.8 kWh/100 km", tool: "compare_modes", query: "highway_mean − urban_mean", hash: "b79c20" },
    ],
    chart: { kind: "series", title: "Logged energy by drive mode", unit: "kWh/100 km", points: [{ t: "City", v: 15.9 }, { t: "Highway", v: 18.7 }] },
    stages: baseStages("compare_modes", "compare_modes + trip_labels", "energy 0.97 · trip labels 0.94"),
  },
  {
    id: "adas-events",
    question: "Were there any ADAS takeovers yesterday?",
    keywords: ["adas", "takeover", "takeovers", "disengage", "driver"],
    intent: "find_events + signal_before_event",
    family: "Events",
    slots: { event: "ADAS_DISENGAGE", window: "yesterday", before: "10 min" },
    answer: "There were {L1} driver takeovers yesterday. The first was at {L2}; average speed in the ten minutes before it was {L3}.",
    ledger: [
      { id: "L1", value: "2 events", tool: "find_events", query: "COUNT(ADAS_DISENGAGE) yesterday", hash: "e82c11" },
      { id: "L2", value: "14:32", tool: "find_events", query: "MIN(event_ts)", hash: "e82c11" },
      { id: "L3", value: "64 km/h", tool: "signal_before_event", query: "AVG(speed_kmh) 10 min pre-event", hash: "e82c11" },
    ],
    chart: { kind: "series", title: "Speed before first takeover", unit: "km/h", points: Array.from({ length: 20 }, (_, i) => ({ t: `${i - 20}m`, v: Math.round(58 + i * 0.4 + Math.sin(i / 2) * 5) })) },
    stages: baseStages("find_events", "find_events + signal_before_event", "speed 0.99 · event log receive-only"),
  },
  {
    id: "battery-health",
    question: "Is my battery health trending downward?",
    keywords: ["battery", "health", "trending", "degradation", "health"],
    intent: "battery_health_trend",
    family: "Battery",
    slots: { method: "theil_sen", window: "logged_sessions", output: "trend_only" },
    answer: "Energy per unit charge is trending {L1} across {L2} logged sessions. The estimated monthly slope is {L3}, with an uncertainty band of {L4}. This is a trend estimate, not a battery-health percentage or remaining-life prediction.",
    ledger: [
      { id: "L1", value: "stable", tool: "battery_health_trend", query: "Theil–Sen slope + p10/p90 gates", hash: "f7c510" },
      { id: "L2", value: "18 sessions", tool: "battery_health_trend", query: "COUNT(valid partial-charge sessions)", hash: "f7c510" },
      { id: "L3", value: "0.4 Wh per SoC point", tool: "battery_health_trend", query: "median_pairwise_slope × 30 days", hash: "f7c510" },
      { id: "L4", value: "−0.8 to +1.1 Wh", tool: "battery_health_trend", query: "p10, p90 pairwise slopes × 30 days", hash: "f7c510" },
    ],
    chart: { kind: "series", title: "Label-free energy-per-charge trend", unit: "Wh/SoC%", points: Array.from({ length: 18 }, (_, i) => ({ t: `S${i + 1}`, v: Math.round((74.8 + Math.sin(i / 2) * 0.8 + i * 0.02) * 10) / 10 })) },
    stages: baseStages("battery_health_trend", "Theil–Sen trend + uncertainty band", "label-free sessions · no SoH or RUL claim"),
  },
  {
    id: "mach-e-refusal",
    question: "Show energy consumption from the recorded Mach-E drives",
    keywords: ["mach", "energy", "consumption", "recorded", "drives"],
    intent: "signal_unavailable",
    family: "Limits",
    slots: { vehicle: "mach_e", signal: "energy_kwh_100km", reason: "pack_current_invalid" },
    refused: true,
    answer: "I can’t integrate energy for these recorded Mach-E drives: pack current stays at {L1}, the decoder’s minimum. I won’t invent a consumption figure.",
    ledger: [
      { id: "L1", value: "−750 A", tool: "signal_daily_mean", query: "opendbc pack current · constant DBC minimum", hash: "9a0e55" },
    ],
    stages: [
      { key: "router", label: "Intent router", ms: 4, detail: "signal_daily_mean · Mach-E recorded" },
      { key: "validate", label: "Validate", ms: 3, detail: "Pack current failed plausibility check" },
      { key: "tools", label: "SQLite tools", ms: 29, detail: "signal_unavailable · provenance retained" },
      { key: "speak", label: "Speak", ms: 610, detail: "Honest refusal · no number invented" },
    ],
  },
  {
    id: "refuse",
    question: "What's the weather tomorrow?",
    keywords: ["weather", "tomorrow", "rain", "news", "stock", "song"],
    intent: "out_of_scope",
    family: "Limits",
    slots: { reason: "no_vehicle_signal" },
    refused: true,
    answer:
      "I can only answer from this car's own logged data, and weather isn't a vehicle signal. Try asking about range, battery, trips or warnings.",
    ledger: [],
    stages: [
      { key: "router", label: "Intent router", ms: 3, detail: "out_of_scope · p=0.94" },
      { key: "validate", label: "Validate", ms: 1, detail: "Refuse · no matching signal" },
      { key: "speak", label: "Speak", ms: 640, detail: "Offline TTS · refusal" },
    ],
  },
];

export function resolveScenarioAnswer(scenario: Scenario): string {
  return scenario.answer.replace(/\{(L\d+)\}/g, (_, id: string) => {
    const entry = scenario.ledger.find((e) => e.id === id);
    if (!entry) throw new Error(`Ledger entry ${id} missing in ${scenario.id}`);
    return entry.value;
  });
}

export function matchScenario(q: string): Scenario {
  const clean = (t: string) => t.toLowerCase().replace(/[^a-z0-9 ]+/g, " ").replace(/\s+/g, " ").trim();
  const norm = clean(q);
  const exact = SCENARIOS.find((s) => clean(s.question) === norm);
  if (exact) return exact;
  const words = new Set(norm.split(" ").filter(Boolean));
  const refuse = SCENARIOS.find((s) => s.id === "refuse") as Scenario;
  if (words.has("health")) return SCENARIOS.find((s) => s.id === "battery-health") as Scenario;
  let best: Scenario | undefined;
  let bestScore = 0;
  let tie = false;
  for (const s of SCENARIOS) {
    const score = new Set(s.keywords.filter((k) => words.has(k))).size;
    if (score > bestScore) { best = s; bestScore = score; tie = false; }
    else if (score === bestScore && score > 0) tie = true;
  }
  if (!best || (tie && bestScore < 2)) return refuse;
  return best;
}

export type ProofTier = "measured" | "real capture";
/**
 * Verified shipped-system numbers. Every value traces to the committed Pi 5
 * rerun of Qwen3-0.6B-v4.1-Q4_0 (results/v4_prod/pi5_q4_v4_1_cert616_rerun.json)
 * and the live demo smoke (results/pi5/demo_v4_1_live_smoke.json). The earlier
 * unverified "F1 0.967 · 227 fault trials" claim and the MiniCPM5-era tiles were
 * removed: nothing here is hand-typed or from a non-shipped candidate.
 */
export const PROOF: { value: string; unit: string; label: string; tier: ProofTier; source: string }[] = [
  { value: "77.76", unit: "%", label: "exact answers · cert_616 479/616 · L3 4-layer stack", tier: "measured", source: "results/v4_prod/pi5_q4_v4_1_cert616_rerun.json · Qwen3-0.6B-v4.1-Q4_0 · Pi 5" },
  { value: "582.64", unit: "MiB", label: "llama-server cgroup memory peak · 2048 MiB cap · zero swap", tier: "measured", source: "pi5_q4_v4_1_cert616_rerun.json · VmHWM 934.61 MiB · cgroup MemoryMax=2G" },
  { value: "10.3", unit: "ms", label: "live fast-path answer · Beat 1 on the Pi 5 demo server", tier: "measured", source: "results/pi5/demo_v4_1_live_smoke.json · signal_daily_mean · L3 Fast-Path CPU" },
  { value: "82", unit: "bypasses", label: "fast-path bypasses on cert_616 (35 on blind_cert_200) · 0 wrong accepts", tier: "measured", source: "pi5_q4_v4_1_cert616_rerun.json · cert_616_pooled.L3 router_bypass_count=82 · router_wrong_count=0" },
  { value: "0", unit: "", label: "silent wrong · NHTSA OOD v2 0/160 · CAR-bench 0/75 at L3", tier: "measured", source: "pi5_q4_v4_1_cert616_rerun.json · by_split L3 silent_wrong_w" },
  { value: "83,331", unit: "", label: "SOME/IP headers agreed · 0/39 false alarms", tier: "real capture", source: "b1_someip_figshare_30970450.json · 20 MB prefix slices" },
  { value: "1.0", unit: "precision", label: "CAN IDS on DoS / fuzzing / replay / steering · timing-preserving masquerade recall 0% (disclosed)", tier: "real capture", source: "milestone6_can_mirgu_eval.json · 13.78 M moving-vehicle frames · masquerade recall 0.0" },
  { value: "25/25", unit: "", label: "batches recovered after SIGKILL", tier: "measured", source: "results/safety/storage_powercut_proof.txt · not a physical power cut" },
];

/**
 * cert_616 per-layer ladder, n=616 questions, Qwen3-0.6B-v4.1-Q4_0 on Pi 5
 * (pi5_q4_v4_1_cert616_rerun.json, cert_616_pooled). L3 = the shipped 4-layer
 * stack: router + typed tools + conformal gate + GBNF generation.
 */
export const CERT616: { layer: string; exactPct: number; silentWrong: number; claimSafePct: number }[] = [
  { layer: "L0 · raw GBNF generation", exactPct: 70.62, silentWrong: 74, claimSafePct: 87.99 },
  { layer: "L1 · + conformal gate", exactPct: 69.81, silentWrong: 70, claimSafePct: 88.64 },
  { layer: "L2 · + typed tools", exactPct: 76.3, silentWrong: 30, claimSafePct: 95.13 },
  { layer: "L3 · + calibrated router (shipped)", exactPct: 77.76, silentWrong: 29, claimSafePct: 95.29 },
];

export const LIMITS = [
  "Cortex-A53/A55 performance not yet measured; Pi 5 (A76) is an optimistic bound.",
  "Timing-preserving CAN masquerade attacks are not detected (0% recall).",
  "No human-microphone speech evaluation on the shipped v4.1 stack yet; Hinglish is typed input only.",
  "SQLite is plaintext unless SQLCipher or the LUKS store is enabled.",
  "Physical CAN listen-only and SD-card power cuts remain untested.",
];
