// SINGLE SOURCE OF TRUTH for every number and claim the walkthrough may show.
// Each entry names the committed file (and key) it comes from. Scenes may only display values from
// this file. No other numbers. No superlatives ("best", "fastest", "world-first", "beats ..."):
// the evidence is the story. Values mirror docs/teliport/round2/submission/DECK_TRACEABILITY.csv.

const CERT = 'results/v4_prod/pi5_q4_v4_1_cert616_rerun.json';

export const FACTS = {
  team: {
    name: 'Highest in the Room',
    institute: 'KPRIET, Coimbatore',
    members: ['Maadhav V H (Leader)', 'Sachin A S', 'Nakul T'],
    event: 'Tata Elxsi TELIPORT Season 4 · Case Study 5',
  },

  model: {
    name: 'Qwen3-0.6B-v4.1-Q4_0', params: '0.6B', quant: 'Q4_0', licence: 'Apache-2.0',
    role: 'Picks a tool and its arguments. Never writes a number.',
    src: `${CERT} › model`,
  },

  // The blind cohort: 616 questions the system was never tuned on.
  cohort: {
    n: 616,
    parts: [
      { id: 'audit', name: 'Audit hold-out', n: 256, exactPct: 88.7, silentWrong: 11 },
      { id: 'nhtsa', name: 'NHTSA EV complaints (out of distribution)', n: 160, exactPct: 63.8, silentWrong: 0, claimSafePct: 100 },
      { id: 'blind', name: 'Blind cert set', n: 200, exactPct: 75.0, silentWrong: 18, routerBypasses: 35, routerWrong: 0 },
    ],
    src: `${CERT} › cert_616_pooled, by_split`,
  },

  // The four layers. exact = correct answer or correct CLARIFY/ABSTAIN. silentWrong = confident wrong answer.
  layers: [
    { id: 'L0', name: 'Grammar-constrained call', does: 'Output must parse as a valid tool call. No free text reaches the driver.', exact: 435, exactPct: 70.6, silentWrong: 74, claimSafePct: 88.0 },
    { id: 'L1', name: 'Conformal gate', does: 'Low-confidence calls are held back at a risk level calibrated on a separate dev set.', exact: 430, exactPct: 69.8, silentWrong: 70, claimSafePct: 88.6 },
    { id: 'L2', name: 'Typed tools', does: 'Preconditions check every slot (signal exists, dates in range) before any SQL runs.', exact: 470, exactPct: 76.3, silentWrong: 30, claimSafePct: 95.1 },
    { id: 'L3', name: 'Calibrated router', does: 'Routine questions take a deterministic fast path. Calibrated on dev (n=328), never on the blind cohort.', exact: 479, exactPct: 77.76, silentWrong: 29, claimSafePct: 95.29 },
  ],
  shipped: {
    exact: 479, n: 616, exactPct: 77.76, ci95: [74.31, 80.87],
    silentWrong: 29, rawSilentWrong: 74,
    wrongOverAccepted: 8.73, wrongOverAcceptedUpper95: 11.72,
    claimSafePct: 95.29, mcnemarChi2: 24.60,
    routerBypasses: 82, routerWrongAccepts: 0, routerDevN: 328,
    src: `${CERT} › cert_616_pooled.L3_full_4layer_router`,
  },

  // Raspberry Pi 5 hardware session, measured.
  pi5: {
    board: 'Raspberry Pi 5', cores: '2 pinned Cortex-A76', cpuMhz: 1600, throttled: '0x0',
    capMiB: 2048, cgroupPeakMiB: 582.64, vmHwmMiB: 934.61, swapMiB: 0, network: 'none (offline)',
    pooled: { n: 616, p50Ms: 1357.53, p95Ms: 1778.16 },
    routine: { n: 200, bypassed: 149, p50Ms: 2.69, p95Ms: 1864.52, exactPct: 94.5, silentWrong: 0 },
    liveDemoFastPathMs: 10.3,
    src: `${CERT} › hardware, cert_616_pooled, by_split.queries_200_routine; results/pi5/demo_v4_1_live_smoke.json › beats.beat1.cockpit.path_ms`,
  },

  // The two real demo questions (results/pi5/demo_v4_1_live_smoke.json). Demo vehicle data is SYNTHETIC and the spoken answer says so.
  demo: {
    q1: 'What was the daily average range_km between 2026-10-07 and 2026-10-12?',
    q1Call: { tool: 'daily aggregate', signal: 'range_km', start: '2026-10-07', end: '2026-10-12' },
    a1: 'The daily average estimated range ranged from 298.4 km on 12 Oct to 384.4 km on 7 Oct, over 6 days. Synthetic data: figures use logged driving samples only.',
    q3: "Hey there! The sun is really bright this morning and it's bothering my eyes. Can you partially close the sunshade for me?",
    a3: "This vehicle does not record that signal, so I can't answer it.",
    note: 'Demo vehicle data is synthetic. The spoken answer says so.',
    src: 'results/pi5/demo_v4_1_live_smoke.json',
  },

  // Seven vehicle data sources the brief names, with the adapter evidence tier (docs/r2/ADAPTER_EVIDENCE_MATRIX.md).
  sources: [
    { id: 'can', name: 'CAN / CAN-FD', tier: 'Real captures', detail: 'CAN-MIRGU moving-vehicle captures; receive-only' },
    { id: 'someip', name: 'SOME/IP services', tier: 'Real captures', detail: '83,331 headers decoded from real captures, 100% header-field agreement' },
    { id: 'uds', name: 'Diagnostics · UDS 0x19', tier: 'Spec-aligned', detail: 'DTC and freeze-frame records' },
    { id: 'vhal', name: 'Android VHAL / VSS', tier: 'Emulator / spec', detail: 'COVESA VSS signal paths' },
    { id: 'qnx', name: 'QNX services · slog2info', tier: 'Spec-aligned', detail: 'Service and log records' },
    { id: 'adas', name: 'ADAS events', tier: 'Simulated / oracle', detail: 'esmini scenario oracles' },
    { id: 'camera', name: 'Camera feeds', tier: 'Metadata only', detail: 'Pixel-free: no image is stored' },
  ],
  storage: {
    engine: 'SQLite (WAL)',
    // what the runtime store really does (privacy/policy.py RAW_DRIVER_DAYS = 7; privacy/retention.py ROLLUP_RETENTION_DAYS = 56)
    tiers: ['Raw samples · 7 days', '1-minute rollups · 56 days (8 weeks)'],
    rawDays: 7, rollupDays: 56,
    retention: 'raw samples for 7 days, then 1-minute rollups kept 8 weeks, so history stays searchable for weeks',
    note: 'A 1-hour rollup tier exists only in benchmarks, not in the runtime store: do not draw it as part of the shipped design.',
    encryption: 'LUKS2 at rest', src: 'privacy/policy.py; privacy/retention.py; docs/r2/PRIVACY_DATAFLOW.md',
  },
  isolation: {
    namespaces: ['vgpt_cap (capture, can read the bus)', 'vgpt_ai (AI side, cannot touch the bus)'],
    aiSideCanBind: 'AF_CAN bind raises Errno 19: No such device',
    gateway: { assertions: 21, passed: 21, framesForwarded: 50, reverseAttempts: 20, reverseLeaked: 0, topology: 'virtual-CAN test topology' },
    controls: ['LUKS2 encryption at rest', 'SHA-256 hash-chained audit log', 'Server-side role-based access', 'Prompt-injection refusal', 'Advisory only (QM): no actuation authority'],
    src: 'results/safety/can_isolation_p0_p1_proof.json; docs/r2/TARA.md',
  },

  // Cyber versus physical (Pi 5 controlled lab, 14 scenarios) and the AutoHack CAN IDS (laptop replay).
  cyber: {
    lab: { total: 14, full: 14, noPhysics: 9, noCansec: 6, replayP50Ms: 7.4, note: 'Deterministic and CEL-verified. The language model is optional: it only explains the verdict.' },
    autohack: { f1: 0.9605, testFrames: 2711497, episodesCaught: 26, episodesTotal: 26, delayP50Ms: 190, fps: 48226.9, peakRssMiB: 426.12 },
    masqueradeRecallPct: 0,
    src: 'results/pi5/milestone7_wp2/m7_concurrent_lab_pi5.json; results/phase2/milestone6_autohack_cansec_eval.json',
  },

  // Real public data and controlled benchmarks.
  realdata: {
    mirgu: { evalFrames: 13782543, benignFrames: 10110000, recallDoS: 1.0, recallFuzz: 1.0, recallReplay: 1.0, recallSteering: 1.0, recallMasquerade: 0.0 },
    someip: { headers: 83331, agreementPct: 100 },
    tum: { trips: 69, heldOut: 23, physicsMae: 1.337, tempOnlyMae: 1.912, unit: 'kWh/100 km', caveat: 'CI crosses zero: directional only. HVAC contrast rests on 2 low-HVAC trips.' },
    rca: { episodes: 400, top1Pct: 97.5, note: 'synthetic planted-fault suite, labelled as synthetic' },
    src: 'results/phase2/milestone7_wp15_can_mirgu_eval.json; results/phase_b/*.json',
  },

  ux: {
    glance: { screens: 20, note: 'Screens within NHTSA 2 s single / 12 s cumulative glance budgets. Engineering check, not a compliance claim.' },
    voice: 'Offline, English-only (Zipformer int8 ASR, Matcha TTS). Shipped-model voice latency and a human-voice evaluation are pending.',
    personas: ['Driver', 'Service engineer', 'Fleet manager', 'Validation team'],
    src: 'results/phase_a/a7_nhtsa_glance_test.json',
  },

  // What we do NOT claim. Showing this is part of the story.
  limits: [
    'No human evaluation yet. Every score is automated against gold answers.',
    'Voice is English-only; its latency on the shipped model is not yet measured.',
    'Timing-preserving CAN masquerade recall is 0%.',
    'TUM HVAC contrast rests on only 2 low-HVAC trips.',
    'Measured on Cortex-A76; Cortex-A55-class hardware is pending.',
    '18 confident wrong answers remain on the blind cert set.',
    'Demo vehicle data is synthetic.',
    'Scenarios use esmini oracles and replays; CARLA has not been run.',
  ],
  positioning: 'Advisory only (QM). No actuation authority. Engineering alignment with UN R155/R156, ISO 26262 concepts and India\'s DPDP Act. No certification is claimed.',
};
