/**
 * Live backend client for the VehicleGPT demo server (demo/server.py).
 *
 * The showcase is live-first: when `demo.server` is reachable it renders real
 * answers (`POST /api/ask`), real telemetry (`GET /api/hud`) and real on-device
 * voice (`POST /api/asr`, `POST /api/tts`). Every call can fail with an Error —
 * callers fall back to the labelled sample replay in scenarios.ts.
 *
 * Base URL resolution order (first healthy wins, cached for the session):
 *   1. same-origin `""` — works behind the Vite dev proxy (/api → 127.0.0.1:8770)
 *      and when demo.server serves the built showcase bundle itself;
 *   2. `VITE_API_BASE` if set (e.g. a LAN address of the Pi 5);
 *   3. direct `http://127.0.0.1:8770`.
 */

export type Persona = "clinical" | "jarvis";

export type LiveCockpit = {
  path_label: string;
  path_kind?: string | undefined;
  path_ms?: number | null;
  safety_label: string;
  safety_kind?: string | undefined;
  safety_reason?: string | null;
};

export type LiveCardRow = { k: string; v: string };
export type LiveCard = { title?: string | undefined; rows: LiveCardRow[] };

export type LiveTimings = Record<string, number | null>;

/** One source dataset entry of the CEL record (licence chip data). */
export type CelSourceDataset = {
  id: string | null;
  kind: string | null;
  name: string | null;
  licence: string | null;
  revision: string | null;
  sha256: string | null;
};

/** The Claim-Evidence Ledger record the server attaches with --cel (subset the drawer shows). */
export type CelRecord = {
  claim_id: string | null;
  vehicle_id: string | null;
  calculation_method: string | null;
  verification_status: string | null;
  sha256_digest: string | null;
  time_start: string | null;
  time_end: string | null;
  source_dataset: CelSourceDataset[];
  qsig_decision: string | null;
  qsig_reliability: number | null;
};

export type LiveAsk = {
  question: string;
  status: string;
  spoken: string;
  cockpit: LiveCockpit;
  timings: LiveTimings;
  card: LiveCard | null;
  family: string | null;
  vehicle: string | null;
  http_wall_ms: number | null;
  /** TTS first-audio ms (X-TTS-TTFA-Ms) when this answer was spoken via /api/tts. */
  tts_ttfa_ms?: number | null;
  /** CEL provenance (issue #17 B3): the claim's ledger record + typed-envelope facts. */
  cel: CelRecord | null;
  cel_passed: boolean | null;
  sql_template: string | null;
  row_count: number | null;
};

export type LiveHud = {
  ts: number | null;
  llama_rss_mib: number | null;
  cgroup_mem_current_mib: number | null;
  cgroup_mem_max_mib: number | null;
  cgroup_uncapped: boolean | null;
  cpu_mhz: number | null;
  throttled: string | null;
  temp_c: number | null;
  last_latency_ms: number | null;
};

export type AsrResult = {
  text: string;
  raw_text: string | null;
  asr_ms: number | null;
  audio_s: number | null;
  rtf: number | null;
  asr_confidence: number | null;
  asr_confidence_source: string | null;
  asr_parseable: boolean | null;
};

/** Read lazily so tests (and runtime config) can change it after import. */
const envBase = (): string => String(import.meta.env["VITE_API_BASE"] ?? "").replace(/\/+$/, "");
export const DIRECT_BASE = "http://127.0.0.1:8770";

let cachedBase: string | null = null;

export function candidateBases(): string[] {
  const out = [""];
  for (const base of [envBase(), DIRECT_BASE]) {
    if (base && !out.includes(base)) out.push(base);
  }
  return out;
}

/** Test hook: forget the cached healthy base so a fresh probe runs. */
export function resetBackendCache(): void {
  cachedBase = null;
}

function num(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function str(value: unknown, fallback: string): string {
  return typeof value === "string" ? value : fallback;
}

function obj(value: unknown): Record<string, unknown> {
  return value != null && typeof value === "object" ? (value as Record<string, unknown>) : {};
}

async function fetchJson(
  base: string,
  path: string,
  init?: RequestInit,
  timeoutMs = 2000,
): Promise<unknown> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(base + path, { ...init, signal: controller.signal });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}

/** Probe candidate bases with /api/health; cache and return the first healthy one. */
export async function probeBackend(timeoutMs = 1500): Promise<string | null> {
  if (typeof window === "undefined") return null;
  if (cachedBase !== null) return cachedBase;
  for (const base of candidateBases()) {
    try {
      await fetchJson(base, "/api/health", { method: "GET" }, timeoutMs);
      cachedBase = base;
      return base;
    } catch {
      /* try the next candidate */
    }
  }
  return null;
}

export function normalizeCard(raw: unknown): LiveCard | null {
  const card = obj(raw);
  if (Object.keys(card).length === 0 && !Array.isArray(card["rows"])) return null;
  const rawRows = Array.isArray(card["rows"]) ? card["rows"] : [];
  const rows: LiveCardRow[] = [];
  for (const row of rawRows) {
    if (Array.isArray(row) && row.length >= 2) {
      rows.push({ k: String(row[0]), v: String(row[1]) });
    } else {
      const entry = obj(row);
      if ("k" in entry && "v" in entry) rows.push({ k: String(entry["k"]), v: String(entry["v"]) });
    }
  }
  return { title: typeof card["title"] === "string" ? card["title"] : undefined, rows };
}

export function normalizeAsk(raw: unknown, question: string): LiveAsk {
  const r = obj(raw);
  const c = obj(r["cockpit"]);
  const rawTimings = obj(r["timings"]);
  const timings: LiveTimings = {};
  for (const [k, v] of Object.entries(rawTimings)) {
    timings[k] = num(v);
  }
  return {
    question: str(r["question"], question),
    status: str(r["status"], "ok"),
    spoken: str(r["spoken"], ""),
    cockpit: {
      path_label: str(c["path_label"], "Unknown path"),
      path_kind: typeof c["path_kind"] === "string" ? c["path_kind"] : undefined,
      path_ms: num(c["path_ms"]),
      safety_label: str(c["safety_label"], "UNVERIFIED"),
      safety_kind: typeof c["safety_kind"] === "string" ? c["safety_kind"] : undefined,
      safety_reason: c["safety_reason"] == null ? null : String(c["safety_reason"]),
    },
    timings,
    card: normalizeCard(r["card"]),
    family: r["family"] == null ? null : String(r["family"]),
    vehicle: r["vehicle"] == null ? null : String(r["vehicle"]),
    http_wall_ms: num(r["http_wall_ms"]),
    tts_ttfa_ms: num(r["tts_ttfa_ms"]),
    cel: normalizeCel(r["cel"]),
    cel_passed: (() => {
      const v = obj(r["cel_verification"]);
      return typeof v["passed"] === "boolean" ? v["passed"] : null;
    })(),
    sql_template: (() => {
      const e = obj(r["envelope"]);
      return e["sql_template"] == null ? null : String(e["sql_template"]);
    })(),
    row_count: num(obj(r["envelope"])["count"]),
  };
}

/** Parse the CEL record the server attaches (null when the server runs without --cel). */
export function normalizeCel(raw: unknown): CelRecord | null {
  const c = obj(raw);
  if (Object.keys(c).length === 0) return null;
  const interval = obj(c["time_interval"]);
  const sources = Array.isArray(c["source_dataset"]) ? c["source_dataset"] : [];
  return {
    claim_id: c["claim_id"] == null ? null : String(c["claim_id"]),
    vehicle_id: c["vehicle_id"] == null ? null : String(c["vehicle_id"]),
    calculation_method: c["calculation_method"] == null ? null : String(c["calculation_method"]),
    verification_status:
      c["verification_status"] == null ? null : String(c["verification_status"]),
    sha256_digest: c["sha256_digest"] == null ? null : String(c["sha256_digest"]),
    time_start: interval["start"] == null ? null : String(interval["start"]),
    time_end: interval["end"] == null ? null : String(interval["end"]),
    source_dataset: sources.map((d) => {
      const e = obj(d);
      return {
        id: e["id"] == null ? null : String(e["id"]),
        kind: e["kind"] == null ? null : String(e["kind"]),
        name: e["name"] == null ? null : String(e["name"]),
        licence: e["licence"] == null ? null : String(e["licence"]),
        revision: e["revision"] == null ? null : String(e["revision"]),
        sha256: e["sha256"] == null ? null : String(e["sha256"]),
      };
    }),
    qsig_decision: c["qsig_decision"] == null ? null : String(c["qsig_decision"]),
    qsig_reliability: num(c["qsig_reliability"]),
  };
}

export type AskOptions = {
  persona?: Persona;
  vehicle?: string;
  role?: string;
  sessionId?: string;
  /** "voice" routes through the server-side low-confidence ASR gate. */
  inputMode?: "voice" | "text";
  asrConfidence?: number | null;
  timeoutMs?: number;
};

function sessionId(): string {
  const c = globalThis.crypto;
  if (c && typeof c.randomUUID === "function") return c.randomUUID();
  return `showcase-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

/** POST /api/ask — a live grounded answer from the demo server. */
export async function askLive(question: string, opts: AskOptions = {}): Promise<LiveAsk> {
  const base = cachedBase ?? (await probeBackend());
  if (base === null) throw new Error("backend offline");
  const body: Record<string, unknown> = {
    question,
    vehicle: opts.vehicle ?? "synthetic",
    role: opts.role ?? "driver",
    session_id: opts.sessionId ?? sessionId(),
  };
  if (opts.persona) body["persona"] = opts.persona;
  if (opts.inputMode) body["input_mode"] = opts.inputMode;
  if (opts.asrConfidence != null) body["asr_confidence"] = opts.asrConfidence;
  const raw = await fetchJson(
    base,
    "/api/ask",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    opts.timeoutMs ?? 30_000,
  );
  return normalizeAsk(raw, question);
}

export function normalizeHud(raw: unknown): LiveHud {
  const r = obj(raw);
  return {
    ts: num(r["ts"]),
    llama_rss_mib: num(r["llama_rss_mib"]),
    cgroup_mem_current_mib: num(r["cgroup_mem_current_mib"]),
    cgroup_mem_max_mib: num(r["cgroup_mem_max_mib"]),
    cgroup_uncapped: typeof r["cgroup_uncapped"] === "boolean" ? r["cgroup_uncapped"] : null,
    cpu_mhz: num(r["cpu_mhz"]),
    throttled: typeof r["throttled"] === "string" ? r["throttled"] : null,
    temp_c: num(r["temp_c"]),
    last_latency_ms: num(r["last_latency_ms"]),
  };
}

/** GET /api/hud — live cgroup/RSS/throttle telemetry from the Pi 5 demo server. */
export async function fetchHud(timeoutMs = 3000): Promise<LiveHud> {
  const base = cachedBase ?? (await probeBackend());
  if (base === null) throw new Error("backend offline");
  return normalizeHud(await fetchJson(base, "/api/hud", { method: "GET" }, timeoutMs));
}

export function normalizeAsr(raw: unknown): AsrResult {
  const r = obj(raw);
  return {
    text: str(r["text"], ""),
    raw_text: typeof r["raw_text"] === "string" ? r["raw_text"] : null,
    asr_ms: num(r["asr_ms"]),
    audio_s: num(r["audio_s"]),
    rtf: num(r["rtf"]),
    asr_confidence: num(r["asr_confidence"]),
    asr_confidence_source:
      typeof r["asr_confidence_source"] === "string" ? r["asr_confidence_source"] : null,
    asr_parseable: typeof r["asr_parseable"] === "boolean" ? r["asr_parseable"] : null,
  };
}

/** POST /api/asr — on-device offline ASR (16-bit PCM WAV in, transcript out). */
export async function transcribeWav(wav: ArrayBuffer, timeoutMs = 30_000): Promise<AsrResult> {
  const base = cachedBase ?? (await probeBackend());
  if (base === null) throw new Error("backend offline");
  return normalizeAsr(
    await fetchJson(
      base,
      "/api/asr",
      { method: "POST", headers: { "Content-Type": "audio/wav" }, body: wav },
      timeoutMs,
    ),
  );
}

/** POST /api/tts — on-device offline TTS; returns a WAV blob. */
export async function synthesizeWav(
  text: string,
  timeoutMs = 30_000,
): Promise<{ blob: Blob; ttfaMs: number | null }> {
  const base = cachedBase ?? (await probeBackend());
  if (base === null) throw new Error("backend offline");
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(base + "/api/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
      signal: controller.signal,
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const header = res.headers.get("X-TTS-TTFA-Ms");
    const ttfaMs = header != null && header.trim() !== "" ? Number(header) : null;
    return { blob: await res.blob(), ttfaMs: ttfaMs != null && Number.isFinite(ttfaMs) ? ttfaMs : null };
  } finally {
    clearTimeout(timer);
  }
}

/** POST /api/eavr/diagnose — run a committed EAVR scene (issue #17 B3 reveal beat). */
export type EavrSceneRun = {
  scene_id: string;
  spoken: string;
  top_hypothesis: string | null;
  ambiguous: boolean | null;
  revealable_signals: string[];
  revealed_signals: string[];
  wall_ms: number | null;
  cel_passed: boolean | null;
};

export async function eavrScene(
  sceneId: string,
  revealSignals?: string[],
  timeoutMs = 30_000,
): Promise<EavrSceneRun> {
  const base = cachedBase ?? (await probeBackend());
  if (base === null) throw new Error("backend offline");
  const body: Record<string, unknown> = { scene_id: sceneId };
  if (revealSignals && revealSignals.length > 0) body["reveal_signals"] = revealSignals;
  const raw = await fetchJson(
    base,
    "/api/eavr/diagnose",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    timeoutMs,
  );
  const r = obj(raw);
  const scene = obj(r["scene"]);
  const diag = obj(r["diagnosis"]);
  const ver = obj(r["cel_verification"]);
  return {
    scene_id: scene["scene_id"] == null ? sceneId : String(scene["scene_id"]),
    spoken: str(r["spoken"], ""),
    top_hypothesis:
      diag["top_hypothesis"] == null ? null : String(diag["top_hypothesis"]),
    ambiguous: typeof diag["ambiguous"] === "boolean" ? diag["ambiguous"] : null,
    revealable_signals: Array.isArray(scene["revealable_signals"])
      ? scene["revealable_signals"].map(String)
      : [],
    revealed_signals: Array.isArray(r["revealed_signals"]) ? r["revealed_signals"].map(String) : [],
    wall_ms: num(r["wall_ms"]),
    cel_passed: typeof ver["passed"] === "boolean" ? ver["passed"] : null,
  };
}

/** The live telemetry snapshot from /api/stream (demo.server LiveTelemetryStream). */
export type LiveSnapshot = {
  mode: string | null;
  speed_kmh: number | null;
  soc_pct: number | null;
  battery_temp_c: number | null;
  alarm: boolean | null;
  ts: number | null;
};

export function normalizeSnapshot(raw: unknown): LiveSnapshot {
  const r = obj(raw);
  return {
    mode: r["mode"] == null ? null : String(r["mode"]),
    speed_kmh: num(r["speed_kmh"]),
    soc_pct: num(r["soc_pct"]),
    battery_temp_c: num(r["battery_temp_c"]),
    alarm: typeof r["alarm"] === "boolean" ? r["alarm"] : null,
    ts: num(r["ts"]),
  };
}

/** GET /api/stream (SSE, 1 Hz) — live vehicle telemetry for the 3D thermal overlay (issue #17 B5).
 *  Returns a closer; onDown fires once if the stream errors (backend without --live). */
export function openLiveStream(
  onSnapshot: (s: LiveSnapshot) => void,
  onDown?: () => void,
): () => void {
  let closed = false;
  let es: EventSource | null = null;
  void (async () => {
    const base = cachedBase ?? (await probeBackend());
    if (base === null || closed) {
      onDown?.();
      return;
    }
    es = new EventSource(base + "/api/stream");
    es.onmessage = (ev) => {
      try {
        onSnapshot(normalizeSnapshot(JSON.parse(ev.data)));
      } catch {
        /* skip a malformed frame */
      }
    };
    es.onerror = () => {
      if (!closed) onDown?.();
    };
  })();
  return () => {
    closed = true;
    es?.close();
  };
}

/** POST /api/fault — trigger/reset the live thermal fault (CSRF token from /api/health). */
export async function triggerFault(
  action: "overheat_ramp" | "reset",
  timeoutMs = 10_000,
): Promise<LiveSnapshot> {
  const base = cachedBase ?? (await probeBackend());
  if (base === null) throw new Error("backend offline");
  const health = await fetchJson(base, "/api/health", { method: "GET" }, timeoutMs);
  const token = obj(health)["csrf_token"];
  const raw = await fetchJson(
    base,
    "/api/fault",
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(typeof token === "string" && token ? { "X-VehicleGPT-CSRF": token } : {}),
      },
      body: JSON.stringify({ action }),
    },
    timeoutMs,
  );
  return normalizeSnapshot(raw);
}
