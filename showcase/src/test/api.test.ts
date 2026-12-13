import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  askLive,
  candidateBases,
  DIRECT_BASE,
  fetchHud,
  normalizeAsr,
  normalizeAsk,
  normalizeCard,
  normalizeHud,
  probeBackend,
  resetBackendCache,
  synthesizeWav,
  transcribeWav,
} from "@/lib/api";

/** The live Beat 1 response recorded in results/pi5/demo_v4_1_live_smoke.json. */
const beat1 = {
  question: "What was the daily average range_km between 2026-10-07 and 2026-10-12?",
  status: "ok",
  spoken:
    "The daily average estimated range ranged from 298.4 km on 12 Oct to 384.4 km on 7 Oct, over 6 days.",
  cockpit: {
    path_label: "L3 Fast-Path CPU",
    path_kind: "fast",
    path_ms: 10.3,
    safety_label: "GROUNDED ANSWER",
    safety_kind: "grounded",
    safety_reason: null,
  },
  timings: {
    model_ms: 10.2,
    query_ms: 1.3,
    total_ms: 10.3,
    card_ms: 5.5,
    ttft_ms: 9.6,
    call_ms: null,
    answer_ms: 0.2,
    router_ms: 1.2187,
  },
  http_wall_ms: 13.4,
  family: "signal_daily_mean",
  vehicle: "synthetic",
};

const beat3 = {
  status: "unsupported",
  spoken: "This vehicle does not record that signal, so I can't answer it.",
  cockpit: {
    path_label: "L0-L2 Local LLM",
    path_kind: "llm",
    path_ms: 851.7,
    safety_label: "ABSTAIN: SCOPE MISMATCH",
    safety_kind: "abstain",
    safety_reason: "SCOPE_MISMATCH",
  },
};

type FetchMock = (input: string | URL | Request, init?: RequestInit) => Promise<Response>;

function okJson(body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  });
}

function mockFetch(handler: FetchMock) {
  vi.stubGlobal("fetch", vi.fn(handler));
}

beforeEach(() => {
  resetBackendCache();
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

describe("normalizeAsk", () => {
  it("maps the recorded Beat 1 fast-path response", () => {
    const live = normalizeAsk(beat1, beat1.question);
    expect(live.cockpit.path_label).toBe("L3 Fast-Path CPU");
    expect(live.cockpit.path_ms).toBe(10.3);
    expect(live.cockpit.safety_label).toBe("GROUNDED ANSWER");
    expect(live.cockpit.safety_kind).toBe("grounded");
    expect(live.spoken).toContain("298.4 km");
    expect(live.timings["total_ms"]).toBe(10.3);
    expect(live.card).toBeNull();
  });

  it("maps the recorded Beat 3 abstain response", () => {
    const live = normalizeAsk(beat3, "sunshade");
    expect(live.cockpit.safety_kind).toBe("abstain");
    expect(live.cockpit.safety_reason).toBe("SCOPE_MISMATCH");
    expect(live.cockpit.path_ms).toBe(851.7);
  });

  it("fails closed on malformed payloads", () => {
    const live = normalizeAsk(null, "q");
    expect(live.spoken).toBe("");
    expect(live.cockpit.safety_label).toBe("UNVERIFIED");
  });
});

describe("normalizeCard", () => {
  it("accepts both object rows and legacy array rows", () => {
    expect(
      normalizeCard({
        title: "Evidence",
        rows: [{ k: "signal", v: "range_km" }, ["window", "2026-10-07..12"]],
      }),
    ).toEqual({
      title: "Evidence",
      rows: [
        { k: "signal", v: "range_km" },
        { k: "window", v: "2026-10-07..12" },
      ],
    });
    expect(normalizeCard(undefined)).toBeNull();
    expect(normalizeCard({ rows: "nope" })).toEqual({ title: undefined, rows: [] });
  });
});

describe("base resolution and probing", () => {
  it("always prefers same-origin first, then env, then direct", () => {
    vi.stubEnv("VITE_API_BASE", "http://192.168.29.39:8770/");
    expect(candidateBases()).toEqual(["", "http://192.168.29.39:8770", DIRECT_BASE]);
  });

  it("does not duplicate the direct base when env matches it", () => {
    vi.stubEnv("VITE_API_BASE", DIRECT_BASE);
    expect(candidateBases()).toEqual(["", DIRECT_BASE]);
  });

  it("falls through same-origin 404 to the direct base and caches it", async () => {
    mockFetch(async (input) => {
      const url = String(input);
      if (url.startsWith("/api/health")) throw new Response("nope", { status: 404 });
      if (url === `${DIRECT_BASE}/api/health`) return okJson({ model: true });
      throw new Error(`unexpected ${url}`);
    });
    expect(await probeBackend()).toBe(DIRECT_BASE);
    expect(await probeBackend()).toBe(DIRECT_BASE); // cached
  });

  it("returns null when every candidate is unreachable", async () => {
    mockFetch(async () => {
      throw new Response("down", { status: 503 });
    });
    expect(await probeBackend(50)).toBeNull();
  });
});

describe("askLive", () => {
  it("POSTs to /api/ask with the expected body and normalizes the answer", async () => {
    const bodies: unknown[] = [];
    mockFetch(async (input, init) => {
      const url = String(input);
      if (url.startsWith("/api/health")) return okJson({ model: true });
      if (url === "/api/ask") {
        bodies.push(JSON.parse(String(init?.body)));
        return okJson(beat1);
      }
      throw new Error(`unexpected ${url}`);
    });
    const live = await askLive(beat1.question, { persona: "jarvis" });
    expect(live.cockpit.path_ms).toBe(10.3);
    const body = bodies[0] as Record<string, unknown>;
    expect(body["question"]).toBe(beat1.question);
    expect(body["vehicle"]).toBe("synthetic");
    expect(body["role"]).toBe("driver");
    expect(body["persona"]).toBe("jarvis");
    expect(typeof body["session_id"]).toBe("string");
  });

  it("forwards voice mode and ASR confidence to the server gate", async () => {
    const bodies: unknown[] = [];
    mockFetch(async (input, init) => {
      const url = String(input);
      if (url.startsWith("/api/health")) return okJson({});
      if (url === "/api/ask") {
        bodies.push(JSON.parse(String(init?.body)));
        return okJson(beat3);
      }
      throw new Error(`unexpected ${url}`);
    });
    await askLive("sunshade", { inputMode: "voice", asrConfidence: 0.42 });
    const body = bodies[0] as Record<string, unknown>;
    expect(body["input_mode"]).toBe("voice");
    expect(body["asr_confidence"]).toBe(0.42);
  });

  it("throws when the backend is offline", async () => {
    mockFetch(async () => {
      throw new Response("down", { status: 503 });
    });
    await expect(askLive("q")).rejects.toThrow("backend offline");
  });
});

describe("hud / voice normalizers", () => {
  it("maps the recorded live HUD payload", () => {
    const hud = normalizeHud({
      ts: 1796634643.748,
      llama_rss_mib: 934.6,
      cgroup_mem_current_mib: 581.6,
      cgroup_mem_max_mib: 2048.0,
      cgroup_uncapped: false,
      cpu_mhz: 2400,
      throttled: "0x0",
      temp_c: 49.0,
      last_latency_ms: 228.8,
    });
    expect(hud.llama_rss_mib).toBe(934.6);
    expect(hud.cgroup_mem_max_mib).toBe(2048);
    expect(hud.cgroup_uncapped).toBe(false);
    expect(hud.throttled).toBe("0x0");
  });

  it("maps the ASR response contract", () => {
    const asr = normalizeAsr({
      text: "what is my range",
      raw_text: "What is my range?",
      asr_ms: 812.3,
      audio_s: 2.2,
      rtf: 0.369,
      asr_confidence: 0.88,
      asr_confidence_source: "ys_log_probs",
      asr_parseable: true,
    });
    expect(asr.text).toBe("what is my range");
    expect(asr.asr_confidence).toBe(0.88);
    expect(asr.asr_confidence_source).toBe("ys_log_probs");
  });
});

describe("voice endpoints", () => {
  it("sends raw WAV bytes to /api/asr with the audio content type", async () => {
    const calls: Array<{ url: string; init: RequestInit | undefined }> = [];
    mockFetch(async (input, init) => {
      const url = String(input);
      calls.push({ url, init });
      if (url.startsWith("/api/health")) return okJson({});
      if (url === "/api/asr") return okJson({ text: "hello" });
      throw new Error(`unexpected ${url}`);
    });
    const wav = new Uint8Array([82, 73, 70, 70]).buffer;
    const res = await transcribeWav(wav);
    expect(res.text).toBe("hello");
    const asrCall = calls.find((c) => c.url === "/api/asr");
    expect(asrCall?.init?.headers).toMatchObject({ "Content-Type": "audio/wav" });
    expect(asrCall?.init?.body).toBe(wav);
  });

  it("returns a WAV blob from /api/tts and surfaces HTTP errors", async () => {
    mockFetch(async (input) => {
      const url = String(input);
      if (url.startsWith("/api/health")) return okJson({});
      if (url === "/api/tts")
        return new Response("RIFF....".slice(0, 8), {
          status: 200,
          headers: { "Content-Type": "audio/wav" },
        });
      throw new Error(`unexpected ${url}`);
    });
    const { blob, ttfaMs } = await synthesizeWav("hello");
    expect(blob.type).toBe("audio/wav");
    expect(ttfaMs).toBeNull(); // no X-TTS-TTFA-Ms header on this mock

    mockFetch(async (input) => {
      const url = String(input);
      if (url.startsWith("/api/health")) return okJson({});
      if (url === "/api/tts") return new Response("{}", { status: 503 });
      throw new Error(`unexpected ${url}`);
    });
    await expect(synthesizeWav("hello")).rejects.toThrow("HTTP 503");
  });

  it("fetchHud throws when offline", async () => {
    mockFetch(async () => {
      throw new Response("down", { status: 503 });
    });
    await expect(fetchHud(50)).rejects.toThrow("backend offline");
  });
});
