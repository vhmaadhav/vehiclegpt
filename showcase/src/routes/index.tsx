import { createFileRoute, Link } from "@tanstack/react-router";
import { useCallback, useEffect, useRef, useState } from "react";
import { AnswerPanel } from "@/components/cluster/AnswerPanel";
import { ChassisScene } from "@/components/cluster/ChassisScene";
import { LiveAnswer } from "@/components/cluster/LiveAnswer";
import { HudStrip } from "@/components/cluster/HudTelemetry";
import { ChargeRing } from "@/components/cabin/ChargeRing";
import { StatTile } from "@/components/cabin/StatTile";
import { ModeSegment } from "@/components/cabin/ModeSegment";
import {
  askLive,
  openLiveStream,
  probeBackend,
  synthesizeWav,
  transcribeWav,
  triggerFault,
  type LiveAsk,
  type LiveSnapshot,
  type Persona,
} from "@/lib/api";
import { blobToWav } from "@/lib/wav";
import { SCENARIOS, matchScenario, resolveScenarioAnswer, type Scenario } from "@/lib/scenarios";
import { evidenceUnlocked, type CabinMode } from "@/lib/cabin";
import {
  CHASSIS_SYSTEMS,
  getChassisSystem,
  type ChassisMode,
  type ChassisSystemId,
} from "@/lib/chassis";
import { useTheme } from "@/lib/theme";

export const Route = createFileRoute("/")({
  ssr: false,
  head: () => ({
    meta: [
      { title: "VehicleGPT · Ask your EV" },
      {
        name: "description",
        content:
          "A calm EV cabin interface: ask your car about range, charging, battery health and trips, offline, with every figure traced to evidence.",
      },
      { property: "og:title", content: "VehicleGPT · Ask your EV" },
      {
        property: "og:description",
        content:
          "An offline assistant for electric vehicles. Every number in every answer is traced back to logged data.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Cabin,
});

const noop = () => undefined;
type OrbState = "idle" | "listening" | "thinking" | "speaking";
const FILTERS = ["Featured", "Battery", "Trips", "Events", "Limits"] as const;
const FEATURED = ["range-drop", "battery-warn", "trip", "mach-e-refusal"];
type Rec = {
  lang: string;
  interimResults: boolean;
  onresult: (e: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void;
  onend: () => void;
  start: () => void;
  stop: () => void;
};

function Cabin() {
  const [q, setQ] = useState("");
  const [scenario, setScenario] = useState<Scenario | null>(null);
  const [live, setLive] = useState<LiveAsk | null>(null);
  const [liveError, setLiveError] = useState<string | null>(null);
  const [backendLive, setBackendLive] = useState(false);
  const [liveTemp, setLiveTemp] = useState<LiveSnapshot | null>(null);
  const [persona, setPersona] = useState<Persona>("clinical");
  const [stage, setStage] = useState(0);
  const [orb, setOrb] = useState<OrbState>("idle");
  const timers = useRef<ReturnType<typeof setTimeout>[]>([]);
  const rec = useRef<Rec | null>(null);
  const mediaRecorder = useRef<MediaRecorder | null>(null);
  const liveAudio = useRef<HTMLAudioElement | null>(null);
  const [mode, setMode] = useState<ChassisMode>("systems");
  const [selected, setSelected] = useState<ChassisSystemId>("battery");
  const [cabinMode, setCabinMode] = useState<CabinMode>("parked");
  const [familyFilter, setFamilyFilter] = useState<(typeof FILTERS)[number]>("Featured");
  const [chime, setChime] = useState(false);

  const reqId = useRef(0);
  const answerRef = useRef<HTMLDivElement | null>(null);
  const [voiceNote, setVoiceNote] = useState<string | null>(null);

  /** One authoritative stop: timers, recognition, recording, speech and stale callbacks. */
  function cancelAll() {
    reqId.current += 1;
    timers.current.forEach(clearTimeout);
    timers.current = [];
    const r = rec.current;
    rec.current = null;
    if (r) {
      r.onend = () => undefined;
      try {
        r.stop();
      } catch {
        /* already stopped */
      }
    }
    const mr = mediaRecorder.current;
    mediaRecorder.current = null;
    if (mr && mr.state !== "inactive") {
      mr.onstop = () => undefined;
      try {
        mr.stop();
      } catch {
        /* already stopped */
      }
    }
    if (liveAudio.current) {
      try {
        liveAudio.current.pause();
      } catch {
        /* already stopped */
      }
      liveAudio.current = null;
    }
    window.speechSynthesis?.cancel();
  }

  useEffect(() => () => cancelAll(), []);

  /** Live-first: probe the demo server on load, when the tab regains focus, and
   *  retry every 10 s while it is offline so a late-started demo.server is
   *  picked up without a page reload. */
  useEffect(() => {
    let cancelled = false;
    let retry: ReturnType<typeof setInterval> | null = null;
    const probe = async () => {
      const base = await probeBackend();
      if (cancelled) return;
      const live = base !== null;
      setBackendLive(live);
      if (live && retry) {
        clearInterval(retry);
        retry = null;
      } else if (!live && !retry) {
        retry = setInterval(() => void probe(), 10_000);
      }
    };
    void probe();
    const onfocus = () => void probe();
    window.addEventListener("focus", onfocus);
    return () => {
      cancelled = true;
      if (retry) clearInterval(retry);
      window.removeEventListener("focus", onfocus);
    };
  }, []);

  const onHudError = useCallback(() => setBackendLive(false), []);

  /** Live 3D thermal overlay (issue #17 B5): /api/stream at 1 Hz drives the battery-pack
   *  tint; /api/fault overheat_ramp ramps it through the real co-pilot alarm. */
  useEffect(() => {
    if (!backendLive) {
      setLiveTemp(null);
      return;
    }
    const close = openLiveStream(
      (snap) => setLiveTemp(snap),
      () => setLiveTemp(null),
    );
    return close;
  }, [backendLive]);

  async function fireOverheatRamp(action: "overheat_ramp" | "reset") {
    try {
      const snap = await triggerFault(action);
      setLiveTemp(snap);
    } catch {
      setVoiceNote("Live fault stream unavailable on this backend (needs demo.server --live).");
    }
  }

  function speakBrowser(spoken: string, my: number) {
    if ("speechSynthesis" in window) {
      const u = new SpeechSynthesisUtterance(spoken);
      u.rate = 1.02;
      u.onend = () => {
        if (my === reqId.current) setOrb("idle");
      };
      u.onerror = u.onend;
      window.speechSynthesis.speak(u);
    } else {
      timers.current.push(setTimeout(() => setOrb("idle"), 3000));
    }
  }

  /** Prefer the server's offline TTS (/api/tts, real voice) over the browser's.
   *  Returns the measured TTS first-audio ms (X-TTS-TTFA-Ms) for the flame bar. */
  async function speakLiveFirst(spoken: string, my: number): Promise<number | null> {
    if (backendLive) {
      try {
        const { blob, ttfaMs } = await synthesizeWav(spoken);
        if (my !== reqId.current) return null;
        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);
        liveAudio.current = audio;
        const finish = () => {
          URL.revokeObjectURL(url);
          liveAudio.current = null;
          if (my === reqId.current) setOrb("idle");
        };
        audio.onended = finish;
        audio.onerror = finish;
        try {
          await audio.play();
          return ttfaMs;
        } catch {
          URL.revokeObjectURL(url);
          liveAudio.current = null;
        }
        return ttfaMs;
      } catch {
        /* backend TTS unavailable — browser voice below */
      }
    }
    speakBrowser(spoken, my);
    return null;
  }

  /** Labelled sample replay, used when the live backend is unreachable. */
  function replayOffline(text: string, my: number) {
    const s = matchScenario(text);
    setScenario(s);
    setStage(0);
    setOrb("thinking");
    let t = 0;
    s.stages.forEach((st, i) => {
      t += Math.min(700, 180 + st.ms * 0.4);
      timers.current.push(setTimeout(() => setStage(i + 1), t));
    });
    timers.current.push(
      setTimeout(() => {
        if (my !== reqId.current) return;
        setOrb("speaking");
        speakBrowser(resolveScenarioAnswer(s), my);
      }, t + 150),
    );
  }

  function ask(
    text: string,
    opts: { viaVoice?: boolean; asrConfidence?: number | null; asrMs?: number | null } = {},
  ) {
    if (!text.trim()) return;
    cancelAll();
    const my = reqId.current;
    timers.current.push(
      setTimeout(
        () => answerRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" }),
        120,
      ),
    );
    setQ(text);
    setLive(null);
    setLiveError(null);
    setOrb("thinking");
    if (backendLive) {
      setScenario(null);
      askLive(text, {
        persona,
        timeoutMs: 20_000,
        ...(opts.viaVoice
          ? { inputMode: "voice" as const, asrConfidence: opts.asrConfidence ?? null }
          : {}),
      })
        .then((res) => {
          if (my !== reqId.current) return;
          const withAsr: LiveAsk =
            opts.asrMs != null && opts.asrMs > 0
              ? { ...res, timings: { ...res.timings, asr_ms: opts.asrMs } }
              : res;
          setLive(withAsr);
          setOrb("speaking");
          void speakLiveFirst(res.spoken, my).then((ttfaMs) => {
            if (my !== reqId.current || ttfaMs == null) return;
            setLive((cur) => (cur ? { ...cur, tts_ttfa_ms: ttfaMs } : cur));
          });
        })
        .catch(() => {
          if (my !== reqId.current) return;
          setBackendLive(false);
          setLiveError("Live backend unreachable — showing the labelled sample replay.");
          replayOffline(text, my);
        });
    } else {
      replayOffline(text, my);
    }
  }

  /** Record with MediaRecorder and transcribe on-device via POST /api/asr. */
  async function startLiveRecording() {
    setOrb("listening");
    const my = reqId.current;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const chunks: Blob[] = [];
      const mr = new MediaRecorder(stream);
      mediaRecorder.current = mr;
      mr.ondataavailable = (e) => {
        if (e.data.size > 0) chunks.push(e.data);
      };
      mr.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        if (my !== reqId.current) return;
        setOrb("thinking");
        try {
          const { wav } = await blobToWav(new Blob(chunks, { type: mr.mimeType }));
          const res = await transcribeWav(wav);
          if (my !== reqId.current) return;
          if (!res.text.trim()) {
            setVoiceNote("Couldn't hear that. Try again or type your question.");
            setOrb("idle");
            return;
          }
          setQ(res.text);
          ask(res.text, { viaVoice: true, asrConfidence: res.asr_confidence, asrMs: res.asr_ms });
        } catch {
          if (my !== reqId.current) return;
          setVoiceNote("On-device ASR failed. Try again or type your question.");
          setOrb("idle");
        }
      };
      mr.start();
    } catch {
      setOrb("idle");
      setVoiceNote("Microphone unavailable. Type your question instead.");
    }
  }

  function onOrb() {
    if (orb === "listening") {
      rec.current?.stop();
      const mr = mediaRecorder.current;
      if (mr && mr.state === "recording") {
        try {
          mr.stop();
        } catch {
          /* already stopped */
        }
      }
      return;
    }
    if (orb !== "idle") {
      cancelAll();
      setStage(scenario ? scenario.stages.length : 0);
      setOrb("idle");
      return;
    }
    setVoiceNote(null);
    if (
      backendLive &&
      typeof window.MediaRecorder !== "undefined" &&
      typeof navigator.mediaDevices?.getUserMedia === "function"
    ) {
      void startLiveRecording();
      return;
    }
    const w = window as unknown as Record<string, (new () => Rec) | undefined>;
    const SR = w["SpeechRecognition"] ?? w["webkitSpeechRecognition"];
    if (!SR) {
      setVoiceNote(
        "Voice input isn’t available in this browser. Type a question or pick one below.",
      );
      return;
    }
    const r = new SR();
    r.lang = "en-IN";
    r.interimResults = false;
    let heard = "";
    r.onresult = (e) => {
      heard = e.results[0]?.[0]?.transcript ?? "";
      setQ(heard);
    };
    r.onend = () => {
      rec.current = null;
      if (heard) ask(heard);
      else setOrb("idle");
    };
    (r as Rec & { onerror?: () => void }).onerror = () => {
      setVoiceNote("Couldn’t hear that. Try again or type your question.");
    };
    rec.current = r;
    setOrb("listening");
    try {
      r.start();
    } catch {
      rec.current = null;
      setOrb("idle");
      setVoiceNote("Voice input couldn’t start. Type your question instead.");
    }
  }

  function safetyChime() {
    cancelAll();
    if (scenario) setStage(scenario.stages.length);
    setOrb("idle");
    setChime(true);
    timers.current.push(setTimeout(() => setChime(false), 1800));
  }

  useEffect(() => {
    cancelAll();
    setStage((st) => (scenario ? scenario.stages.length : st));
    setOrb("idle");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cabinMode]);

  const done = scenario ? stage >= scenario.stages.length : false;
  const [theme] = useTheme();
  const sys = getChassisSystem(selected);
  const warnFired = scenario?.id === "battery-warn" && done;
  const [charge, setCharge] = useState(0);
  useEffect(() => {
    const t = setTimeout(() => setCharge(71), 250);
    return () => clearTimeout(t);
  }, []);
  const hour = new Date().getHours();
  const greeting = hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening";
  const status =
    orb === "listening"
      ? "Listening…"
      : live
        ? `${live.cockpit.safety_label}${live.cockpit.path_ms != null ? ` · ${live.cockpit.path_ms.toFixed(1)} ms` : ""}`
        : scenario && !done
          ? `${scenario.stages[stage]?.label ?? "Verifying"} · step ${stage + 1} of ${scenario.stages.length}`
          : scenario
            ? scenario.refused
              ? "Outside what your car knows"
              : `Verified against ${scenario.ledger.length} logged figures`
            : backendLive
              ? "Live demo.server connected · answers come from the real stack"
              : "Sample replay · live backend offline";
  const tiles = CHASSIS_SYSTEMS.filter((x) => x.id !== "suspension");
  const visibleScenarios =
    familyFilter === "Featured"
      ? SCENARIOS.filter((item) => FEATURED.includes(item.id))
      : SCENARIOS.filter((item) => item.family === familyFilter);

  return (
    <main className="mx-auto max-w-[1440px] px-4 pb-20 pt-2 sm:px-8">
      <h1 className="sr-only">VehicleGPT, ask your electric car</h1>

      <section className="grid gap-4 lg:grid-cols-[minmax(0,1.55fr)_minmax(0,1fr)]">
        {/* Vehicle */}
        <div className="cabin-enter relative min-h-[500px] overflow-hidden rounded-[2rem] bg-card shadow-lift sm:min-h-[580px]">
          <div className="cabin-studio absolute inset-0" />
          <div className="absolute inset-0">
            <ChassisScene
              key={theme}
              selected={selected}
              onSelect={setSelected}
              mode={mode}
              onReady={noop}
              batteryTempC={liveTemp?.battery_temp_c ?? null}
              alarm={liveTemp?.alarm ?? false}
            />
          </div>
          <div className="pointer-events-none absolute inset-x-0 bottom-0 h-44 bg-gradient-to-t from-card via-card/80 to-transparent" />
          <div className="pointer-events-none absolute left-6 top-6 flex items-center gap-5 sm:left-8 sm:top-8">
            <div className="relative grid place-items-center">
              <ChargeRing value={charge} size={112} warn={warnFired} />
              <div className="absolute text-center">
                <div className="tnum text-3xl font-light tracking-[-0.04em]">
                  {charge}
                  <span className="text-base text-muted-foreground">%</span>
                </div>
              </div>
            </div>
            <div>
              <div className="tnum text-5xl font-light tracking-[-0.05em] sm:text-6xl">
                286<span className="ml-1 text-xl text-muted-foreground">km</span>
              </div>
              <div className="mt-1 text-sm text-muted-foreground">
                Estimated range · 18 °C outside
              </div>
            </div>
          </div>
          <div className="pointer-events-none absolute right-6 top-7 hidden text-right sm:block sm:right-8">
            <div className="flex items-center justify-end gap-2 text-xs font-medium">
              <span className="size-1.5 rounded-full bg-volt-ink" />
              Ready to drive
            </div>
            <div className="mt-1 text-xs text-muted-foreground">Concept cabin · sample figures</div>
          </div>
          <div className="absolute inset-x-0 bottom-0 z-20 flex flex-col items-start gap-3 p-6 sm:flex-row sm:items-end sm:justify-between sm:p-8">
            <div key={sys.id} className="pointer-events-none min-w-0 max-w-sm animate-fade-up">
              <div className="flex items-center gap-2 text-sm text-muted-foreground">
                <span
                  className={`size-1.5 rounded-full ${sys.warning ? "bg-ember" : "bg-volt-ink"}`}
                />
                {sys.status}
              </div>
              <div className="mt-1 text-xl font-medium tracking-[-0.02em]">{sys.name}</div>
              <div className="mt-0.5 truncate text-sm text-muted-foreground">{sys.detail}</div>
            </div>
            <div className="pointer-events-auto flex flex-col items-end gap-2">
              <ModeSegment
                label="Vehicle view"
                value={mode}
                onChange={setMode}
                options={[
                  { id: "systems", label: "Exterior" },
                  { id: "thermal", label: "Thermal" },
                  { id: "xray", label: "X-ray" },
                ]}
              />
              {backendLive && liveTemp?.battery_temp_c != null && (
                <div className="flex items-center gap-2 rounded-full bg-card/80 px-2.5 py-1 font-mono text-[9px] tabular-nums text-muted-foreground backdrop-blur">
                  <span className={liveTemp.alarm ? "text-ember" : "text-cyan"}>
                    pack {liveTemp.battery_temp_c.toFixed(1)} °C
                  </span>
                  <button
                    type="button"
                    className="rounded-full bg-muted px-2 py-0.5 text-foreground/80 disabled:opacity-50"
                    onClick={() => void fireOverheatRamp("overheat_ramp")}
                  >
                    ramp fault
                  </button>
                  <button
                    type="button"
                    className="rounded-full bg-muted px-2 py-0.5 text-foreground/80 disabled:opacity-50"
                    onClick={() => void fireOverheatRamp("reset")}
                  >
                    reset
                  </button>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Ask */}
        <div className="cabin-enter-delay flex min-w-0 flex-col rounded-[2rem] bg-card p-6 shadow-soft sm:p-8">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <ModeSegment
              label="Cabin mode"
              value={cabinMode}
              onChange={setCabinMode}
              options={[
                { id: "driving", label: "Driving" },
                { id: "parked", label: "Parked" },
              ]}
            />
            <Link
              to="/planner"
              className="text-sm font-medium text-muted-foreground underline-offset-4 transition-colors hover:text-foreground hover:underline"
            >
              Plan a trip →
            </Link>
          </div>
          <div className="mt-6 flex items-center gap-2 text-sm text-muted-foreground">
            <span
              className={`rounded-full px-2 py-0.5 font-mono text-[9px] tracking-[0.04em] ${backendLive ? "bg-volt-ink/10 text-volt-ink" : "bg-muted text-muted-foreground"}`}
            >
              {backendLive ? "LIVE · demo.server" : "SAMPLE REPLAY · backend offline"}
            </span>
            <span className="size-1.5 rounded-full bg-volt-ink" />
            {greeting}
          </div>
          <h2 className="mt-2 text-4xl font-light leading-[1.05] tracking-[-0.04em] sm:text-5xl">
            What would you like
            <br />
            to know about your car?
          </h2>
          <p className="mt-4 max-w-md text-sm leading-relaxed text-muted-foreground">
            Code computes every figure, so the language model never writes a number. Questions
            outside the car’s data are refused, not guessed.
          </p>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              ask(q);
            }}
            className="mt-8 flex items-center gap-2 rounded-full bg-muted p-1.5 pl-5 ring-ring focus-within:ring-2"
          >
            <input
              value={q}
              onChange={(e) => setQ(e.target.value)}
              placeholder="Ask about range, charging, battery…"
              aria-label="Ask the vehicle a question"
              className="h-10 min-w-0 flex-1 bg-transparent text-base outline-hidden placeholder:text-muted-foreground"
            />
            <button
              type="submit"
              className="h-10 shrink-0 rounded-full bg-foreground px-5 text-sm font-medium text-background transition-all hover:opacity-85 active:scale-95"
            >
              Ask
            </button>
          </form>

          <div
            className="mt-3 flex flex-wrap items-center gap-2"
            role="radiogroup"
            aria-label="Co-pilot voice"
          >
            <span className="font-mono text-[9px] tracking-[0.04em] text-muted-foreground">
              CO-PILOT VOICE
            </span>
            {(["clinical", "jarvis"] as const).map((p) => (
              <button
                key={p}
                role="radio"
                aria-checked={persona === p}
                onClick={() => setPersona(p)}
                className={`rounded-full px-3 py-1 text-xs capitalize transition-colors ${persona === p ? "bg-foreground text-background" : "bg-muted text-muted-foreground hover:text-foreground"}`}
              >
                {p === "clinical" ? "Clinical" : "Jarvis"}
              </button>
            ))}
          </div>

          {backendLive && <HudStrip onError={onHudError} />}
          {liveError && (
            <div
              role="status"
              className="mt-3 rounded-2xl bg-ember/10 px-4 py-2 text-xs text-ember animate-fade-up"
            >
              {liveError}
            </div>
          )}

          <div className="mt-5 flex flex-wrap gap-1.5" aria-label="Question categories">
            {FILTERS.map((filter) => (
              <button
                key={filter}
                onClick={() => setFamilyFilter(filter)}
                aria-pressed={familyFilter === filter}
                className={`rounded-full px-3 py-1 text-xs transition-colors ${familyFilter === filter ? "bg-foreground text-background" : "bg-muted text-muted-foreground hover:text-foreground"}`}
              >
                {filter}
              </button>
            ))}
          </div>
          <ul
            key={familyFilter}
            className="mt-3 divide-y divide-border animate-fade-up"
            aria-label="Suggested questions"
          >
            {visibleScenarios.map((x) => (
              <li key={x.id}>
                <button
                  onClick={() => ask(x.question)}
                  className="group flex w-full items-center justify-between gap-3 py-3.5 text-left"
                >
                  <span
                    className={`min-w-0 truncate transition-colors ${scenario?.id === x.id ? "text-foreground" : "text-muted-foreground group-hover:text-foreground"}`}
                  >
                    {x.question}
                  </span>
                  <span className="shrink-0 text-muted-foreground transition-transform group-hover:translate-x-1">
                    →
                  </span>
                </button>
              </li>
            ))}
          </ul>

          <div className="mt-auto flex items-center gap-4 pt-8">
            <button
              onClick={onOrb}
              aria-label={
                orb === "listening"
                  ? "Stop listening"
                  : orb === "idle"
                    ? "Talk to your car"
                    : "Stop"
              }
              className={`relative grid size-16 shrink-0 place-items-center rounded-full outline-hidden ring-ring transition-all duration-300 hover:scale-105 focus-visible:ring-2 active:scale-95 ${orb === "idle" ? "bg-volt text-accent-foreground shadow-[0_10px_30px_-12px_var(--volt-ink)]" : "bg-foreground text-background"}`}
            >
              {orb !== "idle" && (
                <span className="absolute inset-0 animate-ping rounded-full bg-volt/40" />
              )}
              <svg
                viewBox="0 0 24 24"
                className="relative size-6"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.6"
                aria-hidden="true"
              >
                <rect x="9" y="3" width="6" height="12" rx="3" />
                <path d="M5 11a7 7 0 0 0 14 0M12 18v3" strokeLinecap="round" />
              </svg>
            </button>
            <div className="min-w-0 flex-1" aria-live="polite">
              <div className="text-sm font-medium">
                {orb === "idle"
                  ? "Tap to talk"
                  : orb === "listening"
                    ? "Listening"
                    : orb === "thinking"
                      ? "Checking your car's data"
                      : "Speaking"}
              </div>
              <div className="truncate text-sm text-muted-foreground">{voiceNote ?? status}</div>
            </div>
            {cabinMode === "driving" && (
              <button
                onClick={safetyChime}
                className="shrink-0 rounded-full border border-ember px-4 py-2 text-xs font-medium text-ember transition-colors hover:bg-ember hover:text-primary-foreground"
              >
                Chime
              </button>
            )}
          </div>
          {chime && (
            <div
              role="status"
              className="mt-3 rounded-2xl bg-ember/10 px-4 py-2 text-xs text-ember animate-fade-up"
            >
              OEM safety chime · assistant speech interrupted
            </div>
          )}
          {scenario && !done && (
            <div className="mt-4 h-0.5 overflow-hidden rounded-full bg-muted">
              <div
                className="h-full bg-volt-ink transition-all duration-500"
                style={{ width: `${(stage / scenario.stages.length) * 100}%` }}
              />
            </div>
          )}
        </div>
      </section>

      {/* Systems */}
      <section
        aria-label="Vehicle systems"
        className="mt-4 grid grid-cols-2 gap-2 rounded-[2rem] bg-muted/60 p-2 lg:grid-cols-4"
      >
        {tiles.map((t) => (
          <StatTile
            key={t.id}
            label={t.short}
            value={t.id === "battery" && warnFired ? "47.8" : t.metric}
            unit={t.id === "battery" && warnFired ? "°C" : t.unit.replace("% SOC", "%")}
            note={t.id === "battery" && warnFired ? "Tuesday’s peak · now nominal" : t.status}
            active={selected === t.id}
            warn={t.warning || (t.id === "battery" && warnFired)}
            onClick={() => setSelected(t.id)}
          />
        ))}
      </section>

      {warnFired && (
        <div
          role="status"
          className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-full bg-ember/10 px-6 py-3 text-sm text-ember animate-fade-up"
        >
          <span>Battery ran warm during fast charging on Tuesday. It cooled down on its own.</span>
          <span className="flex gap-4">
            <Link to="/replay" className="font-medium underline-offset-4 hover:underline">
              Replay it →
            </Link>
            <Link to="/incident" className="font-medium underline-offset-4 hover:underline">
              Was the sensor spoofed? →
            </Link>
          </span>
        </div>
      )}

      {live && evidenceUnlocked(cabinMode) && (
        <section
          ref={answerRef}
          className="mt-4 scroll-mt-20 rounded-[2rem] bg-card p-6 shadow-soft animate-fade-up sm:p-8"
          aria-live="polite"
          key={`live-${q}`}
        >
          <div className="mb-6 flex flex-wrap items-end justify-between gap-2">
            <div>
              <div className="text-sm text-muted-foreground">
                Parked · live answer from demo.server
              </div>
              <h2 className="text-2xl font-medium tracking-[-0.03em]">{live.question}</h2>
            </div>
            <Link
              to="/proof"
              className="text-sm text-muted-foreground underline-offset-4 hover:text-foreground hover:underline"
            >
              How answers are checked →
            </Link>
          </div>
          <LiveAnswer live={live} />
        </section>
      )}

      {live && !evidenceUnlocked(cabinMode) && (
        <section
          ref={answerRef}
          className="mt-4 scroll-mt-20 rounded-[2rem] bg-foreground p-6 text-background shadow-lift animate-fade-up sm:p-8"
          aria-live="polite"
          key={`live-driving-${q}`}
        >
          <div className="flex items-center gap-2 text-xs text-background/60">
            <span className="size-1.5 rounded-full bg-volt" />
            Driving · one verified spoken fact · live
          </div>
          <p className="mt-5 max-w-4xl text-2xl font-light leading-relaxed sm:text-3xl">
            {live.spoken}
          </p>
          <p className="mt-6 border-t border-background/15 pt-4 text-xs text-background/60">
            {live.cockpit.safety_label} · {live.cockpit.path_label}
            {live.cockpit.path_ms != null ? ` · ${live.cockpit.path_ms.toFixed(1)} ms` : ""} · POST
            /api/ask
          </p>
        </section>
      )}

      {!live && scenario && evidenceUnlocked(cabinMode) && (
        <section
          ref={answerRef}
          className="mt-4 scroll-mt-20 rounded-[2rem] bg-card p-6 shadow-soft animate-fade-up sm:p-8"
          aria-live="polite"
          key={scenario.id + q}
        >
          <div className="mb-6 flex flex-wrap items-end justify-between gap-2">
            <div>
              <div className="text-sm text-muted-foreground">Parked · detailed answer</div>
              <h2 className="text-2xl font-medium tracking-[-0.03em]">{scenario.question}</h2>
            </div>
            <Link
              to="/proof"
              className="text-sm text-muted-foreground underline-offset-4 hover:text-foreground hover:underline"
            >
              How answers are checked →
            </Link>
          </div>
          <AnswerPanel scenario={scenario} stage={stage} showAnswer={done} />
        </section>
      )}

      {!live && scenario && !evidenceUnlocked(cabinMode) && (
        <section
          ref={answerRef}
          className="mt-4 scroll-mt-20 rounded-[2rem] bg-foreground p-6 text-background shadow-lift animate-fade-up sm:p-8"
          aria-live="polite"
          key={`driving-${scenario.id}-${q}`}
        >
          <div className="flex items-center gap-2 text-xs text-background/60">
            <span className="size-1.5 rounded-full bg-volt" />
            Driving · one verified spoken fact
          </div>
          {done ? (
            <p className="mt-5 max-w-4xl text-2xl font-light leading-relaxed sm:text-3xl">
              {resolveScenarioAnswer(scenario)}
            </p>
          ) : (
            <p className="mt-5 text-2xl font-light text-background/60">{status}</p>
          )}
          <p className="mt-6 border-t border-background/15 pt-4 text-xs text-background/60">
            {scenario.refused
              ? "No claim issued · the limitation is stated aloud"
              : "Synthetic demonstration data · logged driving samples only · evidence unlocks when parked"}
          </p>
        </section>
      )}

      <footer className="mt-12 flex flex-wrap justify-between gap-2 text-xs text-muted-foreground">
        <span>VehicleGPT · Highest in the Room · TELIPORT S4</span>
        <span>
          {backendLive
            ? "Live demo.server · real grounded answers from the running stack"
            : live
              ? "Sample replay · live backend went offline"
              : "Sample replay · live backend offline"}
        </span>
      </footer>
    </main>
  );
}
