import type { LiveTimings } from "@/lib/api";

/**
 * Per-stage latency flame bar (issue #17 B2): renders the measured stage timings
 * /api/ask already returns (router_ms, call_ms/ttft_ms/model_ms, query_ms, card_ms,
 * and the voice asr_ms/vad_ms + TTS first-audio when the ask was spoken) as one
 * horizontal stacked bar with ms labels — the 4-layer stack made visible:
 * the ~2-3 ms deterministic router slice vs the LLM slice.
 * Pure render: every number comes from the server's timings object.
 */

export type FlameStage = { key: string; label: string; ms: number };

/** Derive the ordered stage list from a live /api/ask timings object. */
export function stagesFromTimings(timings: LiveTimings, ttsMs?: number | null): FlameStage[] {
  const t = (k: string): number | null => {
    const v = timings[k];
    return v != null && v > 0 ? v : null;
  };
  const stages: FlameStage[] = [];
  const asr = (t("asr_ms") ?? 0) + (t("vad_ms") ?? 0);
  if (asr > 0) stages.push({ key: "asr", label: "ASR", ms: asr });
  if (t("router_ms") != null) stages.push({ key: "router", label: "Router", ms: t("router_ms")! });
  const llm = t("call_ms") ?? t("ttft_ms") ?? t("model_ms");
  if (llm != null) stages.push({ key: "llm", label: "LLM", ms: llm });
  if (t("query_ms") != null) stages.push({ key: "tools", label: "SQL · tools", ms: t("query_ms")! });
  if (t("card_ms") != null) stages.push({ key: "cel", label: "CEL", ms: t("card_ms")! });
  if (ttsMs != null && ttsMs > 0) stages.push({ key: "tts", label: "TTS", ms: ttsMs });
  return stages;
}

const STAGE_BAR: Record<string, string> = {
  asr: "bg-volt-ink",
  router: "bg-cyan",
  llm: "bg-ember",
  tools: "bg-cyan/60",
  cel: "bg-volt-ink/60",
  tts: "bg-ember/60",
};

const STAGE_DOT: Record<string, string> = {
  asr: "bg-volt-ink",
  router: "bg-cyan",
  llm: "bg-ember",
  tools: "bg-cyan/60",
  cel: "bg-volt-ink/60",
  tts: "bg-ember/60",
};

function fmt(ms: number): string {
  return ms < 10 ? `${ms.toFixed(2)} ms` : `${ms.toFixed(1)} ms`;
}

export function FlameBar({ stages }: { stages: FlameStage[] }) {
  const total = stages.reduce((n, s) => n + s.ms, 0);
  if (!(total > 0)) return null;
  return (
    <figure className="min-w-0">
      <div
        className="flex h-3 w-full overflow-hidden rounded-full border border-border bg-muted"
        role="img"
        aria-label={`Stage latency flame bar, total ${fmt(total)}`}
      >
        {stages.map((s) => (
          <span
            key={s.key}
            className={STAGE_BAR[s.key] ?? "bg-muted"}
            style={{ width: `${(s.ms / total) * 100}%` }}
            title={`${s.label} ${fmt(s.ms)} (${((s.ms / total) * 100).toFixed(1)}%)`}
          />
        ))}
      </div>
      <figcaption className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[9px] tabular-nums text-muted-foreground">
        {stages.map((s) => (
          <span key={s.key} className="flex items-center gap-1">
            <span className={`size-1.5 rounded-full ${STAGE_DOT[s.key] ?? "bg-muted"}`} />
            {s.label} {fmt(s.ms)}
          </span>
        ))}
        <span className="text-foreground/70">Σ {fmt(total)}</span>
      </figcaption>
    </figure>
  );
}
