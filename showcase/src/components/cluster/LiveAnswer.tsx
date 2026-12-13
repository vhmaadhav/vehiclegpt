import type { LiveAsk } from "@/lib/api";
import { CelProvenance } from "./CelProvenance";
import { EavrRevealBeat } from "./EavrReveal";
import { FlameBar, stagesFromTimings } from "./FlameBar";

/** Color for the live safety badge, by safety_kind from /api/ask. */
function safetyTone(kind?: string): string {
  switch (kind) {
    case "grounded":
      return "border-cyan/60 text-cyan";
    case "clarify":
      return "border-volt-ink/60 text-volt-ink";
    case "abstain":
    case "safety_escalation":
      return "border-ember/60 text-ember";
    default:
      return "border-border text-muted-foreground";
  }
}

/**
 * A live answer from POST /api/ask on demo.server: real spoken text, the real
 * cockpit badge (path, latency, safety label) and the evidence card rows the
 * server returned. Nothing here is invented client-side.
 */
export function LiveAnswer({ live, offlineNote }: { live: LiveAsk; offlineNote?: string }) {
  const rows = live.card?.rows ?? [];
  const timings = live.timings ?? {};
  const timingChips = [
    timings["router_ms"] != null
      ? { k: "router", v: `${timings["router_ms"]?.toFixed(1)} ms` }
      : null,
    timings["model_ms"] != null ? { k: "model", v: `${timings["model_ms"]?.toFixed(1)} ms` } : null,
    timings["query_ms"] != null ? { k: "tools", v: `${timings["query_ms"]?.toFixed(1)} ms` } : null,
    timings["total_ms"] != null ? { k: "total", v: `${timings["total_ms"]?.toFixed(1)} ms` } : null,
  ].filter((x): x is { k: string; v: string } => x !== null);

  return (
    <div className="animate-rise space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 font-mono text-[9px] tracking-[0.04em] text-muted-foreground">
        <span className="flex items-center gap-1.5">
          <span className="size-1.5 rounded-full bg-volt-ink" />
          LIVE · demo.server · {live.vehicle ?? "synthetic"}
          {live.family ? ` · ${live.family}` : ""}
        </span>
        <span>{offlineNote ?? "Every number below came from the running stack"}</span>
      </div>

      <div className="grid items-start gap-6 lg:grid-cols-[1.35fr_1fr]">
        <div className="space-y-5">
          <div
            className={`border border-border rounded-3xl border-l-4 bg-background p-5 shadow-soft sm:p-6 ${safetyTone(live.cockpit.safety_kind).includes("ember") ? "border-l-ember" : live.cockpit.safety_kind === "clarify" ? "border-l-volt-ink" : "border-l-cyan"}`}
          >
            <div className="mb-4 flex flex-wrap items-center gap-2">
              <span
                className={`rounded-full border px-2.5 py-1 font-mono text-[9px] tracking-[0.04em] ${safetyTone(live.cockpit.safety_kind)}`}
              >
                {live.cockpit.safety_label}
              </span>
              <span className="rounded-full bg-muted px-2.5 py-1 font-mono text-[9px] tracking-[0.04em]">
                {live.cockpit.path_label}
                {live.cockpit.path_ms != null ? ` · ${live.cockpit.path_ms.toFixed(1)} ms` : ""}
              </span>
              {live.cockpit.safety_reason && (
                <span className="font-mono text-[9px] text-muted-foreground">
                  reason: {live.cockpit.safety_reason}
                </span>
              )}
            </div>
            <p className="font-display text-3xl font-medium leading-[1.08] md:text-4xl">
              {live.spoken}
            </p>
          </div>

          {timingChips.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {timingChips.map((t) => (
                <span
                  key={t.k}
                  className="rounded-full bg-muted px-2.5 py-1 font-mono text-[9px] tabular-nums text-muted-foreground"
                >
                  {t.k} {t.v}
                </span>
              ))}
            </div>
          )}

          {/* Per-stage latency flame bar: the measured ASR -> Router -> LLM -> SQL -> CEL -> TTS
              slices of this exact answer, straight from /api/ask timings (issue #17 B2). */}
          <FlameBar stages={stagesFromTimings(timings, live.tts_ttfa_ms)} />

          {/* EAVR multi-hypothesis reveal-signal beat: ~2 ms scene, hypothesis flip (issue #17 B3). */}
          <EavrRevealBeat />
        </div>

        <aside className="border border-border rounded-3xl bg-background shadow-soft">
          <div className="flex items-center justify-between gap-3 border-b border-border bg-panel px-4 py-3">
            <span className="font-mono text-[9px] tracking-[0.04em]">Claim / evidence card</span>
            <span
              className={`font-mono text-[9px] ${rows.length === 0 ? "text-muted-foreground" : "text-cyan"}`}
            >
              {rows.length === 0 ? "No claims issued" : `${rows.length} traced`}
            </span>
          </div>
          {rows.length === 0 ? (
            <div className="p-5 font-mono text-xs leading-relaxed text-muted-foreground">
              {live.cockpit.safety_kind === "abstain" || live.cockpit.safety_kind === "clarify"
                ? "No tool output was committed, so no number needs verifying."
                : "The server returned no evidence card for this answer."}
            </div>
          ) : (
            <ul className="divide-y divide-border">
              {rows.map((row, i) => (
                <li key={`${row.k}-${i}`} className="px-4 py-3">
                  <div className="grid grid-cols-[minmax(0,1fr)_auto] items-baseline gap-2">
                    <span className="min-w-0 truncate font-mono text-sm">
                      <span className="text-muted-foreground">{row.k}</span>
                    </span>
                    <span className="shrink-0 border border-cyan px-1.5 py-0.5 font-mono text-[8px] tracking-[0.04em] text-cyan">
                      Traced
                    </span>
                  </div>
                  <div className="mt-1 break-words font-mono text-[10px] text-foreground/80">
                    {row.v}
                  </div>
                </li>
              ))}
            </ul>
          )}
          <div className="border-t border-border px-4 py-3">
            <CelProvenance live={live} />
          </div>
          <div className="border-t border-border px-4 py-3 font-mono text-[9px] leading-relaxed text-muted-foreground">
            POST /api/ask · status {live.status}
            {live.http_wall_ms != null ? ` · wall ${live.http_wall_ms.toFixed(1)} ms` : ""}
          </div>
        </aside>
      </div>
    </div>
  );
}
