import { useState } from "react";
import { eavrScene, type EavrSceneRun } from "@/lib/api";

/**
 * EAVR multi-hypothesis Reveal-signal beat (issue #17 B3): the committed
 * thermal_hvac_multihyp scene runs in ~2 ms on the demo server; revealing the
 * companion compressor_power_w signal flips the top hypothesis from
 * unknown_unexplained to cooling_system_abnormality — deterministic,
 * CEL-verified, no LLM. Every figure shown comes from the server response.
 */
const SCENE = "thermal_hvac_multihyp";
const REVEAL_SIGNAL = "compressor_power_w";

export function EavrRevealBeat() {
  const [base, setBase] = useState<EavrSceneRun | null>(null);
  const [revealed, setRevealed] = useState<EavrSceneRun | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function run(reveal: boolean) {
    setBusy(true);
    setError(null);
    try {
      const res = await eavrScene(SCENE, reveal ? [REVEAL_SIGNAL] : undefined);
      if (reveal) setRevealed(res);
      else {
        setBase(res);
        setRevealed(null);
      }
    } catch {
      setError("EAVR scene unavailable on the backend (start demo.server with --eavr).");
    } finally {
      setBusy(false);
    }
  }

  const shown = revealed ?? base;

  return (
    <div className="border border-border rounded-3xl bg-background p-4 shadow-soft">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="flex items-center gap-1.5 font-mono text-[9px] tracking-[0.04em] text-muted-foreground">
          <span className="size-1.5 rounded-full bg-ember" />
          EAVR reveal-signal beat · {SCENE}
        </span>
        <span className="flex gap-1.5">
          <button
            type="button"
            className="rounded-full bg-muted px-2.5 py-1 font-mono text-[9px] text-foreground/80 disabled:opacity-50"
            onClick={() => void run(false)}
            disabled={busy}
          >
            run scene
          </button>
          <button
            type="button"
            className="rounded-full bg-muted px-2.5 py-1 font-mono text-[9px] text-cyan disabled:opacity-50"
            onClick={() => void run(true)}
            disabled={busy}
            title={`Reveal ${REVEAL_SIGNAL} and re-rank the hypotheses`}
          >
            reveal {REVEAL_SIGNAL}
          </button>
        </span>
      </div>
      {error && <p className="mt-2 font-mono text-[9px] text-ember">{error}</p>}
      {shown && (
        <div className="mt-3 space-y-1.5 font-mono text-[9px] leading-relaxed text-muted-foreground">
          <div>
            top hypothesis:{" "}
            <span className={revealed ? "text-cyan" : "text-foreground/80"}>
              {shown.top_hypothesis ?? "—"}
            </span>
            {shown.ambiguous === true && !revealed ? " · ambiguous" : ""}
          </div>
          <div>
            wall {shown.wall_ms != null ? `${shown.wall_ms.toFixed(2)} ms` : "n/a"} · CEL{" "}
            {shown.cel_passed === true ? "verified" : "n/a"}
            {revealed ? ` · revealed: ${shown.revealed_signals.join(", ")}` : ""}
          </div>
          <p className="text-foreground/70">{shown.spoken}</p>
        </div>
      )}
    </div>
  );
}
