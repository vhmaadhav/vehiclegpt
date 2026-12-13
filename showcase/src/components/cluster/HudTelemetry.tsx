import { useEffect, useRef, useState } from "react";
import { fetchHud, type LiveHud } from "@/lib/api";

/**
 * Slim live telemetry strip fed by GET /api/hud on the demo server: LLM RSS,
 * the cgroup memory cap enforcement, CPU clock, throttle state and SoC temp.
 * Renders nothing while the backend is unreachable.
 */
export function HudStrip({
  intervalMs = 5000,
  onError,
}: {
  intervalMs?: number;
  onError?: () => void;
}) {
  const [hud, setHud] = useState<LiveHud | null>(null);
  const alive = useRef(true);

  useEffect(() => {
    alive.current = true;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const tick = async () => {
      try {
        const next = await fetchHud();
        if (alive.current) {
          setHud(next);
          timer = setTimeout(tick, intervalMs);
        }
      } catch {
        if (alive.current) {
          setHud(null);
          onError?.();
        }
      }
    };
    void tick();
    return () => {
      alive.current = false;
      if (timer) clearTimeout(timer);
    };
  }, [intervalMs, onError]);

  if (!hud) return null;

  const cap = hud.cgroup_mem_max_mib;
  const usedPct =
    cap && hud.cgroup_mem_current_mib != null
      ? Math.min(100, (hud.cgroup_mem_current_mib / cap) * 100)
      : null;
  const throttledOk = hud.throttled == null || /0x0/i.test(hud.throttled);

  return (
    <div
      className="mt-4 flex flex-wrap items-center gap-x-4 gap-y-1 rounded-2xl bg-muted/60 px-4 py-2.5 font-mono text-[10px] tabular-nums text-muted-foreground"
      data-testid="hud-strip"
    >
      <span className="flex items-center gap-1.5 text-foreground">
        <span className="size-1.5 rounded-full bg-volt-ink" />
        LIVE TELEMETRY · /api/hud
      </span>
      {hud.llama_rss_mib != null && <span>llama RSS {hud.llama_rss_mib.toFixed(1)} MiB</span>}
      {hud.cgroup_mem_current_mib != null && (
        <span>
          cgroup {hud.cgroup_mem_current_mib.toFixed(1)}
          {cap ? ` / ${cap.toFixed(0)}` : ""} MiB
          {usedPct != null ? ` · ${usedPct.toFixed(1)}%` : ""}
          {hud.cgroup_uncapped === false
            ? " · cap enforced"
            : hud.cgroup_uncapped === true
              ? " · uncapped"
              : ""}
        </span>
      )}
      {hud.cpu_mhz != null && <span>CPU {hud.cpu_mhz.toFixed(0)} MHz</span>}
      {hud.throttled != null && (
        <span className={throttledOk ? "" : "text-ember"}>throttled {hud.throttled}</span>
      )}
      {hud.temp_c != null && <span>SoC {hud.temp_c.toFixed(1)} °C</span>}
      {hud.last_latency_ms != null && <span>last ask {hud.last_latency_ms.toFixed(1)} ms</span>}
    </div>
  );
}
