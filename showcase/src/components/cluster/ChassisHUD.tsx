import { useState } from "react";
import { ChassisScene } from "./ChassisScene";
import { Telltales } from "./Telltales";
import { CHASSIS_MODES, CHASSIS_SYSTEMS, getChassisSystem, type ChassisMode, type ChassisSystemId } from "@/lib/chassis";

export function ChassisHUD() {
  const [selected, setSelected] = useState<ChassisSystemId>("battery");
  const [mode, setMode] = useState<ChassisMode>("systems");
  const [ready, setReady] = useState(false);
  const active = getChassisSystem(selected);

  return (
    <section data-scene-ready={ready ? "true" : undefined} className="relative isolate min-w-0 overflow-hidden bg-card" aria-label="Interactive 3D vehicle chassis">
      <div className="relative z-30 flex flex-wrap items-center justify-between gap-3 border-b border-border bg-foreground px-4 py-3 text-background">
        <div>
          <div className="font-mono text-[9px] tracking-[0.2em] text-background/60">Fig. 01 / Engineering cutaway</div>
          <div className="mt-0.5 font-display text-lg font-semibold tracking-[0.06em]">EV-01 · Vehicle twin</div>
        </div>
        <div className="flex border border-background/40" aria-label="Chassis view">
          {CHASSIS_MODES.map((item, index) => (
            <button
              key={item.id}
              onClick={() => setMode(item.id)}
              aria-pressed={mode === item.id}
              className={`relative z-30 scroll-mt-36 scroll-mb-24 border-r border-background/30 px-3 py-2 font-mono text-[9px] tracking-[0.04em] transition-colors last:border-r-0 ${mode === item.id ? "bg-ember text-primary-foreground" : "text-background/70 hover:bg-background hover:text-foreground"}`}
            >
              <span className="mr-1.5 opacity-50">0{index + 1}</span>{item.label}
            </button>
          ))}
        </div>
      </div>

      <div className="paper-grid relative z-0 h-[500px] sm:h-[540px]">
        <ChassisScene selected={selected} onSelect={setSelected} mode={mode} onReady={() => setReady(true)} />
        <div className="pointer-events-none absolute inset-0 hud-vignette" />

        <div className="pointer-events-none absolute left-4 top-5 sm:left-6">
          <div className="font-mono text-[8px] tracking-[0.2em] text-muted-foreground">Estimated range / km</div>
          <div className="mt-1 font-display text-6xl font-semibold leading-none tracking-[-0.04em] tabular-nums sm:text-7xl">286</div>
          <div className="mt-2 inline-flex items-center gap-2 border border-cyan px-2 py-1 font-mono text-[8px] tracking-[0.04em] text-cyan"><span className="size-1 bg-cyan" /> Model verified</div>
        </div>

        <div className="pointer-events-none absolute right-4 top-5 text-right sm:right-6">
          <div className="font-mono text-[8px] tracking-[0.2em] text-muted-foreground">State of charge</div>
          <div className="mt-1 font-display text-6xl font-semibold leading-none tracking-[-0.04em] tabular-nums text-cyan sm:text-7xl">71<span className="ml-1 text-xl tracking-normal">%</span></div>
          <div className="mt-2 font-mono text-[8px] tracking-[0.04em] text-muted-foreground">Pack mean / 31.4 °C</div>
        </div>

        <div className="pointer-events-none absolute bottom-5 left-5 hidden font-mono text-[8px] tracking-[0.04em] text-muted-foreground lg:block">
          Drag to orbit ↗ &nbsp; Scroll to zoom<br />Select any numbered subsystem
        </div>
        <div className={`pointer-events-none absolute bottom-5 right-5 font-mono text-[8px] tracking-[0.04em] text-cyan ${ready ? "opacity-100" : "opacity-0"}`}>● Plot active</div>
      </div>

      <div className="relative z-20 grid border-t border-border lg:grid-cols-[0.9fr_1.1fr]">
        <aside className="border-b border-foreground bg-background p-4 lg:border-b-0 lg:border-r">
          <div className="flex items-center justify-between font-mono text-[8px] tracking-[0.04em]">
            <span className="text-muted-foreground">Selected / {active.code}</span>
            <span className={active.warning ? "text-ember" : "text-cyan"}>{active.status}</span>
          </div>
          <div className="mt-3 flex items-end justify-between gap-4">
            <h2 className="font-display text-2xl font-semibold leading-none">{active.name}</h2>
            <div className={`shrink-0 font-display text-4xl font-semibold leading-none tabular-nums ${active.warning ? "text-ember" : "text-foreground"}`}>
              {active.metric}<span className="ml-1 text-sm font-normal text-muted-foreground">{active.unit}</span>
            </div>
          </div>
          <p className="mt-3 text-xs leading-relaxed text-muted-foreground">{active.detail}</p>
        </aside>

        <div className="grid grid-cols-2 gap-px bg-border sm:grid-cols-5">
          {CHASSIS_SYSTEMS.map((system, index) => (
            <button
              key={system.id}
              onClick={() => setSelected(system.id)}
              aria-pressed={selected === system.id}
              className={`min-h-16 bg-card px-3 py-2 text-left font-mono text-[9px] tracking-[0.1em] transition-colors ${selected === system.id ? system.warning ? "bg-ember text-primary-foreground" : "bg-cyan text-primary-foreground" : "text-muted-foreground hover:bg-panel hover:text-foreground"}`}
            >
              <span className="mb-1 block text-[8px] opacity-60">0{index + 1}</span>{system.short}
            </button>
          ))}
        </div>
      </div>

      <div className="relative z-20 border-t border-foreground bg-panel px-3 py-3"><Telltales /></div>
      <div className="relative z-20 flex items-center justify-between border-t border-border bg-card px-4 py-2 font-mono text-[8px] tracking-[0.04em] text-muted-foreground">
        <span>Illustrative telemetry / receive-only</span>
        <span>{ready ? "Renderer online" : "Loading geometry"}</span>
      </div>
    </section>
  );
}
