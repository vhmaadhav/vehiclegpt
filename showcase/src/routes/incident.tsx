import { createFileRoute } from "@tanstack/react-router";
import { useState } from "react";
import { SESSIONS } from "@/lib/incidents";

export const Route = createFileRoute("/incident")({
  head: () => ({
    meta: [
      { title: "VehicleGPT · Spoofed sensor or real fault?" },
      { name: "description", content: "Cyber-physical incident replay: VehicleGPT separates a spoofed CAN signal from a genuine battery cooling fault." },
      { property: "og:title", content: "VehicleGPT · Spoofed sensor or real fault?" },
      { property: "og:description", content: "Six replayed sessions show how compromised channels are excluded and faults confirmed from independent evidence." },
    ],
  }),
  component: Incident,
});

const tone = { ok: "bg-muted text-muted-foreground", abnormal: "bg-ember/12 text-ember", compromised: "bg-foreground text-background" } as const;
const word = { ok: "Consistent", abnormal: "Abnormal", compromised: "Excluded" } as const;

function Incident() {
  const [id, setId] = useState("concurrent");
  const s = SESSIONS.find((x) => x.id === id) ?? SESSIONS[0]!;
  return (
    <main className="mx-auto max-w-[1440px] px-4 pb-20 pt-6 sm:px-8">
      <div className="text-sm text-muted-foreground">Cyber-physical replay · sample sessions</div>
      <h1 className="mt-2 max-w-4xl text-4xl font-light leading-[1.05] tracking-[-0.04em] sm:text-6xl">Spoofed sensor, or a real fault?</h1>
      <p className="mt-4 max-w-2xl text-muted-foreground">A faked CAN reading can’t hide a failing cooling loop. Compromised channels are excluded, and a fault is confirmed only from independent physical evidence.</p>

      <div className="mt-8 flex gap-2 overflow-x-auto pb-1" role="tablist" aria-label="Replay sessions">
        {SESSIONS.map((x) => (
          <button key={x.id} role="tab" aria-selected={x.id === id} onClick={() => setId(x.id)}
            className={`shrink-0 rounded-full px-4 py-2 text-sm transition-colors ${x.id === id ? "bg-foreground text-background" : "bg-muted text-muted-foreground hover:text-foreground"}`}>{x.title}</button>
        ))}
      </div>

      <section key={s.id} className="mt-4 grid gap-4 animate-fade-up lg:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
        <div className="rounded-[2rem] bg-card p-6 shadow-soft sm:p-8">
          <div className="grid grid-cols-[minmax(0,1fr)_auto] items-start gap-4">
            <div className="min-w-0">
              <div className="font-mono text-xs text-muted-foreground">Verdict</div>
              <div className="mt-1 text-2xl font-medium tracking-[-0.02em]">{s.verdict.replace("_", " ").toLowerCase().replace(/^./, (c) => c.toUpperCase())}</div>
            </div>
            <span className="shrink-0 rounded-full bg-volt px-3 py-1 font-mono text-xs text-accent-foreground">{s.state}</span>
          </div>
          <p className="mt-4 max-w-2xl text-lg font-light leading-relaxed">{s.summary}</p>
          <ul className="mt-6 grid gap-2 sm:grid-cols-2">
            {s.channels.map((c) => (
              <li key={c.id} className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-3 rounded-2xl bg-background px-4 py-3">
                <div className="min-w-0">
                  <div className="truncate text-sm">{c.label}</div>
                  <div className="font-mono text-[11px] text-muted-foreground">{c.source} · <span className="tnum">{c.value}</span></div>
                </div>
                <span className={`shrink-0 rounded-full px-2.5 py-1 text-[11px] font-medium ${tone[c.state]}`}>{word[c.state]}</span>
              </li>
            ))}
          </ul>
        </div>
        <aside className="rounded-[2rem] bg-card p-6 shadow-soft sm:p-8">
          <div className="font-mono text-xs text-muted-foreground">Incident timeline</div>
          <ol className="mt-4 space-y-4 border-l border-border pl-5">
            {s.timeline.map((t, i) => (
              <li key={t} className="relative animate-fade-up" style={{ animationDelay: `${i * 140}ms` }}>
                <span className="absolute -left-[1.6rem] top-1.5 size-2 rounded-full bg-volt-ink" />
                <span className="text-sm">{t}</span>
              </li>
            ))}
          </ol>
          <p className="mt-8 border-t border-border pt-4 text-xs leading-relaxed text-muted-foreground">Fault states: Normal → Watch → Investigate → Suspected → Confirmed. One spike never confirms a fault; low trust or missing prerequisites force Indeterminate. Sessions are synthetic replays from the repository, not live vehicle findings.</p>
        </aside>
      </section>
    </main>
  );
}
