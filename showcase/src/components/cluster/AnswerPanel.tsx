import { Fragment, useEffect, useState } from "react";
import type { Scenario } from "@/lib/scenarios";
import { AnswerChart } from "./AnswerChart";

export function AnswerPanel({ scenario, stage, showAnswer }: { scenario: Scenario; stage: number; showAnswer: boolean }) {
  const [focus, setFocus] = useState<string | null>(null);
  const [typed, setTyped] = useState(0);
  const parts = scenario.answer.split(/(\{L\d+\})/g);
  const plainLen = parts.reduce((n, p) => n + (p.startsWith("{L") ? 1 : p.length), 0);

  useEffect(() => {
    setTyped(0);
    if (!showAnswer) return;
    const id = setInterval(() => setTyped((t) => (t >= plainLen ? t : t + 2)), 18);
    return () => clearInterval(id);
  }, [showAnswer, plainLen, scenario.id]);

  let budget = typed;
  return (
    <div className="space-y-6">
      <div className="font-mono text-[10px] text-muted-foreground">Prototype trace · stage timings from the Pi 5 pipeline, replayed here from sample data</div>
      <ol className="mt-2 grid grid-cols-2 gap-px border border-border rounded-3xl overflow-hidden bg-border sm:grid-cols-4 lg:grid-cols-7" aria-label="Answer verification pipeline">
        {scenario.stages.map((s, i) => {
          const done = i < stage, live = i === stage;
          return (
            <li key={s.key} className={`relative overflow-hidden bg-card p-3 transition-colors ${done ? "" : live ? "bg-secondary" : "opacity-45"}`}>
              {live && <span className="absolute inset-y-0 left-0 w-1/2 animate-scan bg-linear-to-r from-transparent via-ember/15 to-transparent" />}
              <div className="relative flex items-center justify-between font-mono text-[8px] tracking-[0.04em]">
                <span className={done ? "text-cyan" : "text-muted-foreground"}>{String(i + 1).padStart(2, "0")}</span>
                <span className="tabular-nums text-muted-foreground">{done ? `${s.ms} ms` : live ? "RUN" : "—"}</span>
              </div>
              <div className="relative mt-2 font-display text-base font-semibold leading-none">{s.label}</div>
              <div className="relative mt-1.5 truncate font-mono text-[9px] text-muted-foreground" title={s.detail}>{done ? s.detail : "Awaiting stage"}</div>
            </li>
          );
        })}
      </ol>

      {showAnswer && (
        <div className="grid items-start gap-6 lg:grid-cols-[1.35fr_1fr]">
          <div className="animate-rise space-y-5">
            <div className={`border border-border rounded-3xl border-l-4 bg-background p-5 shadow-soft sm:p-6 ${scenario.refused ? "border-l-ember" : "border-l-cyan"}`}>
              <div className="mb-4 flex items-center justify-between gap-3 font-mono text-[9px] tracking-[0.04em] text-muted-foreground">
                <span>{scenario.refused ? "Refused / out of scope" : "Answer / verified"}</span>
                <span className={scenario.refused ? "text-ember" : "text-cyan"}>{scenario.refused ? (scenario.ledger.length ? "Limit stated · evidence shown" : "No claim issued") : "Evidence checks passed"}</span>
              </div>
              <p className="font-display text-3xl font-medium leading-[1.08] md:text-4xl">
                {parts.map((p, i) => {
                  if (p.startsWith("{L")) {
                    const id = p.slice(1, -1);
                    const l = scenario.ledger.find((x) => x.id === id);
                    if (budget <= 0 || !l) return null;
                    budget -= 1;
                    return (
                      <button key={i} onMouseEnter={() => setFocus(id)} onFocus={() => setFocus(id)} onMouseLeave={() => setFocus(null)} onBlur={() => setFocus(null)} onClick={() => setFocus((f) => (f === id ? null : id))}
                        className={`mx-0.5 border-b-2 border-dotted font-mono text-[0.76em] text-cyan transition-colors ${focus === id ? "border-cyan bg-cyan/15" : "border-cyan/60"}`}>
                        {l.value}<sup className="ml-0.5 text-[9px] text-muted-foreground">{id}</sup>
                      </button>
                    );
                  }
                  const shown = p.slice(0, Math.max(0, budget));
                  budget -= p.length;
                  return <Fragment key={i}>{shown}</Fragment>;
                })}
                {typed < plainLen && <span className="ml-0.5 inline-block h-6 w-2 animate-blink bg-ember align-middle" />}
              </p>
            </div>
            {scenario.chart && <AnswerChart chart={scenario.chart} />}
          </div>

          <aside className="animate-rise border border-border rounded-3xl bg-background shadow-soft" style={{ animationDelay: "160ms" }}>
            <div className="flex items-center justify-between gap-3 border-b border-border bg-panel px-4 py-3">
              <span className="font-mono text-[9px] tracking-[0.04em]">Claim / evidence ledger</span>
              <span className={`font-mono text-[9px] ${scenario.refused ? "text-ember" : "text-cyan"}`}>{scenario.ledger.length === 0 ? "No claims" : `${scenario.ledger.length}/${scenario.ledger.length} traced`}</span>
            </div>
            {scenario.ledger.length === 0 ? (
              <div className="p-5 font-mono text-xs leading-relaxed text-muted-foreground">
                No number was produced, so nothing needs verifying.<br />Intent <span className="text-ember">{scenario.intent}</span> → {Object.values(scenario.slots).join(", ")}
              </div>
            ) : (
              <ul className="divide-y divide-border">
                {scenario.ledger.map((l) => (
                  <li key={l.id} onMouseEnter={() => setFocus(l.id)} onMouseLeave={() => setFocus(null)} className={`px-4 py-4 transition-colors ${focus === l.id ? "bg-cyan/15" : ""}`}>
                    <div className="grid grid-cols-[minmax(0,1fr)_auto] items-baseline gap-2">
                      <span className="min-w-0 truncate font-mono text-sm"><span className="text-muted-foreground">{l.id}</span> <span className="font-semibold text-cyan">{l.value}</span></span>
                      <span className="shrink-0 border border-cyan px-1.5 py-0.5 font-mono text-[8px] tracking-[0.04em] text-cyan">Traced</span>
                    </div>
                    <div className="mt-2 font-mono text-[9px] text-muted-foreground">{l.tool}() · #{l.hash}</div>
                    <div className="mt-1 truncate font-mono text-[9px] text-foreground/70">{l.query}</div>
                  </li>
                ))}
              </ul>
            )}
            <div className="border-t border-border px-4 py-3 font-mono text-[9px] leading-relaxed text-muted-foreground">
              Slots / {Object.entries(scenario.slots).map(([k, v]) => `${k}=${v}`).join(" · ")}
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}
