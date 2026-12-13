import { createFileRoute } from "@tanstack/react-router";
import { useMemo, useState } from "react";

export const Route = createFileRoute("/replay")({
  head: () => ({
    meta: [
      { title: "VehicleGPT · Warning replay" },
      { name: "description", content: "Scrub the 1 Hz signal history leading up to a battery warning, with CUSUM anomaly markers." },
      { property: "og:title", content: "VehicleGPT · Warning replay" },
      { property: "og:description", content: "60 seconds of logged data before BT_HI, replayed frame by frame." },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Replay,
});

const N = 60;
const series = Array.from({ length: N }, (_, i) => {
  const temp = 38.4 + i * 0.12 + Math.sin(i / 3) * 0.5 + (i > 40 ? (i - 40) * 0.1 : 0);
  const kw = i < 8 ? 40 + i * 5 : 80 + Math.sin(i / 2) * 6;
  return { i, temp: Math.round(temp * 10) / 10, kw: Math.round(kw), cusum: 0 };
});
let acc = 0;
for (const p of series) { acc = Math.max(0, acc + (p.temp - 42.5) * 0.6); p.cusum = Math.round(acc * 10) / 10; }
const CUSUM_H = 4;
const flagAt = series.find((p) => p.cusum > CUSUM_H)?.i ?? 0;

function path(vals: number[], lo: number, hi: number, w: number, h: number) {
  return vals.map((v, i) => `${i ? "L" : "M"} ${(i / (vals.length - 1)) * w} ${h - ((v - lo) / (hi - lo)) * h}`).join(" ");
}

function Replay() {
  const [t, setT] = useState(N - 1);
  const p = series[t] ?? series[0]!;
  const tempPath = useMemo(() => path(series.map((s) => s.temp), 36, 50, 1000, 220), []);
  const kwPath = useMemo(() => path(series.map((s) => s.kw), 0, 120, 1000, 220), []);
  const x = (t / (N - 1)) * 1000;
  const warn = p.temp >= 45;

  return (
    <main className="mx-auto max-w-[1500px] px-3 pb-24 pt-8 sm:px-6 sm:pt-12">
      <div className="mb-6 grid gap-2 md:grid-cols-[minmax(0,1fr)_auto] md:items-end">
        <div className="min-w-0">
          <div className="font-mono text-[10px] tracking-[0.04em] text-ember">BT_HI · Tue 01 Dec · 18:42:07</div>
          <h1 className="text-5xl font-light leading-[1.02] tracking-[-0.045em] md:text-7xl">Warning replay</h1>
          <p className="mt-1 max-w-xl text-sm text-muted-foreground">The 60 seconds of 1 Hz data the car logged before the battery temperature warning. Drag to scrub.</p>
        </div>
        <div className={`rounded-full border px-4 py-2 text-sm ${warn ? "border-ember text-ember" : "text-muted-foreground"}`}>{warn ? "● Warning active" : "○ Normal"}</div>
      </div>

      <div className="grid gap-px border border-border rounded-3xl overflow-hidden bg-border roadbook-shadow sm:grid-cols-4">
        {[
          { k: "t", v: `${t - (N - 1)} s` },
          { k: "batt_temp_c", v: p.temp.toFixed(1), hot: warn },
          { k: "pack_kw", v: String(p.kw) },
          { k: "cusum", v: p.cusum.toFixed(1), hot: p.cusum > CUSUM_H },
        ].map((c) => (
          <div key={c.k} className="bg-panel p-4">
            <div className="font-mono text-[10px] tracking-[0.2em] text-muted-foreground">{c.k}</div>
            <div className={`font-display text-4xl tabular-nums ${c.hot ? "text-ember text-glow" : ""}`}>{c.v}</div>
          </div>
        ))}
      </div>

      <div className="mt-8 border border-border rounded-3xl bg-card p-4 roadbook-shadow">
        <svg viewBox="0 -10 1000 240" className="h-72 w-full" preserveAspectRatio="none">
          {Array.from({ length: 13 }, (_, i) => <line key={i} x1={(i / 12) * 1000} x2={(i / 12) * 1000} y1={-10} y2={230} stroke="var(--border)" strokeWidth="1" vectorEffect="non-scaling-stroke" />)}
          <line x1="0" x2="1000" y1={220 - ((45 - 36) / 14) * 220} y2={220 - ((45 - 36) / 14) * 220} stroke="var(--ember)" strokeDasharray="6 6" vectorEffect="non-scaling-stroke" />
          <rect x={(flagAt / (N - 1)) * 1000} y={-10} width={1000 - (flagAt / (N - 1)) * 1000} height={240} fill="var(--ember)" opacity="0.06" />
          <line x1={(flagAt / (N - 1)) * 1000} x2={(flagAt / (N - 1)) * 1000} y1={-10} y2={230} stroke="var(--ember)" vectorEffect="non-scaling-stroke" />
          <path d={kwPath} fill="none" stroke="var(--muted-foreground)" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
          <path d={tempPath} fill="none" stroke="var(--cyan)" strokeWidth="2.5" vectorEffect="non-scaling-stroke" className="glow-cyan" />
          <line x1={x} x2={x} y1={-10} y2={230} stroke="var(--foreground)" vectorEffect="non-scaling-stroke" />
        </svg>
        <input type="range" min={0} max={N - 1} value={t} onChange={(e) => setT(Number(e.target.value))} aria-label="Scrub time" className="mt-3 w-full accent-[var(--cyan)]" />
        <div className="mt-2 flex flex-wrap gap-4 font-mono text-[10px] tracking-[0.2em] text-muted-foreground">
          <span><span className="text-cyan">━</span> batt_temp_c</span>
          <span>━ pack_kw</span>
          <span className="text-ember">┊ 45 °C limit</span>
          <span className="text-ember">│ CUSUM flag at {flagAt - (N - 1)} s</span>
        </div>
      </div>
    </main>
  );
}
