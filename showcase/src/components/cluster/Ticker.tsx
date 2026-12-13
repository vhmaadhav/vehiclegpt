import { useEffect, useState } from "react";

const base = { speed_kmh: 62, soc_pct: 71, batt_temp_c: 31.4, pack_kw: 14.2, hvac_kw: 1.8, tyre_kpa_rl: 214 };
type K = keyof typeof base;

export function Ticker() {
  const [v, setV] = useState(base);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    const id = setInterval(() => {
      setTick((t) => t + 1);
      setV((p) => ({
        speed_kmh: Math.max(0, Math.round(p.speed_kmh + (Math.random() - 0.5) * 4)),
        soc_pct: p.soc_pct,
        batt_temp_c: Math.round((p.batt_temp_c + (Math.random() - 0.45) * 0.1) * 10) / 10,
        pack_kw: Math.round((p.pack_kw + (Math.random() - 0.5) * 2) * 10) / 10,
        hvac_kw: Math.round((1.8 + (Math.random() - 0.5) * 0.3) * 10) / 10,
        tyre_kpa_rl: p.tyre_kpa_rl,
      }));
    }, 1000);
    return () => clearInterval(id);
  }, []);

  return (
    <div className="relative overflow-hidden bg-card">
      <div className="flex items-center justify-between border-b border-border bg-card px-5 py-3 font-mono text-[10px] tracking-[0.04em] text-muted-foreground">
        <span>Signal tape / live replay</span><span className="text-background/60">CAN receive-only · 1 Hz</span>
      </div>
      <div className="grid grid-cols-2 gap-px bg-border sm:grid-cols-3 lg:grid-cols-6">
        {(Object.keys(v) as K[]).map((k) => (
          <div key={k} className="bg-card px-4 py-3">
            <div className="font-mono text-[8px] tracking-[0.04em] text-muted-foreground">{k}</div>
            <div className={`mt-1 font-display text-2xl font-semibold tabular-nums ${k === "tyre_kpa_rl" ? "text-ember" : "text-foreground"}`}>{v[k]}</div>
          </div>
        ))}
      </div>
      <div className="flex items-center justify-between border-t border-border bg-panel px-4 py-1.5 font-mono text-[8px] tracking-[0.04em] text-muted-foreground">
        <span>Illustrative signal history</span><span className="tabular-nums">Frame {String(48210 + tick).padStart(6, "0")}</span>
      </div>
    </div>
  );
}
