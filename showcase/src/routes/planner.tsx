import { createFileRoute, Link } from "@tanstack/react-router";
import { ArrowLeft, BatteryCharging, Check, Gauge, Route as RouteIcon } from "lucide-react";
import { useState } from "react";
import { computeTripPlan, PLANNER_DEFAULTS } from "@/lib/planner";

export const Route = createFileRoute("/planner")({
  head: () => ({
    meta: [
      { title: "VehicleGPT · Trip and charge planner" },
      { name: "description", content: "Plan an EV trip from logged state of charge and energy use, with a deterministic reserve and charging calculation." },
      { property: "og:title", content: "VehicleGPT · Trip and charge planner" },
      { property: "og:description", content: "A deterministic trip feasibility and charge advisor based on your logged driving, never a forecast." },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Planner,
});

const presets = [{ label: "Commute", km: 42 }, { label: "Weekend", km: 180 }, { label: "Road trip", km: 320 }];

function Planner() {
  const [distance, setDistance] = useState(180);
  const [reserve, setReserve] = useState(15);
  const plan = computeTripPlan(distance, reserve);
  const rangeWidth = Math.min(100, plan.usableRangeKm / 400 * 100);
  const distanceWidth = Math.min(100, distance / 400 * 100);

  return (
    <main className="mx-auto max-w-[1280px] px-4 pb-20 pt-8 sm:px-8 sm:pt-12">
      <Link to="/" className="inline-flex items-center gap-2 text-sm text-muted-foreground transition-colors hover:text-foreground"><ArrowLeft className="size-4" />Back to your car</Link>
      <div className="mt-8 flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="font-mono text-xs text-muted-foreground">F1 · Trip feasibility and charge advisor</div>
          <h1 className="mt-2 text-5xl font-light tracking-[-0.05em] sm:text-7xl">Can I make it?</h1>
          <p className="mt-3 max-w-xl text-muted-foreground">Based on your logged driving. An estimate, never a forecast.</p>
        </div>
        <div className="flex gap-2" aria-label="Trip presets">
          {presets.map((preset) => <button key={preset.label} onClick={() => setDistance(preset.km)} className={`rounded-full px-4 py-2 text-sm transition-colors ${distance === preset.km ? "bg-foreground text-background" : "bg-card text-muted-foreground shadow-soft hover:text-foreground"}`}>{preset.label}</button>)}
        </div>
      </div>

      <div className="mt-10 grid gap-4 lg:grid-cols-2">
        <section className="rounded-[2rem] bg-card p-6 shadow-soft sm:p-8" aria-label="Trip settings">
          <div className="flex items-center gap-3"><RouteIcon className="size-5 text-volt-ink" /><h2 className="text-xl font-medium">Your trip</h2></div>
          <div className="mt-10 flex items-end justify-between gap-4">
            <label htmlFor="trip-distance" className="text-sm text-muted-foreground">Distance</label>
            <output htmlFor="trip-distance" className="tnum text-5xl font-light tracking-[-0.04em]">{distance}<span className="ml-1 text-lg text-muted-foreground">km</span></output>
          </div>
          <input id="trip-distance" type="range" min="20" max="400" step="5" value={distance} onChange={(event) => setDistance(Number(event.target.value))} className="mt-6 w-full accent-[var(--volt-ink)]" />
          <div className="mt-2 flex justify-between text-xs text-muted-foreground"><span>20 km</span><span>400 km</span></div>

          <div className="mt-10 flex items-end justify-between gap-4">
            <label htmlFor="trip-reserve" className="text-sm text-muted-foreground">Arrival reserve</label>
            <output htmlFor="trip-reserve" className="tnum text-4xl font-light">{reserve}<span className="ml-1 text-base text-muted-foreground">%</span></output>
          </div>
          <input id="trip-reserve" type="range" min="5" max="50" step="1" value={reserve} onChange={(event) => setReserve(Number(event.target.value))} className="mt-6 w-full accent-[var(--volt-ink)]" />
          <p className="mt-3 text-sm text-muted-foreground">This energy stays untouched in the calculation.</p>

          <div className="mt-10 grid grid-cols-3 gap-2 rounded-3xl bg-muted p-2">
            {[{ value: `${PLANNER_DEFAULTS.socPct}%`, label: "Current charge" }, { value: `${PLANNER_DEFAULTS.consumptionKwh100km}`, label: "kWh/100 km" }, { value: `${PLANNER_DEFAULTS.packKwh} kWh`, label: "Pack size" }].map((item) => (
              <div key={item.label} className="rounded-2xl bg-card p-3"><div className="tnum text-lg font-medium">{item.value}</div><div className="mt-1 text-xs text-muted-foreground">{item.label}</div></div>
            ))}
          </div>
        </section>

        <section className="rounded-[2rem] bg-foreground p-6 text-background shadow-lift sm:p-8" aria-live="polite" aria-label="Trip result">
          <div className="flex items-center justify-between gap-3">
            <span className="inline-flex items-center gap-2 rounded-full bg-background/10 px-3 py-1.5 text-xs">{plan.feasible ? <Check className="size-3.5 text-volt" /> : <BatteryCharging className="size-3.5 text-volt" />}{plan.feasible ? "Feasible" : "Charge stop needed"}</span>
            <Gauge className="size-5 text-background/60" />
          </div>
          <h2 className="mt-8 max-w-md text-4xl font-light leading-tight tracking-[-0.04em]">{plan.feasible ? "Yes, with room to spare." : "A short charge stop gets you there."}</h2>
          <div className="mt-10 grid grid-cols-2 gap-6">
            <div><div className="text-sm text-background/60">Usable range</div><div className="tnum mt-1 text-5xl font-light">{plan.usableRangeKm.toFixed(0)}<span className="ml-1 text-lg text-background/60">km</span></div></div>
            <div><div className="text-sm text-background/60">Trip margin</div><div className={`tnum mt-1 text-5xl font-light ${plan.feasible ? "text-volt" : "text-ember"}`}>{plan.marginKm > 0 ? "+" : ""}{plan.marginKm.toFixed(0)}<span className="ml-1 text-lg text-background/60">km</span></div></div>
          </div>
          {!plan.feasible && <div className="mt-8 rounded-3xl bg-background/10 p-5"><div className="text-sm text-background/60">Add approximately</div><div className="tnum mt-1 text-3xl font-light">{plan.chargeNeededKwh.toFixed(2)} kWh <span className="text-background/50">·</span> {plan.chargeMinutes.toFixed(1)} min</div><div className="mt-1 text-sm text-background/60">at {PLANNER_DEFAULTS.chargerKw} kW charging power</div></div>}
          <div className="relative mt-10 h-3 overflow-hidden rounded-full bg-background/10">
            <div className="absolute inset-y-0 left-0 rounded-full bg-volt transition-all duration-500" style={{ width: `${rangeWidth}%` }} />
            <div className="absolute inset-y-0 left-0 border-r-2 border-background transition-all duration-500" style={{ width: `${distanceWidth}%` }} />
          </div>
          <div className="mt-3 flex justify-between text-xs text-background/60"><span>Usable range</span><span>Trip distance</span></div>
          <div className="mt-8 border-t border-background/15 pt-5 font-mono text-xs leading-relaxed text-background/60">
            <div>Usable energy = ({PLANNER_DEFAULTS.socPct}% − {reserve}%) × {PLANNER_DEFAULTS.packKwh} kWh = {plan.usableKwh.toFixed(2)} kWh</div>
            <div className="mt-2">Trip energy = {distance} km × {PLANNER_DEFAULTS.consumptionKwh100km} kWh/100 km = {plan.neededKwh.toFixed(2)} kWh</div>
          </div>
        </section>
      </div>
      <p className="mt-5 text-xs text-muted-foreground">Demonstration with sample vehicle data. The real prototype reads current charge and consumption from local SQLite.</p>
    </main>
  );
}
