import { useState } from "react";
import { click } from "@/lib/sound";

type Props = { label: string; code: string; on: boolean; onChange: (on: boolean) => void; guarded?: boolean };

/** Aircraft-style bat toggle with an optional flip-up guard. */
export function ToggleSwitch({ label, code, on, onChange, guarded = false }: Props) {
  const [open, setOpen] = useState(!guarded);
  return (
    <div className="flex w-[78px] flex-col items-center gap-2">
      <div className="relative grid h-[92px] w-[58px] place-items-center rounded-sm alloy-plate">
        <span className="screw absolute left-1 top-1 size-1.5 rounded-full" /><span className="screw absolute right-1 bottom-1 size-1.5 rounded-full" />
        <span className={`absolute top-2 size-1.5 rounded-full ${on ? "lamp-on" : "lamp-off"}`} />
        <button
          role="switch"
          aria-checked={on}
          aria-label={label}
          disabled={!open}
          onClick={() => { click(); onChange(!on); }}
          className="relative mt-3 h-14 w-7 rounded-full bg-dash shadow-[inset_0_2px_4px_black] outline-hidden focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed"
        >
          <span className="absolute left-1/2 top-1/2 size-4 -translate-x-1/2 -translate-y-1/2 rounded-full bg-alloy" />
          <span
            className="absolute left-1/2 top-1/2 h-8 w-3 origin-bottom rounded-full bg-linear-to-r from-alloy via-dash-foreground to-alloy shadow-md transition-transform duration-150"
            style={{ transform: `translate(-50%, -100%) rotate(${on ? 0 : 180}deg)`, transformOrigin: "50% 100%" }}
          />
        </button>
        {guarded && (
          <button
            aria-label={open ? `Close ${label} guard` : `Lift ${label} guard`}
            onClick={() => { click(0.7); setOpen(!open); }}
            className="absolute inset-x-1 bottom-1 top-6 origin-top rounded-sm border-2 border-ember/90 bg-ember/35 transition-transform duration-300 outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
            style={{ transform: open ? "perspective(200px) rotateX(-115deg)" : "none" }}
          >
            <span className="sr-only">guard</span>
            <span className="absolute inset-x-2 top-1/2 h-px bg-ember" />
          </button>
        )}
      </div>
      <span className="dymo px-1.5 py-0.5 font-mono text-[8px] uppercase tracking-[0.14em]">{code}</span>
    </div>
  );
}
