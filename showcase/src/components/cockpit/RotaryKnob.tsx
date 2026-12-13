import { useRef } from "react";
import { click } from "@/lib/sound";

type Props = { options: string[]; index: number; onChange: (i: number) => void; label: string };

const SPAN = 240;

/** Detented rotary selector: drag, scroll wheel or arrow keys. */
export function RotaryKnob({ options, index, onChange, label }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const n = options.length;
  const step = n > 1 ? SPAN / (n - 1) : 0;
  const angle = -SPAN / 2 + index * step;
  const set = (i: number) => { const c = Math.max(0, Math.min(n - 1, i)); if (c !== index) { click(1.2); onChange(c); } };

  function fromPointer(x: number, y: number) {
    const r = ref.current?.getBoundingClientRect(); if (!r) return;
    let deg = (Math.atan2(x - (r.left + r.width / 2), -(y - (r.top + r.height / 2))) * 180) / Math.PI;
    deg = Math.max(-SPAN / 2, Math.min(SPAN / 2, deg));
    set(Math.round((deg + SPAN / 2) / step));
  }

  return (
    <div className="relative size-[170px] shrink-0">
      {options.map((_, i) => {
        const a = ((-SPAN / 2 + i * step - 90) * Math.PI) / 180;
        return (
          <button key={i} aria-label={`Select ${options[i]}`} onClick={() => set(i)}
            className={`absolute grid size-6 -translate-x-1/2 -translate-y-1/2 place-items-center font-mono text-[9px] ${i === index ? "text-lamp text-lamp-glow" : "text-dash-muted"}`}
            style={{ left: 85 + 76 * Math.cos(a), top: 85 + 76 * Math.sin(a) }}>{String(i + 1).padStart(2, "0")}</button>
        );
      })}
      <div
        ref={ref}
        role="slider"
        tabIndex={0}
        aria-label={label}
        aria-valuemin={1}
        aria-valuemax={n}
        aria-valuenow={index + 1}
        aria-valuetext={options[index]}
        onKeyDown={(e) => { if (e.key === "ArrowRight" || e.key === "ArrowUp") { e.preventDefault(); set(index + 1); } if (e.key === "ArrowLeft" || e.key === "ArrowDown") { e.preventDefault(); set(index - 1); } }}
        onWheel={(e) => set(index + (e.deltaY > 0 ? 1 : -1))}
        onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); fromPointer(e.clientX, e.clientY); }}
        onPointerMove={(e) => { if (e.buttons) fromPointer(e.clientX, e.clientY); }}
        className="dial-bezel absolute left-1/2 top-1/2 size-[112px] -translate-x-1/2 -translate-y-1/2 cursor-grab touch-none rounded-full outline-hidden focus-visible:ring-2 focus-visible:ring-ring active:cursor-grabbing"
      >
        <div className="absolute inset-[10px] rounded-full bg-[repeating-conic-gradient(var(--alloy)_0_4deg,var(--dash)_4deg_8deg)] transition-transform duration-200" style={{ transform: `rotate(${angle}deg)` }}>
          <div className="absolute inset-[8px] rounded-full alloy-plate" />
          <div className="absolute left-1/2 top-[10px] h-6 w-1 -translate-x-1/2 rounded-full bg-ember" />
        </div>
      </div>
    </div>
  );
}
