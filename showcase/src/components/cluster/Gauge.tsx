type Props = { value: number; min: number; max: number; label: string; unit: string; tone?: "cyan" | "ember"; size?: number; ticks?: number };

const polar = (r: number, deg: number) => {
  const a = ((deg - 90) * Math.PI) / 180;
  return { x: 100 + r * Math.cos(a), y: 100 + r * Math.sin(a) };
};
const arc = (r: number, a0: number, a1: number) => {
  const s = polar(r, a0), e = polar(r, a1);
  return `M ${s.x} ${s.y} A ${r} ${r} 0 ${a1 - a0 > 180 ? 1 : 0} 1 ${e.x} ${e.y}`;
};

export function Gauge({ value, min, max, label, unit, tone = "cyan", size = 220, ticks = 40 }: Props) {
  const frac = Math.max(0, Math.min(1, (value - min) / (max - min)));
  const to = -135 + frac * 270;
  const color = tone === "cyan" ? "var(--cyan)" : "var(--ember)";
  return (
    <div className="relative" style={{ width: size, height: size }}>
      <svg viewBox="0 0 200 200" className="h-full w-full">
        {Array.from({ length: ticks + 1 }, (_, i) => {
          const d = -135 + (i / ticks) * 270;
          const major = i % 5 === 0;
          const p0 = polar(major ? 78 : 82, d), p1 = polar(88, d);
          const lit = i / ticks <= frac;
          return <line key={i} x1={p0.x} y1={p0.y} x2={p1.x} y2={p1.y} stroke={lit ? color : "var(--border)"} strokeWidth={major ? 2 : 1} />;
        })}
        <path d={arc(94, -135, 135)} fill="none" stroke="var(--border)" strokeWidth="1" />
        <path d={arc(94, -135, to)} fill="none" stroke={color} strokeWidth="2.5" className={tone === "cyan" ? "glow-cyan" : "glow-ember"} />
        <g style={{ transformOrigin: "100px 100px", ["--to" as string]: `${to}deg`, transform: `rotate(${to}deg)`, animation: "needle-sweep 1.6s cubic-bezier(.3,.8,.2,1) both" }}>
          <line x1="100" y1="100" x2="100" y2="30" stroke={color} strokeWidth="2" className={tone === "cyan" ? "glow-cyan" : "glow-ember"} />
        </g>
        <circle cx="100" cy="100" r="5" fill="var(--background)" stroke={color} strokeWidth="1.5" />
      </svg>
      <div className="absolute inset-x-0 bottom-[22%] text-center">
        <div className="font-display text-4xl font-semibold leading-none tabular-nums text-foreground text-glow">{value}<span className="ml-1 text-base text-muted-foreground">{unit}</span></div>
        <div className="mt-1 font-mono text-[10px] tracking-[0.04em] text-muted-foreground">{label}</div>
      </div>
    </div>
  );
}
