type Props = {
  value: number; min: number; max: number; label: string; unit: string;
  major?: number; warnFrom?: number; size?: number; sweeping?: boolean; readout?: string;
};

const START = -135, END = 135;

export function NeedleDial({ value, min, max, label, unit, major = 5, warnFrom, size = 200, sweeping = false, readout }: Props) {
  const frac = Math.max(0, Math.min(1, (value - min) / (max - min)));
  const angle = sweeping ? END : START + frac * (END - START);
  const r = 86;
  const ticks = major * 5;
  const polar = (deg: number, rad: number) => {
    const a = ((deg - 90) * Math.PI) / 180;
    return [100 + rad * Math.cos(a), 100 + rad * Math.sin(a)] as const;
  };
  const warnStart = warnFrom !== undefined ? START + ((warnFrom - min) / (max - min)) * (END - START) : null;
  const arc = (a0: number, a1: number, rad: number) => {
    const [x0, y0] = polar(a0, rad); const [x1, y1] = polar(a1, rad);
    return `M ${x0} ${y0} A ${rad} ${rad} 0 ${a1 - a0 > 180 ? 1 : 0} 1 ${x1} ${y1}`;
  };

  return (
    <div className="dial-bezel relative shrink-0 rounded-full" style={{ width: size, height: size, padding: size * 0.07 }} role="img" aria-label={`${label}: ${readout ?? value} ${unit}`}>
      <svg viewBox="0 0 200 200" className="size-full overflow-visible">
        <circle cx="100" cy="100" r="96" fill="var(--dash)" />
        {warnStart !== null && <path d={arc(warnStart, END, r - 4)} stroke="var(--ember)" strokeWidth="7" fill="none" />}
        {Array.from({ length: ticks + 1 }, (_, i) => {
          const deg = START + (i / ticks) * (END - START);
          const big = i % 5 === 0;
          const [x0, y0] = polar(deg, big ? r - 14 : r - 8);
          const [x1, y1] = polar(deg, r);
          return <line key={i} x1={x0} y1={y0} x2={x1} y2={y1} stroke="var(--dash-foreground)" strokeWidth={big ? 2.4 : 1} opacity={big ? 1 : 0.6} />;
        })}
        {Array.from({ length: major + 1 }, (_, i) => {
          const deg = START + (i / major) * (END - START);
          const [x, y] = polar(deg, r - 27);
          const v = Math.round(min + (i / major) * (max - min));
          return <text key={i} x={x} y={y + 4} textAnchor="middle" className="font-display" fontSize="13" fontWeight="700" fill="var(--dash-foreground)">{v}</text>;
        })}
        <text x="100" y="66" textAnchor="middle" className="font-mono" fontSize="7" letterSpacing="1.5" fill="var(--dash-muted)">{label.toUpperCase()}</text>
        <text x="100" y="150" textAnchor="middle" className="font-display" fontSize="26" fontWeight="800" fill="var(--lamp)">{readout ?? Math.round(value)}</text>
        <text x="100" y="163" textAnchor="middle" className="font-mono" fontSize="7" letterSpacing="1.5" fill="var(--dash-muted)">{unit}</text>
        <g style={{ transform: `rotate(${angle}deg)`, transformOrigin: "100px 100px", transition: sweeping ? "transform .9s cubic-bezier(.5,0,.3,1)" : "transform 1.1s cubic-bezier(.34,1.56,.64,1)" }}>
          <polygon points="98,112 102,112 100.6,22 99.4,22" fill="var(--ember)" />
        </g>
        <circle cx="100" cy="100" r="11" fill="var(--alloy)" stroke="var(--dash)" strokeWidth="2" />
        <circle cx="100" cy="100" r="3" fill="var(--dash)" />
      </svg>
      <div className="pointer-events-none absolute inset-[7%] rounded-full bg-linear-to-b from-dash-foreground/12 via-transparent to-transparent" />
    </div>
  );
}
