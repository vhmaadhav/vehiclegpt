/** Thin circular state-of-charge ring; fills slowly on mount. */
export function ChargeRing({ value, size = 220, warn = false }: { value: number; size?: number; warn?: boolean }) {
  const r = 46, c = 2 * Math.PI * r;
  return (
    <svg viewBox="0 0 100 100" width={size} height={size} className="-rotate-90" aria-hidden="true">
      <circle cx="50" cy="50" r={r} fill="none" stroke="var(--border)" strokeWidth="1.5" />
      <circle cx="50" cy="50" r={r} fill="none" stroke={warn ? "var(--ember)" : "var(--volt-ink)"} strokeWidth="2.5" strokeLinecap="round"
        strokeDasharray={c} strokeDashoffset={c * (1 - value / 100)} style={{ transition: "stroke-dashoffset 1.6s cubic-bezier(.2,.7,.2,1), stroke .4s" }} />
    </svg>
  );
}
