type Props = { state: "idle" | "listening" | "thinking" | "speaking"; onClick: () => void };

export function VoiceOrb({ state, onClick }: Props) {
  const active = state !== "idle";
  const tone = state === "listening" ? "var(--ember)" : "var(--cyan)";
  const label = state === "idle" ? "Push to talk" : state === "listening" ? "Listening" : state === "thinking" ? "Checking" : "Speaking";

  return (
    <button
      onClick={onClick}
      aria-label={state === "listening" ? "Stop listening" : "Ask by voice"}
      className="group relative grid size-48 place-items-center rounded-full outline-hidden focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-4"
    >
      <svg viewBox="0 0 200 200" className={`absolute inset-0 ${state === "thinking" ? "animate-spin-slow" : ""}`} aria-hidden="true">
        <circle cx="100" cy="100" r="76" fill="var(--card)" stroke="var(--foreground)" strokeWidth="1" />
        {Array.from({ length: 60 }, (_, i) => {
          const a = (i / 60) * Math.PI * 2;
          const long = i % 5 === 0;
          const r0 = long ? 82 : 87;
          return (
            <line
              key={i}
              x1={100 + r0 * Math.cos(a)}
              y1={100 + r0 * Math.sin(a)}
              x2={100 + 94 * Math.cos(a)}
              y2={100 + 94 * Math.sin(a)}
              stroke={active && (state !== "thinking" || i % 8 < 4) ? tone : "var(--foreground)"}
              strokeWidth={long ? 2 : 1}
            />
          );
        })}
      </svg>
      <span className={`absolute size-28 rounded-full border border-border rounded-3xl bg-ember shadow-soft transition-transform group-hover:-translate-y-0.5 group-active:translate-y-0 ${active ? "animate-orb" : ""}`} />
      <span className="relative px-5 text-center text-primary-foreground">
        <span className="block font-display text-xl font-bold leading-none tracking-[0.04em]">{label}</span>
        <span className="mt-2 block font-mono text-[8px] tracking-[0.04em] opacity-80">{state === "idle" ? "Local voice input" : "On-device"}</span>
      </span>
    </button>
  );
}
