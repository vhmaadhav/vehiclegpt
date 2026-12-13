type State = "idle" | "listening" | "thinking" | "speaking";

/** Big guarded mushroom button with a VU needle that reacts while active. */
export function PushToTalk({ state, onPress }: { state: State; onPress: () => void }) {
  const active = state !== "idle";
  const label = state === "idle" ? "Talk" : state === "listening" ? "Listening" : state === "thinking" ? "Checking" : "Speaking";
  return (
    <div className="flex flex-col items-center gap-3">
      <div className="matrix-screen relative h-10 w-36 overflow-hidden rounded-t-full" aria-hidden="true">
        {Array.from({ length: 9 }, (_, i) => <span key={i} className="absolute bottom-0 left-1/2 h-9 w-px origin-bottom bg-dash-muted/60" style={{ transform: `translateX(-50%) rotate(${-60 + i * 15}deg)` }} />)}
        <span className={`absolute bottom-0 left-1/2 h-9 w-0.5 origin-bottom bg-ember transition-transform ${active ? "animate-[vu_.35s_ease-in-out_infinite_alternate]" : ""}`} style={{ transform: "translateX(-50%) rotate(-55deg)" }} />
      </div>
      <button onClick={onPress} aria-label={state === "listening" ? "Stop listening" : "Ask by voice"}
        className="dial-bezel group relative grid size-32 place-items-center rounded-full outline-hidden focus-visible:ring-2 focus-visible:ring-ring">
        <span className={`absolute inset-4 rounded-full border-b-4 border-dash bg-ember transition-transform group-active:translate-y-1 group-active:border-b-0 ${active ? "lamp-red" : ""}`} />
        <span className="relative text-center text-primary-foreground">
          <span className="block font-display text-lg font-black uppercase leading-none tracking-[0.06em]">{label}</span>
          <span className="mt-1 block font-mono text-[7px] uppercase tracking-[0.18em] opacity-80">on-device</span>
        </span>
      </button>
    </div>
  );
}
