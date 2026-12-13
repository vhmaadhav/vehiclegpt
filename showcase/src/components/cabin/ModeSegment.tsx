export function ModeSegment<T extends string>({ value, options, onChange, label }: { value: T; options: { id: T; label: string }[]; onChange: (v: T) => void; label: string }) {
  return (
    <div role="radiogroup" aria-label={label} className="pointer-events-auto inline-flex gap-0.5 rounded-full border border-background/50 bg-background/65 p-1 shadow-soft backdrop-blur-xl">
      {options.map((o) => (
        <button key={o.id} role="radio" aria-checked={value === o.id} onClick={() => onChange(o.id)}
          className={`rounded-full px-4 py-2 text-xs font-medium outline-hidden ring-ring transition-all duration-300 focus-visible:ring-2 sm:px-5 sm:text-sm ${value === o.id ? "bg-foreground text-background shadow-soft" : "text-muted-foreground hover:bg-card/70 hover:text-foreground"}`}>
          {o.label}
        </button>
      ))}
    </div>
  );
}
