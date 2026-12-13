export function StatTile({ label, value, unit, note, active, warn, onClick }: { label: string; value: string; unit?: string; note: string; active?: boolean; warn?: boolean; onClick?: () => void }) {
  return (
    <button onClick={onClick} aria-pressed={active}
      className={`group min-w-0 rounded-3xl p-5 text-left outline-hidden ring-ring transition-all duration-300 focus-visible:ring-2 ${active ? "bg-card shadow-soft" : "bg-transparent hover:bg-card/60"}`}>
      <div className="flex items-center justify-between gap-2 text-sm text-muted-foreground">
        <span className="truncate">{label}</span>
        <span className={`size-1.5 shrink-0 rounded-full ${warn ? "bg-ember animate-breathe" : active ? "bg-volt-ink" : "bg-border"}`} />
      </div>
      <div className="tnum mt-3 text-3xl font-light tracking-[-0.03em]">{value}<span className="ml-1 text-base text-muted-foreground">{unit}</span></div>
      <div className={`mt-1 truncate text-xs ${warn ? "text-ember" : "text-muted-foreground"}`}>{note}</div>
      <div className="mt-4 h-px overflow-hidden bg-border/70">
        <div className={`h-full origin-left transition-transform duration-500 ${warn ? "w-full bg-ember" : active ? "w-full bg-volt-ink" : "w-0 bg-foreground group-hover:w-1/4"}`} />
      </div>
    </button>
  );
}
