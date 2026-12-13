export type Lamp = { code: string; label: string; on: boolean; red?: boolean };

export function LampCluster({ lamps, test }: { lamps: Lamp[]; test: boolean }) {
  return (
    <ul className="grid grid-cols-3 gap-x-3 gap-y-2" aria-label="Warning lamps">
      {lamps.map((l, i) => {
        const lit = test || l.on;
        return (
          <li key={l.code} className="flex items-center gap-2" aria-label={`${l.label} ${lit ? "on" : "off"}`}>
            <span key={lit ? "on" : "off"} className={`size-3.5 shrink-0 rounded-full ${lit ? `${l.red ? "lamp-red" : "lamp-on"} animate-flicker` : "lamp-off"}`} style={{ animationDelay: `${i * 70}ms` }} />
            <span className={`font-mono text-[8px] uppercase tracking-[0.12em] ${lit ? "text-dash-foreground" : "text-dash-muted/70"}`}>{l.code}</span>
          </li>
        );
      })}
    </ul>
  );
}
