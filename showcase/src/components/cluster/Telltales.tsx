const items = [
  { code: "BT_HI", label: "Battery temp", on: true },
  { code: "TPMS", label: "Tyre RL", on: true, soft: true },
  { code: "ABS", label: "ABS", on: false },
  { code: "12V", label: "Aux battery", on: false },
  { code: "MOT", label: "Motor", on: false },
];

export function Telltales() {
  return (
    <div className="flex flex-wrap justify-center gap-2">
      {items.map((t) => (
        <div key={t.code} className={`flex items-center gap-2 border px-2.5 py-1 font-mono text-[9px] tracking-[0.04em] ${t.on ? "border-ember bg-ember text-primary-foreground" : "border-border text-muted-foreground/60"}`}>
          <span className={`size-1.5 ${t.on ? `bg-primary-foreground ${t.soft ? "" : "animate-blink"}` : "bg-border"}`} />
          {t.code}<span className={`hidden sm:inline ${t.on ? "text-primary-foreground/75" : "text-muted-foreground"}`}>{t.label}</span>
        </div>
      ))}
    </div>
  );
}
