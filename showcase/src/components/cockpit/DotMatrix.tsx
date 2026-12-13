/** Amber dot-matrix strip; renders text in an inset segmented screen. */
export function DotMatrix({ lines, label }: { lines: string[]; label: string }) {
  return (
    <div className="matrix-screen w-full min-w-0 rounded-sm px-4 py-3" role="status" aria-label={label}>
      {lines.map((l, i) => (
        <div key={i + l} className="animate-rise line-clamp-2 font-mono text-[13px] uppercase leading-6 tracking-[0.18em] text-lamp text-lamp-glow sm:text-[15px]" style={{ animationDelay: `${i * 90}ms` }}>{l}</div>
      ))}
    </div>
  );
}
