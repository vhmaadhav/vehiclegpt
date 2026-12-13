import type { LiveAsk } from "@/lib/api";

/**
 * Clickable CEL provenance drawer (issue #17 B3): the claim's ledger record the
 * server attaches with --cel — template_sql, row_count, sha256_digest and the
 * source-dataset licence chips — collapsed behind one disclosure so the answer
 * stays glance-safe while every number stays auditable.
 */
export function CelProvenance({ live }: { live: LiveAsk }) {
  const cel = live.cel;
  if (!cel) return null;
  const verified = live.cel_passed === true;
  return (
    <details className="group border border-border rounded-2xl bg-background open:bg-muted/40">
      <summary className="flex cursor-pointer list-none items-center justify-between gap-3 px-4 py-3 font-mono text-[9px] tracking-[0.04em] text-muted-foreground select-none">
        <span className="flex items-center gap-1.5">
          <span className="size-1.5 rounded-full bg-cyan" />
          CEL provenance · {cel.claim_id ?? "claim"}
        </span>
        <span className={`shrink-0 rounded-full border px-2 py-0.5 ${verified ? "border-cyan/60 text-cyan" : "border-border text-muted-foreground"}`}>
          {verified ? "verified" : (cel.verification_status ?? "recorded")}
        </span>
      </summary>
      <div className="space-y-2 border-t border-border px-4 py-3 font-mono text-[9px] leading-relaxed text-muted-foreground">
        <div className="grid grid-cols-[auto_1fr] gap-x-3">
          <span>template_sql</span>
          <span className="truncate text-foreground/80">{live.sql_template ?? cel.calculation_method ?? "n/a"}</span>
          <span>row_count</span>
          <span className="text-foreground/80">{live.row_count != null ? live.row_count.toLocaleString() : "n/a"}</span>
          <span>window</span>
          <span className="text-foreground/80">
            {cel.time_start ?? "?"} → {cel.time_end ?? "?"}
          </span>
          <span>sha256</span>
          <span className="truncate text-foreground/80" title={cel.sha256_digest ?? undefined}>
            {cel.sha256_digest ?? "n/a"}
          </span>
          <span>qsig</span>
          <span className="text-foreground/80">
            {cel.qsig_decision ?? "n/a"}
            {cel.qsig_reliability != null ? ` · reliability ${cel.qsig_reliability.toFixed(2)}` : ""}
          </span>
        </div>
        {cel.source_dataset.length > 0 && (
          <div className="flex flex-wrap gap-1.5 pt-1">
            {cel.source_dataset.map((d) => (
              <span
                key={d.id ?? d.name ?? "dataset"}
                className="rounded-full bg-muted px-2 py-0.5 text-[8px] text-foreground/80"
                title={`${d.name ?? d.id ?? ""} · ${d.licence ?? ""}${d.sha256 ? ` · ${d.sha256.slice(0, 12)}…` : ""}`}
              >
                {d.kind ?? "dataset"} · {d.licence ?? "licence n/a"}
              </span>
            ))}
          </div>
        )}
      </div>
    </details>
  );
}
