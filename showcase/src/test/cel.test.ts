import { describe, expect, it } from "vitest";
import { normalizeCel } from "@/lib/api";

/** The CEL provenance drawer parses the server's ledger record verbatim (issue #17 B3). */
describe("normalizeCel", () => {
  it("parses claim_id, sha256_digest and the dataset licence chips", () => {
    const cel = normalizeCel({
      claim_id: "CLM-3f59017ea44b",
      vehicle_id: "ev_diag",
      calculation_method: "rollup_daily_mean",
      verification_status: "verified",
      sha256_digest: "9b5dcf9aebca6dfa5f4d9fef4cf7aade50127a1f012907f76e7c65373d7ea2a2",
      time_interval: { start: "2026-10-03", end: "2026-10-07" },
      source_dataset: [
        {
          id: "synthetic-diag-v1",
          kind: "synthetic",
          name: "EV diagnostics fleet, 28 days (seed 101)",
          licence: "Project-generated data; no third-party licence",
          revision: "demo/synth_diag.py seed=101",
          sha256: "ee431749a7699a10fddabbd00d4bf1a56bd305fe24b34e4a0c5fc71e5d153ce1",
        },
      ],
      qsig_decision: "sufficient",
      qsig_reliability: 1.0,
    });
    expect(cel?.claim_id).toBe("CLM-3f59017ea44b");
    expect(cel?.sha256_digest).toContain("9b5dcf9a");
    expect(cel?.time_start).toBe("2026-10-03");
    expect(cel?.source_dataset).toHaveLength(1);
    expect(cel?.source_dataset[0]?.licence).toContain("no third-party licence");
    expect(cel?.qsig_reliability).toBe(1.0);
  });

  it("returns null when the server runs without --cel", () => {
    expect(normalizeCel(null)).toBeNull();
    expect(normalizeCel({})).toBeNull();
  });
});
