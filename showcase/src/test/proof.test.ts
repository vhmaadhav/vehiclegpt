import { describe, expect, it } from "vitest";
import { CERT616, LIMITS, PROOF } from "@/lib/scenarios";

/**
 * The Proof page must show only verified shipped-system numbers. These
 * expectations mirror the committed raw artifacts exactly:
 *   - results/v4_prod/pi5_q4_v4_1_cert616_rerun.json (cert_616_pooled, by_split, hardware)
 *   - results/pi5/demo_v4_1_live_smoke.json (Beat 1 fast-path)
 * If a number here changes, it must change because the raw JSON changed.
 */
describe("proof figures trace to the verified Pi 5 rerun", () => {
  it("shows the shipped cert_616 exact rate: 77.76% (479/616) at L3", () => {
    const tile = PROOF.find((p) => p.value === "77.76");
    expect(tile).toBeDefined();
    expect(tile?.unit).toBe("%");
    expect(tile?.label).toContain("479/616");
    expect(tile?.source).toContain("pi5_q4_v4_1_cert616_rerun.json");
  });

  it("shows the measured cgroup memory peak and cap: 582.64 MiB of 2048 MiB", () => {
    const tile = PROOF.find((p) => p.value === "582.64");
    expect(tile).toBeDefined();
    expect(tile?.label).toContain("2048 MiB cap");
    expect(tile?.label).toContain("zero swap");
  });

  it("shows the measured live fast-path latency: 10.3 ms (Beat 1)", () => {
    const tile = PROOF.find((p) => p.value === "10.3");
    expect(tile).toBeDefined();
    expect(tile?.source).toContain("demo_v4_1_live_smoke.json");
  });

  it("shows the router tile: 82 fast-path bypasses on cert_616 (35 on blind_cert_200), 0 wrong accepts", () => {
    const tile = PROOF.find((p) => p.value === "82");
    expect(tile).toBeDefined();
    expect(tile?.label).toContain("fast-path bypasses on cert_616");
    expect(tile?.label).toContain("35 on blind_cert_200");
    expect(tile?.label).toContain("0 wrong accepts");
    expect(tile?.source).toContain("router_bypass_count=82");
    expect(tile?.source).toContain("router_wrong_count=0");
  });

  it("shows the CAN IDS tile honestly: precision 1.0 with masquerade recall 0% disclosed", () => {
    const tile = PROOF.find((p) => p.value === "1.0" && p.unit === "precision");
    expect(tile).toBeDefined();
    expect(tile?.label).toContain("masquerade recall 0% (disclosed)");
    expect(tile?.source).toContain("milestone6_can_mirgu_eval.json");
    expect(PROOF.some((p) => p.value === "100" && p.unit === "%")).toBe(false);
  });

  it("shows 0 silent-wrong on NHTSA/CAR-bench at L3", () => {
    expect(
      PROOF.some(
        (p) => p.label.includes("NHTSA OOD v2 0/160") && p.label.includes("CAR-bench 0/75"),
      ),
    ).toBe(true);
  });

  it("carries a provenance source for every tile", () => {
    for (const tile of PROOF) {
      expect(tile.source.trim().length, tile.label).toBeGreaterThan(0);
      expect(["measured", "real capture"]).toContain(tile.tier);
    }
  });

  it("does not resurrect the unverified F1 0.967 / 227-trial claim or MiniCPM5 numbers", () => {
    const flat = JSON.stringify({ PROOF, CERT616, LIMITS });
    expect(flat).not.toContain("0.967");
    expect(flat).not.toContain("227");
    expect(flat).not.toContain("MiniCPM5");
    expect(flat).not.toContain("81.7");
    expect(flat).not.toContain("1,247.6");
  });
});

describe("cert_616 ladder", () => {
  it("matches cert_616_pooled from the rerun JSON for every layer", () => {
    expect(CERT616.map((l) => l.exactPct)).toEqual([70.62, 69.81, 76.3, 77.76]);
    expect(CERT616.map((l) => l.silentWrong)).toEqual([74, 70, 30, 29]);
    expect(CERT616.map((l) => l.claimSafePct)).toEqual([87.99, 88.64, 95.13, 95.29]);
  });

  it("peaks at the shipped L3 layer", () => {
    const best = Math.max(...CERT616.map((l) => l.exactPct));
    expect(CERT616[CERT616.length - 1]?.exactPct).toBe(best);
    expect(CERT616[CERT616.length - 1]?.layer).toContain("shipped");
  });
});
