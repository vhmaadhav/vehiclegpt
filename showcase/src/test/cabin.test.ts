import { describe, expect, it } from "vitest";
import { evidenceUnlocked } from "@/lib/cabin";

describe("driving display lock", () => {
  it("hides detailed charts and evidence while driving", () => {
    expect(evidenceUnlocked("driving")).toBe(false);
  });

  it("unlocks detailed charts and evidence while parked", () => {
    expect(evidenceUnlocked("parked")).toBe(true);
  });
});
