import { describe, expect, it } from "vitest";
import { computeTripPlan } from "@/lib/planner";

describe("trip feasibility planner", () => {
  it("keeps a 180 km trip feasible with 70 km margin above the 15% reserve", () => {
    const plan = computeTripPlan(180, 15);
    expect(plan.feasible).toBe(true);
    expect(plan.usableRangeKm).toBe(250);
    expect(plan.marginKm).toBe(70);
    expect(plan.chargeNeededKwh).toBe(0);
  });

  it("requires 11.76 kWh and 14.1 minutes for a 320 km trip", () => {
    const plan = computeTripPlan(320, 15);
    expect(plan.feasible).toBe(false);
    expect(plan.marginKm).toBe(-70);
    expect(plan.chargeNeededKwh).toBe(11.76);
    expect(plan.chargeMinutes).toBe(14.1);
  });

  it("never uses the driver's selected reserve as usable energy", () => {
    const plan = computeTripPlan(20, 50);
    expect(plan.usableKwh).toBe(15.75);
    expect(plan.usableRangeKm).toBe(93.8);
  });
});
