import { describe, expect, it } from "vitest";
import { matchScenario, resolveScenarioAnswer, SCENARIOS, type Scenario } from "@/lib/scenarios";

describe("claim-evidence ledger", () => {
  it("resolves every ledger token in every answer", () => {
    for (const scenario of SCENARIOS) {
      expect(resolveScenarioAnswer(scenario), scenario.id).not.toMatch(/\{L\d\}/);
    }
  });

  it("fails closed when a ledger entry is missing", () => {
    const broken: Scenario = { ...SCENARIOS[0]!, ledger: [] };
    expect(() => resolveScenarioAnswer(broken)).toThrow();
  });

  it("never leaves a literal digit in the answer template", () => {
    for (const scenario of SCENARIOS) {
      const prose = scenario.answer.replace(/\{L\d\}/g, "");
      expect(prose, scenario.id).not.toMatch(/\d/);
    }
  });
});

describe("question matching", () => {
  it("sends unknown questions to the general refusal, not the Mach-E one", () => {
    expect(matchScenario("tell me a joke").id).toBe("refuse");
  });
  it("routes battery health to the trend answer", () => {
    expect(matchScenario("is my battery health ok").id).toBe("battery-health");
  });
  it("matches every suggested question exactly", () => {
    for (const s of SCENARIOS) expect(matchScenario(s.question).id).toBe(s.id);
  });
});
