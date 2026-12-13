import { describe, expect, it } from "vitest";
import { stagesFromTimings } from "@/components/cluster/FlameBar";

/** The flame bar derives its stages purely from the /api/ask timings object (issue #17 B2). */
describe("stagesFromTimings", () => {
  it("orders the full spoken pipeline ASR -> Router -> LLM -> SQL -> CEL -> TTS", () => {
    const stages = stagesFromTimings(
      {
        vad_ms: 1.4,
        asr_ms: 180.2,
        router_ms: 2.69,
        call_ms: 1092.4,
        query_ms: 4.1,
        card_ms: 0.8,
      },
      640.0,
    );
    expect(stages.map((s) => s.key)).toEqual(["asr", "router", "llm", "tools", "cel", "tts"]);
    expect(stages[0]?.ms).toBeCloseTo(181.6, 5); // asr + vad
    expect(stages[2]?.ms).toBeCloseTo(1092.4, 5);
    expect(stages[5]?.label).toBe("TTS");
  });

  it("shows the deterministic fast-path story: router + tools + cel only, no LLM slice", () => {
    const stages = stagesFromTimings({ router_ms: 2.69, query_ms: 1.9, card_ms: 0.4 });
    expect(stages.map((s) => s.key)).toEqual(["router", "tools", "cel"]);
    expect(stages.reduce((n, s) => n + s.ms, 0)).toBeCloseTo(4.99, 5);
  });

  it("falls back to ttft_ms then model_ms for the LLM slice and skips zero/absent stages", () => {
    expect(stagesFromTimings({ ttft_ms: 300.0, query_ms: 2.0 })[0]?.key).toBe("llm");
    expect(stagesFromTimings({ model_ms: 950.0 })[0]?.key).toBe("llm");
    expect(stagesFromTimings({ router_ms: 0, query_ms: null })).toEqual([]);
  });
});
