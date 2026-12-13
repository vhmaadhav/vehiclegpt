"""Separate C prompt-processing and decode time using completed server logs."""
import csv
import json
from pathlib import Path
import re
import statistics
import router

ROOT = Path(__file__).resolve().parents[1]
TIMING = re.compile(r"task\s+(-?\d+)\s*\|\s*(prompt eval time|eval time)\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s+tokens")


def main():
    rows = []
    for directory in ("results/ryzen-2g", "results/ryzen-2g-sachin"):
        dest = ROOT / directory
        for path in sorted((dest / "raw").glob("*.jsonl")):
            records = [json.loads(line) for line in path.read_text().splitlines()]
            if not records or "_summary" not in records[-1]:
                continue
            summary = records[-1]["_summary"]
            assert summary["arms"] == list("ABCR"), path
            label = summary["label"]
            c = [r for r in records if r.get("arm") == "C"]
            # C is the last LLM arm, has one request per question, and R makes no requests.
            log = dest / "logs" / f"{label}__cpu2_2g.server.log"
            tasks = {}
            for match in TIMING.finditer(log.read_text(errors="replace")):
                task, kind, milliseconds, tokens = match.groups()
                tasks.setdefault(task, {})[kind] = (float(milliseconds) / 1000, int(tokens))
            complete = [t for t in tasks.values() if "prompt eval time" in t and "eval time" in t]
            timings = complete[-len(c):]
            assert len(timings) == len(c), label
            overhead = [r["latency_s"] - t["prompt eval time"][0] - t["eval time"][0]
                        for r, t in zip(c, timings)]
            assert all(-.05 <= v <= .5 for v in overhead), (label, overhead)
            families = [router.route(r["question"]) for r in c]
            changed = [i == 0 or family != families[i - 1] for i, family in enumerate(families)]
            rows.append(dict(model=label, n=len(c),
                median_prompt_s=statistics.median(t["prompt eval time"][0] for t in timings),
                median_decode_s=statistics.median(t["eval time"][0] for t in timings),
                median_prompt_tokens=statistics.median(t["prompt eval time"][1] for t in timings),
                median_decode_tokens=statistics.median(t["eval time"][1] for t in timings),
                requests_with_300plus_prompt_tokens=sum(t["prompt eval time"][1] >= 300 for t in timings),
                routed_family_changes=sum(changed),
                large_prefills_after_family_change=sum(change and t["prompt eval time"][1] >= 300
                                                      for change, t in zip(changed, timings)),
                large_prefills_without_family_change=sum(not change and t["prompt eval time"][1] >= 300
                                                        for change, t in zip(changed, timings)),
                max_unaccounted_overhead_s=max(overhead)))
    with (ROOT / "results/ryzen-prefill.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Hybrid C latency breakdown", "",
             "Prompt-processing and generation timings are matched to the last 50 model requests "
             "of each completed A/B/C/R run. Their sums are checked against the recorded HTTP "
             "latencies (within 0.5 seconds). Each column is independently median-aggregated, so "
             "the two medians need not sum to the reported end-to-end median.", "",
             "| Model | Median prompt s | Median decode s | Median prompt tokens | Median decode tokens | Prompt >=300 tokens /50 | Large prefill after family change |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(rows, key=lambda r: -r["median_prompt_s"]):
        lines.append(f'| {r["model"]} | {r["median_prompt_s"]:.3f} | {r["median_decode_s"]:.3f} | '
                     f'{r["median_prompt_tokens"]:.0f} | {r["median_decode_tokens"]:.0f} | '
                     f'{r["requests_with_300plus_prompt_tokens"]} | '
                     f'{r["large_prefills_after_family_change"]}/{r["routed_family_changes"]} |')
    lines += ["", "These are observed runtime timings. The benchmark's C prompt appends the routed "
              "family to the system message, and successive questions can change family. Testing "
              "a stable system prompt or a different prefix-cache/checkpoint policy is a separate "
              "optimization experiment; neither is applied to this baseline rerun.", "",
              "Regenerate with `python3 bench/analyze_cpu_prefill.py`. Incomplete runs are excluded."]
    (ROOT / "results/ryzen-prefill.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
