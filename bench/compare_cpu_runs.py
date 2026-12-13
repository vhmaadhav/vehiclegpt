"""Combine both Ryzen matrices without altering their measurements."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [("Additional", "bench/cpu_candidates.json", "results/ryzen-2g"),
           ("Original", "bench/sachin_candidates.json", "results/ryzen-2g-sachin")]


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", default="results/ryzen-comparison.md")
    ap.add_argument("--csv", default="results/ryzen-comparison.csv")
    args = ap.parse_args()
    rows = []
    for group, manifest_path, directory in SOURCES:
        manifest = json.loads((ROOT / manifest_path).read_text())
        dest = ROOT / directory
        summary = dest / "summary.csv"
        measured = list(csv.DictReader(summary.open())) if summary.exists() else []
        failure_file = dest / "failures.json"
        failures = json.loads(failure_file.read_text()) if failure_file.exists() else []
        for model in manifest["models"]:
            label = model["label"]
            result = next((r for r in measured if r["model"] == label and r["arm"] == "C"), None)
            failure = next((f for f in failures if f["model"] == label), None)
            row = dict(model=label, group=group, status="pending", valid_pct="", answer_pct="",
                       p50_s="", p95_s="", peak_container_mib="", runtime=model.get("runtime", "upstream"))
            if result:
                row.update({k: result[k] for k in ("valid_pct", "answer_pct", "p50_s", "p95_s",
                                                 "peak_container_mib")})
                row["status"] = "complete"
            elif failure:
                row["status"] = failure.get("reason", "runtime_failure")
            rows.append(row)
    rows.sort(key=lambda r: (r["status"] != "complete", -float(r["answer_pct"] or -1),
                             float(r["p50_s"] or "inf"), r["model"]))
    output_csv = ROOT / args.csv
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    completed = sum(r["status"] == "complete" for r in rows)
    pending = sum(r["status"] == "pending" for r in rows)
    failed = len(rows) - completed - pending
    lines = ["# Ryzen comparison: original seven and additional five variants", "",
             f"Completed: {completed}/12. Failed attempts: {failed}. Pending: {pending}.", "",
             "All measured rows use the same Ryzen AI 7 350 x86-64 host, two physical cores, "
             "two inference/prompt threads, context 4096, temperature 0, thinking disabled, "
             "CPU-only inference, 2 GiB memory and no swap. These are not ARM timings. "
             "Each matrix uses the same original first 50 synthetic questions, prompts and scoring, "
             "with A/B/C/R in the same order. The matrices were run sequentially, not interleaved; "
             "a single pass does not establish latency stability.", "",
             "## Hybrid method C (router plus per-tool schema)", "",
             "Peak memory is across the full A/B/C/R run, including loading. Failures have no accuracy "
             "or latency result; a dash is not zero accuracy. Original indicates the seven variants "
             "selected by Sachin; Additional indicates the five new configurations.", "",
             "| Model | Set | Valid % | Answer % | Median s | p95 s | Peak MiB | Outcome |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        values = [f'{float(r[k]):.3f}' if k in ("p50_s", "p95_s") and r[k] else
                  f'{float(r[k]):.1f}' if r[k] else "—" for k in
                  ("valid_pct", "answer_pct", "p50_s", "p95_s", "peak_container_mib")]
        lines.append(f'| {r["model"]} | {r["group"]} | ' + " | ".join(values) + f' | {r["status"]} |')
    lines += ["", "The unchanged router misroutes four questions, so C tool-choice accuracy is 92% "
              "for every completed model. Correct-answer scoring uses deterministic tool results; "
              "consult tool and argument accuracy in the full matrices as well.", "",
              "The Prism models require a separate pinned runtime (prism-b10787-73bfe6c); the others "
              "use upstream b11819. All use CPU-only artifacts and `--load-mode none`. A 2 GiB "
              "application/container budget does not include a complete target-board operating system.", "",
              "## Original CPU numbers and this rerun", "",
              "The source CPU rows also use the first 50 questions. Their latency was measured on "
              "Sachin's Intel laptop and without this enforced memory budget, so the values below "
              "are historical context, not a controlled CPU speedup comparison.", "",
              "| Original variant | Sachin C answer % | Ryzen C answer % | Ryzen outcome |",
              "|---|---:|---:|---|"]
    original = list(csv.DictReader((ROOT / "results/summary.csv").open()))
    for r in rows:
        if r["group"] != "Original":
            continue
        ref = next((x for x in original if x["model"] == r["model"] and x["config"] == "cpu2"
                    and x["arm"] == "C"), None)
        previous = f'{float(ref["answer"]):.0f}' if ref else "not measured"
        current = f'{float(r["answer_pct"]):.0f}' if r["answer_pct"] else "—"
        lines.append(f'| {r["model"]} | {previous} | {current} | {r["status"]} |')
    lines += ["", "## Evidence and reproduction", "",
              "- [Additional five: all methods](ryzen-2g/summary.md)",
              "- [Original seven rerun: all methods and failure outcomes](ryzen-2g-sachin/summary.md)",
              "- [Original seven protocol](../docs/SACHIN_RERUN.md)",
              "- [Additional candidates and protocol](../docs/CPU_PROXY.md)",
              "- Per-question records, runtime logs, worker metadata and container inspection records "
              "are retained alongside each matrix.", "",
              "Regenerate this comparison with `python3 bench/compare_cpu_runs.py`. No existing "
              "measurement is overwritten by the comparison generator."]
    (ROOT / args.out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
