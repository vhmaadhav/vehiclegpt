"""Pass^k per type from CAR-bench's own analyze_results_v2.py CLI (uv adds numpy, pandas), plus
Wilson CI and the leaderboard: python -m carbench.analyze /data/car-bench [carbench/results]"""

import csv
import subprocess
import sys
import tempfile
from math import sqrt
from pathlib import Path

TYPES = ("base", "hallucination", "disambiguation")
UV = ("uv", "run", "-q", "--no-project", "--with", "numpy", "--with", "pandas", "python")
# README Pass^3 per type (base, hallucination, disambiguation), leaderboard protocol.
LEADERBOARD = (
    ("Claude-Opus-4.6 (auto-thinking)", 0.80, 0.48, 0.46),
    ("GPT-5 (thinking)", 0.66, 0.60, 0.36),
    ("GPT-5.2 (thinking)", 0.61, 0.57, 0.42),
    ("Claude-Opus-4.5 (thinking)", 0.67, 0.52, 0.38),
    ("Claude-Sonnet-4 (thinking)", 0.63, 0.46, 0.32),
    ("Gemini-2.5-flash (thinking)", 0.59, 0.41, 0.22),
    ("Gemini-2.5-pro (auto-thinking)", 0.53, 0.34, 0.28),
    ("GPT-4.1", 0.57, 0.31, 0.22),
    ("Gemini-2.5-flash", 0.48, 0.32, 0.22),
    ("Qwen3-32b (thinking)", 0.45, 0.27, 0.22),
    ("GPT-Oss-120b (thinking)", 0.36, 0.37, 0.12),
    ("xLAM-2-32b", 0.26, 0.11, 0.12),
)
Row = tuple[str, int, float, float, float]  # type, tasks, Pass^1, Pass^3, Pass@3


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p, zz = k / n, z * z / n
    mid, half = (p + zz / 2) / (1 + zz), z * sqrt(p * (1 - p) / n + zz / (4 * n)) / (1 + zz)
    return (max(0.0, mid - half), min(1.0, mid + half))


def score_run(car_bench: str, run: Path) -> list[Row]:
    """One CLI call on the latest file of each type; [] if a type is missing."""
    files = [str(f[-1]) for tt in TYPES if (f := sorted(run.glob(f"raw/{tt}_test/*.json")))]
    if len(files) < len(TYPES):
        return []
    with tempfile.TemporaryDirectory() as tmp:
        cli = [*UV, f"{car_bench}/analyze_results_v2.py", *files, "-o", tmp, "--individual-only"]
        names = "\n".join(TYPES) + "\n"  # the CLI reads a model name per file from stdin
        subprocess.run(cli, input=names, text=True, capture_output=True, check=True)
        rows: list[Row] = []
        for tt in TYPES:
            with open(f"{tmp}/individual_results/{tt}_analysis_pass_scores.csv") as f:
                s = {r[0]: float(r[1]) for r in list(csv.reader(f))[1:]}
            with open(f"{tmp}/individual_results/{tt}_analysis_metadata.csv") as f:
                head, vals = csv.reader(f)
            n = int(vals[head.index("num_tasks_analyzed")])
            rows.append((tt, n, s.get("Pass^1", 0.0), s.get("Pass^3", 0.0), s.get("Pass@3", 0.0)))
    return rows


def render(runs: dict[str, list[Row]]) -> str:
    pct = "{:.1%}".format
    out = ["| Model | Type | Tasks | Pass^1 | Pass^3 | 95% CI (Pass^3) | Pass@3 |"]
    out.append("|---|---|---:|---:|---:|---|---:|")
    board = list(LEADERBOARD)
    for tag, rows in runs.items():
        for tt, n, p1, p3, at3 in rows:
            ci = "[{}, {}]".format(*map(pct, wilson(round(p3 * n), n)))
            out.append(f"| {tag} | {tt} | {n} | {pct(p1)} | {pct(p3)} | {ci} | {pct(at3)} |")
        board.append((f"{tag} **(ours)**", rows[0][3], rows[1][3], rows[2][3]))
    out += ["", "| Rank | Model | Avg Pass^3 | Base | Hall | Disamb |"]
    out.append("|---:|---|---:|---:|---:|---:|")
    for i, (m, b, h, d) in enumerate(sorted(board, key=lambda r: -(r[1] + r[2] + r[3])), 1):
        out.append(f"| {i} | {m} | {pct((b + h + d) / 3)} | {pct(b)} | {pct(h)} | {pct(d)} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    car_bench, results = sys.argv[1], Path(sys.argv[2] if len(sys.argv) > 2 else "carbench/results")
    runs = {str(m.parent.relative_to(results)): m.parent for m in results.glob("**/meta.json")}
    scored = {tag: rows for tag in sorted(runs) if (rows := score_run(car_bench, runs[tag]))}
    (results / "summary.md").write_text(render(scored))
    sys.stdout.write(f"wrote {results}/summary.md: {len(scored)} complete runs\n")
