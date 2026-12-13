import shutil
import subprocess
from pathlib import Path

import pytest

from carbench import analyze

CAR_BENCH = Path("/data/car-bench")
PINNED = "ce6dc9d08f4ff81eb4c1a5c317aff25112ee950b"


def test_wilson_and_render_are_consistent() -> None:
    lo, hi = analyze.wilson(5, 10)
    assert round(lo, 4) == 0.2366 and round(hi, 4) == 0.7634
    rows = [
        ("base", 50, 0.4, 0.4, 0.6),
        ("hallucination", 50, 0.1, 0.1, 0.2),
        ("disambiguation", 25, 0.1, 0.1, 0.2),
    ]
    md = analyze.render({"tiny": rows})
    assert "| tiny | base | 50 | 40.0% | 40.0% | [27.6%, 53.8%] | 60.0% |" in md
    assert "| tiny **(ours)** | 20.0% | 40.0% | 10.0% | 10.0% |" in md


def test_leaderboard_reproduces_readme_average() -> None:
    name, b, h, d = analyze.LEADERBOARD[0]
    assert name.startswith("Claude-Opus-4.6")
    assert round((b + h + d) / 3, 2) == 0.58
    assert "| 1 | Claude-Opus-4.6 (auto-thinking) | 58.0% | 80.0% | 48.0% | 46.0% |" in (
        analyze.render({})
    )


@pytest.mark.skipif(
    not (CAR_BENCH / "analyze_results_v2.py").exists(), reason="needs /data/car-bench checkout"
)
def test_score_run_matches_upstream_cli_on_committed_results(tmp_path: Path) -> None:
    head = subprocess.run(
        [shutil.which("git") or "git", "-C", str(CAR_BENCH), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    assert head == PINNED
    run = tmp_path / "run"
    for tt in analyze.TYPES:
        src = sorted((CAR_BENCH / "results" / f"{tt}_test").glob("*.json"))[-1]
        (run / "raw" / f"{tt}_test").mkdir(parents=True)
        shutil.copy(src, run / "raw" / f"{tt}_test" / src.name)
    rows = analyze.score_run(str(CAR_BENCH), run)
    # Upstream CLI on the same files: base Pass^1 84.0%, Pass^3 78.0%, Pass@3 92.0%.
    assert rows == [
        ("base", 50, pytest.approx(0.84), pytest.approx(0.78), pytest.approx(0.92)),
        ("hallucination", 50, pytest.approx(0.54), pytest.approx(0.40), pytest.approx(0.74)),
        ("disambiguation", 25, pytest.approx(0.68), pytest.approx(0.52), pytest.approx(0.88)),
    ]
    assert analyze.score_run(str(CAR_BENCH), tmp_path / "missing") == []
