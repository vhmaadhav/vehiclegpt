"""Golden checks: --dry-run prints the command lines the old Pi scripts ran.

Expected strings come from the removed bench/pi5_retune_fa_kv_grid.py, bench/pi5_v4_fa_latency.py,
bench/eval_latency_ab_pi5._start_server and the run_retune_pi5.sh / run_v4_pi5.sh wrappers.

unittest-native (no pytest dependency): stdout is captured with redirect_stdout, subprocess is
sabotaged with mock.patch so a dry run that tried to start anything fails loudly.
"""

import io
import subprocess
import unittest
from contextlib import redirect_stdout
from unittest import mock

from bench import pi5_experiments as exp
from bench import pi5_ops as ops

CAP = "systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p AllowedCPUs=2-3"
HEAD = "BIN -m M --host 127.0.0.1 --port {} -ngl 0 -t 2 --jinja -np 1"
TUNE = "-lm dio -fa {} --poll 100 --cache-reuse 32"
GRID_TAIL = {"q8_0": " -b 64 -ub 64 -ctk q8_0 -ctv q8_0", "f16": " -b 64 -ub 64"}


def dry_run(*args: str) -> list[str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        ret = exp.main([*args, "--binary", "BIN", "--model", "M", "--out", "o", "--dry-run"])
    assert ret == 0
    return buf.getvalue().splitlines()


class Pi5OpsGoldenTests(unittest.TestCase):
    def test_grid_lines_match_old_cell_flags(self) -> None:
        expected = [
            f"{HEAD.format(18991)} -c 512 {TUNE.format(fa)}{GRID_TAIL[kv]} --slot-save-path <slot-dir>"
            for fa, kv in (("on", "q8_0"), ("on", "f16"), ("off", "q8_0"), ("off", "f16"))
        ]
        self.assertEqual(dry_run("grid"), expected)

    def test_v4_lines_match_old_latency_script(self) -> None:
        expected = [f"{HEAD.format(18981)} -c 1024 {TUNE.format(fa)}" for fa in ("on", "off")]
        self.assertEqual(dry_run("v4"), expected)

    def test_bench_line_matches_old_wrapper(self) -> None:
        expected = f"{CAP} BIN -m M -t 2 -p 256 -n 16 -fa 0,1 -r 3 -o json"
        self.assertEqual(dry_run("bench"), [expected])
        self.assertEqual(" ".join(ops.CAP), CAP)

    def test_dry_run_starts_nothing(self) -> None:
        def boom(*_a: object, **_k: object) -> None:
            raise AssertionError

        with mock.patch.object(subprocess, "Popen", boom), mock.patch.object(subprocess, "run", boom):
            for name in ("grid", "v4", "bench"):
                self.assertTrue(dry_run(name))

    def test_percentile_interpolates_like_the_old_q(self) -> None:
        self.assertEqual(ops.pct([1.0, 2.0, 3.0, 4.0], 0.5), 2.5)
        self.assertEqual(ops.pct([], 0.95), 0.0)


if __name__ == "__main__":
    unittest.main()
