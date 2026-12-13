"""Minimal check of the Mach-E decoder on segment A.

Runs decode_rlog.py in isolated mode (python -I) into a temp folder, then checks:
SOC in 0..100 %, battery temperature in -40..80 C, and non-zero frame counts.
"""
import csv
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RLOG = os.path.join(ROOT, "data", "A", "rlog.zst")
DBC = os.path.join(ROOT, "data", "ford_lincoln_base_pt.dbc")
SCHEMA = os.path.join(ROOT, "data", "schema", "cereal")


@pytest.fixture(scope="module")
def decoded(tmp_path_factory):
    out = tmp_path_factory.mktemp("decode_out")
    cmd = [
        sys.executable, "-I", os.path.join(HERE, "decode_rlog.py"),
        "--rlog", RLOG, "--dbc", DBC, "--schema-dir", SCHEMA, "--out", str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out


def _values(path, signal):
    with open(path, newline="") as fh:
        return [float(r["value"]) for r in csv.DictReader(fh)
                if r["signal"] == signal and r["value"].replace(".", "", 1).lstrip("-").isdigit()]


def test_soc_in_range(decoded):
    vals = _values(decoded / "A_signals.csv", "BattTracSoc2_Pc_Actl")
    assert vals, "no numeric SOC samples decoded"
    assert all(0.0 <= v <= 100.0 for v in vals)


def test_battery_temp_in_range(decoded):
    vals = _values(decoded / "A_signals.csv", "BattTrac_Te_Actl")
    assert vals, "no numeric battery temperature samples decoded"
    assert all(-40.0 <= v <= 80.0 for v in vals)


def test_frame_counts_nonzero(decoded):
    with open(decoded / "A_frames.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows, "frame count table is empty"
    assert all(int(r["frames"]) > 0 for r in rows)
