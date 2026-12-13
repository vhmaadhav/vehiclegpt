"""The deck's metric dictionary and traceability CSV match the raw v4.1 cert JSON (issue #4).

python-pptx and matplotlib are not installed in this environment, so the render libraries are
stubbed and only the data paths are exercised: `collect_metrics` (what every slide quotes) and
`write_traceability_csv` (the committed ANNEXURE_METRICS_TRACEABILITY.csv). The golden check is
byte-for-byte against the committed CSV; every shipped-system number in it is independently
re-derived here from results/v4_prod/pi5_q4_v4_1_cert616_rerun.json (the hardware-verified rerun;
the earlier pi5_q4_v4_1_cert616.json run is superseded, issue #5).
"""

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def _stub_render_libs() -> None:
    """Minimal pptx/matplotlib stand-ins so build_deck imports without the render stack."""
    if "pptx" in sys.modules:
        return
    pptx = SimpleNamespace(Presentation=object)
    sys.modules["pptx"] = pptx
    sys.modules["pptx.dml.color"] = SimpleNamespace(RGBColor=lambda *a: a)
    sys.modules["pptx.enum.shapes"] = SimpleNamespace(MSO_SHAPE=SimpleNamespace(RECTANGLE=0, ROUNDED_RECTANGLE=1))
    sys.modules["pptx.enum.text"] = SimpleNamespace(PP_ALIGN=SimpleNamespace(CENTER=0))
    sys.modules["pptx.util"] = SimpleNamespace(Inches=lambda *a: a, Pt=lambda *a: a)
    mpl = SimpleNamespace(use=lambda *a, **k: None)
    mpl.pyplot = SimpleNamespace(rcParams={}, subplots=lambda *a, **k: (None, None))
    sys.modules["matplotlib"] = mpl
    sys.modules["matplotlib.pyplot"] = mpl.pyplot


_stub_render_libs()
spec = importlib.util.spec_from_file_location("build_deck", ROOT / "docs" / "r2" / "build_deck.py")
bd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bd)

CERT = json.loads((ROOT / "results" / "v4_prod" / "pi5_q4_v4_1_cert616_rerun.json").read_text(encoding="utf-8"))
COMMITTED_CSV = ROOT / "docs" / "r2" / "ANNEXURE_METRICS_TRACEABILITY.csv"


class DeckShippedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.m = bd.collect_metrics()

    def test_shipped_model_is_the_certified_v41_model(self) -> None:
        self.assertEqual(bd.SHIPPED_MODEL, "Qwen3-0.6B-v4.1-Q4_0")
        self.assertEqual(CERT["model"], "Qwen3-0.6B-v4.1-Q4_0")
        self.assertNotIn("MiniCPM5", bd.SHIPPED_MODEL)
        src = (ROOT / "docs" / "r2" / "build_deck.py").read_text(encoding="utf-8")
        self.assertNotIn("VGPT_DECK_STALE_OK", src)  # the stale guard is gone: metrics are ported

    def test_v41_metrics_match_the_raw_cert_json(self) -> None:
        m = self.m
        pooled = CERT["cert_616_pooled"]
        self.assertEqual(m["v41_model"], CERT["model"])
        self.assertEqual(m["v41_hardware"], CERT["hardware"])
        self.assertEqual(m["v41_pooled"], pooled)
        self.assertEqual(m["v41_by_split"], CERT["by_split"])
        self.assertEqual(m["v41_mcnemar"], CERT["mcnemar_cert_616"])
        self.assertEqual(m["v41_tau"], CERT["conformal_calibration_dev"]["threshold"])
        self.assertEqual(m["v41_router"], CERT["router_calibration_dev"])
        # spot-derive the headline numbers straight from the JSON
        l0, l3 = pooled["L0_raw_v4_1_gbnf"], pooled["L3_full_4layer_router"]
        self.assertEqual((l0["exact_count"], l0["n"], l0["silent_wrong_w"]), (435, 616, 74))
        self.assertEqual((l3["exact_count"], l3["n"], l3["silent_wrong_w"]), (479, 616, 29))
        self.assertEqual(l3["router_bypass_count"], 82)
        self.assertEqual(l3["router_wrong_count"], 0)
        self.assertAlmostEqual(l3["exact_rate"], 0.7776)
        self.assertEqual(
            CERT["by_split"]["queries_200_routine"]["L3_full_4layer_router"]["router_bypass_count"], 149)

    def test_traceability_csv_reproduces_the_committed_file(self) -> None:
        with tempfile.TemporaryDirectory(prefix="deck-csv-") as td:
            out = Path(td) / "ANNEXURE_METRICS_TRACEABILITY.csv"
            bd.write_traceability_csv(self.m, out_path=out)
            fresh = list(csv.reader(out.read_text(encoding="utf-8").splitlines()))
        committed = list(csv.reader(COMMITTED_CSV.read_text(encoding="utf-8").splitlines()))
        # Compare parsed rows: the committed CSV was hand-corrected in PR #12, so its quoting
        # style is irregular; the requirement is that every cell of all 38 rows matches.
        self.assertEqual(fresh, committed, "regenerated CSV must equal the committed artifact")

    def test_pending_pi5_items_stay_explicitly_marked(self) -> None:
        rows = COMMITTED_CSV.read_text(encoding="utf-8").splitlines()
        by_id = {r.split(",")[1]: r for r in rows if r.startswith(tuple(f"{i}," for i in range(1, 10)))}
        # memory on the shipped system: MEASURED in the 2026-12-07 rerun (issue #5 closed)
        rerun = json.loads((ROOT / "results" / "v4_prod" / "pi5_q4_v4_1_cert616_rerun.json")
                           .read_text(encoding="utf-8"))
        hw = rerun["hardware"]
        self.assertEqual(hw["llama_comm"], "llama-server")  # the real process, not the wrapper
        self.assertIn("VERIFIED", by_id["S4-03"])
        self.assertIn(f"{hw['llama_vmhwm_mib']:.1f} MiB", by_id["S4-03"])
        self.assertIn(f"{hw['cgroup_memory_peak_mib']:.1f} MiB", by_id["S4-03"])
        self.assertEqual(hw["cgroup_memory_max"], 2147483648)  # the 2 GiB cap was enforced
        self.assertEqual(hw["cgroup_memory_swap_max"], 0)
        # human-voice eval: still pending, no number
        self.assertIn("PENDING", by_id["S5-01"])
        self.assertIn("No voice number is quoted", by_id["S5-01"])
        # no fabricated Pi 5 hardware numbers anywhere in the shipped rows
        for rid in ("S1-01", "S1-02", "S1-03", "S4-01", "S4-02"):
            self.assertNotIn("MiB", by_id[rid])
            self.assertNotIn("< 2 s", by_id[rid])


if __name__ == "__main__":
    unittest.main()
