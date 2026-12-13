"""The Round 2 submission deck carries only certified-rerun figures and no superseded or forbidden wording.

Runs without python-pptx: the committed PPTX is read as a ZIP and its slide and notes text is
scanned for the builder's BANNED patterns; the traceability CSV is checked against the raw JSON;
file sizes (< 5.0 MB), 16:9 widescreen dimensions, official branding & chart media, and portal
duplicate outputs are verified.
"""

import ast
import csv
import json
import re
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "docs" / "teliport" / "round2" / "submission"
BUILDER = SUB / "build_r2_deck.py"
PPTX = SUB / "Maadhav_HighestInTheRoom_KPRIET.pptx"
PDF = SUB / "Maadhav_HighestInTheRoom_KPRIET.pdf"
PPTX_PORTAL = SUB / "Maadhav V H_Highest in the Room_KPRIET.pptx"
PDF_PORTAL = SUB / "Maadhav V H_Highest in the Room_KPRIET.pdf"
TRACE = SUB / "DECK_TRACEABILITY.csv"
CERT = "results/v4_prod/pi5_q4_v4_1_cert616_rerun.json"
MAX_BYTES = 5 * 1024 * 1024  # 5.0 MB TELIPORT hard limit


def _banned() -> list[str]:
    tree = ast.parse(BUILDER.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "BANNED" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("BANNED list not found in builder")


def _deck_text() -> str:
    with zipfile.ZipFile(PPTX) as z:
        parts = [n for n in z.namelist() if re.match(r"ppt/(slides|notesSlides)/\w+\.xml$", n)]
        return "\n".join(" ".join(re.findall(r"<a:t>([^<]*)</a:t>", z.read(n).decode("utf-8"))) for n in parts)


class SubmissionDeckTests(unittest.TestCase):
    def test_ten_slides(self) -> None:
        with zipfile.ZipFile(PPTX) as z:
            slides = [n for n in z.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)]
        self.assertEqual(len(slides), 10)

    def test_widescreen_16_9_and_media_present(self) -> None:
        with zipfile.ZipFile(PPTX) as z:
            pres = ET.fromstring(z.read("ppt/presentation.xml"))
            ns = {"p": "http://schemas.openxmlformats.org/presentationml/2006/main"}
            sz = pres.find("p:sldSz", ns)
            self.assertIsNotNone(sz)
            cx, cy = int(sz.attrib["cx"]), int(sz.attrib["cy"])
            self.assertAlmostEqual(cx, 12192000, delta=1000)
            self.assertAlmostEqual(cy, 6858000, delta=1000)
            media = [n for n in z.namelist() if n.startswith("ppt/media/") and n.endswith(".png")]
            # 2 official logos (TELIPORT S4 + TATA ELXSI) + 4 bespoke 250-DPI charts
            self.assertGreaterEqual(len(media), 6)

    def test_formats_and_size_under_5mb(self) -> None:
        for path in (PPTX, PDF, PPTX_PORTAL, PDF_PORTAL):
            self.assertTrue(path.is_file(), f"missing submission file: {path.name}")
            size = path.stat().st_size
            self.assertGreater(size, 50_000, f"suspiciously tiny file: {path.name}")
            self.assertLess(size, MAX_BYTES, f"{path.name} exceeds 5.0 MB TELIPORT cap ({size} bytes)")
        self.assertEqual(PPTX.read_bytes(), PPTX_PORTAL.read_bytes())
        self.assertEqual(PDF.read_bytes(), PDF_PORTAL.read_bytes())

    def test_no_banned_wording(self) -> None:
        text = _deck_text()
        for pat in _banned():
            self.assertIsNone(re.search(pat, text, flags=re.I), pat)

    def test_builder_never_reads_superseded_run(self) -> None:
        # a quoted path is a load; the docstring may name the superseded file to say it is never read
        self.assertNotRegex(BUILDER.read_text(encoding="utf-8"), r"[\"']results/v4_prod/pi5_q4_v4_1_cert616\.json[\"']")

    def test_headline_figures_trace_to_the_rerun(self) -> None:
        cert = json.loads((ROOT / CERT).read_text(encoding="utf-8"))
        l3 = cert["cert_616_pooled"]["L3_full_4layer_router"]
        with TRACE.open(encoding="utf-8") as fh:
            rows = {r["label"]: r for r in csv.DictReader(fh)}
        self.assertEqual(rows["L3 exact count"]["value_on_slide"], str(l3["exact_count"]))
        self.assertEqual(rows["L3 silent-wrong"]["value_on_slide"], str(l3["silent_wrong_w"]))
        self.assertEqual(rows["L3 exact rate"]["value_on_slide"], "77.76%")
        self.assertEqual(rows["cgroup peak MiB"]["value_on_slide"], f"{cert['hardware']['cgroup_memory_peak_mib']:.2f}")
        for r in rows.values():
            self.assertTrue((ROOT / r["source_json"]).is_file(), r["source_json"])
        text = _deck_text()
        for label in ("L3 exact rate", "L3 W/A", "pooled L3 p95", "routine p95", "cgroup peak MiB"):
            self.assertIn(rows[label]["value_on_slide"], text, label)

    def test_case_study_5_rubric_and_video_parity(self) -> None:
        text = _deck_text()
        # Core Case Study 5 Expected Outputs & Evaluation Criteria + Video Parity anchors
        for needle in (
            "ISOLATION WALL",
            "COVESA VSS",
            "SQLite WAL",
            "Qwen3-0.6B",
            "CAR-bench",
            "AutoHack",
            "GSN",
            "AVENIR",
            "70.6%",
            "77.76%",
            "18 confident wrong",
        ):
            self.assertIn(needle, text, f"missing expected anchor: {needle}")


if __name__ == "__main__":
    unittest.main()
