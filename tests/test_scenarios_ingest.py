"""Scenario timeline -> ingest replay format -> in-process decode in vsl-wt-ingest.

The ingest tree is imported from VSL_INGEST_DIR (default: the sibling worktree). Nothing is
written there. The test is skipped when that tree is not present.
"""
from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scenarios import engine as E  # noqa: E402
from scenarios import to_ingest  # noqa: E402

INGEST_DIR = os.environ.get("VSL_INGEST_DIR", "/home/maadhav/Documents/Development/vsl-wt-ingest")


@unittest.skipUnless(os.path.isdir(os.path.join(INGEST_DIR, "ingest")), "vsl-wt-ingest is not present")
class TestIngestReplay(unittest.TestCase):
    def test_converted_dtc_storm_decodes_with_no_unrouted_or_decode_errors(self):
        if INGEST_DIR not in sys.path:
            sys.path.insert(0, INGEST_DIR)
        from ingest.replay import InProcessLink, Pipeline, make_adapters, run_replay

        scn = E.load_scenario(os.path.join(ROOT, "scenarios", "yaml", "dtc_storm_someip_outage.yaml"))
        neutral = E.simulate(scn)["records"]
        converted, report = to_ingest.convert(neutral)
        self.assertGreater(report["records_out"], 0)

        pipe = Pipeline(InProcessLink(), make_adapters(), conn=None)
        run_replay(converted, pipe, speed=None)
        pipe.finish(quiet_s=0.05)

        self.assertEqual(pipe.unrouted, 0)
        self.assertEqual(sum(pipe.decode_errors.values()), 0, dict(pipe.decode_errors))
        self.assertGreater(sum(pipe.normalised.values()), 0)
        self.assertGreater(pipe.normalised["uds"], 0)
        self.assertGreater(pipe.normalised["qnx"], 0)
        self.assertGreater(pipe.normalised["someip"], 0)


if __name__ == "__main__":
    unittest.main()
