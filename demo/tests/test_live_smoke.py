"""Live smoke test against a real llama-server. Skipped unless both variables are set:

  VEHICLEGPT_LLAMA_BIN=/path/to/llama-server  VEHICLEGPT_MODEL=/path/to/MiniCPM5-1B-Q8_0.gguf
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest

from demo import smoke_live
from demo.tests import helpers

BIN = os.environ.get("VEHICLEGPT_LLAMA_BIN")
MODEL = os.environ.get("VEHICLEGPT_MODEL")


@unittest.skipUnless(BIN and MODEL, "set VEHICLEGPT_LLAMA_BIN and VEHICLEGPT_MODEL to run")
class LiveSmoke(unittest.TestCase):
    def test_ten_bench_questions_with_real_model(self):
        db = helpers.demo_db()
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "smoke.json")
            smoke_live.main(["--binary", BIN, "--model", MODEL, "--db", db, "--out", out])
            with open(out, encoding="utf-8") as fh:
                data = json.load(fh)
        helpers.cleanup()
        self.assertEqual(data["n"], 10)
        self.assertEqual(data["model_path"], 10)
        self.assertGreaterEqual(data["answer_correct"], 8, data)


if __name__ == "__main__":
    unittest.main()
