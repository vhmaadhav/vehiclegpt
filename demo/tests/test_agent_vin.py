"""A VIN typed into a question never reaches the prompt, the answer, or the logs (privacy/ pseudonym)."""
from __future__ import annotations

import datetime as dt
import logging
import os
import tempfile
import unittest

from demo.agent import loop as L
from demo.agent import normalise as norm
from demo.agent import prompt
from demo.tests import helpers
from demo.tests.test_agent_loop import BATTERY_CALL, NOW, ScriptedModel

VIN = "5YJ3E1EA7KF317000"


class VinScrubTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._saved = os.environ.get("VEHICLEGPT_DEVICE_KEY")
        os.environ["VEHICLEGPT_DEVICE_KEY"] = os.path.join(self._tmp.name, "device.key")

    def tearDown(self):
        if self._saved is None:
            os.environ.pop("VEHICLEGPT_DEVICE_KEY", None)
        else:
            os.environ["VEHICLEGPT_DEVICE_KEY"] = self._saved
        self._tmp.cleanup()

    def test_vin_becomes_the_privacy_pseudonym(self):
        text, n = norm.scrub_vins(f"battery temp for {VIN} between 2026-10-03 and 2026-10-07")
        self.assertEqual(n, 1)
        self.assertNotIn(VIN, text)
        self.assertNotIn(VIN.lower(), text)
        self.assertRegex(text, r"VEH-[0-9A-F]{16}")

    def test_same_vin_same_pseudonym_and_no_vin_is_untouched(self):
        a, _ = norm.scrub_vins(VIN)
        b, _ = norm.scrub_vins(VIN.lower())
        self.assertEqual(a, b)
        self.assertEqual(norm.scrub_vins("plain question")[0], "plain question")

    def test_invalid_vin_letters_are_not_scrubbed(self):
        # I, O and Q are not allowed in ISO 3779 VINs, so this 17-character token is not a VIN.
        self.assertEqual(norm.scrub_vins("IIIIIIIIIIIIIIIII")[1], 0)

    def test_normalised_question_and_prompt_have_no_raw_vin(self):
        n = norm.normalise(f"battery temperature for {VIN} from 2026-10-03 to 2026-10-07", dt.date(2026, 10, 21))
        self.assertNotIn(VIN, n.text)
        self.assertNotIn(VIN, n.original)
        for change in n.changes:
            self.assertNotIn(VIN, change)
        text = "\n".join(m["content"] for m in prompt.build_messages(n.text))
        self.assertNotIn(VIN, text)


class VinLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.runner = staticmethod(L.default_run_tool(cls.db, "synthetic"))
        cls._tmp = tempfile.TemporaryDirectory()
        cls._saved = os.environ.get("VEHICLEGPT_DEVICE_KEY")
        os.environ["VEHICLEGPT_DEVICE_KEY"] = os.path.join(cls._tmp.name, "device.key")

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()
        if cls._saved is None:
            os.environ.pop("VEHICLEGPT_DEVICE_KEY", None)
        else:
            os.environ["VEHICLEGPT_DEVICE_KEY"] = cls._saved
        cls._tmp.cleanup()

    def test_vin_question_never_reaches_model_or_logs(self):
        model = ScriptedModel([BATTERY_CALL])
        loop = L.AgentLoop(model=model, run_tool=self.runner, reference_day=dt.date(2026, 10, 21), now_iso=NOW)
        question = f"battery temperature for {VIN} between 2026-10-03 and 2026-10-07"

        class Capture(logging.Handler):
            def __init__(self):
                super().__init__()
                self.text = []

            def emit(self, record):
                self.text.append(record.getMessage())

        cap = Capture()
        logging.getLogger().addHandler(cap)
        try:
            res = loop.ask(question)
        finally:
            logging.getLogger().removeHandler(cap)
            loop.close()
        all_text = "\n".join(m["content"] for msgs in model.call_messages + model.stream_messages for m in msgs)
        self.assertNotIn(VIN, all_text)
        self.assertNotIn(VIN, res.normalised)
        self.assertNotIn(VIN, "\n".join(cap.text))
        self.assertNotIn(VIN, str(res.changes))


if __name__ == "__main__":
    unittest.main()
