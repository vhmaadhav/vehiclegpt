"""The demo's model call is the bench's arm F on every bench question, except for the channel wrap.

Both sides run against a recording stand-in for llama-server that renders the chat messages as
text. The demo moves the bench's instructions into the trusted system channel (after the channel
preamble) and sends the question as quoted data in <question>. Everything else must match the bench
exactly: the scaffold heads, every grammar, every n_predict, and the arguments produced from the
same reply. The test checks that the only difference is that wrap.
"""
from __future__ import annotations

import json
import os
from unittest import mock
import unittest

from demo.tests import helpers  # noqa: F401  (puts ROOT and bench on sys.path)

import compact  # noqa: E402  (bench/compact.py)
import router  # noqa: E402  (bench/router.py)
import run_eval  # noqa: E402  (bench/run_eval.py)
from demo.pipeline import Pipeline  # noqa: E402


_RULES_MODE = mock.patch.dict(os.environ, {"VGPT_MODE": "rules"})


def setUpModule():
    """Bench arm-F parity is a rules-mode pipeline property; model-first prompts: test_agent_loop."""
    _RULES_MODE.start()


def tearDownModule():
    _RULES_MODE.stop()

QUERIES = os.path.join(helpers.ROOT, "data", "queries.jsonl")


def load_queries():
    with open(QUERIES, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def reply_for(query):
    """A reply function: for each grammar, the gold value(s) if they fit it, else a catalogue value.

    The router can pick a family other than the gold one, so the reply must still fit the grammar.
    """
    a = query["gold"]["arguments"]

    def reply(grammar):
        event = a.get("event_type", "ADAS_DISENGAGE")
        signal = a.get("signal", "speed_kmh")
        if "signal" in grammar and "ADAS_DISENGAGE" in grammar:
            return ' "%s", "signal": "%s"' % (event, signal)
        if "ADAS_DISENGAGE" in grammar:
            return ' "%s"' % event
        return ' "%s"' % signal
    return reply


class RecordingServer:
    """Same method names and return shapes as run_eval.LLM (bench) and demo.llm.LlamaClient (demo).

    Each class returns its own shape, so the adapters below pick the right one.
    """

    def __init__(self, reply, bench_shape):
        self.reply = reply
        self.bench_shape = bench_shape
        self.bos_text = None
        self.last_timings = {}
        self.messages = []
        self.prompts, self.grammars, self.n_predicts = [], [], []

    def _render(self, messages):
        return "<render>" + json.dumps(messages, ensure_ascii=False) + "</render>"

    def apply_template(self, messages, timeout=60):
        self.messages.append(messages)
        prompt = self._render(messages)
        return (prompt, 0.0) if self.bench_shape else prompt

    def complete(self, prompt, grammar, n_predict=24, timeout=300):
        self.prompts.append(prompt)
        self.grammars.append(grammar)
        self.n_predicts.append(n_predict)
        out = self.reply(grammar)
        return (out, 0.0, {}) if self.bench_shape else (out, {})


class PromptParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()

    def assertChannelWrapOnly(self, demo, bench, question, tails=True):
        """Demo messages = bench messages with the trusted preamble and the quoted question; prompts differ
        only where those messages are rendered."""
        from prompt_channels import TRUSTED_PREAMBLE, question_block
        self.assertEqual(len(demo.messages), 1)
        self.assertEqual(len(bench.messages), 1)
        d_msgs, b_msgs = demo.messages[0], bench.messages[0]
        self.assertEqual(d_msgs[0]["content"], TRUSTED_PREAMBLE + "\n\n" + b_msgs[0]["content"])
        self.assertEqual(d_msgs[1]["content"], question_block(question))
        if not tails:
            return
        d_render = demo._render(d_msgs)
        b_render = bench._render(b_msgs)
        self.assertEqual(len(demo.prompts), len(bench.prompts))
        for d_prompt, b_prompt in zip(demo.prompts, bench.prompts):
            self.assertTrue(b_prompt.startswith(b_render))
            self.assertEqual(d_prompt, d_render + b_prompt[len(b_render):])

    @classmethod
    def tearDownClass(cls):
        helpers.cleanup()

    def test_demo_call_equals_bench_arm_f_on_all_bench_questions(self):
        queries = load_queries()
        self.assertEqual(len(queries), 200)
        checked = 0
        for q in queries:
            question, family = q["question"], router.route(q["question"])
            slots, _reason = compact.extract_slots(question, family)
            self.assertIsNotNone(slots, q["id"])  # arm F falls back to arm C here; not compared
            with self.subTest(id=q["id"]):
                bench = RecordingServer(reply_for(q), bench_shape=True)
                bench_pred, _lat, error, _fb = run_eval.arm_scaffold_f(bench, question)
                self.assertIsNone(error)
                self.assertIsNotNone(bench_pred)

                demo = RecordingServer(reply_for(q), bench_shape=False)
                pipe = Pipeline(self.db, llm=demo)
                args = pipe._model_args(question, family, slots)

                self.assertChannelWrapOnly(demo, bench, question)
                self.assertEqual(demo.grammars, bench.grammars)
                self.assertEqual(demo.n_predicts, bench.n_predicts)
                self.assertEqual(json.dumps(args, sort_keys=True),
                                 json.dumps(bench_pred["arguments"], sort_keys=True))
                checked += 1
        self.assertEqual(checked, 200)

    def test_rule_questions_change_only_the_event_slot(self):
        # Where the keyword rule fires, the messages stay arm F's; find_events makes no model call,
        # and signal_before_event asks for the signal alone with the event type already in the head.
        from demo.pipeline import event_type_from_rule
        fired = 0
        for q in load_queries():
            question, family = q["question"], router.route(q["question"])
            rule = event_type_from_rule(question)
            if rule is None or family not in ("find_events", "signal_before_event"):
                continue
            fired += 1
            slots, _reason = compact.extract_slots(question, family)
            with self.subTest(id=q["id"]):
                bench = RecordingServer(reply_for(q), bench_shape=True)
                run_eval.arm_scaffold_f(bench, question)
                demo = RecordingServer(reply_for(q), bench_shape=False)
                args = Pipeline(self.db, llm=demo)._model_args(question, family, slots, event_type=rule)
                self.assertEqual(args["event_type"], rule)
                if family == "find_events":
                    self.assertEqual(demo.messages, [])  # no model call at all
                    self.assertEqual(demo.prompts, [])
                else:
                    # the event type is written in the head, so only the messages are compared here
                    self.assertChannelWrapOnly(demo, bench, question, tails=False)
                    self.assertEqual(demo.grammars, [compact.SIGNAL_Q_GRAMMAR])
                    self.assertTrue(demo.prompts[0].endswith(
                        '"event_type": "%s", "signal":' % rule))
        self.assertGreater(fired, 0)

    def test_template_request_matches_bench_arm_c_and_f(self):
        # Thinking off and reasoning none, as bench/run_eval.LLM.apply_template sends them.
        import inspect
        from demo import llm as llmlib
        src_demo = inspect.getsource(llmlib.LlamaClient.apply_template)
        src_bench = inspect.getsource(run_eval.LLM.apply_template)
        for needle in ('"reasoning_effort": "none"', '"enable_thinking": False'):
            self.assertIn(needle, src_demo)
            self.assertIn(needle, src_bench)
        self.assertIsNone(llmlib.LlamaClient("http://127.0.0.1:1").bos_text)  # keep the <s> text


if __name__ == "__main__":
    unittest.main()
