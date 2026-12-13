from pathlib import Path

import pytest

# Both modules import modal (and data.py pydantic) at module level: skip without them.
mc = pytest.importorskip("carbench.modal_carbench")
data = pytest.importorskip("carbench.native.data")

BASE = [
    "vllm",
    "serve",
    "{hf}",
    "--served-model-name",
    "{hf}",
    "--host",
    "127.0.0.1",
    "--port",
    "8000",
    "--dtype",
    "bfloat16",
    "--max-model-len",
    "32768",
    "--gpu-memory-utilization",
    "0.90",
    "--enable-auto-tool-choice",
    "--tool-call-parser",
    "{parser}",
    "--default-chat-template-kwargs",
    '{"enable_thinking": {think}}',
]


def _expected(hf: str, parser: str, think: str, extra: list[str]) -> list[str]:
    return [
        a.replace("{hf}", hf).replace("{parser}", parser).replace("{think}", think) for a in BASE
    ] + extra


def test_vllm_command_is_identical_to_pre_refactor_for_every_key() -> None:
    assert mc.vllm_argv(mc.MODELS["qwen3-0.6b"]) == _expected(
        "Qwen/Qwen3-0.6B", "hermes", "false", []
    )
    assert mc.vllm_argv(mc.MODELS["qwen3-1.7b"]) == _expected(
        "Qwen/Qwen3-1.7B", "hermes", "false", []
    )
    assert mc.vllm_argv(mc.MODELS["qwen3.5-0.8b"]) == _expected(
        "Qwen/Qwen3.5-0.8B", "qwen3_coder", "false", []
    )
    assert mc.vllm_argv(mc.MODELS["lfm2-1.2b-tool"]) == _expected(
        "LiquidAI/LFM2-1.2B-Tool", "lfm2", "false", []
    )
    assert mc.vllm_argv(mc.MODELS["qwen3-32b-think-anchor"]) == _expected(
        "Qwen/Qwen3-32B", "hermes", "true", ["--reasoning-parser", "qwen3"]
    )
    assert mc.MODELS["qwen3-32b-think-anchor"] == mc.ModelSpec(
        "Qwen/Qwen3-32B", "hermes", thinking=True, gpu="A100-80GB", reasoning_parser="qwen3"
    )


def test_scrub_redacts_only_matching_files(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "run.log").write_text("GET /?key=SECRET123 failed")
    (tmp_path / "sub" / "meta.json").write_text("{}")
    assert mc.scrub_tree(str(tmp_path), "SECRET123") == 1
    assert (tmp_path / "run.log").read_text() == "GET /?key=<REDACTED> failed"
    assert (tmp_path / "sub" / "meta.json").read_text() == "{}"
    assert mc.scrub_tree(str(tmp_path), "") == 0


def _row(tid: str, split: str, instr: str, acts: list[tuple[str, dict[str, object]]]):
    actions = [{"name": n, "kwargs": k} for n, k in acts]
    return data.Row(config="base", split=split, task_id=tid, instruction=instr, actions=actions)


def test_decontam_drops_exact_instruction_and_exact_actions_only() -> None:
    test = [_row("t1", "test", "Turn the fan up.", [("set_fan_speed", {"level": 3})])]
    train = [
        _row("a", "train", "turn the FAN up!", [("x", {})]),  # same instruction after normalising
        _row("b", "train", "Make it cooler.", [("set_fan_speed", {"level": 3})]),  # same actions
        _row("c", "train", "Open the sunroof please now.", [("open", {})]),
    ]
    assert [r.task_id for r in data.decontam(train, test)] == ["c"]


def test_boilerplate_eight_grams_do_not_drop() -> None:
    boiler = "you are a car assistant and must follow the wiki rules carefully for every request"
    test = [_row("t", "test", boiler + " radio on", [("radio", {})])]
    train = [_row("tr", "train", boiler + " sunroof open", [("sunroof", {})])]
    assert [r.task_id for r in data.decontam(train, test)] == ["tr"]


def test_canon_ignores_kwarg_order_and_norm_strips_punctuation() -> None:
    assert data.canon([{"name": "f", "kwargs": {"x": 1, "y": 2}}]) == data.canon(
        [{"kwargs": {"y": 2, "x": 1}, "name": "f"}]
    )
    assert data.norm("Hello, WORLD!") == "hello world"


def test_tool_call_arguments_become_dicts() -> None:
    as_text = data.Fn.model_validate({"name": "f", "arguments": '{"a": 1}'})
    as_dict = data.Fn.model_validate({"name": "f", "arguments": {"a": 1}})
    assert as_text.model_dump() == as_dict.model_dump() == {"name": "f", "arguments": {"a": 1}}
