"""CAR-bench test split for small open models on Modal: vLLM, run.py, Gemini user simulator.

modal run carbench/modal_carbench.py::probe_models
modal run carbench/modal_carbench.py::smoke --model-key qwen3-0.6b     # 27 episodes
modal run --detach carbench/modal_carbench.py::full --model-key qwen3-0.6b --concurrency 8
"""

import http.client
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import modal

CARBENCH_REPO = "https://github.com/CAR-bench/car-bench"
CARBENCH_COMMIT = "ce6dc9d08f4ff81eb4c1a5c317aff25112ee950b"
CAR_BENCH_DIR = "/opt/car-bench"
VLLM_VERSION = "0.34.0"
PORT = 8000
GEMINI_USER_MODEL = "gemini-3.7-flash"
TASK_TYPES = ("base", "hallucination", "disambiguation")


@dataclass(frozen=True, slots=True)
class ModelSpec:
    hf_id: str
    tool_parser: str
    thinking: bool
    gpu: str
    reasoning_parser: str | None = None


MODELS = {
    "qwen3-0.6b": ModelSpec("Qwen/Qwen3-0.6B", "hermes", thinking=False, gpu="A10G"),
    "qwen3-1.7b": ModelSpec("Qwen/Qwen3-1.7B", "hermes", thinking=False, gpu="A10G"),
    "qwen3.5-0.8b": ModelSpec("Qwen/Qwen3.5-0.8B", "qwen3_coder", thinking=False, gpu="A10G"),
    "lfm2-1.2b-tool": ModelSpec("LiquidAI/LFM2-1.2B-Tool", "lfm2", thinking=False, gpu="A10G"),
    "qwen3-32b-think-anchor": ModelSpec(
        "Qwen/Qwen3-32B", "hermes", thinking=True, gpu="A100-80GB", reasoning_parser="qwen3"
    ),
}

# Child process, so this file imports no third-party code. Exit 0 only if LiteLLM, the way
# run.py calls it, gets the tool call back from the vLLM server.
GATE_SNIPPET = """
import sys
from litellm import completion
tool = {"type": "function", "function": {"name": "set_fan_speed", "description": "Set fan speed.",
        "parameters": {"type": "object", "properties": {"level": {"type": "integer"}}}}}
msgs = [{"role": "user", "content": "Set the fan speed to level 3."}]
reply = completion(model=sys.argv[1], custom_llm_provider="hosted_vllm", messages=msgs,
                   tools=[tool], temperature=0.0).choices[0].message
sys.exit(0 if any(c.function.name == "set_fan_speed" for c in reply.tool_calls or []) else 1)
"""

app = modal.App("carbench-small-models")
results_vol = modal.Volume.from_name("carbench-results", create_if_missing=True)
hf_cache_vol = modal.Volume.from_name("carbench-hf-cache", create_if_missing=True)
SECRETS = [modal.Secret.from_name("carbench-gemini")]  # always attached; key never printed
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(f"vllm=={VLLM_VERSION}", "openai>=1.40", "huggingface_hub")
    .run_commands(
        f"git clone {CARBENCH_REPO} {CAR_BENCH_DIR}",
        f"cd {CAR_BENCH_DIR} && git checkout {CARBENCH_COMMIT} && pip install -e .",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0", "PYTHONUNBUFFERED": "1"})
)


@dataclass(frozen=True, slots=True)
class RunResult:
    tag: str
    aborted: str | None
    rc: dict[str, int]
    gpu_seconds: int
    scrubbed_files: int


def vllm_argv(spec: ModelSpec) -> list[str]:
    flags = (
        f"vllm serve {spec.hf_id} --served-model-name {spec.hf_id} --host 127.0.0.1 --port {PORT} "
        "--dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.90 "
        f"--enable-auto-tool-choice --tool-call-parser {spec.tool_parser}"
    ).split()
    think = ["--default-chat-template-kwargs", json.dumps({"enable_thinking": spec.thinking})]
    reason = ["--reasoning-parser", spec.reasoning_parser] if spec.reasoning_parser else []
    return flags + think + reason


def scrub_tree(root: str, secret: str) -> int:
    """Replace the secret with <REDACTED> in every file under root. Returns files changed."""
    if not secret:
        return 0
    hits = [p for p in Path(root).rglob("*") if p.is_file() and secret.encode() in p.read_bytes()]
    for p in hits:
        p.write_bytes(p.read_bytes().replace(secret.encode(), b"<REDACTED>"))
    return len(hits)


def _wait_for_vllm(proc: subprocess.Popen[bytes], log_path: str) -> None:
    deadline = time.time() + 1200
    while time.time() < deadline and proc.poll() is None:
        conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
        try:
            conn.request("GET", "/v1/models")
            if conn.getresponse().status == 200:
                return
        except OSError:
            time.sleep(5)
        finally:
            conn.close()
    proc.kill()
    message = f"vLLM not ready (rc={proc.poll()}); see {log_path}"
    raise RuntimeError(message)


@app.function(
    image=image,
    gpu="A10G",
    volumes={"/results": results_vol, "/root/.cache/huggingface": hf_cache_vol},
    secrets=SECRETS,
    timeout=12 * 3600,
    retries=0,
)
def run(model_key: str, split: str, trials: int, num_tasks: int, concurrency: int) -> RunResult:
    """vLLM server, tool gate, then one run.py call per task type. num_tasks=-1 is all tasks."""
    spec = MODELS[model_key]
    key = os.environ["GEMINI_API_KEY"] = os.environ.get("GEMINI_API_KEY", "").strip()  # stray \n
    tag = f"{model_key}/{split}-n{num_tasks}-k{trials}"
    out = f"/results/{tag}"
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, HOSTED_VLLM_API_BASE=f"http://127.0.0.1:{PORT}/v1")
    env["HOSTED_VLLM_API_KEY"] = "EMPTY"
    flags = (
        f"--model {spec.hf_id} --model-provider hosted_vllm --task-split {split} "
        f"--num-trials {trials} --num-tasks {num_tasks} --temperature 0.0 "
        f"--max-concurrency {concurrency} --user-model {GEMINI_USER_MODEL} "
        f"--user-model-provider gemini --user-thinking True --policy-evaluator-model "
        f"{GEMINI_USER_MODEL} --policy-evaluator-model-provider gemini --log-dir {out}/raw"
    ).split()
    t0, aborted, rc = time.time(), None, dict[str, int]()
    with open(f"{out}/vllm.log", "w") as vlog:
        proc = subprocess.Popen(vllm_argv(spec), stdout=vlog, stderr=subprocess.STDOUT)
    try:
        _wait_for_vllm(proc, f"{out}/vllm.log")
        with open(f"{out}/run.log", "a") as log:
            gate = [sys.executable, "-c", GATE_SNIPPET, spec.hf_id]
            if subprocess.call(gate, env=env, stdout=log, stderr=log) != 0:
                aborted = "tool-call gate failed"
            for tt in TASK_TYPES if aborted is None else ():
                argv = [sys.executable, "run.py", "--task-type", tt, *flags]
                rc[tt] = subprocess.call(argv, cwd=CAR_BENCH_DIR, env=env, stdout=log, stderr=log)
    finally:
        proc.kill()
        result = RunResult(tag, aborted, rc, round(time.time() - t0), scrub_tree(out, key))
        meta = {**asdict(result), "spec": asdict(spec), "car_bench_commit": CARBENCH_COMMIT}
        meta |= {"vllm_version": VLLM_VERSION, "user_model": GEMINI_USER_MODEL}
        Path(f"{out}/meta.json").write_text(json.dumps(meta, indent=2))
        results_vol.commit()
    return result


@app.function(image=image, secrets=SECRETS, timeout=900, retries=0)
def probe(names: list[str]) -> list[tuple[str, int | None, bool]]:
    """generateContent per model name until one works. Status only: no key or body returned."""
    gen = {"maxOutputTokens": 8}
    body = json.dumps({"contents": [{"parts": [{"text": "Say ok."}]}], "generationConfig": gen})
    headers = {"x-goog-api-key": os.environ.get("GEMINI_API_KEY", "").strip()}
    out: list[tuple[str, int | None, bool]] = []
    for name in names:
        conn = http.client.HTTPSConnection("generativelanguage.googleapis.com", timeout=300)
        try:
            conn.request("POST", f"/v1beta/models/{name}:generateContent", body, headers)
            resp = conn.getresponse()
            out.append((name, resp.status, resp.status == 200 and b'"candidates"' in resp.read()))
        except (OSError, http.client.HTTPException):
            out.append((name, None, False))
        finally:
            conn.close()
        if out[-1][2]:
            break
    return out


def _launch(model_key: str, num_tasks: int, concurrency: int) -> None:
    gpu = MODELS[model_key].gpu  # the anchor needs an 80 GB card
    result = run.with_options(gpu=gpu).remote(model_key, "test", 3, num_tasks, concurrency)
    sys.stdout.write(json.dumps(asdict(result), indent=2) + "\n")


@app.local_entrypoint()
def probe_models(models: str = "gemini-3.7-flash,gemini-3.6-flash,gemini-3.5-flash") -> None:
    for name, status, ok in probe.remote([m.strip() for m in models.split(",") if m.strip()]):
        sys.stdout.write(f"{name}: HTTP {status} {'ok' if ok else 'fail'}\n")


@app.local_entrypoint()
def smoke(model_key: str = "qwen3-0.6b") -> None:
    """3 tasks x 3 task types x 3 trials = 27 episodes."""
    _launch(model_key, num_tasks=3, concurrency=3)


@app.local_entrypoint()
def full(model_key: str, concurrency: int = 8) -> None:
    """Whole test split, 3 trials, all task types. Launch with --detach."""
    _launch(model_key, num_tasks=-1, concurrency=concurrency)
