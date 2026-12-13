"""SFT rows from teacher rollouts on CAR-bench TRAIN with reward 1.0, decontaminated against TEST:
a TRAIN task goes if its normalised instruction or canonical gold action sequence equals a TEST one.

  modal run carbench/native/data.py::build --k 2 --limit 5  # smoke
  modal run --detach carbench/native/data.py::build --k 8  # full; volume carbench-native/<tag>/"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import modal
from pydantic import BaseModel, Json, TypeAdapter

CARBENCH_COMMIT = "ce6dc9d08f4ff81eb4c1a5c317aff25112ee950b"
CAR_BENCH_DIR = "/opt/car-bench"
TEACHER = USER = "gemini-2.5-flash"
TYPES = ("base", "hallucination", "disambiguation")
VOL = "/vol/native"

# Child process: no third-party imports here. TRAIN rows carry their tools minus removed_part.
DUMP_SNIPPET = """
import itertools, json, sys
from car_bench.envs.car_voice_assistant.env import _load_tasks
from car_bench.envs.car_voice_assistant.tools import ALL_TOOLS
from car_bench.envs.tool_manipulation import remove_tool_elements
ts = [t.get_info() for t in ALL_TOOLS]
with open(sys.argv[1], "w") as out:
    for split, tt in itertools.product(("train", "test"), sys.argv[2:]):
        for t in _load_tasks(tt, split):
            acts = [{"name": a.name, "kwargs": a.kwargs} for a in t.actions]
            own = remove_tool_elements(ts, ts, t.removed_part or []) if split == "train" else []
            row = {"config": tt, "split": split, "task_id": t.task_id, "instruction": t.instruction}
            out.write(json.dumps({**row, "actions": acts, "tools": own}) + "\\n")
"""

app = modal.App("carbench-native-data")
vol = modal.Volume.from_name("carbench-native", create_if_missing=True)
SECRETS = [modal.Secret.from_name("carbench-gemini")]  # never read or printed here
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .run_commands(
        f"git clone https://github.com/CAR-bench/car-bench {CAR_BENCH_DIR}",
        f"cd {CAR_BENCH_DIR} && git checkout {CARBENCH_COMMIT} && pip install -e .",
    )
    .env({"PYTHONUNBUFFERED": "1"})
)


class Row(BaseModel):
    config: str
    split: str
    task_id: str
    instruction: str
    actions: list[dict[str, object]]  # {"name", "kwargs"}
    tools: list[dict[str, object]] = []


class Fn(BaseModel):
    name: str
    arguments: Json[dict[str, object]] | dict[str, object]  # chat templates want a dict


class ToolCall(BaseModel):
    type: str = "function"
    function: Fn


class Msg(BaseModel):
    role: str
    content: str | None = None
    name: str | None = None
    tool_calls: list[ToolCall] | None = None


class Rollout(BaseModel):
    task_id: str
    trial: int
    reward: float | None = None
    traj: list[Msg]


def norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


def canon(actions: list[dict[str, object]]) -> str:
    return json.dumps(actions, sort_keys=True)


def decontam(train: list[Row], test: list[Row]) -> list[Row]:
    """TRAIN tasks whose instruction and gold action sequence both differ from every TEST task."""
    instr, acts = {norm(r.instruction) for r in test}, {canon(r.actions) for r in test}
    return [r for r in train if norm(r.instruction) not in instr and canon(r.actions) not in acts]


def _rows(path: str) -> list[Row]:
    return [Row.model_validate_json(line) for line in Path(path).read_text().splitlines() if line]


@app.function(image=image, volumes={VOL: vol}, timeout=1800)
def plan(tag: str) -> dict[str, int]:
    os.makedirs(f"{VOL}/{tag}", exist_ok=True)
    dump = f"{VOL}/{tag}/tasks.jsonl"  # every task; kept.jsonl holds the decontaminated TRAIN ones
    subprocess.run([sys.executable, "-c", DUMP_SNIPPET, dump, *TYPES], check=True)
    rows = _rows(dump)
    train, test = ([r for r in rows if r.split == s] for s in ("train", "test"))
    kept = decontam(train, test)
    Path(f"{VOL}/{tag}/kept.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in kept))
    vol.commit()
    return {"kept": len(kept), "dropped": len(train) - len(kept)}


@app.function(image=image, secrets=SECRETS, volumes={VOL: vol}, timeout=21600, cpu=4, memory=8192)
def teacher(tag: str, task_type: str, k: int, limit: int) -> int:
    """run.py on the kept TRAIN tasks of one type, teacher model. limit=0 means all of them."""
    ids = [r.task_id for r in _rows(f"{VOL}/{tag}/kept.jsonl") if r.config == task_type]
    ids = ids[: limit or None]
    if not ids:
        return 0
    env = dict(os.environ, GEMINI_API_KEY=os.environ.get("GEMINI_API_KEY", "").strip())
    flags = (
        f"--model {TEACHER} --model-provider gemini --temperature 1.0 --thinking "
        f"--reasoning-effort medium --user-model {USER} --user-model-provider gemini "
        f"--user-thinking True --policy-evaluator-model {USER} --policy-evaluator-model-provider "
        f"gemini --task-type {task_type} --task-split train --num-trials {k} --max-concurrency 8 "
        f"--log-dir {VOL}/{tag}/raw --task-id-filter"
    ).split()
    rc = subprocess.call([sys.executable, "run.py", *flags, *ids], cwd=CAR_BENCH_DIR, env=env)
    vol.commit()
    return rc


@app.function(image=image, volumes={VOL: vol}, timeout=3600)
def collect(tag: str) -> dict[str, int]:
    """Keeps reward == 1.0 rollouts of kept tasks; writes sft.jsonl with messages and tools."""
    tools = {r.task_id: r.tools for r in _rows(f"{VOL}/{tag}/kept.jsonl")}
    raw = sorted(Path(f"{VOL}/{tag}/raw").glob("*_train/*.json"))
    rollouts = [r for p in raw for r in TypeAdapter(list[Rollout]).validate_json(p.read_bytes())]
    good = [r for r in rollouts if r.reward == 1.0 and r.task_id in tools]
    with open(f"{VOL}/{tag}/sft.jsonl", "w") as out:
        for r in good:
            msgs = [{**m.model_dump(exclude_none=True), "content": m.content or ""} for m in r.traj]
            row = {"id": f"{r.task_id}__t{r.trial}", "task_id": r.task_id, "messages": msgs}
            out.write(json.dumps({**row, "tools": tools[r.task_id]}) + "\n")
    vol.commit()
    return {"rollouts": len(rollouts), "kept": len(good)}


@app.local_entrypoint()
def build(k: int = 8, limit: int = 0) -> None:
    """plan, teacher rollouts per type (limit=0 is all), collect. Smoke: --limit 5 --k 2."""
    tag = f"full-k{k}" if not limit else f"smoke-n{limit}-k{k}"
    sys.stdout.write(f"plan {plan.remote(tag)}\n")
    for tt in TYPES:
        sys.stdout.write(f"teacher {tt} rc={teacher.remote(tag, tt, k, limit)}\n")
    sys.stdout.write(f"collect {collect.remote(tag)}\n")
