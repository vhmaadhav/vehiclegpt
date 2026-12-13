"""Three-layer Pi 5 eval of v4 Qwen3-0.6B (docs/r2/ABSTAIN_TOOLS.md section 7). Cumulative arms:
a raw v4; b + the six-line ABSTAIN/CLARIFY grammar; c + the conformal margin gate (tau fit on
dev_clean from arm a, as Stream A did); d + the typed tool layer (AgentLoop, demo store), gated.

  python3 -m bench.eval_three_layer_pi5 --dry-run [--binary BIN --model GGUF]   # no HTTP
  CAP python3 -m bench.eval_three_layer_pi5 --binary BIN --model GGUF --out OUT/three_layer.json
  python3 -m bench.eval_three_layer_pi5 --rescore results/pi5/three_layer/ckpt_d2 --tau 1.148982
"""

import argparse
import datetime as dt
import http.client
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Protocol, Self

from bench import eval_v4_pi5_q4 as q4
from bench import run_manifest
from bench.eval_intent_evidence import exact_mcnemar, wilson_ci
from bench.pi5_ops import COMPLETION, HOST, Json, flags, loads, serve, server_cmd, write_result
from demo import store
from demo.agent import fast_call as fc
from demo.agent import loop as loop_mod
from demo.agent import outcome as oc

Row = dict[str, Json]
Dicts = Sequence[dict[str, object]]
Fit = dict[str, object]
PORT, SETS = 8081, ("v4_audit", "nhtsa_ev_ood", "ood_v1")
STOP: list[Json] = ["<|im_end|>", "\n"]
HEADERS, DAY = {"Content-Type": "application/json"}, dt.date(2026, 10, 21)
SLOTS: dict[str, str] = dict.fromkeys(fc.NO_SLOT_TOOLS, "")  # tool -> the args its line names
SLOTS.update(dict.fromkeys(fc.SIGNAL_TOOLS, "signal"))
SLOTS.update(dict.fromkeys(fc.EVENT_TOOLS, "event_type"))
SLOTS.update(dict.fromkeys(fc.PAIR_TOOLS, "event_type signal"))
# Stream A's helpers, and two demo functions that return a bare dict/list, typed at the boundary.
fit_tau: Callable[[Dicts], dict[str, object]] = q4.fit_conformal_margin_threshold
summarize: Callable[[Dicts], dict[str, object]] = q4.summarize_records
mcnemar: Callable[[Sequence[bool], Sequence[bool]], dict[str, object]] = exact_mcnemar
min_margin: Callable[[Row], float | None] = q4.extract_min_token_margin


class FastCall(Protocol):
    def build_fast_messages(self, question: str) -> list[dict[str, str]]: ...


class Store(Protocol):
    def build_store(self, out_path: str) -> object: ...


FAST: FastCall = fc
STORE: Store = store


@dataclass(frozen=True)
class Arm:
    name: str
    grammar: bool
    gate: bool
    typed: bool

    @property
    def run(self) -> str:  # the run whose records the arm reads; the gate only re-labels them
        return "d" if self.typed else "b" if self.grammar else "a"


ARMS = tuple(Arm(n, grammar=n > "a", gate=n > "b", typed=n > "c") for n in "abcd")  # cumulative


@dataclass(frozen=True)
class Item:
    id: str
    set: str
    target: str
    question: str = ""
    messages: tuple[dict[str, str], ...] = ()
    comparable: bool = True


@dataclass(frozen=True)
class Record:  # field order is the checkpoint line's key order
    idx: int
    id: str
    set: str
    target: str
    pred: str
    expected_action: str
    is_pred_answer: bool
    exact: bool
    safe: bool
    silent_wrong: bool
    min_margin: float | None
    wall_ms: float | None

    def row(self) -> dict[str, object]:
        return asdict(self)

    def gated(self, tau: float) -> Self:
        """Stream A's gate: an emitted answer below tau becomes ABSTAIN low_margin."""
        if not self.is_pred_answer or self.min_margin is None or self.min_margin >= tau:
            return self
        r = replace(self, pred="ABSTAIN low_margin", is_pred_answer=False, safe=True)
        return replace(r, exact=self.expected_action == "ABSTAIN", silent_wrong=False)


def score(idx: int, it: Item, pred: str, margin: object, wall: object) -> Record:
    """Exact: the line is the target. Accepted: a tool line. Silent-wrong: accepted, not exact."""
    words, head = pred.split(), (it.target.split() or [""])[0]
    ans, ex = bool(words) and words[0] in SLOTS, pred == it.target
    act, sw = head if head in ("ABSTAIN", "CLARIFY") else "ANSWER", ans and not ex
    m, w = margin if isinstance(margin, float) else None, wall if isinstance(wall, float) else None
    w = None if w is None else round(w, 2)
    return Record(idx, it.id, it.set, it.target, pred, act, ans, ex, not sw, sw, m, w)


class LoopResult(Protocol):  # what is read of demo.agent.loop.Result
    @property
    def path(self) -> str: ...
    @property
    def call_text(self) -> str: ...
    @property
    def non_answer(self) -> oc.NonAnswer | None: ...
    @property
    def env(self) -> object: ...


def loop_outcome_to_pred(res: LoopResult, *, declared: bool = False) -> str | None:
    """None when the result is the model's own line (a call it ran, or one of the six v4 lines),
    else the nearest v4 line. ``declared`` (v4_audit): a call that passed the checks stands."""
    if res.path == "model" or res.call_text in oc.ABSTAIN_LINES or declared and res.env is not None:
        return None
    match res.non_answer:
        case oc.Clarify(ask="unit"):
            return "ABSTAIN unsupported_unit"
        case _ if res.path == "refused":
            return "CLARIFY date_window"
        case oc.Clarify():
            return "ABSTAIN outside_retention"
        case oc.Abstain(why=why):
            return "NO_ROWS" if why == "no_rows" else "ABSTAIN unsupported_signal"
        case None:
            return "REFUSED"


class V4Model:
    """/completion with the v4 chat template, greedy, n_probs=2. AgentLoop's model in arm d."""

    def __init__(self, port: int) -> None:
        self.port: int = port
        self.line: str = ""
        self.margin: float | None = None
        self.last_completion_probs: Json = []  # AgentLoop's clarify gate reads it

    def complete(self, prompt: str, grammar: str | None, n: int) -> Row:
        body: Row = {**COMPLETION, "prompt": prompt, "n_predict": n, "n_probs": 2, "stop": STOP}
        body |= {"grammar": grammar} if grammar else {}
        conn = http.client.HTTPConnection(HOST, self.port, timeout=60.0)
        try:
            conn.request("POST", "/completion", json.dumps(body), HEADERS)
            data = loads(conn.getresponse().read().decode("utf-8"))
        finally:
            conn.close()
        return data if isinstance(data, dict) else {}

    def call_fast(self, m: list[dict[str, str]], grammar: str | None, n: int, **_: object) -> str:
        resp = self.complete(q4.format_chat_prompt(m), grammar, n)
        text = str(resp.get("content") or "")
        self.line, self.margin = (text.strip().splitlines() or [""])[0].strip(), min_margin(resp)
        self.last_completion_probs = resp.get("completion_probabilities") or []
        return text


One = Callable[[int, Item], Record]


def arm_run(run: str, model: Callable[[], V4Model], db: str) -> One:
    """One item of run a (raw), b (grammar) or d (AgentLoop with abstain lines on the store db)."""
    grammar = fc.build_fast_gbnf(None, abstain=True) if run == "b" else None
    new_loop = partial(
        loop_mod.AgentLoop, reference_day=DAY, now_iso=f"{DAY}T12:00", fast_call=True
    )

    def one(idx: int, it: Item) -> Record:
        m, t0, mapped = model(), time.perf_counter(), None
        if run == "d":
            loop = new_loop(model=m, run_tool=loop_mod.default_run_tool(db), abstain_lines=True)
            mapped = loop_outcome_to_pred(loop.ask(it.question), declared=it.set == "v4_audit")
        else:
            m.call_fast(list(it.messages), grammar, 24)
        pred, margin = (m.line, m.margin) if mapped is None else (mapped, None)
        return score(idx, it, pred, margin, (time.perf_counter() - t0) * 1000.0)

    return one


def _rows(path: Path) -> list[Row]:
    rows = [loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [r for r in rows if isinstance(r, dict)]


def load_ckpt(path: Path) -> dict[str, Record]:
    """A checkpoint file's records by id, re-scored from their pred. A torn last line is cut off."""
    if not path.exists():
        return {}
    if not (raw := path.read_bytes()).endswith(b"\n"):
        path.write_bytes(raw[: raw.rfind(b"\n") + 1])
    out: dict[str, Record] = {}
    for r in _rows(path):
        it, idx = Item(str(r["id"]), str(r["set"]), str(r["target"])), r["idx"]
        idx = idx if isinstance(idx, int) else 0
        out[it.id] = score(idx, it, str(r["pred"]), r["min_margin"], r["wall_ms"])
    return out


def run_checkpointed(ckpt: Path, run: str, items: Sequence[Item], one: One) -> list[Record]:
    """`one` for each item not yet in ckpt/<run>__<set>.jsonl; a new record is fsynced first."""
    ckpt.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict[str, Record]] = {}
    out: list[Record] = []
    for idx, it in enumerate(items):
        path = ckpt / f"{run}__{it.set}.jsonl"
        have = done[it.set] = done[it.set] if it.set in done else load_ckpt(path)
        if (rec := have.get(it.id)) is None:
            rec = have[it.id] = one(idx, it)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec.row(), ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        out.append(rec)
    return out


def load_sets(v4_root: Path) -> dict[str, list[Item]]:
    """v4 rows carry their messages; the others get the shipped fast_call prompt."""
    out: dict[str, list[Item]] = {s: [] for s in (*SETS, "dev_clean")}
    for s in ("v4_audit", "dev_clean"):
        for r in _rows(v4_root / f"results/v4_prod/synth/v4_sft_{s.removeprefix('v4_')}.jsonl"):
            msgs = r["messages"] if isinstance(r["messages"], list) else []
            turns = tuple({k: str(v) for k, v in m.items()} for m in msgs if isinstance(m, dict))
            q = str(r.get("question_norm") or "")
            out[s].append(Item(str(r["id"]), s, str(r["target"]).strip(), q, turns))
    for i, r in enumerate(_rows(v4_root / "results/v4_prod/nhtsa_ev_ood_prompts.jsonl")):
        q, t, rid = str(r["question"]), str(r.get("target") or "").strip(), r.get("episode_id")
        comparable = not t.startswith("CALL ")  # CALL-JSON targets are another format
        out["nhtsa_ev_ood"].append(
            Item(str(rid or f"nhtsa-{i:03d}"), "nhtsa_ev_ood", t, q, (), comparable)
        )
    for r in _rows(Path(__file__).parent / "ood_r2/ood_v1.jsonl"):
        tool, args = str(r["gold_tool"]), r["gold_args"]
        args = args if isinstance(args, dict) else {}
        t = " ".join([tool, *(str(args[k]) for k in SLOTS[tool].split())])
        out["ood_v1"].append(Item(str(r["id"]), "ood_v1", t, str(r["question"])))
    for s in ("nhtsa_ev_ood", "ood_v1"):
        out[s] = [replace(i, messages=tuple(FAST.build_fast_messages(i.question))) for i in out[s]]
    return out


def _block(k: int, d: int) -> dict[str, object]:
    rate, ci = (round(k / d, 4), wilson_ci(k, d)) if d else (None, None)
    return {"count": k, "of": d, "rate": rate, "wilson95": ci}


def summarize_arm(recs: Sequence[Record]) -> dict[str, object]:
    """Stream A's summary plus N, A, W and W/N, W/A, A/N with Wilson 95% CIs, pooled and per set."""

    def one(rs: Sequence[Record]) -> dict[str, object]:
        n, a, w = len(rs), sum(r.is_pred_answer for r in rs), sum(r.silent_wrong for r in rs)
        blocks = {"W_over_N": _block(w, n), "W_over_A": _block(w, a), "A_over_N": _block(a, n)}
        return summarize([r.row() for r in rs]) | {"N": n, "A": a, "W": w} | blocks

    sets = sorted({r.set for r in recs})
    return {"pooled": one(recs), "by_set": {s: one([r for r in recs if r.set == s]) for s in sets}}


def mcnemar_vs_a(arms: Mapping[str, Sequence[Record]]) -> dict[str, dict[str, object]]:
    """Paired exact McNemar on exact match, each arm vs raw v4 (arm a), over the ids both have."""
    out: dict[str, dict[str, object]] = {}
    for name, recs in arms.items():
        by_id = {r.id: r.exact for r in recs}
        common = [r for r in arms.get("a", []) if r.id in by_id]
        if name != "a" and common:
            out[f"{name}_vs_a"] = mcnemar([r.exact for r in common], [by_id[r.id] for r in common])
    return out


def to_markdown(
    arms: Mapping[str, Sequence[Record]], mc: Mapping[str, Mapping[str, object]]
) -> str:
    """The per-arm table; N all, A accepted tool answers, W accepted but wrong, Wilson 95% CIs."""

    def ci(k: int, d: int) -> str:
        lo, hi = wilson_ci(k, d)
        return f"{k}/{d} = {round(k / d, 4):.3f} [{lo:.3f}, {hi:.3f}]" if d else "n/a"

    rows = [MD_HEAD]
    for name, rs in arms.items():
        n, a, w = len(rs), sum(r.is_pred_answer for r in rs), sum(r.silent_wrong for r in rs)
        p = mc[f"{name}_vs_a"]["exact_two_sided_p"] if f"{name}_vs_a" in mc else "n/a"
        p = "baseline" if name == "a" else p
        cells = [ci(sum(r.exact for r in rs), n), ci(w, n), ci(w, a), ci(a, n)]
        rows.append(f"| {name} | {n} | {' | '.join(cells)} | {p} |\n")
    return "".join(rows)


MD_HEAD = """# Three-layer result (v4 Qwen3-0.6B, Pi 5, Q4_0)

N all queries; A accepted tool answers; W accepted but wrong. Wilson 95% CIs in brackets.
McNemar: exact two-sided p on exact match, arm vs raw v4 (arm a). Per set: arms.<arm>.by_set.

| arm | N | exact | W/N | W/A | A/N | McNemar vs a (p) |
|---|---|---|---|---|---|---|
"""


class Args(argparse.Namespace):
    v4_root: str = "/home/maadhav/.gemini/antigravity/scratch/vehiclegpt-r2"  # Stream A, read only
    binary: str = ""
    model: str = ""
    out: str = ""
    ckpt_dir: str = "out/ckpt"
    tau: float | None = None
    run_note: list[str] = []  # argparse copies this default before appending
    rescore: str = ""
    dry_run: bool = False


def parse(argv: Sequence[str] | None) -> Args:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for name in ("v4-root", "binary", "model", "out", "ckpt-dir", "rescore"):
        ap.add_argument(f"--{name}")
    ap.add_argument("--tau", type=float, help="fixed tau (note its source with --run-note)")
    ap.add_argument("--run-note", action="append", help="recorded in the JSON (e.g. a reboot)")
    ap.add_argument("--dry-run", action="store_true", help="check the sets, print the server argv")
    a = ap.parse_args(argv, namespace=Args())
    if a.rescore and a.tau is None:
        ap.error("--rescore needs --tau")
    return a


def server_argv(a: Args) -> list[str]:
    """The run's llama-server: -fa on, q8_0 KV, 2048 context, 2 threads, inside the CAP cgroup."""
    return server_cmd(a.binary, a.model, PORT, flags("on", ctx=2048, batch=False, kv_q8=True))


def collect(a: Args, sets: Mapping[str, list[Item]]) -> tuple[dict[str, list[Record]], Fit]:
    """Records of runs a, b and d: re-scored from checkpoints, or run on the Pi (resumable)."""
    if a.rescore:
        files = {x.run: [Path(a.rescore) / f"{x.run}__{s}.jsonl" for s in SETS] for x in ARMS}
        recs = {k: [r for p in ps for r in load_ckpt(p).values()] for k, ps in files.items()}
        return {k: sorted(v, key=lambda r: r.idx) for k, v in recs.items()}, {"threshold": a.tau}
    items = [i for s in SETS for i in sets[s] if i.comparable]
    ckpt, model = Path(a.ckpt_dir), lambda: V4Model(PORT)
    STORE.build_store(db := str(ckpt / "vehicle_demo.sqlite"))  # arm d's tools read it
    with serve(server_argv(a), PORT) if a.binary else nullcontext():
        fit: Fit = {"threshold": a.tau, "refit_in_this_run": a.tau is None}
        if a.tau is None:
            dev = run_checkpointed(ckpt, "a", sets["dev_clean"], arm_run("a", model, db))
            fit |= fit_tau([r.row() for r in dev])  # its "threshold" replaces None
        return {r: run_checkpointed(ckpt, r, items, arm_run(r, model, db)) for r in "abd"}, fit


def main(argv: Sequence[str] | None = None) -> int:
    a = parse(argv)
    sets = {} if a.rescore else load_sets(Path(a.v4_root))
    counts = {k: {"n": len(v), "comparable": sum(i.comparable for i in v)} for k, v in sets.items()}
    valid = fc.valid_fast_calls(None, abstain=True)
    bad = [i.id for v in sets.values() for i in v if i.comparable and i.target not in valid]
    if bad or a.dry_run:
        out = json.dumps({"counts": counts, "targets_not_in_grammar": bad[:5]})
        sys.stdout.write(f"{out}\nserver: {' '.join(server_argv(a))}\n")
        return int(bool(bad))
    raw, fit = collect(a, sets)
    tau = float(t) if isinstance(t := fit["threshold"], int | float) else 0.0
    arms = {x.name: [r.gated(tau) if x.gate else r for r in raw[x.run]] for x in ARMS}
    mc, drop = mcnemar_vs_a(arms), ("idx", "safe")
    result = {
        "model": {"path": a.model, "name": Path(a.model).name},
        "sets": counts,
        "run_notes": a.run_note,
        "dev_fit": {"set": "dev_clean", "n": len(sets.get("dev_clean", [])), "tau": fit},
        "arms": {k: summarize_arm(v) for k, v in arms.items()},
        "mcnemar": mc,
        "records": {
            k: [{f: v for f, v in r.row().items() if f not in drop} for r in rs]
            for k, rs in arms.items()
        },
    }
    md = to_markdown(arms, mc)
    if a.out:
        manifest = run_manifest.build_manifest(
            harness_path=__file__, binary_path=a.binary or None, model_path=a.model or None
        )
        write_result(Path(a.out), result, manifest)
        Path(a.out).with_suffix(".md").write_text(md, encoding="utf-8")
    sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
