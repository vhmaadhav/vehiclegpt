"""Job table for the Kaggle agent evals (kaggle/run_job.sh JOB).

Two kernels, one per call-guard setting, so the base model is measured alone (guard off) and with the
safety net (guard on). Each runs the same four steps on the same GGUF (the job's "gguf" field, set by
render_kernel from VGPT_GGUF). Each step runs in the unpacked code tree.

  bench_gold150  seeded sample of 150 from the 200 public bench + 100 Gold questions (CALL accuracy)
  robust  bench/robust_r2/robust_variants.jsonl   476 variants (paraphrase, Indian English, units, ...)
  brief5  the 8 brief-5 scenario questions through the server (demo.brief5.run)
"""
from __future__ import annotations

URL = "http://127.0.0.1:8801"
OUT = "/kaggle/working/out"
BRIEF5_PORT = 8770


def _steps(guard: str) -> list[dict]:
    env = {"VGPT_CALL_GUARD": guard, "VGPT_CALL_CONSTRAINT": "hint"}
    return [
        # Bench + Gold CALL accuracy on a fixed seeded sample of 150 of the 300 (kaggle/make_sample.py,
        # seed 20261129): capped so the job fits the time budget. The full 200 + 100 is not run.
        {"name": "bench_gold150", "env": env,
         "argv": ["python3", "-m", "demo.agent.eval", "--set", "kaggle/sample/bench_gold_150.jsonl", "--url", URL,
                  "--out", f"{OUT}/bench_gold150.jsonl"]},
        {"name": "robust", "env": env,
         "argv": ["python3", "-m", "demo.agent.eval_robust", "--url", URL, "--out", f"{OUT}/robust.jsonl"]},
        # Brief 5 through the model-first path: the server runs in the background on the prebuilt store.
        {"name": "brief5_server", "bg": True, "env": env,
         "ready_url": f"http://127.0.0.1:{BRIEF5_PORT}/api/health",
         "argv": ["python3", "-m", "demo.server", "--db", "demo/data/brief5_demo.sqlite", "--llm", URL,
                  "--no-voice", "--no-live", "--port", str(BRIEF5_PORT)]},
        {"name": "brief5",
         "argv": ["python3", "-m", "demo.brief5.run", "--base", f"http://127.0.0.1:{BRIEF5_PORT}",
                  "--out", f"{OUT}/brief5_run.json", "--label", "kaggle x86 CPU, 4 threads (not Pi)"]},
    ]


def _topk_steps(topk: int) -> list[dict]:
    """CALL accuracy only (the bench + Gold set, 150 questions) with the guard off: the TOPK A/B.
    Constraint "free" so the full catalogue is the baseline (TOPK 0) and the candidates are the only
    narrowing (TOPK 3). Brief-5 and the robust set are not run for this arm."""
    env = {"VGPT_CALL_GUARD": "off", "VGPT_CALL_CONSTRAINT": "free", "VGPT_CALL_TOPK": str(topk)}
    return [dict(s, env=env) for s in _steps("off") if s["name"] == "bench_gold150"]


JOBS = {
    "agent-eval-guard-on": _steps("on"),
    "agent-eval-guard-off": _steps("off"),
    "agent-eval-k0-off": _topk_steps(0),
    "agent-eval-k5-off": _topk_steps(5),
}
