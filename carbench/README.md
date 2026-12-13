# CAR-bench on small open models (Modal)

Test split of [CAR-bench](https://github.com/CAR-bench/car-bench), pinned at
`ce6dc9d08f4ff81eb4c1a5c317aff25112ee950b`, under the leaderboard protocol (base 50, hallucination 50,
disambiguation 25 tasks, 3 trials). Models of 2B parameters or fewer, plus a Qwen3-32B thinking anchor.

## Commands (run from the worktree root)

```bash
modal run carbench/modal_carbench.py::probe_models                  # Gemini status only
modal run carbench/modal_carbench.py::smoke --model-key qwen3-0.6b  # 27 episodes: 3 tasks x 3 types x 3 trials
modal run --detach carbench/modal_carbench.py::full --model-key qwen3-0.6b --concurrency 8

git clone https://github.com/CAR-bench/car-bench /data/car-bench
git -C /data/car-bench checkout ce6dc9d08f4ff81eb4c1a5c317aff25112ee950b
python -m carbench.analyze /data/car-bench carbench/results   # runs the upstream CLI via uv

modal run carbench/native/data.py::build --k 2 --limit 5            # smoke: decontam, teacher, collect
modal run --detach carbench/native/data.py::build --k 8             # full TRAIN build
modal run carbench/native/sft_modal.py::smoke                       # 20-step TRL LoRA check
```

Tests: `TMPDIR=/data/claude-tmp uv run --no-project --with pytest --with modal --with pydantic python -m pytest -q carbench/tests`
(without modal and pydantic, `test_carbench.py` is skipped and only the analyze tests run).

## Keys (`MODELS` in modal_carbench.py)

| Key | Tool parser | Thinking | GPU |
|---|---|---|---|
| qwen3-0.6b, qwen3-1.7b | hermes | off | A10G |
| qwen3.5-0.8b | qwen3_coder (unverified) | off | A10G |
| lfm2-1.2b-tool | lfm2 (unverified) | off | A10G |
| qwen3-32b-think-anchor | hermes, reasoning qwen3 | on | A100-80GB |

## Protocol

- Agent: vLLM 0.34.0, OpenAI API with auto tool choice, LiteLLM `hosted_vllm`, temperature 0.0.
- User simulator and policy evaluator: `gemini-3.7-flash`. Thinking on for the user.
- Gate: one tool call through LiteLLM `hosted_vllm`, as run.py makes it, before any task runs. A failure aborts the run.
- Metric: Avg Pass^3 = mean of per-type Pass^3. `analyze.py` takes Pass^k from the pinned `analyze_results_v2.py` CLI
  and adds Wilson 95% CI and the README leaderboard.
- The Gemini secret is attached to every function. Output files are scrubbed of the key.

## Budget

Hard cap **$40** across Modal GPU and Gemini. Run the 27-episode smoke first and measure the real cost of
one episode before any full run.
