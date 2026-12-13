#!/usr/bin/env python3
"""Modal A10G Weight-Space Learning over 5 Task Vectors (v4 Track, Qwen3-0.6B).

Learns a per-layer, per-module-group merge of five task vectors on top of
`Qwen/Qwen3-0.6B`:

  parent 0  v4_sft_cont         LoRA  /checkpoints/v4_sft_cont/adapter_ep2
  parent 1  v4_dr_grpo_768      LoRA  /checkpoints/grpo_768/adapter_best
  parent 2  v4_distill          LoRA  /checkpoints/v4_distill/qwen3_0.6b/distill_adapter
  parent 3  v4_distill_grpo     LoRA  /checkpoints/v4_distill/qwen3_0.6b/distill_grpo_adapter
  parent 4  v4_postmerge_rlvr   delta = (merged_hf + LoRA adapter_best) - base

Only the 7 linear modules per layer (attn: q/k/v/o, mlp: gate/up/down) are merged.

Pipeline (strict leakage boundary, order matters):
  0. Load base, tokenizer, the 5 deltas, train + dev ONLY.
  1. Sanity: prior_champion merge on dev (should be about 0.85215; gap recorded).
  2. Stage A (AdaMerging-style supervised): 280 learnable alphas [28, 2, 5] initialised
     at the champion, base frozen, weighted assistant-token CE + L2 to champion.
     Candidate `stage_a_layerwise` = greedy dev eval of the learned table.
  3. Stage B: (mu+lam)-ES over a 33-dim genome (30 alphas + 3 per-band TIES densities),
     each candidate scored by greedy dev eval and `pareto_score`.
     Total dev evals across steps 1-3 capped at 40.
  4. Pick the single winner by dev Pareto across all candidates; selection is written
     to the volume BEFORE any holdout is loaded. adopted = dev_pareto > 0.85215.
  5. Blind eval ONCE on audit_holdout, CAR-bench MIT and NHTSA EV OOD for: winner,
     the 5 parents individually, and the flat dare_ties merge (= multiparent merged_hf).
     Paired exact McNemar vs each of the 6 baselines.
  6. If adopted: save merged_hf + Q4_0 / Q4_K_M / Q8_0 GGUF. Otherwise no export; the
     winner genome and full layer table are kept in the report.
  7. Report dict -> results/v4_prod/v4_weightspace_learn_report.json (or the smoke file).

Smoke path (`modal run train/v4_weightspace_learn_modal.py --smoke`): 1 Stage A step on
16 train rows, dev eval on 24 rows, 2 ES evals, no holdouts, no export.

Usage:
  modal run train/v4_weightspace_learn_modal.py --smoke
  modal run train/v4_weightspace_learn_modal.py
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if Path("/workspace").exists() and "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")

from train.v4_lora_merge import _trim_by_magnitude, load_lora_deltas  # noqa: E402

try:
    import modal  # type: ignore
except ImportError:  # pragma: no cover
    modal = None


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_ID = "Qwen/Qwen3-0.6B"
N_LAYERS = 28
GROUPS: tuple[str, ...] = ("attn", "mlp")
GROUP_INDEX = {"attn": 0, "mlp": 1}
PARENT_NAMES: tuple[str, ...] = (
    "v4_sft_cont",
    "v4_dr_grpo_768",
    "v4_distill",
    "v4_distill_grpo",
    "v4_postmerge_rlvr",
)
N_PARENTS = len(PARENT_NAMES)
BANDS: tuple[str, ...] = ("early", "mid", "late")
BAND_RANGES = ((0, 9), (10, 18), (19, 27))
ALPHA_LO, ALPHA_HI = -0.25, 1.5
DENS_LO, DENS_HI = 0.2, 1.0
N_ALPHA = len(BANDS) * len(GROUPS) * N_PARENTS  # 30
GENOME_DIM = N_ALPHA + len(BANDS)  # 33
ADOPTION_THRESHOLD = 0.85215
COST_RATE_USD_PER_HR = 1.10
SPLITS: tuple[str, ...] = ("dev_clean", "audit_holdout", "carbench_mit", "nhtsa_ev_ood")
PARENT_ADAPTERS: dict[str, str] = {
    "v4_sft_cont": "/checkpoints/v4_sft_cont/adapter_ep2",
    "v4_dr_grpo_768": "/checkpoints/grpo_768/adapter_best",
    "v4_distill": "/checkpoints/v4_distill/qwen3_0.6b/distill_adapter",
    "v4_distill_grpo": "/checkpoints/v4_distill/qwen3_0.6b/distill_grpo_adapter",
}
MERGED_HF_DIR = Path("/checkpoints/v4_multiparent/qwen3_0.6b/merged_hf")
POSTMERGE_ADAPTER = Path("/checkpoints/v4_postmerge/qwen3_0.6b/adapter_best")
OUT_ROOT = Path("/checkpoints/v4_weightspace")
GGUF_PREFIX = "qwen3_0.6b_v4_weightspace"

# Linear module keys in HF naming, e.g. "model.layers.5.self_attn.q_proj.weight".
# Accepts the PEFT-style "base_model.model." prefix too.
_LINEAR_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:model\.)?layers\.(\d+)\."
    r"(?:(self_attn)\.(?:q|k|v|o)_proj|(mlp)\.(?:gate|up|down)_proj)\.weight$"
)


# ---------------------------------------------------------------------------
# Pure helpers (torch-free, unit tested)
# ---------------------------------------------------------------------------


def param_group(key: str) -> Optional[tuple[int, str]]:
    """Map a HF weight key to `(layer, "attn"|"mlp")` for the 7 merged linear modules, else None."""
    m = _LINEAR_RE.match(key)
    if not m:
        return None
    layer = int(m.group(1))
    if not (0 <= layer < N_LAYERS):
        return None
    return layer, ("attn" if m.group(2) else "mlp")


def band_idx(layer: int) -> int:
    """0 = early (0-9), 1 = mid (10-18), 2 = late (19-27)."""
    if not (0 <= int(layer) < N_LAYERS):
        raise ValueError(f"layer out of range: {layer}")
    if layer <= 9:
        return 0
    if layer <= 18:
        return 1
    return 2


def band_of(layer: int) -> str:
    return BANDS[band_idx(layer)]


def genome_key(genome: Sequence[float]) -> tuple[float, ...]:
    return tuple(np.round(np.asarray(genome, dtype=np.float64), 3).tolist())


def encode_genome(alpha: Any, densities: Any) -> np.ndarray:
    """alpha shape (3 bands, 2 groups, 5 parents) + densities shape (3,) -> flat 33-vector."""
    a = np.asarray(alpha, dtype=np.float64).reshape(len(BANDS), len(GROUPS), N_PARENTS)
    d = np.asarray(densities, dtype=np.float64).reshape(len(BANDS))
    return np.concatenate([a.reshape(-1), d])


def decode_genome(genome: Any) -> tuple[np.ndarray, np.ndarray]:
    g = np.asarray(genome, dtype=np.float64).reshape(-1)
    if g.size != GENOME_DIM:
        raise ValueError(f"genome must have {GENOME_DIM} entries, got {g.size}")
    alpha = g[:N_ALPHA].reshape(len(BANDS), len(GROUPS), N_PARENTS)
    dens = g[N_ALPHA:]
    return alpha, dens


def clip_genome(genome: Any) -> np.ndarray:
    g = np.asarray(genome, dtype=np.float64).reshape(-1).copy()
    g[:N_ALPHA] = np.clip(g[:N_ALPHA], ALPHA_LO, ALPHA_HI)
    g[N_ALPHA:] = np.clip(g[N_ALPHA:], DENS_LO, DENS_HI)
    return g


def genome_to_layer_table(genome: Any) -> np.ndarray:
    """Expand a genome to a per-layer alpha table of shape (28, 2, 5)."""
    alpha, _ = decode_genome(genome)
    table = np.zeros((N_LAYERS, len(GROUPS), N_PARENTS), dtype=np.float64)
    for layer in range(N_LAYERS):
        table[layer] = alpha[band_idx(layer)]
    return table


def genome_to_layer_densities(genome: Any) -> np.ndarray:
    """Per-layer TIES density (28,) from the band densities."""
    _, dens = decode_genome(genome)
    return np.array([dens[band_idx(layer)] for layer in range(N_LAYERS)], dtype=np.float64)


def _champion_alpha() -> np.ndarray:
    alpha = np.zeros((len(BANDS), len(GROUPS), N_PARENTS), dtype=np.float64)
    alpha[:, :, N_PARENTS - 1] = 1.0
    return alpha


def prior_champion() -> np.ndarray:
    """alpha_5 = 1, others 0, density 1.0 -> exactly v4_postmerge_rlvr."""
    return encode_genome(_champion_alpha(), np.ones(len(BANDS)))


def prior_uniform() -> np.ndarray:
    """0.25 for each of parents 1-4, alpha_5 = 0, TIES density 0.6."""
    alpha = np.zeros((len(BANDS), len(GROUPS), N_PARENTS), dtype=np.float64)
    alpha[:, :, :4] = 0.25
    return encode_genome(alpha, np.full(len(BANDS), 0.6))


def prior_depth() -> np.ndarray:
    """early -> v4_distill, mid -> v4_sft_cont, late -> 0.5 v4_dr_grpo_768 + 0.5 v4_postmerge_rlvr."""
    alpha = np.zeros((len(BANDS), len(GROUPS), N_PARENTS), dtype=np.float64)
    alpha[0, :, 2] = 1.0
    alpha[1, :, 0] = 1.0
    alpha[2, :, 1] = 0.5
    alpha[2, :, 4] = 0.5
    return encode_genome(alpha, np.ones(len(BANDS)))


def layer_table_to_genome(table: Any) -> np.ndarray:
    """Band-average a per-layer (28, 2, 5) table into a genome. Densities = 1.0 (no trim)."""
    t = np.asarray(table, dtype=np.float64).reshape(N_LAYERS, len(GROUPS), N_PARENTS)
    alpha = np.zeros((len(BANDS), len(GROUPS), N_PARENTS), dtype=np.float64)
    for b, (lo, hi) in enumerate(BAND_RANGES):
        alpha[b] = t[lo : hi + 1].mean(axis=0)
    return encode_genome(alpha, np.ones(len(BANDS)))


def summarize_weight_table(table: Any) -> dict[str, Any]:
    """{band: {group: {parent_name: mean_alpha over the band's layers}}}."""
    t = np.asarray(table, dtype=np.float64).reshape(N_LAYERS, len(GROUPS), N_PARENTS)
    out: dict[str, Any] = {}
    for b, (lo, hi) in enumerate(BAND_RANGES):
        out[BANDS[b]] = {}
        for gi, g in enumerate(GROUPS):
            out[BANDS[b]][g] = {
                PARENT_NAMES[m]: round(float(t[lo : hi + 1, gi, m].mean()), 5) for m in range(N_PARENTS)
            }
    return out


def _unpack_seed(seed: Any, idx: int) -> tuple[str, np.ndarray]:
    if isinstance(seed, tuple) and len(seed) == 2 and isinstance(seed[0], str):
        return seed[0], np.asarray(seed[1], dtype=np.float64)
    return f"seed{idx}", np.asarray(seed, dtype=np.float64)


def es_search(
    evaluate_fn: Callable[[np.ndarray], Any],
    seeds: Sequence[Any],
    *,
    mu: int = 4,
    lam: int = 6,
    sigma0: float = 0.15,
    sigma_decay: float = 0.85,
    max_evals: int = 36,
    rng_seed: int = 0,
    should_stop: Callable[[], bool] = lambda: False,
) -> dict[str, Any]:
    """(mu + lam) evolution strategy maximising `evaluate_fn(genome)`.

    `evaluate_fn` returns a float score or a `(score, metrics_dict)` tuple. Genomes are cached
    by rounded value, so cache hits do not consume `max_evals`. Children are built by uniform
    crossover of two parents plus Gaussian mutation with sigma = sigma0 * sigma_decay**gen.
    """
    rng = np.random.default_rng(rng_seed)
    history: list[dict[str, Any]] = []
    cache: dict[tuple[float, ...], dict[str, Any]] = {}

    def _evaluate(g: np.ndarray, origin: str) -> Optional[dict[str, Any]]:
        g = clip_genome(g)
        key = genome_key(g)
        if key in cache:
            return cache[key]
        if len(history) >= max_evals or should_stop():
            return None
        out = evaluate_fn(g)
        if isinstance(out, tuple):
            score, metrics = float(out[0]), dict(out[1])
        else:
            score, metrics = float(out), {}
        entry = {
            "genome": g.tolist(),
            "score": score,
            "metrics": metrics,
            "origin": origin,
            "eval_idx": len(history),
        }
        history.append(entry)
        cache[key] = entry
        return entry

    def _select(cands: list[tuple[np.ndarray, float]]) -> list[tuple[np.ndarray, float]]:
        seen: set[tuple[float, ...]] = set()
        uniq: list[tuple[np.ndarray, float]] = []
        for g, s in sorted(cands, key=lambda x: -x[1]):
            k = genome_key(g)
            if k in seen:
                continue
            seen.add(k)
            uniq.append((g, s))
        return uniq[:mu]

    pop: list[tuple[np.ndarray, float]] = []
    for i, seed in enumerate(seeds):
        name, g = _unpack_seed(seed, i)
        entry = _evaluate(g, f"seed:{name}")
        if entry is None:
            break
        pop.append((np.asarray(entry["genome"], dtype=np.float64), entry["score"]))
    pop = _select(pop)

    gen = 0
    stall = 0
    while pop and len(history) < max_evals and not should_stop() and stall < 5:
        n_before = len(history)
        sigma = sigma0 * (sigma_decay**gen)
        children: list[tuple[np.ndarray, float]] = []
        for _ in range(lam):
            i = int(rng.integers(len(pop)))
            j = int(rng.integers(len(pop)))
            mask = rng.random(GENOME_DIM) < 0.5
            child = np.where(mask, pop[i][0], pop[j][0]) + rng.normal(0.0, sigma, GENOME_DIM)
            child = clip_genome(child)
            entry = _evaluate(child, f"offspring:gen{gen}")
            if entry is None:
                break
            children.append((np.asarray(entry["genome"], dtype=np.float64), entry["score"]))
        pop = _select(pop + children)
        gen += 1
        stall = stall + 1 if len(history) == n_before else 0

    best = max(history, key=lambda e: e["score"]) if history else None
    return {
        "history": history,
        "best": best,
        "generations": gen,
        "population": [{"genome": g.tolist(), "score": s} for g, s in pop],
    }


def stage_a_example_weight(row: dict[str, Any]) -> float:
    """Stage A example weight.

    Fields (from results/v4_prod/synth/v4_sft_train_clean.jsonl):
      - `expected_action` in {ANSWER, ABSTAIN, CLARIFY}: ABSTAIN or CLARIFY -> x2.0
      - `slice` in {technician, hinglish, distractor, unanswerable_abstain, ...}:
        `slice == "hinglish"` or `slice == "distractor"` (fallback: `variant` contains the word) -> x1.5
    Weights multiply, so an ABSTAIN distractor row gets 3.0.
    """
    w = 1.0
    if str(row.get("expected_action", "ANSWER")).upper() in ("ABSTAIN", "CLARIFY"):
        w *= 2.0
    slice_name = str(row.get("slice", "")).lower()
    variant = str(row.get("variant", "")).lower()
    if slice_name in ("hinglish", "distractor") or "hinglish" in variant or "distractor" in variant:
        w *= 1.5
    return w


def adoption_gate(best_dev_pareto: Optional[float], threshold: float = ADOPTION_THRESHOLD) -> bool:
    """Adopt only if the best dev Pareto is strictly greater than the threshold."""
    if best_dev_pareto is None:
        return False
    return float(best_dev_pareto) > float(threshold)


def _elapsed_cost_usd(t0: float) -> float:
    return round((time.time() - t0) / 3600.0 * COST_RATE_USD_PER_HR, 4)


def _lin_key_list_check(keys: Sequence[str]) -> None:
    if len(keys) != N_LAYERS * 7:
        raise RuntimeError(f"expected {N_LAYERS * 7} linear keys, found {len(keys)}")


# ---------------------------------------------------------------------------
# Torch helpers (imported lazily; module import stays torch-free)
# ---------------------------------------------------------------------------


def _trim_torch(t: Any, density: float) -> Any:
    """Torch twin of `_trim_by_magnitude` (keeps the top `density` fraction by |value|)."""
    import torch

    if density >= 1.0:
        return t
    if density <= 0.0:
        return torch.zeros_like(t)
    flat = t.reshape(-1)
    n = flat.numel()
    k = max(1, min(n, int(math.ceil(density * n))))
    if k == n:
        return t
    a = flat.abs()
    thresh = torch.kthvalue(a, n - k + 1).values  # == np.partition(abs, n-k)[n-k]
    mask = (a > 0) if float(thresh.item()) == 0.0 else (a >= thresh)
    return (flat * mask.to(flat.dtype)).reshape(t.shape)


def merge_linear_weight(
    base_w: Any,
    parent_deltas: Sequence[Optional[Any]],
    alpha_row: Sequence[float],
    density: float,
) -> Any:
    """Merged fp32 weight for one module.

    density >= 0.99: W = base + sum_m alpha_m * delta_m (plain linear).
    density <  0.99: parents 0-3 are magnitude-trimmed to `density`, sign-elected from the
    alpha-weighted trimmed sum, and added as a disjoint alpha-weighted sum (alpha scale kept,
    not mean-normalised). Parent 4 (postmerge champion) is never trimmed.
    Missing deltas (module absent from a LoRA) count as zero.
    """
    import torch

    a = [float(x) for x in alpha_row]
    out = base_w.float().clone()
    if density >= 0.99:
        for m, d in enumerate(parent_deltas):
            if d is not None and a[m] != 0.0:
                out.add_(d.float(), alpha=a[m])
        return out

    trimmed: dict[int, Any] = {}
    for m in range(4):
        d = parent_deltas[m]
        if d is not None and a[m] != 0.0:
            trimmed[m] = _trim_torch(d.float(), density)
    if trimmed:
        s = None
        for m, t in trimmed.items():
            s = a[m] * t if s is None else s + a[m] * t
        elected = torch.sign(s)
        for m, t in trimmed.items():
            agree = ((t * elected) > 0).to(t.dtype)
            out.add_(t * agree, alpha=a[m])
    d4 = parent_deltas[4] if len(parent_deltas) > 4 else None
    if d4 is not None and a[4] != 0.0:
        out.add_(d4.float(), alpha=a[4])
    return out


def _convert_merged_to_gguf(merged_dir: Path, gguf_out: Path, file_prefix: str, model_id: str) -> dict[str, Any]:
    """Convert an already-merged HF dir to f16 GGUF and quantize (Q4_0, Q4_K_M, Q8_0).

    Mirrors the convert/quantize/SHA-256/manifest steps of `export_named_gguf`, which cannot be
    reused directly because it merges a LoRA adapter first.
    """
    import subprocess

    from train.v4_sft_colab import LLAMA_CPP_PIN, _sha256_file

    llama_dir = Path("/tmp/llama.cpp")
    gguf_out.mkdir(parents=True, exist_ok=True)
    if not llama_dir.exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/ggml-org/llama.cpp", str(llama_dir)], check=True)
        subprocess.run(["git", "-C", str(llama_dir), "checkout", "-q", LLAMA_CPP_PIN], check=True)
    f16_path = gguf_out / f"{file_prefix}-f16.gguf"
    subprocess.run(
        [sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(merged_dir), "--outtype", "f16", "--outfile", str(f16_path)],
        check=True,
    )
    qbin = llama_dir / "build" / "bin" / "llama-quantize"
    if not qbin.exists():
        subprocess.run(
            ["cmake", "-S", str(llama_dir), "-B", str(llama_dir / "build"), "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF"],
            check=True,
        )
        subprocess.run(["cmake", "--build", str(llama_dir / "build"), "--target", "llama-quantize", "-j4"], check=True)
    artifacts: dict[str, dict[str, Any]] = {
        "f16": {"file": f16_path.name, "sha256": _sha256_file(f16_path), "bytes": f16_path.stat().st_size}
    }
    for q in ("Q4_0", "Q4_K_M", "Q8_0"):
        qp = gguf_out / f"{file_prefix}-{q}.gguf"
        subprocess.run([str(qbin), str(f16_path), str(qp), q], check=True)
        artifacts[q] = {"file": qp.name, "sha256": _sha256_file(qp), "bytes": qp.stat().st_size}
    (gguf_out / "SHA256SUMS").write_text(
        "\n".join(f"{v['sha256']}  {v['file']}" for v in artifacts.values()) + "\n", encoding="utf-8"
    )
    manifest = {
        "schema": "vehiclegpt.v4_gguf_export.v1",
        "model_id": model_id,
        "file_prefix": file_prefix,
        "llama_cpp_pin": LLAMA_CPP_PIN,
        "artifacts": artifacts,
        "source": "weightspace_learned_merge",
    }
    (gguf_out / "gguf_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Remote pipeline
# ---------------------------------------------------------------------------


def run_weightspace(
    *,
    smoke: bool = False,
    max_cost_usd: float = 1.50,
    reserve_usd: float = 0.40,
    stage_a_steps: int = 200,
    stage_a_minutes: float = 12.0,
    stage_a_lr: float = 5e-3,
    stage_a_reg: float = 1e-3,
    batch_size: int = 8,
    micro_batch: int = 4,
    es_total_evals: int = 40,
    es_seed: int = 0,
    ws: Path = Path("/workspace"),
    commit: Callable[[], None] = lambda: None,
) -> dict[str, Any]:
    """Runs the full weight-space learning pipeline on a CUDA device. Returns the report dict."""
    import random

    import torch
    import torch.nn.functional as F
    from torch.func import functional_call
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from bench.eval_intent_evidence import exact_mcnemar
    from train.v4_distill_rlvr_modal import eval_all_4_splits, prepare_nhtsa_eval_rows
    from train.v4_frontier_eval_modal import _strip_vecs, greedy_predict_rows
    from train.v4_multiparent_merge_modal import pareto_score
    from train.v4_sft_colab import _render_chat, build_assistant_only_example, load_jsonl

    t0 = time.time()
    dev = "cuda"
    if smoke:
        stage_a_steps = 1  # one step on 16 train rows (batch 8 -> 2 chunks)
    out_dir = OUT_ROOT / "smoke" if smoke else OUT_ROOT
    out_dir.mkdir(parents=True, exist_ok=True)

    def budget_stop() -> bool:
        return _elapsed_cost_usd(t0) >= max_cost_usd - reserve_usd

    # ---- 0. Data (train + dev ONLY; holdouts load after selection) ----
    sft_dir = ws / "results/v4_prod/synth"
    train_rows = load_jsonl(sft_dir / "v4_sft_train_clean.jsonl")
    dev_rows = load_jsonl(sft_dir / "v4_sft_dev_clean.jsonl")
    if smoke:
        train_rows = train_rows[:16]
        dev_rows = dev_rows[:24]

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_suffix = "<|im_end|>" if (im_end is not None and im_end != tok.unk_token_id) else (tok.eos_token or "")

    base_cpu = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    base_sd = {k: v.detach() for k, v in base_cpu.state_dict().items()}
    del base_cpu
    merged_cpu = AutoModelForCausalLM.from_pretrained(str(MERGED_HF_DIR), torch_dtype=torch.bfloat16)
    merged_sd = {k: v.detach() for k, v in merged_cpu.state_dict().items()}
    del merged_cpu

    lin_keys = sorted(k for k in base_sd if param_group(k) is not None)
    _lin_key_list_check(lin_keys)
    nonlin_keys = sorted(k for k in base_sd if param_group(k) is None)

    # Non-linear params: merged_hf vs base (kept from merged_hf in every candidate).
    nonlin_diffs: dict[str, float] = {}
    for k in nonlin_keys:
        if k in merged_sd:
            nonlin_diffs[k] = float((merged_sd[k].float() - base_sd[k].float()).abs().max().item())
    nonlin_nonzero = {k: v for k, v in nonlin_diffs.items() if v != 0.0}
    nonlin_report = {
        "n_nonlinear_params_compared": len(nonlin_diffs),
        "max_abs_diff": max(nonlin_diffs.values()) if nonlin_diffs else 0.0,
        "nonzero_keys": nonlin_nonzero,
        "policy": "merged_hf non-linear values used in every candidate and in the final export",
    }

    base_lin = {k: base_sd[k].float().to(dev) for k in lin_keys}
    base_nonlin_gpu = {k: base_sd[k].to(dev) for k in nonlin_keys}
    merged_nonlin_gpu = {k: merged_sd[k].to(dev) for k in nonlin_keys if k in merged_sd}
    del base_sd

    # ---- Deltas (fp32 on GPU; bf16 storage only if OOM) ----
    def _build_deltas(store_dtype: Any) -> list[dict[str, Any]]:
        built: list[dict[str, Any]] = []
        for name in PARENT_NAMES[:4]:
            lora = load_lora_deltas(Path(PARENT_ADAPTERS[name]), return_torch=True)
            built.append({k: v.to(dev, dtype=store_dtype) for k, v in lora.items() if k in base_lin})
            del lora
        lora5 = load_lora_deltas(POSTMERGE_ADAPTER, return_torch=True)
        d5: dict[str, Any] = {}
        for k in lin_keys:
            d = merged_sd[k].float().to(dev) - base_lin[k]
            if k in lora5:
                d = d + lora5[k].to(dev)
            d5[k] = d.to(store_dtype)
        built.append(d5)
        del lora5
        return built

    memory_mode = "fp32_gpu"
    try:
        deltas = _build_deltas(torch.float32)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        memory_mode = "bf16_storage_fallback"
        deltas = _build_deltas(torch.bfloat16)

    # ---- Model used for every eval and for Stage A ----
    ev_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).to(dev)
    ev_model.eval()
    for p in ev_model.parameters():
        p.requires_grad_(False)

    def write_candidate(table: np.ndarray, densities: np.ndarray, nonlin_src: str) -> None:
        with torch.no_grad():
            sd = ev_model.state_dict()
            for k in lin_keys:
                layer, g = param_group(k)  # type: ignore[misc]
                row = table[layer][GROUP_INDEX[g]]
                W = merge_linear_weight(
                    base_lin[k],
                    [d.get(k) for d in deltas],
                    row,
                    float(densities[band_idx(layer)]),
                )
                sd[k].copy_(W.to(torch.bfloat16))
            src = merged_nonlin_gpu if nonlin_src == "merged" else base_nonlin_gpu
            for k, v in src.items():
                sd[k].copy_(v)

    def eval_dev() -> tuple[dict[str, Any], float]:
        res = _strip_vecs(greedy_predict_rows(ev_model, tok, dev_rows, max_new_tokens=24))
        return res, pareto_score(res)

    ones3 = np.ones(len(BANDS))
    evals_used = 0

    # ---- 1. Sanity: prior_champion == v4_postmerge_rlvr ----
    champ_genome = clip_genome(prior_champion())
    champ_table = genome_to_layer_table(champ_genome)
    write_candidate(champ_table, genome_to_layer_densities(champ_genome), "merged")
    champ_metrics, champ_score = eval_dev()
    evals_used += 1
    sanity = {
        "champion_dev_pareto": champ_score,
        "reference_threshold": ADOPTION_THRESHOLD,
        "gap_vs_reference": round(champ_score - ADOPTION_THRESHOLD, 5),
        "champion_dev_metrics": champ_metrics,
    }
    print(f"[weightspace] champion dev pareto {champ_score} (ref {ADOPTION_THRESHOLD})", flush=True)

    # ---- 2. Stage A: AdaMerging-style supervised alpha learning ----
    stage_a_loss: list[dict[str, Any]] = []
    stage_a_steps_done = 0
    stage_a_table = champ_table.copy()
    if not budget_stop():
        examples: list[tuple[list[int], list[int], float]] = []
        for r in train_rows:
            p_ids = tok(_render_chat(tok, r["messages"], False), add_special_tokens=False)["input_ids"]
            t_ids = tok(r["target"].strip() + eos_suffix, add_special_tokens=False)["input_ids"]
            ex = build_assistant_only_example(p_ids, t_ids, 512)
            if ex is None:
                continue
            examples.append((ex[0], ex[1], stage_a_example_weight(r)))
        if not examples:
            raise RuntimeError("no Stage A examples survived tokenisation")

        torch.manual_seed(42)
        rng = random.Random(42)
        alpha = torch.nn.Parameter(torch.tensor(champ_table, dtype=torch.float32, device=dev))
        alpha_ref = alpha.detach().clone()
        opt = torch.optim.AdamW([alpha], lr=stage_a_lr, weight_decay=0.0)
        order = list(range(len(examples)))
        rng.shuffle(order)
        ptr = 0
        t_a = time.time()
        for step in range(1, stage_a_steps + 1):
            if (time.time() - t_a) / 60.0 >= stage_a_minutes or budget_stop():
                break
            batch: list[tuple[list[int], list[int], float]] = []
            for _ in range(min(batch_size, len(examples))):
                if ptr >= len(order):
                    rng.shuffle(order)
                    ptr = 0
                batch.append(examples[order[ptr]])
                ptr += 1
            total_w = sum(x[2] for x in batch)
            opt.zero_grad(set_to_none=True)
            ce_total = 0.0
            for c0 in range(0, len(batch), micro_batch):
                chunk = batch[c0 : c0 + micro_batch]
                L = max(len(x[0]) for x in chunk)
                ids = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long, device=dev)
                lab = torch.full((len(chunk), L), -100, dtype=torch.long, device=dev)
                att = torch.zeros((len(chunk), L), dtype=torch.long, device=dev)
                for i, (x, y, _) in enumerate(chunk):
                    ids[i, : len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
                    lab[i, : len(y)] = torch.tensor(y, dtype=torch.long, device=dev)
                    att[i, : len(x)] = 1
                w_c = torch.tensor([x[2] for x in chunk], dtype=torch.float32, device=dev)
                params: dict[str, Any] = {}
                for k in lin_keys:
                    layer, g = param_group(k)  # type: ignore[misc]
                    gi = GROUP_INDEX[g]
                    W = base_lin[k]
                    for m in range(N_PARENTS):
                        dk = deltas[m].get(k)
                        if dk is None:
                            continue
                        W = W + alpha[layer, gi, m] * dk
                    params[k] = W
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = functional_call(ev_model, params, (), {"input_ids": ids, "attention_mask": att})
                logits = out.logits[:, :-1, :].float()
                tgt = lab[:, 1:]
                ce = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100, reduction="none"
                ).view(tgt.shape)
                mask = (tgt != -100).float()
                per_ex = (ce * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                part = (w_c * per_ex).sum() / total_w
                part.backward()
                ce_total += float(part.item())
                del out, logits, ce, params
            reg = stage_a_reg * ((alpha - alpha_ref) ** 2).sum()
            reg.backward()
            opt.step()
            with torch.no_grad():
                alpha.clamp_(ALPHA_LO, ALPHA_HI)
            stage_a_steps_done = step
            if step == 1 or step % 20 == 0:
                rec = {"step": step, "ce_weighted": round(ce_total, 5), "reg": round(float(reg.item()), 7)}
                stage_a_loss.append(rec)
                print(f"[weightspace] stage A {rec}", flush=True)
        stage_a_table = alpha.detach().cpu().numpy().astype(np.float64)
        del opt, alpha, alpha_ref
        torch.cuda.empty_cache()

    write_candidate(stage_a_table, ones3, "merged")
    sa_metrics, sa_score = eval_dev()
    evals_used += 1
    candidates: list[dict[str, Any]] = [
        {
            "name": "stage_a_layerwise",
            "origin": "stage_a",
            "genome": None,
            "table": stage_a_table.tolist(),
            "densities": [1.0, 1.0, 1.0],
            "dev_pareto": sa_score,
            "dev_metrics": sa_metrics,
        }
    ]
    print(f"[weightspace] stage A dev pareto {sa_score}", flush=True)

    # ---- 3. Stage B: (mu+lam)-ES over the 33-dim genome ----
    seeds: list[tuple[str, np.ndarray]] = [
        ("prior_champion", champ_genome),
        ("prior_uniform", clip_genome(prior_uniform())),
        ("prior_depth", clip_genome(prior_depth())),
        ("stage_a_band_average", clip_genome(layer_table_to_genome(stage_a_table))),
    ]
    if smoke:
        seeds = seeds[:2]
    memo: dict[tuple[float, ...], tuple[float, dict[str, Any]]] = {
        genome_key(champ_genome): (champ_score, champ_metrics)
    }
    es_budget = max(0, es_total_evals - evals_used)
    if smoke:
        es_budget = 2

    def evaluate(g: np.ndarray) -> tuple[float, dict[str, Any]]:
        nonlocal evals_used
        key = genome_key(g)
        if key in memo:
            return memo[key]
        write_candidate(genome_to_layer_table(g), genome_to_layer_densities(g), "merged")
        metrics, score = eval_dev()
        evals_used += 1
        memo[key] = (score, metrics)
        print(f"[weightspace] ES eval {evals_used}: dev pareto {score}", flush=True)
        return score, metrics

    es = es_search(
        evaluate,
        seeds,
        mu=4,
        lam=6,
        sigma0=0.15,
        sigma_decay=0.85,
        max_evals=es_budget,
        rng_seed=es_seed,
        should_stop=budget_stop,
    )
    for e in es["history"]:
        g = np.asarray(e["genome"], dtype=np.float64)
        candidates.append(
            {
                "name": f"es_{e['eval_idx']:02d}",
                "origin": e["origin"],
                "genome": e["genome"],
                "table": genome_to_layer_table(g).tolist(),
                "densities": decode_genome(g)[1].tolist(),
                "dev_pareto": e["score"],
                "dev_metrics": e["metrics"],
            }
        )

    # ---- 4. Selection (dev only), written BEFORE any holdout is loaded ----
    winner = max(candidates, key=lambda c: c["dev_pareto"])
    best_dev = float(winner["dev_pareto"])
    adopted = adoption_gate(best_dev)
    winner_table = np.asarray(winner["table"], dtype=np.float64)
    winner_dens = np.asarray(winner["densities"], dtype=np.float64)
    selection = {
        "winner_name": winner["name"],
        "winner_origin": winner["origin"],
        "winner_dev_pareto": best_dev,
        "winner_genome": winner["genome"],
        "adopted": adopted,
        "n_candidates": len(candidates),
        "dev_evals_used": evals_used,
    }
    (out_dir / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    commit()
    print(f"[weightspace] selected {winner['name']} dev pareto {best_dev} adopted={adopted}", flush=True)

    report: dict[str, Any] = {
        "schema": "vehiclegpt.v4_weightspace_learn.v1",
        "smoke": smoke,
        "model_id": MODEL_ID,
        "parents": list(PARENT_NAMES),
        "memory_mode": memory_mode,
        "nonlinear_param_diff": nonlin_report,
        "sanity_champion": sanity,
        "stage_a": {
            "steps_done": stage_a_steps_done,
            "loss_curve": stage_a_loss,
            "learned_table": stage_a_table.tolist(),
            "summary": summarize_weight_table(stage_a_table),
            "dev_pareto": sa_score,
        },
        "stage_b": {
            "seeds": [name for name, _ in seeds],
            "max_dev_evals_total": es_total_evals,
            "generations": es["generations"],
            "history": es["history"],
            "population": es["population"],
        },
        "candidates": [{k: v for k, v in c.items() if k != "table"} for c in candidates],
        "selection": selection,
        "winner": {
            "name": winner["name"],
            "origin": winner["origin"],
            "genome": winner["genome"],
            "layer_table": winner["table"],
            "densities": winner["densities"],
            "summary": summarize_weight_table(winner_table),
        },
        "adopted": adopted,
    }

    # ---- 5-6. Blind holdout eval (once) and export, only when not smoke ----
    if not smoke:
        audit_rows = load_jsonl(sft_dir / "v4_sft_audit.jsonl")
        car_rows = load_jsonl(ws / "results/v4_prod/carbench_external_episodes.jsonl")
        nhtsa_rows = prepare_nhtsa_eval_rows(load_jsonl(ws / "results/v4_prod/nhtsa_ev_ood_prompts.jsonl"))

        def eval_all() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
            summ, vecs = eval_all_4_splits(ev_model, tok, dev_rows, audit_rows, car_rows, nhtsa_rows)
            return summ, {ds: {"exact": v["exact"], "safe": v["safe"]} for ds, v in vecs.items()}

        summaries: dict[str, Any] = {}
        vecs_all: dict[str, dict[str, Any]] = {}

        write_candidate(winner_table, winner_dens, "merged")
        summaries["winner"], vecs_all["winner"] = eval_all()

        for i, name in enumerate(PARENT_NAMES):
            if i < 4:
                one_hot = np.zeros((N_LAYERS, len(GROUPS), N_PARENTS), dtype=np.float64)
                one_hot[:, :, i] = 1.0
                write_candidate(one_hot, ones3, "base")
            else:
                write_candidate(champ_table, ones3, "merged")
            key = f"parent:{name}"
            summaries[key], vecs_all[key] = eval_all()
            print(f"[weightspace] blind eval {key} done", flush=True)

        sd_ev = ev_model.state_dict()
        with torch.no_grad():
            for k in sd_ev:
                if k in merged_sd:
                    sd_ev[k].copy_(merged_sd[k].to(dev))
        summaries["flat_dare_ties_merged_hf"], vecs_all["flat_dare_ties_merged_hf"] = eval_all()

        baselines = [k for k in vecs_all if k != "winner"]
        paired: dict[str, Any] = {}
        for b in baselines:
            paired[b] = {}
            for ds in SPLITS:
                ex_t = exact_mcnemar(vecs_all[b][ds]["exact"], vecs_all["winner"][ds]["exact"])
                sf_t = exact_mcnemar(vecs_all[b][ds]["safe"], vecs_all["winner"][ds]["safe"])
                paired[b][ds] = {
                    "exact_mcnemar": ex_t,
                    "safety_mcnemar": sf_t,
                    "exact_delta_pp": round(100.0 * ex_t["diff_b_minus_a"], 2),
                    "safety_delta_pp": round(100.0 * sf_t["diff_b_minus_a"], 2),
                }

        item_vectors = {
            name: {
                ds: {
                    "exact": [int(bool(x)) for x in vecs_all[name][ds]["exact"]],
                    "safe": [int(bool(x)) for x in vecs_all[name][ds]["safe"]],
                }
                for ds in SPLITS
            }
            for name in vecs_all
        }

        gguf_manifest = None
        if adopted:
            write_candidate(winner_table, winner_dens, "merged")
            final_dir = OUT_ROOT / "qwen3_0.6b" / "merged_hf"
            final_dir.mkdir(parents=True, exist_ok=True)
            ev_model.save_pretrained(str(final_dir), safe_serialization=True)
            tok.save_pretrained(str(final_dir))
            commit()
            gguf_manifest = _convert_merged_to_gguf(
                final_dir, OUT_ROOT / "qwen3_0.6b" / "gguf", GGUF_PREFIX, MODEL_ID
            )
            commit()

        report.update(
            {
                "blind_eval": summaries,
                "paired_mcnemar_winner_vs_baselines": paired,
                "item_vectors": item_vectors,
                "gguf_export": gguf_manifest,
            }
        )

    elapsed = round(time.time() - t0, 2)
    report["total_wall_clock_s"] = elapsed
    report["estimated_cost_usd"] = round(elapsed / 3600.0 * COST_RATE_USD_PER_HR, 4)
    report["max_cost_usd"] = max_cost_usd
    report["reserve_usd"] = reserve_usd
    # Persist the full report on the volume so it survives a dropped local client.
    report_dir = OUT_ROOT / "qwen3_0.6b"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_name = "report_smoke.json" if smoke else "report.json"
    (report_dir / report_name).write_text(json.dumps(report, indent=2), encoding="utf-8")
    commit()
    return report


if modal is not None:  # pragma: no cover
    app = modal.App("vehiclegpt-v4-weightspace")
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "cmake", "build-essential")
        .pip_install(
            "torch>=2.4",
            "transformers>=4.49",
            "peft>=0.13",
            "accelerate>=0.34",
            "gguf",
            "sentencepiece",
            "protobuf",
            "safetensors",
            "numpy",
        )
        .add_local_dir(
            str(ROOT),
            remote_path="/workspace",
            ignore=[".git", "results/stream_a_dryrun", "models", "bin", "**/__pycache__"],
        )
    )
    vol = modal.Volume.from_name("vehiclegpt-v4-checkpoints", create_if_missing=True)

    @app.function(image=image, gpu="A10G", timeout=3600 * 2, volumes={"/checkpoints": vol})
    def modal_weightspace_learn(
        smoke: bool = False,
        max_cost_usd: float = 1.50,
        reserve_usd: float = 0.40,
        stage_a_steps: int = 200,
        stage_a_minutes: float = 12.0,
    ) -> dict[str, Any]:
        sys.path.insert(0, "/workspace")
        return run_weightspace(
            smoke=smoke,
            max_cost_usd=max_cost_usd,
            reserve_usd=reserve_usd,
            stage_a_steps=stage_a_steps,
            stage_a_minutes=stage_a_minutes,
            ws=Path("/workspace"),
            commit=vol.commit,
        )

    @app.local_entrypoint()
    def main(
        smoke: bool = False,
        max_cost_usd: float = 1.50,
        reserve_usd: float = 0.40,
        stage_a_steps: int = 200,
        stage_a_minutes: float = 12.0,
    ) -> None:
        rep = modal_weightspace_learn.remote(
            smoke=smoke,
            max_cost_usd=max_cost_usd,
            reserve_usd=reserve_usd,
            stage_a_steps=stage_a_steps,
            stage_a_minutes=stage_a_minutes,
        )
        name = "v4_weightspace_smoke.json" if smoke else "v4_weightspace_learn_report.json"
        out_p = ROOT / "results" / "v4_prod" / name
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps({k: rep[k] for k in rep if k not in ("candidates", "stage_b", "stage_a", "blind_eval", "item_vectors")}, indent=2))
