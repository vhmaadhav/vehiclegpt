#!/usr/bin/env python3
"""Multi-Parent LoRA Task-Vector Merging Operators (Linear Soup, SLERP, TIES, DARE-TIES).

Works in pure NumPy (zero-GPU/zero-torch dependency for offline verification) and seamlessly
accepts `torch.Tensor` inputs/outputs when PyTorch is available on GPU/Modal workers.
Materializes exact per-layer LoRA task vectors `dW_i = (alpha / r) * (B_i @ A_i)` in
float32 so parents of any LoRA rank can be merged without cross-term artifacts.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import torch  # type: ignore
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


def _is_torch_tensor(x: Any) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _to_np(x: Any) -> tuple[np.ndarray, bool]:
    if _is_torch_tensor(x):
        return x.detach().cpu().to(torch.float32).numpy(), True
    return np.asarray(x, dtype=np.float32), False


def _maybe_to_torch(arr: np.ndarray, ref: Any) -> Any:
    if _is_torch_tensor(ref):
        return torch.from_numpy(np.ascontiguousarray(arr)).to(device=ref.device, dtype=torch.float32)
    return arr.astype(np.float32, copy=False)


def merge_linear(deltas: Sequence[Any], weights: Sequence[float]) -> Any:
    """Weighted linear task-vector sum (Task Arithmetic / Rewarded Soup)."""
    if not deltas or len(deltas) != len(weights):
        raise ValueError("deltas and weights must be non-empty and equal length")
    first_np, _ = _to_np(deltas[0])
    out = np.zeros_like(first_np, dtype=np.float32)
    for d, w in zip(deltas, weights):
        wf = float(w)
        if wf != 0.0:
            dn, _ = _to_np(d)
            out += wf * dn
    return _maybe_to_torch(out, deltas[0])


def merge_slerp(
    delta_a: Any,
    delta_b: Any,
    t: float,
    *,
    dot_threshold: float = 0.9995,
) -> Any:
    """Spherical linear interpolation (SLERP) between two task vectors with norm preservation."""
    t_f = float(t)
    a, _ = _to_np(delta_a)
    b, _ = _to_np(delta_b)
    if t_f <= 0.0:
        return _maybe_to_torch(a.copy(), delta_a)
    if t_f >= 1.0:
        return _maybe_to_torch(b.copy(), delta_a)

    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return _maybe_to_torch((1.0 - t_f) * a + t_f * b, delta_a)

    a_hat = a / na
    b_hat = b / nb
    dot = max(-1.0, min(1.0, float(np.sum(a_hat * b_hat))))
    if abs(dot) > dot_threshold:
        return _maybe_to_torch((1.0 - t_f) * a + t_f * b, delta_a)

    theta = math.acos(dot)
    sin_theta = math.sin(theta)
    if abs(sin_theta) < 1e-8:
        return _maybe_to_torch((1.0 - t_f) * a + t_f * b, delta_a)

    wa = math.sin((1.0 - t_f) * theta) / sin_theta
    wb = math.sin(t_f * theta) / sin_theta
    interp_dir = wa * a_hat + wb * b_hat
    dir_norm = float(np.linalg.norm(interp_dir))
    target_norm = (1.0 - t_f) * na + t_f * nb
    if dir_norm < 1e-12:
        return _maybe_to_torch((1.0 - t_f) * a + t_f * b, delta_a)
    return _maybe_to_torch(interp_dir * (target_norm / dir_norm), delta_a)


def _trim_by_magnitude(arr: np.ndarray, density: float) -> np.ndarray:
    arr_f = np.asarray(arr, dtype=np.float32)
    if density >= 1.0:
        return arr_f
    if density <= 0.0:
        return np.zeros_like(arr_f, dtype=np.float32)
    flat = arr_f.reshape(-1)
    n = flat.size
    k = max(1, min(n, int(math.ceil(density * n))))
    if k == n:
        return arr_f
    abs_flat = np.abs(flat)
    thresh = float(np.partition(abs_flat, n - k)[n - k])
    mask = (abs_flat > 0.0) if thresh == 0.0 else (abs_flat >= thresh)
    return (flat * mask.astype(np.float32)).reshape(arr_f.shape)


def merge_ties(
    deltas: Sequence[Any],
    weights: Sequence[float],
    *,
    density: float = 0.5,
) -> Any:
    """TIES-Merging: Trim low-magnitude entries, Elect majority sign, Disjoint merge."""
    if not deltas or len(deltas) != len(weights):
        raise ValueError("deltas and weights must be non-empty and equal length")
    trimmed = [_trim_by_magnitude(_to_np(d)[0], density) for d in deltas]
    weighted_sum = np.zeros_like(trimmed[0], dtype=np.float32)
    for td, w in zip(trimmed, weights):
        weighted_sum += float(w) * td
    elected_sign = np.sign(weighted_sum)

    acc = np.zeros_like(weighted_sum, dtype=np.float32)
    agree_w = np.zeros_like(weighted_sum, dtype=np.float32)
    for td, w in zip(trimmed, weights):
        wf = float(w)
        if wf <= 0.0:
            continue
        agree = ((td * elected_sign) > 0.0).astype(np.float32)
        acc += wf * td * agree
        agree_w += wf * agree

    out = np.zeros_like(weighted_sum, dtype=np.float32)
    nz = agree_w > 0.0
    out[nz] = acc[nz] / agree_w[nz]
    return _maybe_to_torch(out, deltas[0])


def merge_dare_ties(
    deltas: Sequence[Any],
    weights: Sequence[float],
    *,
    drop_rate: float = 0.3,
    density: float = 0.5,
    seed: int = 42,
) -> Any:
    """DARE-TIES: deterministic Bernoulli drop + `1/(1-p)` rescale followed by TIES-Merging."""
    if not (0.0 <= drop_rate < 1.0):
        raise ValueError(f"drop_rate must be in [0, 1), got {drop_rate}")
    if drop_rate == 0.0:
        return merge_ties(deltas, weights, density=density)

    keep_prob = 1.0 - float(drop_rate)
    scale = 1.0 / keep_prob
    rescaled: list[np.ndarray] = []
    for idx, d in enumerate(deltas):
        dn, _ = _to_np(d)
        rng = np.random.default_rng(seed + idx)
        mask = (rng.random(dn.shape, dtype=np.float32) < keep_prob).astype(np.float32)
        rescaled.append(dn * mask * scale)
    merged_np = merge_ties(rescaled, weights, density=density)
    return _maybe_to_torch(merged_np, deltas[0])


def load_lora_deltas(adapter_dir: Path, *, return_torch: bool | None = None) -> dict[str, Any]:
    """Load a PEFT LoRA adapter (`.safetensors`, `.bin`, or `.npz`) into `{weight_key: delta}`."""
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    alpha = float(cfg.get("lora_alpha", 32))
    r_default = float(cfg.get("r", 16))
    alpha_pat = cfg.get("alpha_pattern") or {}
    rank_pat = cfg.get("rank_pattern") or {}

    raw: dict[str, np.ndarray] = {}
    sf_path = adapter_dir / "adapter_model.safetensors"
    bin_path = adapter_dir / "adapter_model.bin"
    npz_path = adapter_dir / "adapter_model.npz"

    if sf_path.exists():
        from safetensors.torch import load_file  # type: ignore

        raw_t = load_file(str(sf_path), device="cpu")
        raw = {k: v.float().numpy() for k, v in raw_t.items()}
    elif npz_path.exists():
        with np.load(str(npz_path)) as npz:
            raw = {k: np.asarray(npz[k], dtype=np.float32) for k in npz.files}
    elif bin_path.exists() and torch is not None:
        raw_t = torch.load(str(bin_path), map_location="cpu")
        raw = {k: v.float().numpy() for k, v in raw_t.items()}
    else:
        raise FileNotFoundError(f"No supported adapter weights found in {adapter_dir}")

    pairs: dict[str, dict[str, np.ndarray]] = {}
    for k, v in raw.items():
        if ".lora_A." in k:
            prefix = k.split(".lora_A.")[0]
            pairs.setdefault(prefix, {})["A"] = v
        elif ".lora_B." in k:
            prefix = k.split(".lora_B.")[0]
            pairs.setdefault(prefix, {})["B"] = v

    use_torch = (torch is not None) if return_torch is None else return_torch
    deltas: dict[str, Any] = {}
    for prefix, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            continue
        A = np.asarray(ab["A"], dtype=np.float32)
        B = np.asarray(ab["B"], dtype=np.float32)
        clean_key = prefix.removeprefix("base_model.model.") + ".weight"
        mod_r = float(rank_pat.get(prefix, A.shape[0] or r_default))
        mod_alpha = float(alpha_pat.get(prefix, alpha))
        scaling = mod_alpha / max(1.0, mod_r)
        mat = (B @ A) * np.float32(scaling)
        deltas[clean_key] = torch.from_numpy(mat) if (use_torch and torch is not None) else mat
    return deltas


def merge_state_deltas(
    parent_deltas: Sequence[Mapping[str, Any]],
    method: str,
    weights: Sequence[float],
    *,
    density: float = 0.5,
    drop_rate: float = 0.3,
    seed: int = 42,
) -> dict[str, Any]:
    """Merge multiple `{weight_key: delta}` mappings with `linear`, `slerp`, `ties`, or `dare_ties`."""
    all_keys = sorted({k for pd in parent_deltas for k in pd.keys()})
    merged: dict[str, Any] = {}
    for k in all_keys:
        ref = next(pd[k] for pd in parent_deltas if k in pd)
        ref_np, is_t = _to_np(ref)
        tensors = []
        for pd in parent_deltas:
            if k in pd:
                tensors.append(pd[k])
            else:
                z = np.zeros_like(ref_np, dtype=np.float32)
                tensors.append(torch.from_numpy(z) if (is_t and torch is not None) else z)
        if method == "linear":
            merged[k] = merge_linear(tensors, weights)
        elif method == "slerp":
            if len(tensors) != 2:
                raise ValueError("slerp expects exactly 2 parents")
            wsum = float(weights[0]) + float(weights[1])
            t = float(weights[1]) / wsum if wsum > 0 else 0.5
            merged[k] = merge_slerp(tensors[0], tensors[1], t)
        elif method == "ties":
            merged[k] = merge_ties(tensors, weights, density=density)
        elif method == "dare_ties":
            merged[k] = merge_dare_ties(tensors, weights, drop_rate=drop_rate, density=density, seed=seed)
        else:
            raise ValueError(f"Unknown merge method: {method}")
    return merged
