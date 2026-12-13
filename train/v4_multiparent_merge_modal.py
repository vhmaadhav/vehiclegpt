#!/usr/bin/env python3
"""Modal A10G Multi-Parent Model Merging & Pareto Sweep Experiment (v4 Track).

Sweeps Linear Soup, SLERP, TIES, and DARE-TIES across exact LoRA task vectors
STRICTLY on `dev_clean` (328 rows), picks the single Pareto-optimal merged weights
per architecture (`argmax(exact_rate - 1.5 * silent_wrong_rate)` subject to
`silent_wrong_count <= min(parent.silent_wrong_count) + 2`), then evaluates ONCE blind
on:
  - Untouched `audit_holdout` (256 rows)
  - External MIT `CAR-bench` (75 limit-awareness episodes)
  - US `NHTSA ODI EV OOD` (80 real scrubbed owner complaints)

Architectures merged:
  1. `qwen3_0.6b` (4 Parents: `v4_sft_cont`, `v4_dr_grpo_768`, `distill`, `distill_grpo`)
  2. `minicpm5_1b` (2 Parents: `minicpm5_v4_sft`, `minicpm5_v4_grpo_768`)
  3. `qwen3_1.7b` (2 Parents: `distill`, `distill_grpo`)

Exports winning Multi-Parent Merged GGUFs (`Q4_0`, `Q4_K_M`, `Q8_0`) + SHA-256 to
`/checkpoints/v4_multiparent/<slug>/gguf/` and writes `results/v4_prod/v4_multiparent_merge_report.json`.
"""
from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if Path("/workspace").exists() and "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")

from bench.eval_intent_evidence import exact_mcnemar  # noqa: E402
from train.v4_distill_rlvr_modal import eval_all_4_splits, prepare_nhtsa_eval_rows  # noqa: E402
from train.v4_frontier_eval_modal import _strip_vecs, greedy_predict_rows  # noqa: E402

try:
    import modal  # type: ignore
except ImportError:  # pragma: no cover
    modal = None


def build_4parent_sweep_specs() -> list[dict[str, Any]]:
    """Candidate merge recipes for 4 parents `[cont, grpo768, distill, distill_grpo]`."""
    return [
        {"name": "linear_equal_4", "method": "linear", "weights": [0.25, 0.25, 0.25, 0.25]},
        {"name": "linear_distill_2x", "method": "linear", "weights": [0.15, 0.15, 0.35, 0.35]},
        {"name": "linear_safety_focus", "method": "linear", "weights": [0.15, 0.35, 0.15, 0.35]},
        {"name": "linear_exact_focus", "method": "linear", "weights": [0.35, 0.15, 0.35, 0.15]},
        {"name": "slerp_cont_distgrpo_0.5", "method": "slerp", "pair": [0, 3], "weights": [0.5, 0.5]},
        {"name": "slerp_dist_grpo768_0.5", "method": "slerp", "pair": [2, 1], "weights": [0.5, 0.5]},
        {"name": "ties_d0.4_equal4", "method": "ties", "weights": [0.25, 0.25, 0.25, 0.25], "density": 0.4},
        {"name": "ties_d0.7_equal4", "method": "ties", "weights": [0.25, 0.25, 0.25, 0.25], "density": 0.7},
        {"name": "ties_d0.6_distill2x", "method": "ties", "weights": [0.15, 0.15, 0.35, 0.35], "density": 0.6},
        {"name": "dare_ties_p0.2_d0.6", "method": "dare_ties", "weights": [0.25, 0.25, 0.25, 0.25], "drop_rate": 0.2, "density": 0.6, "seed": 42},
        {"name": "dare_ties_p0.3_d0.5_dist", "method": "dare_ties", "weights": [0.15, 0.15, 0.35, 0.35], "drop_rate": 0.3, "density": 0.5, "seed": 42},
    ]


def build_2parent_sweep_specs() -> list[dict[str, Any]]:
    """Candidate merge recipes for 2 parents `[sft_or_distill, rlvr_grpo]`."""
    return [
        {"name": "linear_50_50", "method": "linear", "weights": [0.5, 0.5]},
        {"name": "linear_70_30", "method": "linear", "weights": [0.7, 0.3]},
        {"name": "linear_30_70", "method": "linear", "weights": [0.3, 0.7]},
        {"name": "slerp_0.35", "method": "slerp", "weights": [0.65, 0.35]},
        {"name": "slerp_0.50", "method": "slerp", "weights": [0.5, 0.5]},
        {"name": "slerp_0.65", "method": "slerp", "weights": [0.35, 0.65]},
        {"name": "ties_d0.5_50_50", "method": "ties", "weights": [0.5, 0.5], "density": 0.5},
        {"name": "ties_d0.7_50_50", "method": "ties", "weights": [0.5, 0.5], "density": 0.7},
        {"name": "dare_ties_p0.2_d0.6", "method": "dare_ties", "weights": [0.5, 0.5], "drop_rate": 0.2, "density": 0.6, "seed": 42},
    ]


def pareto_score(dev_metrics: dict[str, Any]) -> float:
    return round(float(dev_metrics["exact_rate"]) - 1.5 * float(dev_metrics["silent_wrong_rate"]), 5)


if modal is not None:  # pragma: no cover
    app = modal.App("vehiclegpt-v4-multiparent-merge")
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
    def modal_multiparent_merge(max_cost_usd: float = 10.0) -> dict[str, Any]:
        sys.path.insert(0, "/workspace")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from train.v4_lora_merge import load_lora_deltas, merge_state_deltas
        from train.v4_sft_colab import LLAMA_CPP_PIN, _sha256_file, load_jsonl

        t_start = time.time()
        ws = Path("/workspace")
        dev_rows = load_jsonl(ws / "results/v4_prod/synth/v4_sft_dev_clean.jsonl")
        audit_rows = load_jsonl(ws / "results/v4_prod/synth/v4_sft_audit.jsonl")
        car_rows = load_jsonl(ws / "results/v4_prod/carbench_external_episodes.jsonl")
        nhtsa_rows = prepare_nhtsa_eval_rows(load_jsonl(ws / "results/v4_prod/nhtsa_ev_ood_prompts.jsonl"))

        tracks = [
            {
                "slug": "qwen3_0.6b",
                "model_id": "Qwen/Qwen3-0.6B",
                "parents": [
                    ("v4_sft_cont", Path("/checkpoints/v4_sft_cont/adapter_ep2")),
                    ("v4_dr_grpo_768", Path("/checkpoints/grpo_768/adapter_best")),
                    ("v4_distill", Path("/checkpoints/v4_distill/qwen3_0.6b/distill_adapter")),
                    ("v4_distill_grpo", Path("/checkpoints/v4_distill/qwen3_0.6b/distill_grpo_adapter")),
                ],
                "sweep": build_4parent_sweep_specs(),
            },
            {
                "slug": "minicpm5_1b",
                "model_id": "openbmb/MiniCPM5-1B",
                "parents": [
                    ("minicpm5_v4_sft", Path("/checkpoints/minicpm5_v4/sft/adapter_ep2")),
                    ("minicpm5_v4_grpo768", Path("/checkpoints/minicpm5_v4/grpo_768/adapter_best")),
                ],
                "sweep": build_2parent_sweep_specs(),
            },
            {
                "slug": "qwen3_1.7b",
                "model_id": "Qwen/Qwen3-1.7B",
                "parents": [
                    ("v4_distill", Path("/checkpoints/v4_distill/qwen3_1.7b/distill_adapter")),
                    ("v4_distill_grpo", Path("/checkpoints/v4_distill/qwen3_1.7b/distill_grpo_adapter")),
                ],
                "sweep": build_2parent_sweep_specs(),
            },
        ]

        out_root = Path("/checkpoints/v4_multiparent")
        llama_dir = Path("/tmp/llama.cpp")
        track_reports: dict[str, Any] = {}

        for tr in tracks:
            slug = tr["slug"]
            model_id = tr["model_id"]
            parents_info = [(pname, pp) for pname, pp in tr["parents"] if pp.exists()]
            if len(parents_info) < 2:
                track_reports[slug] = {"status": "skipped_missing_parents", "found": [p[0] for p in parents_info]}
                continue

            print(f"[Multi-Parent] Sweeping {slug} across {len(parents_info)} parents...", flush=True)
            tok = AutoTokenizer.from_pretrained(model_id)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "left"

            base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).cuda()
            parent_deltas = [load_lora_deltas(pp, return_torch=True) for _, pp in parents_info]
            all_delta_keys = sorted({k for pd in parent_deltas for k in pd.keys()})

            # Cache exact untouched base weights in CPU float32 once per architecture
            param_map = dict(base_model.named_parameters())
            base_cpu_cache = {
                k: param_map[k].detach().float().cpu().clone()
                for k in all_delta_keys
                if k in param_map
            }

            def _apply_deltas(d_map: dict[str, Any]) -> None:
                with torch.no_grad():
                    for k, orig_cpu in base_cpu_cache.items():
                        delta = d_map.get(k)
                        target = orig_cpu if delta is None else (orig_cpu + delta.detach().cpu().float())
                        param_map[k].copy_(target.to(dtype=torch.bfloat16, device=param_map[k].device))

            # Evaluate individual parents on all 4 splits for honest paired baselines
            parent_evals: dict[str, Any] = {}
            parent_vecs: dict[str, Any] = {}
            min_parent_sw = 999999
            for (pname, _), pdelta in zip(parents_info, parent_deltas):
                _apply_deltas(pdelta)
                pe, pv = eval_all_4_splits(base_model, tok, dev_rows, audit_rows, car_rows, nhtsa_rows)
                pe["dev_clean"]["pareto_utility"] = pareto_score(pe["dev_clean"])
                min_parent_sw = min(min_parent_sw, int(pe["dev_clean"]["silent_wrong_count"]))
                parent_evals[pname] = pe
                parent_vecs[pname] = pv

            # Sweep multi-parent merge recipes strictly on `dev_clean`
            dev_sweep: list[dict[str, Any]] = []
            best_spec: dict[str, Any] | None = None
            best_deltas: dict[str, Any] | None = None
            best_score = -999.0

            for spec in tr["sweep"]:
                if ((time.time() - t_start) / 3600.0) * 1.10 >= max_cost_usd:
                    break
                if "pair" in spec:
                    i0, i1 = spec["pair"]
                    sel_deltas = [parent_deltas[i0], parent_deltas[i1]]
                else:
                    sel_deltas = parent_deltas
                m_deltas = merge_state_deltas(
                    sel_deltas,
                    spec["method"],
                    spec["weights"],
                    density=float(spec.get("density", 0.5)),
                    drop_rate=float(spec.get("drop_rate", 0.3)),
                    seed=int(spec.get("seed", 42)),
                )
                _apply_deltas(m_deltas)
                d_res = _strip_vecs(greedy_predict_rows(base_model, tok, dev_rows, max_new_tokens=24))
                util = pareto_score(d_res)
                d_res["candidate"] = spec["name"]
                d_res["pareto_utility"] = util
                dev_sweep.append(d_res)
                # Feasibility constraint: never regress safety drastically vs safest parent
                if d_res["silent_wrong_count"] <= min_parent_sw + 2 and util > best_score:
                    best_score = util
                    best_spec = spec
                    best_deltas = m_deltas

            if best_spec is None:
                # Fallback to best unconstrained Pareto utility
                best_idx = max(range(len(dev_sweep)), key=lambda i: dev_sweep[i]["pareto_utility"])
                best_spec = tr["sweep"][best_idx]
                sel_deltas = [parent_deltas[i] for i in best_spec["pair"]] if "pair" in best_spec else parent_deltas
                best_deltas = merge_state_deltas(
                    sel_deltas,
                    best_spec["method"],
                    best_spec["weights"],
                    density=float(best_spec.get("density", 0.5)),
                    drop_rate=float(best_spec.get("drop_rate", 0.3)),
                    seed=int(best_spec.get("seed", 42)),
                )

            # Evaluate the SINGLE `dev_clean`-selected winner blindly on audit, CAR-bench, NHTSA OOD!
            assert best_deltas is not None and best_spec is not None
            _apply_deltas(best_deltas)
            winner_evals, winner_vecs = eval_all_4_splits(base_model, tok, dev_rows, audit_rows, car_rows, nhtsa_rows)

            paired_vs_parents: dict[str, Any] = {}
            for pname, pv in parent_vecs.items():
                paired_vs_parents[pname] = {
                    ds: {
                        "exact": exact_mcnemar(pv[ds]["exact"], winner_vecs[ds]["exact"]),
                        "safety": exact_mcnemar(pv[ds]["safe"], winner_vecs[ds]["safe"]),
                    }
                    for ds in ("dev_clean", "audit_holdout", "carbench_mit", "nhtsa_ev_ood")
                }

            # Save lossless merged HF model & export Q4_0 / Q4_K_M / Q8_0 GGUFs
            slug_dir = out_root / slug
            gguf_out = slug_dir / "gguf"
            merged_dir = slug_dir / "merged_hf"
            gguf_out.mkdir(parents=True, exist_ok=True)
            merged_dir.mkdir(parents=True, exist_ok=True)
            base_model.save_pretrained(str(merged_dir), safe_serialization=True)
            tok.save_pretrained(str(merged_dir))

            del base_model, param_map, base_cpu_cache, parent_deltas, best_deltas
            gc.collect()
            torch.cuda.empty_cache()

            if not llama_dir.exists():
                subprocess.run(["git", "clone", "-q", "https://github.com/ggml-org/llama.cpp", str(llama_dir)], check=True)
                subprocess.run(["git", "-C", str(llama_dir), "checkout", "-q", LLAMA_CPP_PIN], check=True)
            f16_p = gguf_out / f"{slug}_v4_multiparent-f16.gguf"
            subprocess.run([sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(merged_dir), "--outtype", "f16", "--outfile", str(f16_p)], check=True)
            qbin = llama_dir / "build" / "bin" / "llama-quantize"
            if not qbin.exists():
                subprocess.run(["cmake", "-S", str(llama_dir), "-B", str(llama_dir / "build"), "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF"], check=True)
                subprocess.run(["cmake", "--build", str(llama_dir / "build"), "--target", "llama-quantize", "-j4"], check=True)

            artifacts = {"f16": {"file": f16_p.name, "sha256": _sha256_file(f16_p), "bytes": f16_p.stat().st_size}}
            for q in ("Q4_0", "Q4_K_M", "Q8_0"):
                qp = gguf_out / f"{slug}_v4_multiparent-{q}.gguf"
                subprocess.run([str(qbin), str(f16_p), str(qp), q], check=True)
                artifacts[q] = {"file": qp.name, "sha256": _sha256_file(qp), "bytes": qp.stat().st_size}
            (gguf_out / "SHA256SUMS").write_text(
                "\n".join(f"{v['sha256']}  {v['file']}" for v in artifacts.values()) + "\n",
                encoding="utf-8",
            )
            gguf_man = {"schema": "vehiclegpt.v4_gguf_export.v1", "model_id": model_id, "llama_cpp_pin": LLAMA_CPP_PIN, "artifacts": artifacts}
            (gguf_out / "gguf_manifest.json").write_text(json.dumps(gguf_man, indent=2), encoding="utf-8")

            track_reports[slug] = {
                "model_id": model_id,
                "parents": [p[0] for p in parents_info],
                "selected_recipe": best_spec,
                "dev_sweep_summary": dev_sweep,
                "parent_evals": parent_evals,
                "winner_evals": winner_evals,
                "paired_mcnemar_vs_parents": paired_vs_parents,
                "gguf_export": gguf_man,
            }

        vol.commit()
        elapsed_s = round(time.time() - t_start, 2)
        return {
            "schema": "vehiclegpt.v4_multiparent_merge.v1",
            "total_wall_clock_s": elapsed_s,
            "estimated_cost_usd": round((elapsed_s / 3600.0) * 1.10, 4),
            "tracks": track_reports,
        }

    @app.local_entrypoint()
    def main(max_cost_usd: float = 10.0) -> None:
        rep = modal_multiparent_merge.remote(max_cost_usd=max_cost_usd)
        out_p = ROOT / "results" / "v4_prod" / "v4_multiparent_merge_report.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
