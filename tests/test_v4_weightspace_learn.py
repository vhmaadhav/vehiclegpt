"""Offline unit tests for train/v4_weightspace_learn_modal.py (no GPU, no modal, no torch required)."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from train.v4_lora_merge import _trim_by_magnitude, load_lora_deltas
from train.v4_weightspace_learn_modal import (
    ADOPTION_THRESHOLD,
    BANDS,
    GENOME_DIM,
    N_LAYERS,
    N_PARENTS,
    adoption_gate,
    band_idx,
    band_of,
    clip_genome,
    decode_genome,
    encode_genome,
    es_search,
    genome_to_layer_densities,
    genome_to_layer_table,
    layer_table_to_genome,
    param_group,
    prior_champion,
    prior_depth,
    prior_uniform,
    stage_a_example_weight,
    summarize_weight_table,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
ROOT = Path(__file__).resolve().parents[1]


class TestParamGroup(unittest.TestCase):
    def test_linear_keys_map_to_layer_and_group(self) -> None:
        self.assertEqual(param_group("model.layers.5.self_attn.q_proj.weight"), (5, "attn"))
        self.assertEqual(param_group("model.layers.27.self_attn.o_proj.weight"), (27, "attn"))
        self.assertEqual(param_group("model.layers.0.mlp.gate_proj.weight"), (0, "mlp"))
        self.assertEqual(param_group("model.layers.20.mlp.down_proj.weight"), (20, "mlp"))

    def test_peft_prefix_accepted(self) -> None:
        self.assertEqual(param_group("base_model.model.model.layers.3.self_attn.v_proj.weight"), (3, "attn"))

    def test_non_merged_params_are_none(self) -> None:
        for key in (
            "model.embed_tokens.weight",
            "lm_head.weight",
            "model.norm.weight",
            "model.layers.3.input_layernorm.weight",
            "model.layers.3.post_attention_layernorm.weight",
            "model.layers.3.self_attn.q_norm.weight",
            "model.layers.3.self_attn.k_norm.weight",
            "model.layers.3.self_attn.q_proj.bias",
            "model.layers.28.self_attn.q_proj.weight",
        ):
            self.assertIsNone(param_group(key), key)

    def test_all_28_layers_seven_modules_covered(self) -> None:
        keys = []
        for layer in range(N_LAYERS):
            for mod in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                keys.append(f"model.layers.{layer}.{mod}.weight")
        groups = [param_group(k) for k in keys]
        self.assertTrue(all(g is not None for g in groups))
        self.assertEqual(len(set(groups)), N_LAYERS * 2)


class TestBands(unittest.TestCase):
    def test_band_edges(self) -> None:
        self.assertEqual(band_idx(0), 0)
        self.assertEqual(band_idx(9), 0)
        self.assertEqual(band_idx(10), 1)
        self.assertEqual(band_idx(18), 1)
        self.assertEqual(band_idx(19), 2)
        self.assertEqual(band_idx(27), 2)
        self.assertEqual(band_of(12), "mid")
        self.assertEqual(BANDS, ("early", "mid", "late"))

    def test_out_of_range_raises(self) -> None:
        with self.assertRaises(ValueError):
            band_idx(28)
        with self.assertRaises(ValueError):
            band_idx(-1)


class TestGenome(unittest.TestCase):
    def test_dimensions(self) -> None:
        self.assertEqual(GENOME_DIM, 33)
        self.assertEqual(prior_champion().shape, (33,))

    def test_encode_decode_roundtrip(self) -> None:
        rng = np.random.default_rng(1)
        alpha = rng.normal(size=(3, 2, 5))
        dens = rng.uniform(0.2, 1.0, size=3)
        g = encode_genome(alpha, dens)
        a2, d2 = decode_genome(g)
        np.testing.assert_allclose(a2, alpha)
        np.testing.assert_allclose(d2, dens)

    def test_decode_rejects_wrong_size(self) -> None:
        with self.assertRaises(ValueError):
            decode_genome(np.zeros(32))

    def test_clip_bounds(self) -> None:
        g = np.zeros(33)
        g[:30] = np.linspace(-5, 5, 30)
        g[30:] = [0.0, 0.5, 9.0]
        c = clip_genome(g)
        self.assertTrue(np.all(c[:30] >= -0.25) and np.all(c[:30] <= 1.5))
        np.testing.assert_allclose(c[30:], [0.2, 0.5, 1.0])
        # clip must not mutate its input
        self.assertEqual(g[30], 0.0)

    def test_layer_table_shape_and_band_constancy(self) -> None:
        g = clip_genome(prior_depth())
        table = genome_to_layer_table(g)
        self.assertEqual(table.shape, (N_LAYERS, 2, N_PARENTS))
        np.testing.assert_allclose(table[0], table[9])
        np.testing.assert_allclose(table[10], table[18])
        np.testing.assert_allclose(table[19], table[27])
        dens = genome_to_layer_densities(g)
        self.assertEqual(dens.shape, (N_LAYERS,))
        self.assertTrue(np.allclose(dens, 1.0))

    def test_champion_reproduces_postmerge_only(self) -> None:
        g = prior_champion()
        table = genome_to_layer_table(g)
        self.assertTrue(np.all(table[:, :, 4] == 1.0))
        self.assertTrue(np.all(table[:, :, :4] == 0.0))
        _, dens = decode_genome(g)
        np.testing.assert_allclose(dens, [1.0, 1.0, 1.0])

    def test_uniform_prior(self) -> None:
        alpha, dens = decode_genome(prior_uniform())
        np.testing.assert_allclose(alpha[:, :, :4], 0.25)
        self.assertTrue(np.all(alpha[:, :, 4] == 0.0))
        np.testing.assert_allclose(dens, 0.6)

    def test_depth_prior(self) -> None:
        alpha, dens = decode_genome(prior_depth())
        self.assertEqual(alpha[0, 0, 2], 1.0)  # early -> v4_distill
        self.assertEqual(alpha[1, 1, 0], 1.0)  # mid -> v4_sft_cont
        self.assertEqual(alpha[2, 0, 1], 0.5)  # late -> dr_grpo_768
        self.assertEqual(alpha[2, 1, 4], 0.5)  # late -> postmerge
        self.assertTrue(np.allclose(dens, 1.0))
        # Each band's total weight is 1.0 (depth prior is a convex combination).
        for b in range(3):
            self.assertAlmostEqual(float(alpha[b, 0].sum()), 1.0)

    def test_layer_table_to_genome_band_average(self) -> None:
        table = np.zeros((N_LAYERS, 2, N_PARENTS))
        table[:10, :, 0] = 0.2
        table[10:19, :, 0] = 0.4
        table[19:, :, 0] = 0.6
        alpha, dens = decode_genome(layer_table_to_genome(table))
        np.testing.assert_allclose(alpha[:, :, 0], [[0.2, 0.2], [0.4, 0.4], [0.6, 0.6]])
        np.testing.assert_allclose(dens, 1.0)

    def test_summarize_weight_table(self) -> None:
        table = genome_to_layer_table(prior_depth())
        s = summarize_weight_table(table)
        self.assertEqual(set(s.keys()), {"early", "mid", "late"})
        self.assertEqual(set(s["early"].keys()), {"attn", "mlp"})
        self.assertEqual(set(s["early"]["attn"].keys()), {
            "v4_sft_cont", "v4_dr_grpo_768", "v4_distill", "v4_distill_grpo", "v4_postmerge_rlvr"})
        self.assertAlmostEqual(s["early"]["mlp"]["v4_distill"], 1.0)
        self.assertAlmostEqual(s["late"]["attn"]["v4_postmerge_rlvr"], 0.5)


class TestEsSearch(unittest.TestCase):
    def _target(self) -> np.ndarray:
        return clip_genome(prior_depth())

    def test_toy_quadratic_improves_over_seeds_and_respects_budget(self) -> None:
        target = self._target()

        def fn(g: np.ndarray) -> float:
            return -float(np.sum((g - target) ** 2))

        seeds = [prior_uniform(), prior_champion()]
        seed_best = max(fn(clip_genome(s)) for s in seeds)
        res = es_search(fn, seeds, mu=4, lam=6, max_evals=30, rng_seed=3)
        self.assertLessEqual(len(res["history"]), 30)
        self.assertGreaterEqual(res["best"]["score"], seed_best)
        self.assertEqual(res["history"][0]["origin"], "seed:seed0")
        self.assertIn("eval_idx", res["best"])
        self.assertEqual(len(res["best"]["genome"]), GENOME_DIM)

    def test_deterministic_for_same_rng_seed(self) -> None:
        target = self._target()

        def fn(g: np.ndarray) -> float:
            return -float(np.sum((g - target) ** 2))

        a = es_search(fn, [prior_uniform()], max_evals=15, rng_seed=7)
        b = es_search(fn, [prior_uniform()], max_evals=15, rng_seed=7)
        self.assertEqual([e["score"] for e in a["history"]], [e["score"] for e in b["history"]])

    def test_cache_does_not_double_evaluate(self) -> None:
        calls: list[int] = []

        def fn(g: np.ndarray) -> float:
            calls.append(1)
            return float(g[0])

        res = es_search(fn, [prior_champion(), prior_champion()], max_evals=5, rng_seed=0)
        # Duplicate seed collapses to one real evaluation.
        self.assertEqual(len(calls), len(res["history"]))
        keys = {tuple(np.round(e["genome"], 3)) for e in res["history"]}
        self.assertEqual(len(keys), len(res["history"]))

    def test_should_stop_halts_search(self) -> None:
        evals: list[int] = []

        def fn(g: np.ndarray) -> float:
            evals.append(1)
            return float(-np.sum(g**2))

        res = es_search(fn, [prior_uniform()], max_evals=100, rng_seed=0,
                        should_stop=lambda: len(evals) >= 4)
        self.assertEqual(len(res["history"]), 4)
        self.assertEqual(len(evals), 4)

    def test_metrics_tuple_is_kept(self) -> None:
        def fn(g: np.ndarray) -> tuple[float, dict]:
            return float(-np.sum(g**2)), {"exact_rate": 0.5}

        res = es_search(fn, [prior_uniform()], max_evals=2, rng_seed=0)
        self.assertEqual(res["history"][0]["metrics"], {"exact_rate": 0.5})


class TestStageAWeight(unittest.TestCase):
    def test_weights(self) -> None:
        self.assertEqual(stage_a_example_weight({"expected_action": "ANSWER", "slice": "technician"}), 1.0)
        self.assertEqual(stage_a_example_weight({"expected_action": "ABSTAIN", "slice": "unanswerable_abstain"}), 2.0)
        self.assertEqual(stage_a_example_weight({"expected_action": "CLARIFY", "slice": "ambiguous_clarify"}), 2.0)
        self.assertEqual(stage_a_example_weight({"expected_action": "ANSWER", "slice": "hinglish"}), 1.5)
        self.assertEqual(stage_a_example_weight({"expected_action": "ANSWER", "slice": "distractor"}), 1.5)
        self.assertEqual(stage_a_example_weight({"expected_action": "ABSTAIN", "slice": "distractor"}), 3.0)

    def test_variant_fallback(self) -> None:
        self.assertEqual(stage_a_example_weight({"expected_action": "ANSWER", "slice": "x", "variant": "v4_hinglish_openai"}), 1.5)

    def test_real_train_rows_have_expected_fields(self) -> None:
        p = ROOT / "results/v4_prod/synth/v4_sft_train_clean.jsonl"
        if not p.exists():
            self.skipTest("train file not present")
        with p.open(encoding="utf-8") as fh:
            rows = [json.loads(next(fh)) for _ in range(5)]
        for r in rows:
            self.assertIn("expected_action", r)
            self.assertIn("slice", r)
            self.assertGreaterEqual(stage_a_example_weight(r), 1.0)


class TestAdoptionGate(unittest.TestCase):
    def test_strictly_greater(self) -> None:
        self.assertEqual(ADOPTION_THRESHOLD, 0.85215)
        self.assertFalse(adoption_gate(0.85215))
        self.assertTrue(adoption_gate(0.85216))
        self.assertFalse(adoption_gate(0.8))
        self.assertFalse(adoption_gate(None))


class TestLoraKeyMapping(unittest.TestCase):
    def test_peft_npz_adapter_maps_to_model_param_keys(self) -> None:
        rng = np.random.default_rng(0)
        A = rng.normal(size=(2, 4)).astype(np.float32)  # r=2, in=4
        B = rng.normal(size=(3, 2)).astype(np.float32)  # out=3, r=2
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}), encoding="utf-8")
            np.savez(
                d / "adapter_model.npz",
                **{
                    "base_model.model.model.layers.7.self_attn.q_proj.lora_A.weight": A,
                    "base_model.model.model.layers.7.self_attn.q_proj.lora_B.weight": B,
                },
            )
            deltas = load_lora_deltas(d, return_torch=False)
        key = "model.layers.7.self_attn.q_proj.weight"
        self.assertIn(key, deltas)
        self.assertEqual(param_group(key), (7, "attn"))
        np.testing.assert_allclose(deltas[key], (B @ A) * 2.0, rtol=1e-5, atol=1e-6)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestTorchMerge(unittest.TestCase):
    def test_trim_torch_matches_numpy_trim(self) -> None:
        import torch

        from train.v4_weightspace_learn_modal import _trim_torch

        rng = np.random.default_rng(5)
        arr = rng.normal(size=(7, 9)).astype(np.float32)  # continuous -> no ties
        for density in (0.2, 0.5, 0.9):
            ref = _trim_by_magnitude(arr, density)
            got = _trim_torch(torch.from_numpy(arr), density).numpy()
            np.testing.assert_allclose(got, ref, atol=0.0)

    def test_champion_merge_equals_base_plus_postmerge_delta(self) -> None:
        import torch

        from train.v4_weightspace_learn_modal import merge_linear_weight

        base = torch.randn(4, 4)
        deltas = [torch.randn(4, 4) for _ in range(5)]
        alpha = [0.0, 0.0, 0.0, 0.0, 1.0]
        out = merge_linear_weight(base, deltas, alpha, density=1.0)
        torch.testing.assert_close(out, base + deltas[4])

    def test_trimmed_merge_small_example(self) -> None:
        import torch

        from train.v4_weightspace_learn_modal import merge_linear_weight

        base = torch.zeros(2, 2)
        d0 = torch.tensor([[1.0, -2.0], [3.0, 0.1]])
        out = merge_linear_weight(base, [d0, None, None, None, None], [1.0, 0, 0, 0, 0], density=0.5)
        # Top 50% by magnitude keeps -2 and 3; sign election keeps both (single parent).
        torch.testing.assert_close(out, torch.tensor([[0.0, -2.0], [3.0, 0.0]]))

    def test_missing_delta_counts_as_zero(self) -> None:
        import torch

        from train.v4_weightspace_learn_modal import merge_linear_weight

        base = torch.ones(2, 2)
        d4 = torch.full((2, 2), 2.0)
        out = merge_linear_weight(base, [None, None, None, None, None], [0.5, 0.5, 0.5, 0.5, 0.5], density=1.0)
        torch.testing.assert_close(out, base)
        out2 = merge_linear_weight(base, [None, None, None, None, d4], [0, 0, 0, 0, 0.5], density=1.0)
        torch.testing.assert_close(out2, base + 1.0)


if __name__ == "__main__":
    unittest.main()
