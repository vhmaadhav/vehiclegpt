"""Unit tests for Multi-Parent LoRA Task-Vector Merging operators (pure NumPy)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from train.v4_lora_merge import (
    load_lora_deltas,
    merge_dare_ties,
    merge_linear,
    merge_slerp,
    merge_state_deltas,
    merge_ties,
)


class TestV4LoraMerge(unittest.TestCase):
    def test_linear_and_slerp_identities(self) -> None:
        a = np.array([[3.0, 0.0], [0.0, 4.0]], dtype=np.float32)
        b = np.array([[0.0, 5.0], [0.0, 0.0]], dtype=np.float32)  # same L2 norm = 5.0
        self.assertTrue(np.allclose(merge_linear([a, b], [0.5, 0.5]), 0.5 * a + 0.5 * b))
        self.assertTrue(np.allclose(merge_slerp(a, b, 0.0), a))
        self.assertTrue(np.allclose(merge_slerp(a, b, 1.0), b))
        mid = merge_slerp(a, b, 0.5)
        self.assertAlmostEqual(float(np.linalg.norm(mid)), 5.0, places=4)

    def test_ties_resolves_sign_conflict(self) -> None:
        p1 = np.array([10.0, -0.1, 2.0], dtype=np.float32)
        p2 = np.array([8.0, -0.2, 2.0], dtype=np.float32)
        p3 = np.array([-1.0, 5.0, 2.0], dtype=np.float32)
        out = merge_ties([p1, p2, p3], [1.0, 1.0, 1.0], density=0.7)
        # Coord 0: positive elected (10+8-1 > 0), average of positive voters = (10+8)/2 = 9.0
        self.assertAlmostEqual(float(out[0]), 9.0, places=4)
        # Coord 2: unanimous +2.0
        self.assertAlmostEqual(float(out[2]), 2.0, places=4)

    def test_dare_ties_determinism(self) -> None:
        rng = np.random.default_rng(7)
        p1 = rng.standard_normal((16, 16), dtype=np.float32)
        p2 = rng.standard_normal((16, 16), dtype=np.float32)
        m1 = merge_dare_ties([p1, p2], [0.5, 0.5], drop_rate=0.3, density=0.6, seed=123)
        m2 = merge_dare_ties([p1, p2], [0.5, 0.5], drop_rate=0.3, density=0.6, seed=123)
        self.assertTrue(np.array_equal(m1, m2))

    def test_load_lora_deltas_exact_matrix_product(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ad = Path(td)
            (ad / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}), encoding="utf-8")
            A = np.ones((4, 3), dtype=np.float32)
            B = np.full((2, 4), 0.5, dtype=np.float32)
            np.savez(
                ad / "adapter_model.npz",
                **{
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": A,
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": B,
                },
            )
            deltas = load_lora_deltas(ad, return_torch=False)
            self.assertIn("model.layers.0.self_attn.q_proj.weight", deltas)
            expected = np.full((2, 3), 4.0, dtype=np.float32)
            self.assertTrue(np.allclose(deltas["model.layers.0.self_attn.q_proj.weight"], expected))
            combined = merge_state_deltas([deltas, deltas], "linear", [0.4, 0.6])
            self.assertTrue(np.allclose(combined["model.layers.0.self_attn.q_proj.weight"], expected))


if __name__ == "__main__":
    unittest.main()
