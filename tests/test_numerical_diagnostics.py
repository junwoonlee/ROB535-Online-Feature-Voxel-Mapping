from __future__ import annotations

import unittest

import torch

from fvmap.learning.numerical_diagnostics import (
    analyze_decoder_numerics,
    decoder_operator_spectral_regularizer,
)
from fvmap.learning.online_dictionary import OnlineDictionaryLearner


class NumericalDiagnosticsTest(unittest.TestCase):
    def test_analyze_decoder_numerics_detects_rank_deficiency(self) -> None:
        latent_batch = torch.tensor(
            [
                [1.0, 0.0],
                [2.0, 0.0],
                [3.0, 0.0],
            ],
            dtype=torch.float32,
        )
        gt_features = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        projection_weight = torch.tensor(
            [
                [1.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        dictionary_weight = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.8, 0.2, 0.0],
                [0.6, 0.4, 0.0],
            ],
            dtype=torch.float32,
        )

        stats = analyze_decoder_numerics(
            latent_batch=latent_batch,
            gt_features=gt_features,
            projection_weight=projection_weight,
            dictionary_weight=dictionary_weight,
            temperature=0.2,
            max_samples=32,
            assignment_topk=3,
        )

        self.assertEqual(stats["diagnostic_samples"], 3)
        self.assertEqual(stats["latent_batch_rank"], 1)
        self.assertEqual(stats["projection_rank"], 1)
        self.assertEqual(stats["assignment_ls_underdetermined"], 0)
        self.assertGreaterEqual(float(stats["residual_rel_l2"]), 0.0)
        self.assertIn("local_linear_rel_l2", stats)
        self.assertIn("local_operator_rank_mean", stats)
        self.assertLessEqual(float(stats["cosine_mean"]), 1.0)

    def test_online_dictionary_reports_numerical_diagnostics(self) -> None:
        learner = OnlineDictionaryLearner(
            latent_dim=4,
            dictionary_size=8,
            device="cpu",
        )
        voxel_indices = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        gt_features = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
            ],
            dtype=torch.float32,
        )
        learner.optimize_observations(
            voxel_indices=voxel_indices,
            gt_features=gt_features,
            steps=2,
        )

        stats = learner.numerical_diagnostics(
            voxel_indices=voxel_indices,
            gt_features=gt_features,
            max_samples=16,
            assignment_topk=4,
        )

        self.assertEqual(stats["diagnostic_samples"], 4)
        self.assertGreaterEqual(int(stats["projection_rank"]), 1)
        self.assertIn("assignment_ls_cond", stats)
        self.assertIn("local_operator_mean_rank", stats)

    def test_decoder_operator_spectral_regularizer_prefers_flatter_spectrum(self) -> None:
        healthy = torch.zeros((2, 4, 6), dtype=torch.float32)
        healthy[:, 0, 0] = 1.0
        healthy[:, 1, 1] = 1.0
        healthy[:, 2, 2] = 1.0
        collapsed = torch.zeros((2, 4, 6), dtype=torch.float32)
        collapsed[:, 0, 0] = 3.0
        collapsed[:, 1, 1] = 0.2
        collapsed[:, 2, 2] = 0.02

        healthy_loss, healthy_stats = decoder_operator_spectral_regularizer(healthy, structural_nullity=1)
        collapsed_loss, collapsed_stats = decoder_operator_spectral_regularizer(collapsed, structural_nullity=1)

        self.assertLess(float(healthy_loss.item()), float(collapsed_loss.item()))
        self.assertGreater(healthy_stats["a_reg_effective_rank_frac"], collapsed_stats["a_reg_effective_rank_frac"])
        self.assertGreater(healthy_stats["a_reg_min_sv_ratio"], collapsed_stats["a_reg_min_sv_ratio"])


if __name__ == "__main__":
    unittest.main()
