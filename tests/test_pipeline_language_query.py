from __future__ import annotations

import unittest

import numpy as np
import torch

from fvmap.pipeline import compute_language_query_probabilities


class LanguageQueryScoreTest(unittest.TestCase):
    def test_positive_query_gets_higher_probability_for_aligned_feature(self) -> None:
        map_features = torch.tensor(
            [
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        query_features = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )

        scores = compute_language_query_probabilities(
            map_features,
            query_features,
            temperature=0.05,
            positive_index=-1,
        )

        self.assertEqual(scores.shape, (2,))
        self.assertTrue(np.all(scores >= 0.0))
        self.assertTrue(np.all(scores <= 1.0))
        self.assertGreater(float(scores[0]), 0.99)
        self.assertLess(float(scores[1]), 0.01)


if __name__ == "__main__":
    unittest.main()
