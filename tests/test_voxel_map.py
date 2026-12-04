from __future__ import annotations

import unittest

import numpy as np

from fvmap.mapping.voxel_map import SparseVoxelMap


class SparseVoxelMapTest(unittest.TestCase):
    def test_same_voxel_accumulates_statistics(self) -> None:
        voxel_map = SparseVoxelMap(voxel_size=0.5, backend="hash")
        points = np.array(
            [
                [0.05, 0.05, 0.05],
                [0.10, 0.10, 0.10],
                [1.00, 0.00, 0.00],
            ],
            dtype=np.float32,
        )
        colors = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        features = np.array(
            [
                [1.0, 1.0],
                [3.0, 3.0],
                [5.0, 5.0],
            ],
            dtype=np.float32,
        )

        batch = voxel_map.integrate(points_world=points, colors=colors, features=features)
        self.assertEqual(len(voxel_map), 2)
        self.assertEqual(batch.voxel_indices.shape[0], 2)

        color_means = voxel_map.colors
        feature_means = voxel_map.feature_means
        self.assertTrue(np.allclose(color_means[0], np.array([0.5, 0.5, 0.0], dtype=np.float32)))
        self.assertTrue(np.allclose(feature_means[0], np.array([2.0, 2.0], dtype=np.float32)))

    def test_accumulate_existing_feature_observations_matches_only_existing_voxels(self) -> None:
        voxel_map = SparseVoxelMap(voxel_size=0.5, backend="hash")
        points = np.array(
            [
                [0.05, 0.05, 0.05],
                [0.10, 0.10, 0.10],
                [1.00, 0.00, 0.00],
            ],
            dtype=np.float32,
        )
        colors = np.zeros((3, 3), dtype=np.float32)
        features = np.array(
            [
                [1.0, 1.0],
                [3.0, 3.0],
                [5.0, 5.0],
            ],
            dtype=np.float32,
        )
        voxel_map.integrate(points_world=points, colors=colors, features=features)

        query_points = np.array(
            [
                [0.02, 0.02, 0.02],
                [0.12, 0.12, 0.12],
                [2.00, 2.00, 2.00],
            ],
            dtype=np.float32,
        )
        query_features = np.array(
            [
                [10.0, 1.0],
                [20.0, 2.0],
                [30.0, 3.0],
            ],
            dtype=np.float32,
        )
        matched = voxel_map.accumulate_existing_feature_observations(query_points, query_features)
        self.assertIsNotNone(matched)
        voxel_indices, feature_sums, counts = matched
        self.assertTrue(np.array_equal(voxel_indices, np.array([0], dtype=np.int64)))
        self.assertTrue(np.array_equal(counts, np.array([2], dtype=np.int32)))
        self.assertTrue(np.allclose(feature_sums, np.array([[30.0, 3.0]], dtype=np.float32)))

    def test_integrate_aggregates_extra_feature_exports(self) -> None:
        voxel_map = SparseVoxelMap(voxel_size=0.5, backend="hash")
        points = np.array(
            [
                [0.05, 0.05, 0.05],
                [0.10, 0.10, 0.10],
                [1.00, 0.00, 0.00],
            ],
            dtype=np.float32,
        )
        colors = np.zeros((3, 3), dtype=np.float32)
        features = np.array(
            [
                [1.0, 1.0],
                [3.0, 3.0],
                [5.0, 5.0],
            ],
            dtype=np.float32,
        )
        extra_features = {
            "sam_mask_support_means": np.array(
                [
                    [1.0],
                    [0.0],
                    [0.5],
                ],
                dtype=np.float32,
            )
        }

        batch = voxel_map.integrate(
            points_world=points,
            colors=colors,
            features=features,
            extra_features=extra_features,
        )

        self.assertTrue(np.array_equal(batch.observation_counts, np.array([2, 1], dtype=np.int32)))
        self.assertIn("sam_mask_support_means", batch.extra_features)
        self.assertTrue(
            np.allclose(
                batch.extra_features["sam_mask_support_means"],
                np.array([[0.5], [0.5]], dtype=np.float32),
            )
        )


if __name__ == "__main__":
    unittest.main()
