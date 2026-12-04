from __future__ import annotations

import unittest

import numpy as np

from fvmap.learning.replay_buffer import ObservationReplayBuffer


class ObservationReplayBufferTest(unittest.TestCase):
    def test_reservoir_replay_buffer_keeps_uniform_random_subset(self) -> None:
        np.random.seed(0)
        buffer = ObservationReplayBuffer(capacity=3)
        buffer.add(
            voxel_indices=np.array([1, 2], dtype=np.int64),
            features=np.array([[10.0, 1.0], [20.0, 2.0]], dtype=np.float32),
        )
        buffer.add(
            voxel_indices=np.array([3, 4], dtype=np.int64),
            features=np.array([[30.0, 3.0], [40.0, 4.0]], dtype=np.float32),
        )

        sample = buffer.sample(10)
        self.assertIsNotNone(sample)
        assert sample is not None
        voxel_indices, features = sample
        order = np.argsort(voxel_indices)
        self.assertTrue(np.array_equal(voxel_indices[order], np.array([2, 3, 4], dtype=np.int64)))
        self.assertTrue(
            np.allclose(
                features[order],
                np.array(
                    [
                        [20.0, 2.0],
                        [30.0, 3.0],
                        [40.0, 4.0],
                    ],
                    dtype=np.float32,
                ),
            )
        )
        self.assertEqual(buffer.stats()["total_added"], 4)
        self.assertEqual(buffer.stats()["replacement_policy"], "reservoir_uniform")

    def test_zero_capacity_buffer_is_unbounded(self) -> None:
        buffer = ObservationReplayBuffer(capacity=0)
        buffer.add(
            voxel_indices=np.array([1], dtype=np.int64),
            features=np.array([[1.0, 2.0]], dtype=np.float32),
        )
        buffer.add(
            voxel_indices=np.array([2, 3], dtype=np.int64),
            features=np.array([[3.0, 4.0], [5.0, 6.0]], dtype=np.float32),
        )
        sample = buffer.sample(10)
        self.assertIsNotNone(sample)
        assert sample is not None
        voxel_indices, features = sample
        order = np.argsort(voxel_indices)
        self.assertTrue(np.array_equal(voxel_indices[order], np.array([1, 2, 3], dtype=np.int64)))
        self.assertTrue(
            np.allclose(
                features[order],
                np.array(
                    [
                        [1.0, 2.0],
                        [3.0, 4.0],
                        [5.0, 6.0],
                    ],
                    dtype=np.float32,
                ),
            )
        )
        self.assertEqual(buffer.stats()["capacity"], None)
        self.assertEqual(buffer.stats()["replacement_policy"], "append_all")


if __name__ == "__main__":
    unittest.main()
