from __future__ import annotations

import unittest

import numpy as np

from fvmap.pipeline import MappingPipeline


class _DummyVoxelMap:
    def __init__(self, size: int) -> None:
        self._size = int(size)

    def __len__(self) -> int:
        return self._size


class PipelineSamExportTest(unittest.TestCase):
    def test_auxiliary_export_payload_tracks_dense_and_sam_maps(self) -> None:
        pipeline = MappingPipeline.__new__(MappingPipeline)
        pipeline.voxel_map = _DummyVoxelMap(3)
        pipeline._auxiliary_export_feature_sums = {}
        pipeline._auxiliary_export_feature_counts = {}
        pipeline._auxiliary_export_feature_metadata = {}

        pipeline._register_auxiliary_export_metadata(
            {
                "dense_feature_means": {
                    "feature_semantics": "clip_vit_l14_336_maskclip_patch_tokens",
                    "feature_source": "foundation_backbone_dense",
                },
                "sam_mask_support_means": {
                    "feature_semantics": "sam_mask_support_probability",
                    "feature_source": "mobilesamv2_mask_support",
                },
            }
        )
        pipeline._accumulate_auxiliary_export_features(
            voxel_indices=np.array([0, 2], dtype=np.int64),
            observation_counts=np.array([2, 1], dtype=np.int32),
            extra_features={
                "dense_feature_means": np.array(
                    [
                        [10.0, 20.0],
                        [30.0, 40.0],
                    ],
                    dtype=np.float32,
                ),
                "sam_mask_support_means": np.array(
                    [
                        [1.0],
                        [0.25],
                    ],
                    dtype=np.float32,
                ),
            },
        )

        payload, metadata = pipeline._build_auxiliary_export_payload()

        self.assertIn("dense_feature_means", payload)
        self.assertIn("sam_mask_support_means", payload)
        self.assertTrue(np.allclose(payload["dense_feature_means"][0], np.array([10.0, 20.0], dtype=np.float32)))
        self.assertTrue(np.allclose(payload["dense_feature_means"][1], np.array([0.0, 0.0], dtype=np.float32)))
        self.assertTrue(np.allclose(payload["dense_feature_means"][2], np.array([30.0, 40.0], dtype=np.float32)))
        self.assertTrue(np.allclose(payload["sam_mask_support_means"][:, 0], np.array([1.0, 0.0, 0.25], dtype=np.float32)))
        self.assertEqual(metadata["sam_feature_array"], "sam_mask_support_means")
        self.assertEqual(metadata["dense_feature_array"], "dense_feature_means")
        self.assertEqual(
            metadata["auxiliary_feature_metadata"]["dense_feature_means"]["feature_semantics"],
            "clip_vit_l14_336_maskclip_patch_tokens",
        )


if __name__ == "__main__":
    unittest.main()
