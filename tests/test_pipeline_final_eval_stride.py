from __future__ import annotations

import unittest

import numpy as np

from fvmap.config import PipelineConfig
from fvmap.pipeline import MappingPipeline


class _DummyDataset:
    def __init__(self, frame_count: int) -> None:
        self.frame_count = int(frame_count)

    def planned_frame_count(self, max_frames: int | None = None, stride: int = 1) -> int:
        count = len(range(0, self.frame_count, max(1, int(stride))))
        if max_frames is not None:
            count = min(count, int(max_frames))
        return count


class _DummyVoxelMap:
    feature_means = None
    ijk = np.zeros((2, 3), dtype=np.int32)

    def __len__(self) -> int:
        return 7


class _RecordingLearner:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def optimize_observations(self, **kwargs):
        self.calls.append(dict(kwargs))
        return {
            "loss": 0.5,
            "feature_loss": 0.25,
            "dictionary_optimizer_state_resets": 0.0,
            "dictionary_optimizer_state_resets_total": 0.0,
        }


class PipelineFinalEvalStrideTest(unittest.TestCase):
    def test_reinfer_observation_can_use_eval_stride_independent_of_mapping_stride(self) -> None:
        pipeline = MappingPipeline.__new__(MappingPipeline)
        pipeline.config = PipelineConfig(
            dataset_root=__file__,
            frame_stride=10,
            final_eval_frame_stride=1,
            final_eval_target="reinfer_observation",
            max_frames=2000,
        )
        pipeline.dataset = _DummyDataset(frame_count=2000)
        pipeline.voxel_map = _DummyVoxelMap()

        target, voxel_ids, target_info = pipeline._build_final_eval_targets()

        self.assertIsNone(target)
        self.assertIsNone(voxel_ids)
        self.assertEqual(target_info["mapping_frame_stride"], 10)
        self.assertEqual(target_info["final_eval_frame_stride"], 1)
        self.assertEqual(target_info["frames_planned"], 2000)

    def test_reinfer_observation_defaults_eval_stride_to_mapping_stride(self) -> None:
        pipeline = MappingPipeline.__new__(MappingPipeline)
        pipeline.config = PipelineConfig(
            dataset_root=__file__,
            frame_stride=10,
            final_eval_target="reinfer_observation",
            max_frames=2000,
        )
        pipeline.dataset = _DummyDataset(frame_count=2000)
        pipeline.voxel_map = _DummyVoxelMap()

        _, _, target_info = pipeline._build_final_eval_targets()

        self.assertEqual(target_info["mapping_frame_stride"], 10)
        self.assertEqual(target_info["final_eval_frame_stride"], 10)
        self.assertEqual(target_info["frames_planned"], 200)

    def test_strict_observation_refinement_uses_reinfer_observation_batches(self) -> None:
        pipeline = MappingPipeline.__new__(MappingPipeline)
        pipeline.config = PipelineConfig(
            dataset_root=__file__,
            device="cpu",
            final_eval_target="reinfer_observation",
            strict_observation_refine_epochs=2,
            strict_observation_refine_steps_per_frame=3,
            strict_observation_refine_update_dictionary=False,
            show_progress=False,
        )
        pipeline.voxel_map = _DummyVoxelMap()
        pipeline.learner = _RecordingLearner()
        pipeline.strict_observation_refinement_log = []
        observation = (
            np.asarray([0, 1], dtype=np.int64),
            np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            np.asarray([4, 5], dtype=np.int32),
        )
        pipeline._iter_reinferred_frame_voxel_observations = lambda progress_desc=None: iter([observation])

        summary = pipeline._run_strict_observation_refinement()

        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertEqual(summary["batches"], 2)
        self.assertEqual(summary["voxel_observations"], 4)
        self.assertEqual(summary["point_observations"], 18)
        self.assertEqual(len(pipeline.learner.calls), 2)
        self.assertEqual(pipeline.learner.calls[0]["steps"], 3)
        self.assertFalse(bool(pipeline.learner.calls[0]["update_dictionary"]))


if __name__ == "__main__":
    unittest.main()
