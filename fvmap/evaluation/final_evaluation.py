from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

from fvmap.config import PipelineConfig
from fvmap.evaluation.common import bytes_to_mb
from fvmap.evaluation.full_map import evaluate_full_map_features
from fvmap.mapping.voxel_map import SparseVoxelMap


@dataclass(slots=True)
class FinalEvaluationRunner:
    config: PipelineConfig
    voxel_map: SparseVoxelMap
    learner: object
    output_dir: Path

    @staticmethod
    def _run_phase(name: str, fn):
        print(f"[final_eval] started {name}")
        start = time.perf_counter()
        result = fn()
        elapsed = time.perf_counter() - start
        print(f"[final_eval] finished {name} in {elapsed:.2f}s")
        return result, float(elapsed)

    def build(
        self,
        *,
        frames_processed: int,
        mapping_wall_seconds: float,
        pre_final_eval_wall_seconds: float | None,
        artifact_export_wall_seconds: float | None,
        learner_stats_summary: dict[str, object],
        cpu_rss_mb: float | None,
        cuda_mem_final: dict[str, float] | None,
        gt_feature_means: object | None = None,
        gt_voxel_ids: object | None = None,
        observation_stream_fn: object | None = None,
        target_info: dict[str, object] | None = None,
    ) -> dict[str, object]:
        phase_timings: dict[str, float] = {}
        print("[final_eval] started all")
        total_start = time.perf_counter()

        full_map_eval, phase_timings["full_map"] = self._run_phase(
            "full_map",
            lambda: evaluate_full_map_features(
                config=self.config,
                voxel_map=self.voxel_map,
                learner=self.learner,
                gt_feature_means=gt_feature_means,
                voxel_ids=gt_voxel_ids,
                observation_stream_fn=observation_stream_fn,
            ),
        )

        latent_parameter_bytes = int(learner_stats_summary.get("latent_parameter_bytes", 0))
        latent_support_index_bytes = int(learner_stats_summary.get("latent_support_index_bytes", 0))
        final_resources: dict[str, float | int | None] = {
            "wall_seconds": float(mapping_wall_seconds),
            "fps": None
            if frames_processed <= 0 or mapping_wall_seconds <= 1e-9
            else float(frames_processed) / float(mapping_wall_seconds),
            "wall_seconds_scope": "frame_loop_only_excludes_post_loop_export_and_final_eval",
            "pre_final_eval_wall_seconds": None
            if pre_final_eval_wall_seconds is None
            else float(pre_final_eval_wall_seconds),
            "artifact_export_wall_seconds": None
            if artifact_export_wall_seconds is None
            else float(artifact_export_wall_seconds),
            "cpu_rss_mb": cpu_rss_mb,
            "gpu_allocated_mb": None if cuda_mem_final is None else float(cuda_mem_final["allocated_mb"]),
            "gpu_reserved_mb": None if cuda_mem_final is None else float(cuda_mem_final["reserved_mb"]),
            "gpu_peak_allocated_mb": None if cuda_mem_final is None else float(cuda_mem_final["max_allocated_mb"]),
            "gpu_peak_reserved_mb": None if cuda_mem_final is None else float(cuda_mem_final["max_reserved_mb"]),
            "latent_parameter_bytes": latent_parameter_bytes,
            "latent_parameter_mb": bytes_to_mb(latent_parameter_bytes),
            "latent_support_index_bytes": latent_support_index_bytes,
            "latent_support_index_mb": bytes_to_mb(latent_support_index_bytes),
            "latent_map_storage_bytes": int(latent_parameter_bytes + latent_support_index_bytes),
            "latent_map_storage_mb": bytes_to_mb(int(latent_parameter_bytes + latent_support_index_bytes)),
        }
        final_evaluation: dict[str, object] = {
            "full_map": full_map_eval,
            "resources": final_resources,
        }
        map_mean_reference = getattr(self.voxel_map, "feature_means", None)
        if observation_stream_fn is not None and getattr(map_mean_reference, "shape", (0,))[0] > 0:
            map_mean_reference_eval, phase_timings["map_mean_reference"] = self._run_phase(
                "map_mean_reference",
                lambda: evaluate_full_map_features(
                    config=self.config,
                    voxel_map=self.voxel_map,
                    learner=self.learner,
                    gt_feature_means=map_mean_reference,
                    voxel_ids=None,
                    observation_stream_fn=None,
                ),
            )
            if isinstance(map_mean_reference_eval, dict):
                map_mean_reference_eval["target_source"] = "stored_voxel_feature_means"
                final_evaluation["map_mean_reference"] = map_mean_reference_eval
        if target_info:
            final_evaluation["target"] = dict(target_info)

        phase_timings["total"] = float(time.perf_counter() - total_start)
        final_evaluation["phase_timings"] = phase_timings
        print(f"[final_eval] finished all in {phase_timings['total']:.2f}s")
        return final_evaluation
