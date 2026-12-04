from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import logging
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from fvmap.config import PipelineConfig
from fvmap.datasets import build_dataset
from fvmap.evaluation import FinalEvaluationRunner, bytes_to_mb, print_final_evaluation
from fvmap.evaluation.replica_semantic import evaluate_replica_semantics
from fvmap.evaluation.semantic_kitti import (
    evaluate_semantic_kitti_semantics,
    evaluate_semantic_kitti_semantics_streaming,
    semantic_kitti_eval_classes,
    semantic_kitti_prompt,
)
from fvmap.features.sam_clip import build_feature_extractor, sample_feature_map
from fvmap.geometry import backproject_depth, depth_edge_keep_mask, transform_points
from fvmap.learning.decoder_io import (
    build_decoder_payload_from_components,
    load_decoder_payload,
)
from fvmap.learning.online_dictionary import OnlineDictionaryLearner
from fvmap.learning.replay_buffer import ObservationReplayBuffer
from fvmap.mapping.rayfront_occupancy import RayfrontSemanticOccupancyEvidence
from fvmap.mapping.robust_feature_fusion import (
    combine_observation_weights,
    depth_incidence_weights,
    sam_mask_interior_weights,
)
from fvmap.mapping.voxel_map import SparseVoxelMap
from fvmap.visualization.rerun_logger import RerunLogger

LOGGER = logging.getLogger(__name__)


def _build_semantic_fps_only_evaluation(
    *,
    config: PipelineConfig,
    voxel_map: SparseVoxelMap,
    frames_processed: int,
    mapping_wall_seconds: float,
) -> dict[str, object]:
    """Build the minimal final-eval shell needed by semantic evaluation.

    No reconstruction target, cosine/L2 metric, or plotting work is triggered
    here; only mapping FPS is recorded.
    """
    del config, voxel_map
    fps = (
        None
        if frames_processed <= 0 or mapping_wall_seconds <= 1e-9
        else float(frames_processed) / float(mapping_wall_seconds)
    )
    return {
        "evaluation_mode": "semantic_fps_only",
        "resources": {
            "wall_seconds": float(mapping_wall_seconds),
            "fps": fps,
            "wall_seconds_scope": "frame_loop_only_excludes_post_loop_export_and_final_eval",
        },
        "phase_timings": {"total": 0.0},
        "skipped_metrics": ["cosine", "l2"],
    }


def compute_language_query_probabilities(
    map_features: torch.Tensor,
    query_features: torch.Tensor,
    temperature: float = 0.05,
    positive_index: int = -1,
) -> np.ndarray:
    if map_features.numel() == 0:
        return np.zeros((0,), dtype=np.float32)
    map_norm = F.normalize(map_features.to(dtype=torch.float32), dim=-1)
    query_norm = F.normalize(query_features.to(device=map_norm.device, dtype=torch.float32), dim=-1)
    logits = map_norm @ query_norm.t()
    temp = max(float(temperature), 1e-6)
    if query_norm.shape[0] == 1:
        scores = torch.sigmoid(logits[:, 0] / temp)
    else:
        probs = torch.softmax(logits / temp, dim=-1)
        scores = probs[:, int(positive_index)]
    return scores.detach().cpu().numpy().astype(np.float32)


def _runtime_export_profile_options(export_profile: str) -> dict[str, object]:
    normalized = str(export_profile).strip().lower()
    if normalized in {"full", ""}:
        return {
            "name": "full",
            "include_decoded_features": True,
            "include_feature_history": True,
            "compressed": True,
        }
    if normalized == "lightweight":
        return {
            "name": "lightweight",
            "include_decoded_features": False,
            "include_feature_history": False,
            "compressed": False,
        }
    raise ValueError(f"Unsupported export_profile={export_profile!r}; expected full or lightweight")


class MappingPipeline:
    _RERUN_QUERY_DEFAULT_CANONICAL_WORDS: tuple[str, ...] = ("object", "things")

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        seed = int(getattr(config, "random_seed", 0))
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if bool(getattr(config, "robust_feature_fusion", False)) and not bool(config.store_map_feature_history):
            print(
                "[robust_fusion] enabling training-time map feature history for temporal consistency; "
                "the deployment latent-map memory metric still excludes this training buffer"
            )
            config.store_map_feature_history = True
        self.output_dir = config.resolved_output_dir()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pretrained_decoder_info: dict[str, object] | None = None
        self._validate_decoder_configuration()

        self.dataset = build_dataset(
            config.dataset_root,
            intrinsics=config.intrinsics,
            rebase_first_pose=config.rebase_first_pose,
            kitti_depth_root=config.kitti_depth_root,
            kitti_depth_scale=config.kitti_depth_scale,
        )
        self.effective_vlm_max_image_dim = self._resolve_vlm_max_image_dim()
        self.voxel_map = SparseVoxelMap(
            voxel_size=config.voxel_size,
            backend=config.backend,
            device=config.device,
            packed_coordinate_keys=config.packed_voxel_keys,
        )
        self.rayfront_occupancy = (
            RayfrontSemanticOccupancyEvidence(
                voxel_size=config.voxel_size,
                point_stride=config.point_stride,
                occupied_observation_weight=config.rayfront_occupancy_observation_weight,
                max_empty_count=config.rayfront_occupancy_max_empty_count,
                max_occupied_count=config.rayfront_occupancy_max_occupied_count,
                semantic_threshold=config.rayfront_occupancy_semantic_threshold,
                surface_margin_voxels=config.rayfront_occupancy_surface_margin_voxels,
                depth_min=config.depth_min,
            )
            if bool(config.rayfront_occupancy_filter)
            else None
        )
        self.feature_extractor = build_feature_extractor(
            backend=config.feature_backend,
            device=config.device,
            feature_map_size=config.feature_map_size,
            export_sam_maps=bool(config.export_sam_maps),
            sam_mask_erosion_px=int(config.sam_mask_erosion_px),
        )
        self.feature_metadata = getattr(self.feature_extractor, "export_metadata", lambda: None)()
        if isinstance(self.feature_metadata, dict):
            setattr(self.voxel_map, "feature_metadata", dict(self.feature_metadata))
        self._auxiliary_export_feature_sums: dict[str, np.ndarray] = {}
        self._auxiliary_export_feature_counts: dict[str, np.ndarray] = {}
        self._auxiliary_export_feature_metadata: dict[str, dict[str, object]] = {}
        self._export_view_manifest_records: list[dict[str, object]] = []
        self.configuration_warnings = self._collect_configuration_warnings()
        for warning in self.configuration_warnings:
            print(f"[warning] {warning}")
        self.logger = RerunLogger(app_id=config.rerun_app_id, enabled=config.rerun)
        self.rerun_inspection_state = self._initialize_rerun_inspection_state()
        self.learner = OnlineDictionaryLearner(
            latent_dim=config.latent_dim,
            dictionary_size=config.dictionary_size,
            learning_rate=config.learning_rate,
            dictionary_init_std=config.dictionary_init_std,
            temperature=config.temperature,
            decoder_sparse_topk=config.decoder_sparse_topk,
            decoder_sparse_training=config.decoder_sparse_training,
            voxel_balanced_feature_loss=config.voxel_balanced_feature_loss,
            robust_angular_feature_loss=config.robust_angular_feature_loss,
            angular_huber_beta=config.angular_huber_beta,
            compressed_prior_robust_loss=config.compressed_prior_robust_loss,
            compressed_prior_temporal_weight=config.compressed_prior_temporal_weight,
            compressed_prior_min_observations=config.compressed_prior_min_observations,
            compressed_prior_consistency_floor=config.compressed_prior_consistency_floor,
            compressed_prior_consistency_power=config.compressed_prior_consistency_power,
            compressed_prior_consistency_min_weight=config.compressed_prior_consistency_min_weight,
            decoder_residual_weight=config.decoder_residual_weight,
            decoder_residual_trainable=config.decoder_residual_trainable,
            projection_orthogonality_weight=config.projection_orthogonality_weight,
            freeze_decoder=config.freeze_decoder,
            decoder_dense_backend=config.decoder_dense_backend,
            device=config.device,
        )
        self._load_pretrained_decoder_if_requested()
        self.training_log: list[dict[str, float]] = []
        self.strict_observation_refinement_log: list[dict[str, float]] = []
        self.strict_observation_refinement_summary: dict[str, object] | None = None
        self.numerical_diagnostics_log: list[dict[str, object]] = []
        self.last_feature_debug_info: dict[str, object] | None = None
        self.last_depth_edge_filter_info: dict[str, object] = {}
        self.robust_fusion_stats: dict[str, float] = {
            "frames": 0.0,
            "point_count": 0.0,
            "point_weight_sum": 0.0,
            "voxel_observations": 0.0,
            "rejected_voxel_observations": 0.0,
            "cosine_sum": 0.0,
            "cosine_count": 0.0,
        }
        replay_source = str(self.config.replay_source).lower()
        self.replay_buffer = (
            ObservationReplayBuffer(
                capacity=self.config.replay_buffer_capacity,
                chunked=self.config.chunked_replay_buffer,
                chunk_rows=self.config.replay_buffer_chunk_rows,
                fast_sampling=self.config.fast_replay_sampling,
                random_seed=self.config.random_seed,
            )
            if replay_source == "observation_buffer"
            else None
        )

    def _validate_decoder_configuration(self) -> None:
        if not self.config.freeze_decoder:
            return
        if (
            self.config.pretrained_decoder_path is None
            and self.config.pretrained_dictionary_path is None
            and self.config.pretrained_projection_path is None
        ):
            raise ValueError(
                "freeze_decoder requires pretrained decoder weights. Set pretrained_decoder_path "
                "or both pretrained_dictionary_path and pretrained_projection_path."
            )

    def _load_pretrained_decoder_if_requested(self) -> None:
        has_decoder_path = self.config.pretrained_decoder_path is not None
        has_component_paths = (
            self.config.pretrained_dictionary_path is not None
            or self.config.pretrained_projection_path is not None
        )
        if not has_decoder_path and not has_component_paths:
            return
        if has_decoder_path and has_component_paths:
            raise ValueError(
                "Use either pretrained_decoder_path or the pretrained dictionary/projection paths, not both"
            )
        if self.config.pretrained_dictionary_path is None or self.config.pretrained_projection_path is None:
            if has_component_paths:
                raise ValueError("Both pretrained_dictionary_path and pretrained_projection_path are required together")

        if not hasattr(self.learner, "load_decoder_state"):
            raise AttributeError("Learner does not support loading pretrained decoder state")

        if has_decoder_path:
            payload = load_decoder_payload(self.config.pretrained_decoder_path)
            source = {
                "mode": "decoder_payload",
                "decoder_path": str(self.config.pretrained_decoder_path),
            }
        else:
            payload = build_decoder_payload_from_components(
                projection_path=self.config.pretrained_projection_path,
                dictionary_path=self.config.pretrained_dictionary_path,
                latent_dim=self.config.latent_dim,
                dictionary_size=self.config.dictionary_size,
                temperature=self.config.temperature,
                storage_model="voxel",
            )
            source = {
                "mode": "component_tensors",
                "projection_path": str(self.config.pretrained_projection_path),
                "dictionary_path": str(self.config.pretrained_dictionary_path),
            }

        payload_storage_model = str(payload.get("storage_model", "voxel"))
        if payload_storage_model != "voxel":
            raise ValueError(f"Pretrained decoder storage_model {payload_storage_model} is not a voxel decoder")

        self.learner.load_decoder_state(payload, strict=True)
        self.pretrained_decoder_info = {
            **source,
            "frozen": bool(self.config.freeze_decoder),
            "storage_model": payload_storage_model,
            "feature_dim": None if payload.get("feature_dim") is None else int(payload["feature_dim"]),
            "dictionary_size": int(payload["dictionary_size"]),
            "latent_dim": int(payload["latent_dim"]),
        }

    def _save_decoder_artifacts(self) -> dict[str, str] | None:
        if not hasattr(self.learner, "save_decoder_state_pt") or not hasattr(self.learner, "export_decoder_state"):
            return None

        decoder_state_path = self.learner.save_decoder_state_pt(self.output_dir / "decoder_state.pt")
        payload = self.learner.export_decoder_state(detach=True, include_stream_dictionary=True)
        projection_weight = payload.get("projection_weight")
        dictionary_weight = payload.get("dictionary_weight")
        stream_dictionary = payload.get("stream_dictionary")
        if projection_weight is None or dictionary_weight is None:
            return {"decoder_state_path": str(decoder_state_path)}

        projection_path = self.output_dir / "projection_matrix.pt"
        dictionary_path = self.output_dir / "dictionary.pt"
        torch.save(torch.as_tensor(projection_weight, dtype=torch.float32).cpu(), projection_path)
        torch.save(torch.as_tensor(dictionary_weight, dtype=torch.float32).cpu(), dictionary_path)

        artifact_paths: dict[str, str] = {
            "decoder_state_path": str(decoder_state_path),
            "projection_path": str(projection_path),
            "dictionary_path": str(dictionary_path),
        }
        if stream_dictionary is not None:
            stream_dictionary_path = self.output_dir / "stream_dictionary.pt"
            torch.save(torch.as_tensor(stream_dictionary, dtype=torch.float32).cpu(), stream_dictionary_path)
            artifact_paths["stream_dictionary_path"] = str(stream_dictionary_path)
        return artifact_paths

    def _decode_export_features(self) -> np.ndarray | None:
        if len(self.voxel_map) == 0:
            return None
        decoded_np = self._decode_feature_matrix_numpy(progress_desc="save decode")
        if decoded_np is None:
            return None
        if decoded_np.ndim != 2 or decoded_np.shape[0] != len(self.voxel_map):
            raise ValueError(
                "Decoded export features do not match the voxel map shape: "
                f"decoded={tuple(decoded_np.shape)} voxels={len(self.voxel_map)}"
            )
        return decoded_np

    def _include_decoded_export_features(self, export_options: dict[str, object]) -> bool:
        if self._is_semantic_kitti_dataset():
            return False
        if bool(export_options["include_decoded_features"]):
            return True
        if not bool(getattr(self.config, "semantic_eval", False)):
            return False
        requested_semantic_array = str(
            getattr(self.config, "semantic_feature_array", "decoded_feature_means") or "decoded_feature_means"
        ).strip().lower()
        if requested_semantic_array in {
            "decoded_feature_means",
            "aligned_feature_means",
        }:
            return True
        dataset_type = str(getattr(getattr(self, "dataset", None), "intrinsics", SimpleNamespace(dataset_type="")).dataset_type).lower()
        if dataset_type == "kitti_odometry" and self._can_stream_decoded_semantic_features():
            return False
        if bool(getattr(self.config, "store_map_feature_history", True)):
            return False
        return hasattr(self.learner, "decode_voxel_indices") or hasattr(self.learner, "decode_all")

    def _is_semantic_kitti_dataset(self) -> bool:
        dataset_type = str(
            getattr(
                getattr(self, "dataset", None),
                "intrinsics",
                SimpleNamespace(dataset_type=""),
            ).dataset_type
        ).strip().lower()
        return dataset_type == "kitti_odometry"

    def _can_stream_decoded_semantic_features(self) -> bool:
        return int(len(self.voxel_map)) > 0 and hasattr(self.learner, "decode_voxel_indices")

    def _decode_feature_matrix_numpy(
        self,
        *,
        progress_desc: str | None = None,
    ) -> np.ndarray | None:
        total_voxels = int(len(self.voxel_map))
        if total_voxels <= 0:
            return None
        if not hasattr(self.learner, "decode_voxel_indices"):
            if not hasattr(self.learner, "decode_all"):
                return None
            batch_size = max(1, int(getattr(self.config, "semantic_decode_batch_size", 4096)))
            with torch.no_grad():
                decoded = self.learner.decode_all(
                    map_voxel_coords=self.voxel_map.ijk,
                    batch_size=batch_size,
                )
            if decoded.numel() == 0:
                return None
            return decoded.detach().cpu().numpy().astype(np.float32, copy=False)

        batch_size = max(1, int(getattr(self.config, "semantic_decode_batch_size", 4096)))
        ranges = range(0, total_voxels, batch_size)
        iterator = ranges
        progress = None
        if progress_desc and self.config.show_progress and total_voxels > batch_size:
            from tqdm import tqdm

            progress = tqdm(
                ranges,
                total=(total_voxels + batch_size - 1) // batch_size,
                desc=progress_desc,
                unit="batch",
                dynamic_ncols=True,
                leave=True,
            )
            iterator = progress

        chunks: list[np.ndarray] = []
        try:
            with torch.no_grad():
                for start in iterator:
                    end = min(total_voxels, int(start) + batch_size)
                    voxel_indices = torch.arange(
                        int(start),
                        int(end),
                        device=self.learner.device_ref,
                        dtype=torch.long,
                    )
                    decoded_chunk = self.learner.decode_voxel_indices(voxel_indices)
                    chunks.append(decoded_chunk.detach().cpu().numpy().astype(np.float32, copy=False))
        finally:
            if progress is not None:
                progress.close()

        if not chunks:
            return None
        if len(chunks) == 1:
            return chunks[0]
        return np.concatenate(chunks, axis=0)

    def _iter_decoded_feature_chunks_numpy(
        self,
        *,
        progress_desc: str | None = None,
    ):
        total_voxels = int(len(self.voxel_map))
        if total_voxels <= 0 or not hasattr(self.learner, "decode_voxel_indices"):
            return
        batch_size = max(1, int(getattr(self.config, "semantic_decode_batch_size", 4096)))
        ranges = range(0, total_voxels, batch_size)
        iterator = ranges
        progress = None
        if progress_desc and self.config.show_progress and total_voxels > batch_size:
            from tqdm import tqdm

            progress = tqdm(
                ranges,
                total=(total_voxels + batch_size - 1) // batch_size,
                desc=progress_desc,
                unit="batch",
                dynamic_ncols=True,
                leave=True,
            )
            iterator = progress

        try:
            with torch.no_grad():
                for start in iterator:
                    end = min(total_voxels, int(start) + batch_size)
                    voxel_indices = torch.arange(
                        int(start),
                        int(end),
                        device=getattr(self.learner, "device_ref", torch.device(self.config.device)),
                        dtype=torch.long,
                    )
                    decoded_chunk = self.learner.decode_voxel_indices(voxel_indices)
                    yield decoded_chunk.detach().cpu().numpy().astype(np.float32, copy=False)
                    del decoded_chunk, voxel_indices
        finally:
            if progress is not None:
                progress.close()

    def _scaled_vlm_intrinsics(
        self,
        *,
        original_hw: tuple[int, int],
        vlm_input_hw: tuple[int, int],
    ) -> tuple[float, float, float, float]:
        orig_h, orig_w = int(original_hw[0]), int(original_hw[1])
        vlm_h, vlm_w = int(vlm_input_hw[0]), int(vlm_input_hw[1])
        scale_x = float(vlm_w) / float(max(orig_w, 1))
        scale_y = float(vlm_h) / float(max(orig_h, 1))
        intrinsics = self.dataset.intrinsics
        return (
            float(intrinsics.fx) * scale_x,
            float(intrinsics.fy) * scale_y,
            float(intrinsics.cx) * scale_x,
            float(intrinsics.cy) * scale_y,
        )

    def _record_export_view_manifest(
        self,
        *,
        frame,
        rgb: np.ndarray,
        vlm_rgb: np.ndarray,
        feature_map,
        feature_debug: dict[str, object] | None,
    ) -> None:
        feature_grid_hw = (int(feature_map.shape[1]), int(feature_map.shape[2]))
        image_grid_thw_payload = None
        if isinstance(feature_debug, dict):
            raw_grid = feature_debug.get("image_grid_thw")
            if isinstance(raw_grid, (list, tuple)) and len(raw_grid) == 3:
                try:
                    image_grid_thw_payload = [int(raw_grid[0]), int(raw_grid[1]), int(raw_grid[2])]
                except (TypeError, ValueError):
                    image_grid_thw_payload = None

        original_hw = (int(rgb.shape[0]), int(rgb.shape[1]))
        vlm_input_hw = (int(vlm_rgb.shape[0]), int(vlm_rgb.shape[1]))
        fx, fy, cx, cy = self._scaled_vlm_intrinsics(
            original_hw=original_hw,
            vlm_input_hw=vlm_input_hw,
        )
        self._export_view_manifest_records.append(
            {
                "frame_index": int(frame.index),
                "c2w": np.asarray(frame.c2w, dtype=np.float32).reshape(4, 4),
                "original_hw": [int(original_hw[0]), int(original_hw[1])],
                "vlm_input_hw": [int(vlm_input_hw[0]), int(vlm_input_hw[1])],
                "feature_grid_hw": [int(feature_grid_hw[0]), int(feature_grid_hw[1])],
                "image_grid_thw": None if image_grid_thw_payload is None else list(image_grid_thw_payload),
                "intrinsics": [float(fx), float(fy), float(cx), float(cy)],
                "rgb_path": str(frame.rgb_path),
            }
        )

    def _build_export_view_manifest_payload(self) -> tuple[dict[str, np.ndarray], dict[str, object]]:
        if not self._export_view_manifest_records:
            return {}, {}

        frame_indices = np.asarray(
            [record["frame_index"] for record in self._export_view_manifest_records],
            dtype=np.int32,
        )
        c2w = np.asarray(
            [record["c2w"] for record in self._export_view_manifest_records],
            dtype=np.float32,
        ).reshape((-1, 4, 4))
        original_hw = np.asarray(
            [record["original_hw"] for record in self._export_view_manifest_records],
            dtype=np.int32,
        ).reshape((-1, 2))
        vlm_input_hw = np.asarray(
            [record["vlm_input_hw"] for record in self._export_view_manifest_records],
            dtype=np.int32,
        ).reshape((-1, 2))
        feature_grid_hw = np.asarray(
            [record["feature_grid_hw"] for record in self._export_view_manifest_records],
            dtype=np.int32,
        ).reshape((-1, 2))
        intrinsics = np.asarray(
            [record["intrinsics"] for record in self._export_view_manifest_records],
            dtype=np.float32,
        ).reshape((-1, 4))

        image_grid_thw = np.full((len(self._export_view_manifest_records), 3), -1, dtype=np.int32)
        for row_idx, record in enumerate(self._export_view_manifest_records):
            raw_grid = record.get("image_grid_thw")
            if isinstance(raw_grid, list) and len(raw_grid) == 3:
                image_grid_thw[row_idx] = np.asarray(raw_grid, dtype=np.int32)

        payload = {
            "view_frame_indices": frame_indices,
            "view_c2w": c2w,
            "view_original_hw": original_hw,
            "view_vlm_input_hw": vlm_input_hw,
            "view_feature_grid_hw": feature_grid_hw,
            "view_intrinsics": intrinsics,
            "view_image_grid_thw": image_grid_thw,
        }
        metadata = {
            "view_manifest_version": 1,
            "view_manifest_frame_count": int(frame_indices.shape[0]),
            "view_manifest_saved": True,
        }
        return payload, metadata

    def _register_auxiliary_export_metadata(self, metadata: dict[str, object] | None) -> None:
        if not isinstance(metadata, dict):
            return
        for raw_name, raw_value in metadata.items():
            name = str(raw_name)
            if not isinstance(raw_value, dict):
                continue
            existing = self._auxiliary_export_feature_metadata.get(name, {})
            existing.update({str(key): value for key, value in raw_value.items()})
            self._auxiliary_export_feature_metadata[name] = existing

    def _sample_auxiliary_feature_maps(
        self,
        *,
        pixels_xy: np.ndarray,
        image_shape: tuple[int, int, int] | tuple[int, int],
    ) -> dict[str, np.ndarray]:
        auxiliary_maps = getattr(self.feature_extractor, "last_auxiliary_feature_maps", None)
        if not isinstance(auxiliary_maps, dict) or not auxiliary_maps:
            return {}
        self._register_auxiliary_export_metadata(
            getattr(self.feature_extractor, "last_auxiliary_feature_metadata", None)
        )
        sampled_features: dict[str, np.ndarray] = {}
        for raw_name, raw_map in auxiliary_maps.items():
            if raw_map is None:
                continue
            feature_map = raw_map
            if not torch.is_tensor(feature_map):
                feature_map = torch.as_tensor(feature_map, device=self.config.device, dtype=torch.float32)
            if feature_map.ndim == 2:
                feature_map = feature_map.unsqueeze(0)
            if feature_map.ndim != 3:
                raise ValueError(
                    f"Auxiliary feature map {raw_name!r} must have shape (C, H, W), got {tuple(feature_map.shape)}"
                )
            sampled = sample_feature_map(feature_map, pixels_xy, image_shape)
            sampled_features[str(raw_name)] = sampled.detach().cpu().numpy().astype(np.float32, copy=False)
        return sampled_features

    def _ensure_auxiliary_export_storage(self, array_name: str, feature_dim: int) -> None:
        voxel_count = int(len(self.voxel_map))
        current_sums = self._auxiliary_export_feature_sums.get(array_name)
        current_counts = self._auxiliary_export_feature_counts.get(array_name)
        if current_sums is None or current_counts is None:
            self._auxiliary_export_feature_sums[array_name] = np.zeros((voxel_count, feature_dim), dtype=np.float32)
            self._auxiliary_export_feature_counts[array_name] = np.zeros((voxel_count,), dtype=np.int32)
            return
        if int(current_sums.shape[1]) != int(feature_dim):
            raise ValueError(
                f"Auxiliary export feature {array_name!r} changed dimension from "
                f"{current_sums.shape[1]} to {feature_dim}"
            )
        if int(current_sums.shape[0]) >= voxel_count:
            return
        grown_sums = np.zeros((voxel_count, feature_dim), dtype=np.float32)
        grown_counts = np.zeros((voxel_count,), dtype=np.int32)
        grown_sums[: current_sums.shape[0]] = current_sums
        grown_counts[: current_counts.shape[0]] = current_counts
        self._auxiliary_export_feature_sums[array_name] = grown_sums
        self._auxiliary_export_feature_counts[array_name] = grown_counts

    def _accumulate_auxiliary_export_features(
        self,
        *,
        voxel_indices: np.ndarray,
        observation_counts: np.ndarray,
        extra_features: dict[str, np.ndarray] | None,
    ) -> None:
        if not isinstance(extra_features, dict) or not extra_features:
            return
        rows = np.asarray(voxel_indices, dtype=np.int64).reshape((-1,))
        weights = np.asarray(observation_counts, dtype=np.int32).reshape((-1,))
        if rows.shape[0] != weights.shape[0]:
            raise ValueError("voxel_indices and observation_counts must have the same length")
        for raw_name, raw_values in extra_features.items():
            array_name = str(raw_name)
            feature_means = np.asarray(raw_values, dtype=np.float32)
            if feature_means.ndim != 2 or feature_means.shape[0] != rows.shape[0]:
                raise ValueError(
                    f"Auxiliary export feature {array_name!r} must have shape (N, D) aligned with voxel rows"
                )
            self._ensure_auxiliary_export_storage(array_name, int(feature_means.shape[1]))
            self._auxiliary_export_feature_sums[array_name][rows] += (
                feature_means * weights[:, None].astype(np.float32, copy=False)
            )
            self._auxiliary_export_feature_counts[array_name][rows] += weights

    def _build_auxiliary_export_payload(self) -> tuple[dict[str, np.ndarray], dict[str, object]]:
        if not self._auxiliary_export_feature_sums:
            return {}, {}

        payload: dict[str, np.ndarray] = {}
        metadata: dict[str, object] = {
            "sam_export_enabled": True,
            "auxiliary_feature_arrays": sorted(self._auxiliary_export_feature_sums.keys()),
        }
        auxiliary_feature_metadata: dict[str, dict[str, object]] = {}
        for array_name in sorted(self._auxiliary_export_feature_sums.keys()):
            sums = np.asarray(self._auxiliary_export_feature_sums[array_name], dtype=np.float32)
            counts = np.asarray(self._auxiliary_export_feature_counts[array_name], dtype=np.int32).reshape((-1,))
            means = np.zeros_like(sums, dtype=np.float32)
            valid = counts > 0
            if bool(valid.any()):
                means[valid] = sums[valid] / counts[valid, None].astype(np.float32, copy=False)
            payload[array_name] = means.astype(np.float32, copy=False)
            if array_name in self._auxiliary_export_feature_metadata:
                feature_metadata = dict(self._auxiliary_export_feature_metadata[array_name])
                feature_metadata.setdefault("feature_dim", int(means.shape[1]))
                auxiliary_feature_metadata[array_name] = feature_metadata

        if auxiliary_feature_metadata:
            metadata["auxiliary_feature_metadata"] = auxiliary_feature_metadata
        if "sam_mask_support_means" in payload:
            metadata["sam_feature_array"] = "sam_mask_support_means"
            metadata["sam_feature_semantics"] = "sam_mask_support_probability"
        if "dense_feature_means" in payload:
            metadata["dense_feature_array"] = "dense_feature_means"
            dense_metadata = auxiliary_feature_metadata.get("dense_feature_means", {})
            dense_semantics = dense_metadata.get("feature_semantics")
            if dense_semantics is not None:
                metadata["dense_feature_semantics"] = str(dense_semantics)
        return payload, metadata

    def _build_export_feature_payload(
        self,
        *,
        include_decoded_features: bool = True,
        include_voxel_feature_arrays: bool = True,
    ) -> tuple[dict[str, np.ndarray], dict[str, object]]:
        export_metadata = dict(self.feature_metadata) if isinstance(self.feature_metadata, dict) else {}
        base_semantics = str(export_metadata.get("feature_semantics", ""))
        if not bool(include_voxel_feature_arrays):
            extra_payload, view_metadata = self._build_export_view_manifest_payload()
            export_metadata.update(view_metadata)
            for key in (
                "map_feature_array",
                "decoded_feature_array",
                "aligned_feature_array",
                "dense_feature_array",
                "sam_feature_array",
                "query_feature_array",
            ):
                export_metadata.pop(key, None)
            export_metadata.update(
                {
                    "voxel_feature_arrays_exported": False,
                    "voxel_feature_export_policy": "semantic_kitti_geometry_latent_only",
                }
            )
            return extra_payload, export_metadata

        export_metadata.setdefault("map_feature_array", "feature_means")
        export_metadata.setdefault("map_feature_semantics", base_semantics)
        export_metadata["query_feature_array"] = "feature_means"
        export_metadata["query_feature_semantics"] = base_semantics
        export_metadata["query_feature_source"] = "map_feature_means"

        extra_payload, view_metadata = self._build_export_view_manifest_payload()
        auxiliary_payload, auxiliary_metadata = self._build_auxiliary_export_payload()
        extra_payload.update(auxiliary_payload)
        export_metadata.update(view_metadata)
        export_metadata.update(auxiliary_metadata)
        if not bool(include_decoded_features):
            return extra_payload, export_metadata

        decoded_features = self._decode_export_features()
        if decoded_features is None:
            return extra_payload, export_metadata

        extra_payload["decoded_feature_means"] = decoded_features.astype(np.float32, copy=False)
        export_metadata["decoded_feature_array"] = "decoded_feature_means"
        export_metadata["decoded_feature_semantics"] = base_semantics
        export_metadata["decoded_feature_dim"] = int(decoded_features.shape[1])
        export_metadata["query_feature_array"] = "decoded_feature_means"
        export_metadata["query_feature_semantics"] = base_semantics
        export_metadata["query_feature_source"] = "latent_decoded"

        return extra_payload, export_metadata

    @staticmethod
    def _filter_voxel_aligned_export_payload(
        payload: dict[str, np.ndarray],
        keep_mask: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Filter feature arrays while preserving frame/view manifest arrays."""
        keep = np.asarray(keep_mask, dtype=bool).reshape((-1,))
        filtered: dict[str, np.ndarray] = {}
        for raw_key, raw_value in payload.items():
            key = str(raw_key)
            value = np.asarray(raw_value)
            if (
                not key.startswith("view_")
                and value.ndim > 0
                and int(value.shape[0]) == int(keep.shape[0])
            ):
                value = value[keep]
            filtered[key] = value
        return filtered

    def _export_rayfront_occupancy_semantic_map(
        self,
        *,
        path: Path,
        export_feature_payload: dict[str, np.ndarray],
        export_feature_metadata: dict[str, object],
        include_feature_means: bool,
        include_feature_history: bool,
        compressed: bool,
    ) -> tuple[Path, dict[str, object]] | None:
        tracker = self.rayfront_occupancy
        if tracker is None:
            return None
        voxel_count = int(len(self.voxel_map))
        keep_mask = tracker.keep_mask(voxel_count)
        evidence = tracker.evidence(voxel_count)
        filtered_payload = self._filter_voxel_aligned_export_payload(
            export_feature_payload,
            keep_mask,
        )
        filtered_payload["rayfront_occupancy_evidence"] = evidence[keep_mask].astype(np.int16, copy=False)
        filtered_payload["source_voxel_indices"] = np.flatnonzero(keep_mask).astype(np.int64, copy=False)
        filtered_metadata = dict(export_feature_metadata)
        filtered_metadata.update(
            {
                "semantic_support_filter": "rayfront_occupancy_evidence",
                "semantic_support_source_voxel_count": int(voxel_count),
                "semantic_support_kept_voxel_count": int(keep_mask.sum()),
                "semantic_support_export_only": True,
            }
        )
        filtered_path = self.voxel_map.export_npz(
            path,
            extra_payload=filtered_payload,
            feature_metadata=filtered_metadata,
            include_feature_means=bool(include_feature_means),
            include_feature_history=bool(include_feature_history),
            compressed=bool(compressed),
            voxel_keep_mask=keep_mask,
        )
        summary = tracker.summary(voxel_count)
        summary["filtered_map_path"] = str(filtered_path)
        return filtered_path, summary

    @staticmethod
    def _parse_csv_words(value: str | None, *, default: tuple[str, ...]) -> tuple[str, ...]:
        if value is None:
            return tuple(default)
        words = tuple(part.strip() for part in str(value).split(",") if part.strip() != "")
        if words:
            return words
        return tuple(default)

    def _initialize_rerun_inspection_state(self) -> dict[str, object] | None:
        query = str(getattr(self.config, "rerun_inspection_query", "") or "").strip()
        if query == "" or not bool(self.config.rerun):
            return None
        if not hasattr(self.feature_extractor, "encode_text_queries"):
            return None

        canonical_words = self._parse_csv_words(
            getattr(self.config, "rerun_inspection_canonical_words", "object,things"),
            default=self._RERUN_QUERY_DEFAULT_CANONICAL_WORDS,
        )
        negative_words = self._parse_csv_words(
            getattr(self.config, "rerun_inspection_negative_words", ""),
            default=(),
        )
        word_list = list(canonical_words) + list(negative_words) + [query]
        try:
            with torch.no_grad():
                text_features = self.feature_extractor.encode_text_queries(word_list)
        except Exception as exc:
            print(
                "[warning] "
                f"Rerun inspection query {query!r} could not be encoded and will be skipped: "
                f"{type(exc).__name__}: {exc}"
            )
            return None
        if not torch.is_tensor(text_features) or text_features.ndim != 2 or text_features.shape[0] != len(word_list):
            print(
                "[warning] "
                f"Rerun inspection query {query!r} returned invalid text features and will be skipped."
            )
            return None
        return {
            "query": query,
            "word_list": tuple(word_list),
            "text_features": text_features.detach().cpu().to(dtype=torch.float32),
            "positive_index": len(word_list) - 1,
            "temperature": float(getattr(self.config, "rerun_inspection_temperature", 0.05)),
            "source": str(getattr(self.config, "rerun_inspection_source", "auto")).strip().lower(),
        }

    def _iter_rerun_inspection_feature_sources(
        self,
        *,
        decoded_features: np.ndarray | None,
    ) -> list[tuple[np.ndarray, str]]:
        requested = str(getattr(self.config, "rerun_inspection_source", "auto")).strip().lower()
        sources: list[tuple[np.ndarray, str]] = []
        if requested == "decoded":
            if decoded_features is not None:
                sources.append((decoded_features, "decoded"))
            return sources
        if requested == "feature_means":
            if self.voxel_map.feature_means is not None:
                sources.append((self.voxel_map.feature_means, "feature_means"))
            return sources
        if requested == "both":
            if decoded_features is not None:
                sources.append((decoded_features, "decoded"))
            if self.voxel_map.feature_means is not None:
                sources.append((self.voxel_map.feature_means, "feature_means"))
            return sources
        if decoded_features is not None:
            sources.append((decoded_features, "decoded"))
            return sources
        if self.voxel_map.feature_means is not None:
            sources.append((self.voxel_map.feature_means, "feature_means"))
        return sources

    def _compute_rerun_inspection_scores(
        self,
        feature_matrix: np.ndarray,
    ) -> np.ndarray | None:
        state = self.rerun_inspection_state
        if state is None:
            return None
        features = np.asarray(feature_matrix, dtype=np.float32)
        if features.ndim != 2 or features.shape[0] != len(self.voxel_map):
            return None
        text_features = torch.as_tensor(state["text_features"], dtype=torch.float32)
        if features.shape[1] != int(text_features.shape[1]):
            return None
        map_features = torch.from_numpy(features)
        return compute_language_query_probabilities(
            map_features=map_features,
            query_features=text_features,
            temperature=float(state["temperature"]),
            positive_index=int(state["positive_index"]),
        )

    def _encode_semantic_query_embeddings(self, class_names: Sequence[str]) -> dict[str, np.ndarray] | None:
        if not bool(getattr(self.config, "semantic_auto_query_embeddings", True)):
            return None
        if not hasattr(self.feature_extractor, "encode_text_queries"):
            return None

        names = [str(name) for name in class_names if str(name).strip() != ""]
        if not names:
            return {}
        prompts = [semantic_kitti_prompt(name) for name in names]
        try:
            with torch.no_grad():
                encoded = self.feature_extractor.encode_text_queries(prompts)
        except Exception as exc:
            print(
                "[warning] "
                "SemanticKITTI text query auto-encoding failed; falling back to --semantic-query-path: "
                f"{type(exc).__name__}: {exc}"
            )
            return None
        if not torch.is_tensor(encoded) or encoded.ndim != 2 or int(encoded.shape[0]) != len(names):
            print("[warning] SemanticKITTI text query auto-encoding returned an invalid tensor; falling back to --semantic-query-path.")
            return None
        encoded_np = encoded.detach().cpu().to(dtype=torch.float32).numpy()
        return {name: encoded_np[row].astype(np.float32, copy=False) for row, name in enumerate(names)}

    @staticmethod
    def _safe_stage_path_component(value: str) -> str:
        return "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in str(value))

    def _evaluate_semantic_map(
        self,
        *,
        map_path: Path,
        output_dir: Path,
        dataset_type: str,
        query_embeddings: dict[str, np.ndarray] | None = None,
        use_decoded_feature_stream: bool = False,
    ) -> dict[str, object]:
        if dataset_type == "kitti_odometry":
            gt_frame_stride = (
                int(self.config.semantic_gt_frame_stride)
                if self.config.semantic_gt_frame_stride is not None
                else int(self.config.frame_stride)
            )
            if use_decoded_feature_stream:
                feature_metadata = dict(self.feature_metadata) if isinstance(self.feature_metadata, dict) else {}
                return evaluate_semantic_kitti_semantics_streaming(
                    map_path=map_path,
                    output_dir=output_dir,
                    dataset=self.dataset,
                    centers=self.voxel_map.centers,
                    origin=getattr(self.voxel_map, "origin", np.zeros((3,), dtype=np.float32)),
                    voxel_size=float(getattr(self.voxel_map, "voxel_size", self.config.voxel_size)),
                    feature_chunks_fn=lambda: self._iter_decoded_feature_chunks_numpy(
                        progress_desc="semantic decode"
                    ),
                    feature_count=int(len(self.voxel_map)),
                    feature_source="decoded_feature_stream",
                    feature_semantics=str(feature_metadata.get("feature_semantics", "")),
                    query_path=self.config.semantic_query_path,
                    query_embeddings=query_embeddings,
                    exclude_classes=self.config.semantic_exclude_classes,
                    max_association_distance=self.config.semantic_max_association_distance,
                    gt_class_only=self.config.semantic_gt_class_only,
                    restrict_predictions_to_gt_classes=self.config.semantic_restrict_predictions_to_gt_classes,
                    export_predictions=self.config.semantic_export_predictions,
                    config_path=self.config.semantic_kitti_config,
                    label_root=self.config.semantic_kitti_label_root,
                    gt_max_frames=self.config.max_frames,
                    gt_frame_stride=gt_frame_stride,
                    gt_point_stride=self.config.semantic_gt_point_stride,
                    gt_map_path=self.config.semantic_gt_map_path,
                    score_normalization=self.config.semantic_score_normalization,
                    score_center_alpha=self.config.semantic_score_center_alpha,
                    score_std_beta=self.config.semantic_score_std_beta,
                    spatial_smoothing_k=self.config.semantic_spatial_smoothing_k,
                    spatial_smoothing_radius=self.config.semantic_spatial_smoothing_radius,
                )
            return evaluate_semantic_kitti_semantics(
                map_path=map_path,
                output_dir=output_dir,
                dataset=self.dataset,
                query_path=self.config.semantic_query_path,
                query_embeddings=query_embeddings,
                feature_array=self.config.semantic_feature_array,
                exclude_classes=self.config.semantic_exclude_classes,
                max_association_distance=self.config.semantic_max_association_distance,
                gt_class_only=self.config.semantic_gt_class_only,
                restrict_predictions_to_gt_classes=self.config.semantic_restrict_predictions_to_gt_classes,
                export_predictions=self.config.semantic_export_predictions,
                config_path=self.config.semantic_kitti_config,
                label_root=self.config.semantic_kitti_label_root,
                gt_max_frames=self.config.max_frames,
                gt_frame_stride=gt_frame_stride,
                gt_point_stride=self.config.semantic_gt_point_stride,
                gt_map_path=self.config.semantic_gt_map_path,
                score_normalization=self.config.semantic_score_normalization,
                score_center_alpha=self.config.semantic_score_center_alpha,
                score_std_beta=self.config.semantic_score_std_beta,
                spatial_smoothing_k=self.config.semantic_spatial_smoothing_k,
                spatial_smoothing_radius=self.config.semantic_spatial_smoothing_radius,
            )
        return evaluate_replica_semantics(
            map_path=map_path,
            output_dir=output_dir,
            dataset_root=self.config.dataset_root,
            vmap_root=self.config.semantic_vmap_root,
            official_gt_root=self.config.semantic_official_gt_root,
            semantic_gt_source=self.config.semantic_gt_source,
            semantic_scene=self.config.semantic_scene,
            query_path=self.config.semantic_query_path,
            feature_array=self.config.semantic_feature_array,
            exclude_classes=self.config.semantic_exclude_classes,
            max_association_distance=self.config.semantic_max_association_distance,
            gt_class_only=self.config.semantic_gt_class_only,
            export_predictions=self.config.semantic_export_predictions,
            score_normalization=self.config.semantic_score_normalization,
        )

    def _resolve_depth_image(self, frame, rgb: np.ndarray) -> np.ndarray:
        if hasattr(self.dataset, "load_depth_for_frame"):
            return self.dataset.load_depth_for_frame(frame, rgb=rgb)
        if frame.depth_path is None:
            raise ValueError("Dataset frame does not provide depth and loader has no load_depth_for_frame implementation")
        return self.dataset.load_depth(frame.depth_path)

    def _update_rayfront_occupancy(
        self,
        *,
        depth: np.ndarray,
        camera_to_world: np.ndarray,
        hit_voxel_indices: np.ndarray,
    ) -> None:
        tracker = self.rayfront_occupancy
        if tracker is None:
            return
        tracker.update(
            voxel_centers_world=self.voxel_map.centers,
            depth_image=depth,
            camera_to_world=camera_to_world,
            intrinsics=getattr(self.dataset, "intrinsics", self.config.intrinsics),
            hit_voxel_indices=hit_voxel_indices,
        )

    def _backproject_depth(self, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if hasattr(self.dataset, "backproject_depth_image"):
            points_cam, pixels_xy, depths_m = self.dataset.backproject_depth_image(
                depth,
                stride=self.config.point_stride,
                depth_min=self.config.depth_min,
            )
        else:
            points_cam, pixels_xy, depths_m = backproject_depth(
                depth,
                self.dataset.intrinsics,
                stride=self.config.point_stride,
                depth_min=self.config.depth_min,
            )

        input_points = int(points_cam.shape[0])
        enabled = bool(getattr(self.config, "depth_edge_filter", True))
        info: dict[str, object] = {
            "depth_edge_filter_enabled": enabled,
            "depth_edge_filter_input_points": input_points,
            "depth_edge_filter_kept_points": input_points,
            "depth_edge_filter_rejected_points": 0,
            "depth_edge_filter_rejected_fraction": 0.0,
            "depth_edge_filter_abs_threshold_m": float(getattr(self.config, "depth_edge_abs_threshold_m", 0.08)),
            "depth_edge_filter_rel_threshold": float(getattr(self.config, "depth_edge_rel_threshold", 0.03)),
            "depth_edge_filter_dilate_px": int(getattr(self.config, "depth_edge_dilate_px", 1)),
        }
        if not enabled or input_points == 0:
            self.last_depth_edge_filter_info = info
            return points_cam, pixels_xy, depths_m

        intrinsics = getattr(self.dataset, "intrinsics", self.config.intrinsics)
        keep_image = depth_edge_keep_mask(
            depth,
            intrinsics,
            depth_min=float(self.config.depth_min),
            abs_threshold_m=float(getattr(self.config, "depth_edge_abs_threshold_m", 0.08)),
            rel_threshold=float(getattr(self.config, "depth_edge_rel_threshold", 0.03)),
            dilation_px=int(getattr(self.config, "depth_edge_dilate_px", 1)),
        )
        height, width = keep_image.shape
        px = np.rint(pixels_xy[:, 0]).astype(np.int64, copy=False)
        py = np.rint(pixels_xy[:, 1]).astype(np.int64, copy=False)
        in_bounds = (px >= 0) & (px < width) & (py >= 0) & (py < height)
        keep_points = np.zeros((input_points,), dtype=bool)
        keep_points[in_bounds] = keep_image[py[in_bounds], px[in_bounds]]
        kept_points = int(keep_points.sum())
        info["depth_edge_filter_kept_points"] = kept_points
        info["depth_edge_filter_rejected_points"] = int(input_points - kept_points)
        info["depth_edge_filter_rejected_fraction"] = (
            0.0 if input_points == 0 else float(input_points - kept_points) / float(input_points)
        )
        self.last_depth_edge_filter_info = info
        if kept_points == input_points:
            return points_cam, pixels_xy, depths_m
        return points_cam[keep_points], pixels_xy[keep_points], depths_m[keep_points]

    def _resolve_vlm_max_image_dim(self) -> int | None:
        if self.config.vlm_max_image_dim is not None:
            value = int(self.config.vlm_max_image_dim)
            if value <= 0:
                return None
            return value
        return None

    def _prepare_vlm_input(
        self,
        rgb: np.ndarray,
        pixels_xy: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
        max_dim = self.effective_vlm_max_image_dim
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        if max_dim is None or max(height, width) <= max_dim:
            return rgb, pixels_xy, {
                "original_hw": f"{height}x{width}",
                "vlm_input_hw": f"{height}x{width}",
                "vlm_resize_scale": 1.0,
                "vlm_resized": False,
            }

        scale = float(max_dim) / float(max(height, width))
        resized_width = max(1, int(round(width * scale)))
        resized_height = max(1, int(round(height * scale)))
        resized_rgb = np.asarray(
            Image.fromarray(rgb).resize((resized_width, resized_height), resample=Image.BILINEAR),
            dtype=np.uint8,
        )
        scaled_pixels = pixels_xy.astype(np.float32, copy=True)
        scaled_pixels[:, 0] *= float(resized_width) / float(width)
        scaled_pixels[:, 1] *= float(resized_height) / float(height)
        scaled_pixels[:, 0] = np.clip(scaled_pixels[:, 0], 0.0, float(max(resized_width - 1, 0)))
        scaled_pixels[:, 1] = np.clip(scaled_pixels[:, 1], 0.0, float(max(resized_height - 1, 0)))
        return resized_rgb, scaled_pixels, {
            "original_hw": f"{height}x{width}",
            "vlm_input_hw": f"{resized_height}x{resized_width}",
            "vlm_resize_scale": scale,
            "vlm_resized": True,
        }

    def _sample_replay_batch(self, sample_count: int) -> tuple[np.ndarray, np.ndarray] | None:
        count = max(0, int(sample_count))
        if count <= 0:
            return None
        replay_source = str(self.config.replay_source).lower()
        if replay_source == "map_mean":
            return self.voxel_map.sample_feature_replay(count)
        if replay_source == "observation_buffer":
            if self.replay_buffer is None:
                return None
            return self.replay_buffer.sample(count)
        raise ValueError(f"Unsupported replay_source={self.config.replay_source}")

    def _record_replay_observations(
        self,
        voxel_indices: np.ndarray,
        features: np.ndarray | None,
    ) -> None:
        if self.replay_buffer is None or features is None:
            return
        self.replay_buffer.add(
            voxel_indices=np.asarray(voxel_indices, dtype=np.int64),
            features=np.asarray(features, dtype=np.float32),
        )

    def _robust_feature_integration_kwargs(
        self,
        *,
        depth: np.ndarray,
        pixels_xy: np.ndarray,
    ) -> dict[str, object]:
        enabled = bool(getattr(self.config, "robust_feature_fusion", False))
        compressed_enabled = bool(
            getattr(self.config, "compressed_prior_robust_loss", False)
        )
        quality_enabled = enabled or compressed_enabled
        angular_enabled = bool(getattr(self.config, "angular_outlier_rejection", False))
        if not quality_enabled and not angular_enabled:
            return {}

        point_count = int(np.asarray(pixels_xy).shape[0])
        if quality_enabled:
            intrinsics = self.dataset.intrinsics
            view_weights = depth_incidence_weights(
                depth,
                pixels_xy,
                fx=float(intrinsics.fx),
                fy=float(intrinsics.fy),
                cx=float(intrinsics.cx),
                cy=float(intrinsics.cy),
                neighbor_offset=max(1, int(self.config.point_stride) // 2),
                min_weight=float(self.config.robust_fusion_view_min_weight),
                power=float(self.config.robust_fusion_view_power),
            )
            sam_weights = sam_mask_interior_weights(
                getattr(self.feature_extractor, "last_sam_masks", None),
                pixels_xy,
                (int(depth.shape[0]), int(depth.shape[1])),
                min_weight=float(self.config.robust_fusion_sam_min_weight),
            )
            point_weights = combine_observation_weights(view_weights, sam_weights)
        else:
            point_weights = np.ones((point_count,), dtype=np.float32)

        stats = self.robust_fusion_stats
        stats["frames"] += 1.0
        stats["point_count"] += float(point_count)
        stats["point_weight_sum"] += float(point_weights.sum(dtype=np.float64))
        return {
            "feature_weights": point_weights,
            "feature_consistency_weighting": enabled,
            "feature_consistency_floor": float(self.config.robust_fusion_consistency_floor),
            "feature_consistency_power": float(self.config.robust_fusion_consistency_power),
            "feature_consistency_min_weight": float(self.config.robust_fusion_consistency_min_weight),
            "angular_outlier_cosine_threshold": (
                float(self.config.angular_outlier_cosine_threshold) if angular_enabled else -1.0
            ),
            "angular_outlier_min_observations": int(self.config.angular_outlier_min_observations),
        }

    def _record_robust_fusion_batch(self, batch) -> None:
        if (
            not bool(getattr(self.config, "robust_feature_fusion", False))
            and not bool(getattr(self.config, "compressed_prior_robust_loss", False))
            and not bool(getattr(self.config, "angular_outlier_rejection", False))
        ):
            return
        stats = self.robust_fusion_stats
        stats["voxel_observations"] += float(batch.voxel_indices.shape[0])
        rejected = getattr(batch, "feature_rejected", None)
        if rejected is not None:
            stats["rejected_voxel_observations"] += float(np.count_nonzero(rejected))
        cosine = getattr(batch, "feature_cosine_to_prior", None)
        if cosine is not None:
            finite = np.asarray(cosine, dtype=np.float32)
            finite = finite[np.isfinite(finite)]
            stats["cosine_sum"] += float(finite.sum(dtype=np.float64))
            stats["cosine_count"] += float(finite.size)

    def _robust_fusion_summary(self) -> dict[str, object] | None:
        if (
            not bool(getattr(self.config, "robust_feature_fusion", False))
            and not bool(getattr(self.config, "compressed_prior_robust_loss", False))
            and not bool(getattr(self.config, "angular_outlier_rejection", False))
        ):
            return None
        stats = dict(self.robust_fusion_stats)
        point_count = max(1.0, stats["point_count"])
        voxel_count = max(1.0, stats["voxel_observations"])
        cosine_count = max(1.0, stats["cosine_count"])
        return {
            "enabled": bool(getattr(self.config, "robust_feature_fusion", False)),
            "compressed_prior_robust_loss": bool(
                getattr(self.config, "compressed_prior_robust_loss", False)
            ),
            "compressed_prior_source": "previous_compressed_decode",
            "compressed_prior_temporal_weight": float(
                getattr(self.config, "compressed_prior_temporal_weight", 0.25)
            ),
            "compressed_prior_min_observations": int(
                getattr(self.config, "compressed_prior_min_observations", 2)
            ),
            "view_min_weight": float(self.config.robust_fusion_view_min_weight),
            "view_power": float(self.config.robust_fusion_view_power),
            "sam_min_weight": float(self.config.robust_fusion_sam_min_weight),
            "consistency_floor": float(self.config.robust_fusion_consistency_floor),
            "consistency_power": float(self.config.robust_fusion_consistency_power),
            "consistency_min_weight": float(self.config.robust_fusion_consistency_min_weight),
            "train_target": str(self.config.robust_fusion_train_target),
            "angular_outlier_rejection": bool(self.config.angular_outlier_rejection),
            "angular_outlier_cosine_threshold": float(self.config.angular_outlier_cosine_threshold),
            "angular_outlier_min_observations": int(self.config.angular_outlier_min_observations),
            "frames": int(stats["frames"]),
            "point_count": int(stats["point_count"]),
            "mean_point_weight": float(stats["point_weight_sum"] / point_count),
            "voxel_observations": int(stats["voxel_observations"]),
            "rejected_voxel_observations": int(stats["rejected_voxel_observations"]),
            "rejected_voxel_observation_fraction": float(
                stats["rejected_voxel_observations"] / voxel_count
            ),
            "mean_cosine_to_prior": float(stats["cosine_sum"] / cosine_count),
            "cosine_observation_count": int(stats["cosine_count"]),
        }

    def _training_observations_from_batch(
        self,
        batch,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if batch.features is None:
            return (
                np.zeros((0,), dtype=np.int64),
                np.zeros((0, 0), dtype=np.float32),
                np.zeros((0,), dtype=bool),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.int64),
            )
        valid = np.ones((batch.voxel_indices.shape[0],), dtype=bool)
        observation_weights = getattr(batch, "feature_observation_weights", None)
        if observation_weights is not None:
            valid &= np.asarray(observation_weights, dtype=np.float32) > 1e-8
        rejected = getattr(batch, "feature_rejected", None)
        if rejected is not None:
            valid &= ~np.asarray(rejected, dtype=bool)

        batch_rows = np.flatnonzero(valid).astype(np.int64, copy=False)
        indices = np.asarray(batch.voxel_indices, dtype=np.int64)[valid]
        features = np.asarray(batch.features, dtype=np.float32)[valid]
        is_new = np.asarray(batch.is_new, dtype=bool)[valid]
        if observation_weights is None:
            quality_weights = np.ones((indices.shape[0],), dtype=np.float32)
        else:
            point_counts = np.asarray(batch.observation_counts, dtype=np.float32)[valid]
            quality_weights = np.asarray(observation_weights, dtype=np.float32)[valid]
            quality_weights = np.clip(
                quality_weights / np.clip(point_counts, 1.0, None),
                0.0,
                1.0,
            ).astype(np.float32, copy=False)
        # integrate() has already counted this accepted frame observation.
        # Subtract it so min_prior_observations describes history strictly
        # before the current raw target.
        prior_counts = np.maximum(
            np.asarray(self.voxel_map.feature_observation_counts[indices], dtype=np.int64) - 1,
            0,
        )
        if (
            indices.size > 0
            and bool(getattr(self.config, "robust_feature_fusion", False))
            and str(self.config.robust_fusion_train_target).lower() == "map_mean"
        ):
            robust_means = self.voxel_map.feature_means_for_indices(indices)
            if robust_means is None:
                raise RuntimeError("robust_fusion_train_target=map_mean requires map feature history")
            features = robust_means.astype(np.float32, copy=False)
        finite = np.isfinite(features).all(axis=1) & (np.linalg.norm(features, axis=1) > 1e-8)
        return (
            indices[finite],
            features[finite],
            is_new[finite],
            quality_weights[finite],
            prior_counts[finite],
            batch_rows[finite],
        )

    def _lookup_point_voxel_indices(self, points_world: np.ndarray) -> np.ndarray:
        points = np.asarray(points_world, dtype=np.float32).reshape((-1, 3))
        if points.shape[0] == 0:
            return np.zeros((0,), dtype=np.int64)
        ijk = np.floor((points - self.voxel_map.origin[None, :]) / self.voxel_map.voxel_size + 0.5).astype(np.int32)
        indices = np.full((ijk.shape[0],), -1, dtype=np.int64)
        for row, coord in enumerate(ijk):
            idx = self.voxel_map.coord_to_index.get((int(coord[0]), int(coord[1]), int(coord[2])))
            if idx is not None:
                indices[row] = int(idx)
        return indices

    def _iter_reinferred_frame_voxel_observations(
        self,
        *,
        progress_desc: str | None = None,
    ):
        frame_stride = max(1, int(getattr(self.config, "final_eval_frame_stride", None) or self.config.frame_stride))
        total = self.dataset.planned_frame_count(max_frames=self.config.max_frames, stride=frame_stride)
        iterator = self.dataset.iter_frames(max_frames=self.config.max_frames, stride=frame_stride)
        progress = None
        if progress_desc and self.config.show_progress:
            from tqdm import tqdm

            progress = tqdm(
                iterator,
                total=total,
                desc=progress_desc,
                unit="frame",
                dynamic_ncols=True,
                leave=True,
            )
            iterator = progress
        try:
            for frame in iterator:
                rgb = self.dataset.load_rgb(frame.rgb_path)
                depth = self._resolve_depth_image(frame, rgb)
                points_cam, pixels_xy, _ = self._backproject_depth(depth)
                if points_cam.shape[0] == 0:
                    continue
                points_world = transform_points(frame.c2w, points_cam)
                vlm_rgb, vlm_pixels_xy, _ = self._prepare_vlm_input(rgb, pixels_xy)
                feature_map = self.feature_extractor.extract(vlm_rgb)
                sampled_features = sample_feature_map(feature_map, vlm_pixels_xy, vlm_rgb.shape)
                sampled_features_np = sampled_features.detach().cpu().numpy().astype(np.float32)
                matched = self.voxel_map.accumulate_existing_feature_observations(
                    points_world=points_world,
                    features=sampled_features_np,
                )
                if matched is None:
                    continue
                voxel_indices, feature_sums, point_counts = matched
                frame_feature_means = (
                    feature_sums / np.clip(point_counts[:, None], 1, None).astype(np.float32, copy=False)
                ).astype(np.float32, copy=False)
                yield voxel_indices, frame_feature_means, point_counts
        finally:
            if progress is not None:
                progress.close()

    def _run_strict_observation_refinement(self) -> dict[str, object] | None:
        epochs = max(0, int(getattr(self.config, "strict_observation_refine_epochs", 0)))
        if epochs <= 0:
            self.strict_observation_refinement_summary = None
            return None

        if str(getattr(self.config, "final_eval_target", "reinfer_observation")).lower() != "reinfer_observation":
            summary = {
                "enabled": True,
                "skipped": True,
                "skip_reason": "final_eval_target_is_not_reinfer_observation",
                "requested_epochs": int(epochs),
            }
            self.strict_observation_refinement_summary = summary
            return summary

        steps = max(1, int(getattr(self.config, "strict_observation_refine_steps_per_frame", 1)))
        update_dictionary = bool(getattr(self.config, "strict_observation_refine_update_dictionary", False))
        print(
            "[strict_refine] started "
            f"epochs={epochs} steps_per_frame={steps} update_dictionary={int(update_dictionary)}"
        )
        start_t = time.perf_counter()
        self.strict_observation_refinement_log = []
        total_batches = 0
        total_voxel_observations = 0
        total_point_observations = 0

        for epoch in range(epochs):
            epoch_start_t = time.perf_counter()
            epoch_batches = 0
            epoch_voxel_observations = 0
            epoch_point_observations = 0
            for voxel_indices_np, frame_feature_means_np, point_counts_np in self._iter_reinferred_frame_voxel_observations(
                progress_desc=f"strict refine {epoch + 1}/{epochs}"
            ):
                if voxel_indices_np.size == 0 or frame_feature_means_np.size == 0:
                    continue
                batch_indices = torch.from_numpy(np.asarray(voxel_indices_np, dtype=np.int64)).to(self.config.device)
                gt_features = torch.from_numpy(
                    np.asarray(frame_feature_means_np, dtype=np.float32)
                ).to(self.config.device)
                stats = self.learner.optimize_observations(
                    voxel_indices=batch_indices,
                    gt_features=gt_features,
                    map_voxel_coords=self.voxel_map.ijk,
                    steps=steps,
                    update_dictionary=update_dictionary,
                )
                epoch_batches += 1
                total_batches += 1
                voxel_observations = int(batch_indices.numel())
                point_observations = int(np.asarray(point_counts_np, dtype=np.int64).sum())
                epoch_voxel_observations += voxel_observations
                epoch_point_observations += point_observations
                total_voxel_observations += voxel_observations
                total_point_observations += point_observations
                stats_record = {
                    key: float(value)
                    for key, value in stats.items()
                    if isinstance(value, (int, float, np.floating))
                }
                stats_record.update(
                    {
                        "epoch": float(epoch + 1),
                        "batch": float(epoch_batches),
                        "voxel_observations": float(voxel_observations),
                        "point_observations": float(point_observations),
                    }
                )
                self.strict_observation_refinement_log.append(stats_record)

            epoch_wall = time.perf_counter() - epoch_start_t
            last_loss = (
                None
                if not self.strict_observation_refinement_log
                else self.strict_observation_refinement_log[-1].get("feature_loss")
            )
            print(
                "[strict_refine] epoch "
                f"{epoch + 1}/{epochs}: "
                f"batches={epoch_batches} "
                f"voxel_obs={epoch_voxel_observations} "
                f"point_obs={epoch_point_observations} "
                f"feature_loss={'na' if last_loss is None else f'{float(last_loss):.6f}'} "
                f"wall={epoch_wall:.2f}s"
            )

        wall_seconds = time.perf_counter() - start_t
        summary = {
            "enabled": True,
            "skipped": False,
            "epochs": int(epochs),
            "steps_per_frame": int(steps),
            "update_dictionary": bool(update_dictionary),
            "batches": int(total_batches),
            "voxel_observations": int(total_voxel_observations),
            "point_observations": int(total_point_observations),
            "wall_seconds": float(wall_seconds),
            "last": None
            if not self.strict_observation_refinement_log
            else dict(self.strict_observation_refinement_log[-1]),
        }
        self.strict_observation_refinement_summary = summary
        print(
            "[strict_refine] finished "
            f"batches={total_batches} "
            f"voxel_obs={total_voxel_observations} "
            f"wall={wall_seconds:.2f}s"
        )
        return summary

    def _build_final_eval_targets(self) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, object]]:
        requested_mode = str(getattr(self.config, "final_eval_target", "map_mean")).lower()
        map_feature_means = getattr(self.voxel_map, "feature_means", None)
        eval_frame_stride = max(
            1,
            int(getattr(self.config, "final_eval_frame_stride", None) or self.config.frame_stride),
        )

        def _map_mean_target_info(source: str, fallback_reason: str | None = None) -> dict[str, object]:
            evaluated_count = (
                0
                if not isinstance(map_feature_means, np.ndarray) or map_feature_means.ndim != 2
                else int(map_feature_means.shape[0])
            )
            info: dict[str, object] = {
                "requested_mode": requested_mode,
                "source": source,
                "voxel_count_total": int(len(self.voxel_map)),
                "voxel_count_evaluated": evaluated_count,
                "coverage_fraction": None
                if len(self.voxel_map) <= 0
                else float(evaluated_count) / float(len(self.voxel_map)),
            }
            if fallback_reason is not None:
                info["fallback_reason"] = fallback_reason
            return info

        if requested_mode == "map_mean":
            target = map_feature_means if isinstance(map_feature_means, np.ndarray) else None
            return target, None, _map_mean_target_info("map_feature_means")
        if requested_mode == "reinfer_observation":
            return None, None, {
                "requested_mode": requested_mode,
                "source": "reinfer_per_frame_voxel_observation",
                "voxel_count_total": int(len(self.voxel_map)),
                "voxel_count_evaluated": None,
                "coverage_fraction": None,
                "frames_planned": int(
                    self.dataset.planned_frame_count(max_frames=self.config.max_frames, stride=eval_frame_stride)
                ),
                "mapping_frame_stride": int(self.config.frame_stride),
                "final_eval_frame_stride": int(eval_frame_stride),
                "accumulated_across_frames": False,
                "observation_scope": "per_frame_voxel",
            }

        if len(self.voxel_map) == 0:
            return None, None, {
                "requested_mode": requested_mode,
                "source": "reinfer_empty_map",
                "voxel_count_total": 0,
                "voxel_count_evaluated": 0,
                "coverage_fraction": None,
            }

        feature_dim = getattr(self.learner, "feature_dim", None)
        if feature_dim is None or int(feature_dim) <= 0:
            target = map_feature_means if isinstance(map_feature_means, np.ndarray) else None
            return target, None, _map_mean_target_info(
                "map_feature_means_fallback",
                fallback_reason="learner_feature_dim_unavailable",
            )

        print("[final_eval] started reinfer_targets")
        start = time.perf_counter()
        sums = np.zeros((len(self.voxel_map), int(feature_dim)), dtype=np.float64)
        counts = np.zeros((len(self.voxel_map),), dtype=np.int64)
        matched_frames = 0
        matched_points = 0
        matched_voxel_observations = 0
        total = self.dataset.planned_frame_count(max_frames=self.config.max_frames, stride=eval_frame_stride)
        for voxel_indices, frame_feature_means, point_counts in self._iter_reinferred_frame_voxel_observations(
            progress_desc="final eval reinfer",
        ):
            feature_sums = frame_feature_means * point_counts[:, None].astype(np.float32, copy=False)
            sums[voxel_indices] += feature_sums.astype(np.float64, copy=False)
            counts[voxel_indices] += point_counts.astype(np.int64, copy=False)
            matched_frames += 1
            matched_points += int(point_counts.sum())
            matched_voxel_observations += int(voxel_indices.shape[0])

        valid_voxel_ids = np.flatnonzero(counts > 0).astype(np.int64, copy=False)
        elapsed = time.perf_counter() - start
        if valid_voxel_ids.size == 0:
            print(f"[final_eval] finished reinfer_targets in {elapsed:.2f}s (no matches)")
            target = map_feature_means if isinstance(map_feature_means, np.ndarray) else None
            return target, None, _map_mean_target_info(
                "map_feature_means_fallback",
                fallback_reason="reinfer_no_matches",
            )

        reinferred_feature_means = (
            sums[valid_voxel_ids] / np.clip(counts[valid_voxel_ids, None], 1, None).astype(np.float64, copy=False)
        ).astype(np.float32, copy=False)
        print(f"[final_eval] finished reinfer_targets in {elapsed:.2f}s")
        target_info = {
            "requested_mode": requested_mode,
            "source": "reinfer_feature_means",
            "voxel_count_total": int(len(self.voxel_map)),
            "voxel_count_evaluated": int(valid_voxel_ids.shape[0]),
            "coverage_fraction": float(valid_voxel_ids.shape[0]) / float(max(1, len(self.voxel_map))),
            "frames_planned": int(total),
            "mapping_frame_stride": int(self.config.frame_stride),
            "final_eval_frame_stride": int(eval_frame_stride),
            "frames_with_matches": int(matched_frames),
            "matched_point_count": int(matched_points),
            "matched_voxel_observations": int(matched_voxel_observations),
            "accumulated_across_frames": True,
            "observation_scope": "per_frame_voxel_then_average_across_frames",
        }
        return reinferred_feature_means, valid_voxel_ids, target_info

    def _collect_configuration_warnings(self) -> list[str]:
        warnings: list[str] = []
        feature_metadata = self.feature_metadata if isinstance(self.feature_metadata, dict) else {}

        if feature_metadata.get("fell_back_to_official_repo"):
            requested = feature_metadata.get("requested_model_source")
            resolved = feature_metadata.get("resolved_model_source")
            reason = feature_metadata.get("fallback_reason", "unknown_reason")
            backend_name = str(feature_metadata.get("feature_backend", "visual")).strip() or "visual"
            warnings.append(
                f"Requested {backend_name} model source {requested!r} was not loadable ({reason}); using {resolved!r} instead."
            )

        sam_init_error = feature_metadata.get("sam_init_error")
        if sam_init_error:
            warnings.append(
                "MobileSAMV2 did not initialize, so mapping will use dense backbone features instead of SAM-pooled object features: "
                f"{sam_init_error}"
            )
        rerun_query = str(getattr(self.config, "rerun_inspection_query", "") or "").strip()
        if rerun_query != "":
            if not bool(self.config.rerun):
                warnings.append(
                    f"rerun_inspection_query={rerun_query!r} is set but Rerun is disabled; the query heatmap will not be shown."
                )
            elif not hasattr(self.feature_extractor, "encode_text_queries"):
                warnings.append(
                    f"rerun_inspection_query={rerun_query!r} requires a text-query-capable feature backend such as hf or langslam; "
                    f"current backend {self.feature_extractor.__class__.__name__} does not expose CLIP-style text encoding."
                )
        return warnings

    def run(self) -> dict[str, object]:
        from tqdm import tqdm

        prepare_feature_extractor = getattr(self.feature_extractor, "prepare", None)
        if callable(prepare_feature_extractor):
            input_height = int(self.dataset.intrinsics.height)
            input_width = int(self.dataset.intrinsics.width)
            max_dim = self.effective_vlm_max_image_dim
            if max_dim is not None and max(input_height, input_width) > int(max_dim):
                scale = float(max_dim) / float(max(input_height, input_width))
                input_height = max(1, int(round(input_height * scale)))
                input_width = max(1, int(round(input_width * scale)))
            prepare_feature_extractor(height=input_height, width=input_width)

        run_start_t = time.perf_counter()
        if self.config.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        timing_enabled = bool(self.config.profile_timing)
        timing_every = max(1, int(self.config.profile_timing_every))
        stage_times_s: dict[str, float] = {
            "load_inputs": 0.0,
            "backproject_transform": 0.0,
            "feature_extract_sample": 0.0,
            "voxel_integrate": 0.0,
            "rayfront_occupancy": 0.0,
            "prepare_tensors": 0.0,
            "train_step": 0.0,
            "rerun_log": 0.0,
        }

        def _stage_done(stage: str, start_t: float) -> None:
            if not timing_enabled:
                return
            if self.config.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            stage_times_s[stage] += time.perf_counter() - start_t

        def _cpu_rss_mb() -> float | None:
            try:
                with open("/proc/self/status", "r", encoding="utf-8") as handle:
                    for line in handle:
                        if line.startswith("VmRSS:"):
                            # VmRSS is reported in kB on Linux.
                            parts = line.split()
                            if len(parts) >= 2:
                                return float(parts[1]) / 1024.0
            except OSError:
                return None
            return None

        def _cuda_mem_mb() -> dict[str, float] | None:
            if not (self.config.device.startswith("cuda") and torch.cuda.is_available()):
                return None
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            return {
                "allocated_mb": float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0),
                "reserved_mb": float(torch.cuda.memory_reserved()) / (1024.0 * 1024.0),
                "max_allocated_mb": float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0),
                "max_reserved_mb": float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0),
                "free_mb": float(free_bytes) / (1024.0 * 1024.0),
                "total_mb": float(total_bytes) / (1024.0 * 1024.0),
            }

        def _fmt_numeric(
            value: object,
            *,
            digits: int = 3,
            scientific: bool = False,
        ) -> str:
            if value is None:
                return "na"
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                return str(value)
            if not np.isfinite(numeric):
                return "na"
            if scientific:
                return f"{numeric:.{digits}e}"
            return f"{numeric:.{digits}f}"

        def _fmt_rank(diag: dict[str, object], prefix: str) -> str:
            rank = int(diag.get(f"{prefix}_rank", 0) or 0)
            cols = int(diag.get(f"{prefix}_cols", 0) or 0)
            return f"{rank}/{cols}"

        def _print_numerical_diagnostics(diag: dict[str, object]) -> None:
            frame_number = int(diag.get("frame", 0) or 0)
            sample_count = int(diag.get("diagnostic_samples", 0) or 0)
            active_cols = int(diag.get("assignment_active_cols", 0) or 0)
            underdetermined = int(diag.get("assignment_ls_underdetermined", 0) or 0)
            local_input_dim = int(diag.get("local_operator_input_dim", 0) or 0)
            print(
                "[numerics] "
                f"frame={frame_number}: "
                f"samples={sample_count} "
                f"decode={_fmt_numeric(diag.get('decoded_rel_l2', diag.get('residual_rel_l2')))} "
                f"Aq={_fmt_numeric(diag.get('local_linear_rel_l2'))} "
                f"cos={_fmt_numeric(diag.get('decoded_cosine_mean', diag.get('cosine_mean')))} "
                f"latent(rank={_fmt_rank(diag, 'latent_batch')} cond={_fmt_numeric(diag.get('latent_batch_cond'), scientific=True)}) "
                f"proj(rank={_fmt_rank(diag, 'projection')} cond={_fmt_numeric(diag.get('projection_cond'), scientific=True)}) "
                f"A_lat(rank~={_fmt_numeric(diag.get('local_operator_rank_mean'))}/{local_input_dim} "
                f"cond50={_fmt_numeric(diag.get('local_operator_cond_median'), scientific=True)}) "
                f"A_topk(active={active_cols} rank={_fmt_rank(diag, 'assignment_ls')} "
                f"cond={_fmt_numeric(diag.get('assignment_ls_cond'), scientific=True)} "
                f"under={underdetermined}) "
                f"entropy={_fmt_numeric(diag.get('assignment_entropy_mean'))} "
                f"top1={_fmt_numeric(diag.get('assignment_top1_mass_mean'))}"
            )

        def _storage_debug() -> tuple[dict[str, object], dict[str, object]]:
            map_stats = self.voxel_map.storage_stats()
            learner_stats = self.learner.storage_stats(num_voxels=len(self.voxel_map))
            return map_stats, learner_stats

        total = self.dataset.planned_frame_count(max_frames=self.config.max_frames, stride=self.config.frame_stride)
        frame_iterator = self.dataset.iter_frames(
            max_frames=self.config.max_frames,
            stride=self.config.frame_stride,
        )

        def _load_frame_inputs(frame):
            rgb = self.dataset.load_rgb(frame.rgb_path)
            depth = self._resolve_depth_image(frame, rgb)
            return frame, rgb, depth

        def _prefetched_frames():
            raw_iterator = iter(frame_iterator)
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="fvmap-input") as pool:
                try:
                    next_frame = next(raw_iterator)
                except StopIteration:
                    return
                future = pool.submit(_load_frame_inputs, next_frame)
                while True:
                    loaded = future.result()
                    try:
                        next_frame = next(raw_iterator)
                    except StopIteration:
                        yield loaded
                        break
                    future = pool.submit(_load_frame_inputs, next_frame)
                    yield loaded

        pbar_source = (
            _prefetched_frames() if self.config.input_prefetch else frame_iterator
        )
        pbar = tqdm(
            pbar_source,
            total=total,
            desc="frames",
            unit="frame",
            disable=not self.config.show_progress,
        )

        replay_prefetch_enabled = bool(
            self.config.replay_prefetch
            and str(self.config.replay_source).lower() == "observation_buffer"
            and self.replay_buffer is not None
        )
        replay_prefetch_pool = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="fvmap-replay")
            if replay_prefetch_enabled
            else None
        )
        replay_copy_stream = (
            torch.cuda.Stream()
            if replay_prefetch_enabled
            and self.config.device.startswith("cuda")
            and torch.cuda.is_available()
            else None
        )
        replay_future = None

        frames_processed = 0
        for frame_item in pbar:
            prefetched_replay_batch = None
            prefetched_replay_indices_t = None
            prefetched_replay_features_t = None
            stage_start = time.perf_counter()
            if self.config.input_prefetch:
                frame, rgb, depth = frame_item
            else:
                frame = frame_item
                rgb = self.dataset.load_rgb(frame.rgb_path)
                depth = self._resolve_depth_image(frame, rgb)
            _stage_done("load_inputs", stage_start)

            stage_start = time.perf_counter()
            points_cam, pixels_xy, depths_m = self._backproject_depth(depth)
            if points_cam.shape[0] == 0:
                continue

            points_world = transform_points(frame.c2w, points_cam)
            point_colors = rgb[pixels_xy[:, 1].astype(np.int32), pixels_xy[:, 0].astype(np.int32)].astype(np.float32) / 255.0
            _stage_done("backproject_transform", stage_start)

            stage_start = time.perf_counter()
            vlm_rgb, vlm_pixels_xy, vlm_resize_info = self._prepare_vlm_input(rgb, pixels_xy)
            feature_map = self.feature_extractor.extract(vlm_rgb)
            sampled_features = sample_feature_map(feature_map, vlm_pixels_xy, vlm_rgb.shape)
            use_gpu_voxel_features = bool(self.config.gpu_voxel_feature_aggregation)
            sampled_features_np = None
            integration_features = sampled_features
            if not use_gpu_voxel_features:
                sampled_features_np = sampled_features.detach().cpu().numpy().astype(
                    np.float32
                )
                integration_features = sampled_features_np
            sampled_auxiliary_features = self._sample_auxiliary_feature_maps(
                pixels_xy=vlm_pixels_xy,
                image_shape=vlm_rgb.shape,
            )
            feature_debug = getattr(self.feature_extractor, "last_debug_info", None)
            depth_filter_info = dict(getattr(self, "last_depth_edge_filter_info", {}) or {})
            if isinstance(feature_debug, dict):
                feature_debug.update(vlm_resize_info)
                feature_debug.update(depth_filter_info)
                self.last_feature_debug_info = dict(feature_debug)
            else:
                self.last_feature_debug_info = {**vlm_resize_info, **depth_filter_info}
            self._record_export_view_manifest(
                frame=frame,
                rgb=rgb,
                vlm_rgb=vlm_rgb,
                feature_map=feature_map,
                feature_debug=feature_debug if isinstance(feature_debug, dict) else None,
            )
            _stage_done("feature_extract_sample", stage_start)

            if replay_future is not None:
                # Sampling was launched after the preceding frame appended its
                # observations, so this is exactly the history population that
                # synchronous sampling would see for the current frame.
                prefetched_replay_batch = replay_future.result()
                replay_future = None
                if prefetched_replay_batch is not None:
                    replay_indices_np, replay_features_np = prefetched_replay_batch
                    replay_indices_host = torch.from_numpy(replay_indices_np)
                    replay_features_host = torch.from_numpy(
                        replay_features_np.astype(np.float32, copy=False)
                    )
                    if self.config.device.startswith("cuda") and torch.cuda.is_available():
                        replay_indices_host = replay_indices_host.pin_memory()
                        replay_features_host = replay_features_host.pin_memory()
                    if replay_copy_stream is None:
                        prefetched_replay_indices_t = replay_indices_host.to(
                            self.config.device,
                            non_blocking=True,
                        )
                        prefetched_replay_features_t = replay_features_host.to(
                            self.config.device,
                            non_blocking=True,
                        )
                    else:
                        with torch.cuda.stream(replay_copy_stream):
                            prefetched_replay_indices_t = replay_indices_host.to(
                                self.config.device,
                                non_blocking=True,
                            )
                            prefetched_replay_features_t = replay_features_host.to(
                                self.config.device,
                                non_blocking=True,
                            )

            stage_start = time.perf_counter()
            robust_integration_kwargs = self._robust_feature_integration_kwargs(
                depth=depth,
                pixels_xy=pixels_xy,
            )
            batch = self.voxel_map.integrate(
                points_world=points_world,
                colors=point_colors,
                features=integration_features,
                extra_features=sampled_auxiliary_features or None,
                depths=depths_m,
                frame_index=frame.index,
                store_features=bool(self.config.store_map_feature_history),
                **robust_integration_kwargs,
            )
            if use_gpu_voxel_features:
                # The per-point tensor can be hundreds of MB for 1152-D
                # NARADIO features. The batch retains only per-voxel means.
                del sampled_features
                integration_features = None
            if batch.voxel_indices.shape[0] == 0:
                continue
            self._record_robust_fusion_batch(batch)
            _stage_done("voxel_integrate", stage_start)

            stage_start = time.perf_counter()
            self._update_rayfront_occupancy(
                depth=depth,
                camera_to_world=frame.c2w,
                hit_voxel_indices=batch.voxel_indices,
            )
            _stage_done("rayfront_occupancy", stage_start)

            stage_start = time.perf_counter()
            (
                train_indices_np,
                train_features_np,
                train_is_new_np,
                train_weights_np,
                train_prior_counts_np,
                train_batch_rows_np,
            ) = self._training_observations_from_batch(batch)
            batch_indices = torch.from_numpy(train_indices_np).to(self.config.device)
            if batch.features_device is not None:
                batch_rows_t = torch.as_tensor(
                    train_batch_rows_np,
                    device=batch.features_device.device,
                    dtype=torch.long,
                )
                gt_features = batch.features_device.index_select(0, batch_rows_t)
            else:
                gt_features = torch.from_numpy(train_features_np).to(self.config.device)
            train_weights_t = torch.from_numpy(train_weights_np).to(self.config.device)
            train_prior_counts_t = torch.from_numpy(train_prior_counts_np).to(self.config.device)
            new_mask = torch.from_numpy(train_is_new_np).to(self.config.device)
            new_voxel_indices = batch_indices[new_mask]
            new_features = gt_features[new_mask] if int(new_mask.sum().item()) > 0 else None
            _stage_done("prepare_tensors", stage_start)

            train_step = max(1, int(self.config.train_every_frame))
            if frames_processed % train_step == 0:
                stage_start = time.perf_counter()
                replay_indices_t = None
                replay_features_t = None
                replay_prior_counts_t = None
                replay_samples = max(0, int(self.config.replay_samples_per_frame))
                replay_batch = (
                    prefetched_replay_batch
                    if replay_prefetch_enabled
                    else self._sample_replay_batch(replay_samples)
                )
                if replay_batch is not None:
                    replay_indices, replay_features = replay_batch
                    if replay_copy_stream is not None:
                        current_stream = torch.cuda.current_stream()
                        current_stream.wait_stream(replay_copy_stream)
                        if prefetched_replay_indices_t is not None:
                            prefetched_replay_indices_t.record_stream(current_stream)
                        if prefetched_replay_features_t is not None:
                            prefetched_replay_features_t.record_stream(current_stream)
                    replay_indices_t = (
                        prefetched_replay_indices_t
                        if prefetched_replay_indices_t is not None
                        else torch.from_numpy(replay_indices).to(self.config.device)
                    )
                    replay_features_t = (
                        prefetched_replay_features_t
                        if prefetched_replay_features_t is not None
                        else torch.from_numpy(
                            replay_features.astype(np.float32, copy=False)
                        ).to(self.config.device)
                    )
                    replay_prior_counts_t = torch.from_numpy(
                        np.asarray(
                            self.voxel_map.feature_observation_counts[replay_indices],
                            dtype=np.int64,
                        )
                    ).to(self.config.device)
                stats = self.learner.optimize_observations(
                    voxel_indices=batch_indices,
                    gt_features=gt_features,
                    new_voxel_indices=new_voxel_indices,
                    new_features=new_features,
                    replay_voxel_indices=replay_indices_t,
                    replay_features=replay_features_t,
                    observation_weights=train_weights_t,
                    observation_prior_counts=train_prior_counts_t,
                    replay_prior_counts=replay_prior_counts_t,
                    map_voxel_coords=self.voxel_map.ijk,
                    steps=self.config.train_steps_per_frame,
                )
                self.training_log.append(stats)
                diag_every = max(1, int(self.config.numerical_diagnostics_every))
                next_frame_number = frames_processed + 1
                if (
                    self.config.numerical_diagnostics
                    and hasattr(self.learner, "numerical_diagnostics")
                    and next_frame_number % diag_every == 0
                ):
                    diag_kwargs = {
                        "voxel_indices": batch_indices,
                        "gt_features": gt_features,
                        "replay_voxel_indices": replay_indices_t,
                        "replay_features": replay_features_t,
                        "max_samples": self.config.numerical_diagnostics_max_samples,
                        "assignment_topk": self.config.numerical_diagnostics_assignment_topk,
                    }
                    diag = self.learner.numerical_diagnostics(**diag_kwargs)
                    diag_record: dict[str, object] = {
                        "frame": int(next_frame_number),
                        "frame_index": int(frame.index),
                        "num_voxels": int(len(self.voxel_map)),
                        "train_batch_size": int(batch_indices.numel()),
                        "new_voxel_count": int(new_mask.sum().item()),
                        "replay_batch_size": 0 if replay_indices_t is None else int(replay_indices_t.numel()),
                        "train_loss": float(stats.get("loss", 0.0)),
                        "feature_loss": float(stats.get("feature_loss", 0.0)),
                        "dictionary_reg": float(stats.get("dictionary_reg", 0.0)),
                    }
                    diag_record.update(diag)
                    self.numerical_diagnostics_log.append(diag_record)
                    _print_numerical_diagnostics(diag_record)
                _stage_done("train_step", stage_start)

            self._record_replay_observations(
                voxel_indices=train_indices_np,
                features=train_features_np,
            )
            if replay_prefetch_pool is not None:
                replay_samples = max(0, int(self.config.replay_samples_per_frame))
                if replay_samples > 0:
                    replay_future = replay_prefetch_pool.submit(
                        self._sample_replay_batch,
                        replay_samples,
                    )
            self._accumulate_auxiliary_export_features(
                voxel_indices=batch.voxel_indices,
                observation_counts=batch.observation_counts,
                extra_features=batch.extra_features,
            )


            if self.config.rerun and self.logger.enabled and (frames_processed % max(1, self.config.rerun_every) == 0):
                stage_start = time.perf_counter()
                decoded: np.ndarray | None = None
                if self.config.rerun_feature_pca:
                    batch_size = max(1, int(getattr(self.config, "semantic_decode_batch_size", 4096)))
                    decoded = self.learner.decode_all(
                        map_voxel_coords=self.voxel_map.ijk,
                        batch_size=batch_size,
                    ).detach().cpu().numpy().astype(np.float32)
                viewer_pose_overlays = None
                if hasattr(self.dataset, "viewer_pose_overlays"):
                    viewer_pose_overlays = self.dataset.viewer_pose_overlays(frame)
                self.logger.log_frame(
                    frame.index,
                    rgb,
                    depth.astype(np.float32) / self.dataset.intrinsics.depth_scale,
                    frame.c2w,
                    extra_poses=viewer_pose_overlays,
                )
                self.logger.log_voxel_map(
                    frame.index,
                    self.voxel_map.centers,
                    self.voxel_map.colors,
                    decoded_features=decoded,
                    gt_features=self.voxel_map.feature_means,
                    feature_pca_state=None,
                    require_shared_pca_state=False,
                    voxel_size=self.config.voxel_size,
                    map_geometry=self.config.rerun_map_geometry,
                    radii=self.config.voxel_size * 0.35,
                    max_points=self.config.max_rerun_points,
                )
                if self.rerun_inspection_state is not None:
                    rerun_query_sources = self._iter_rerun_inspection_feature_sources(
                        decoded_features=decoded,
                    )
                    for rerun_query_features, rerun_query_source in rerun_query_sources:
                        rerun_query_scores = self._compute_rerun_inspection_scores(rerun_query_features)
                        if rerun_query_scores is not None:
                            self.logger.log_query_map(
                                frame.index,
                                self.voxel_map.centers,
                                rerun_query_scores,
                                query_name=str(self.rerun_inspection_state["query"]),
                                source_name=str(rerun_query_source),
                                voxel_size=self.config.voxel_size,
                                map_geometry=self.config.rerun_map_geometry,
                                radii=self.config.voxel_size * 0.35,
                                max_points=self.config.max_rerun_points,
                            )
                _stage_done("rerun_log", stage_start)

            frames_processed += 1
            if (
                self.config.device.startswith("cuda")
                and torch.cuda.is_available()
                and not self.config.disable_periodic_empty_cache
                and frames_processed > 0
                and frames_processed % 64 == 0
            ):
                torch.cuda.empty_cache()
            if timing_enabled and frames_processed % timing_every == 0:
                total_profiled = sum(stage_times_s.values())
                if total_profiled > 0.0:
                    sorted_stages = sorted(stage_times_s.items(), key=lambda x: x[1], reverse=True)
                    top_name, top_sec = sorted_stages[0]
                    top_ms = 1000.0 * top_sec / float(frames_processed)
                    top_pct = 100.0 * top_sec / total_profiled
                    pbar.set_postfix_str(f"bottleneck={top_name} {top_ms:.1f}ms/f ({top_pct:.1f}%)")
                    top_lines = ", ".join(
                        [
                            f"{name}={1000.0 * sec / float(frames_processed):.1f}ms/f ({(100.0 * sec / total_profiled):.1f}%)"
                            for name, sec in sorted_stages[:3]
                        ]
                    )
                    cpu_rss = _cpu_rss_mb()
                    cuda_mem = _cuda_mem_mb()
                    mem_parts: list[str] = []
                    if cpu_rss is not None:
                        mem_parts.append(f"cpu_rss={cpu_rss:.1f}MB")
                    if cuda_mem is not None:
                        mem_parts.append(f"gpu_alloc={cuda_mem['allocated_mb']:.1f}MB")
                        mem_parts.append(f"gpu_reserved={cuda_mem['reserved_mb']:.1f}MB")
                        mem_parts.append(f"gpu_peak_alloc={cuda_mem['max_allocated_mb']:.1f}MB")
                        mem_parts.append(f"gpu_peak_reserved={cuda_mem['max_reserved_mb']:.1f}MB")
                    map_stats, learner_stats = _storage_debug()
                    mem_parts.append(f"map_arrays={bytes_to_mb(int(map_stats['total_array_bytes'])):.1f}MB")
                    mem_parts.append(f"map_feat_hist={bytes_to_mb(int(map_stats['feature_history_bytes'])):.1f}MB")
                    mem_parts.append(f"latent={bytes_to_mb(int(learner_stats['latent_parameter_bytes'])):.1f}MB")
                    mem_parts.append(f"latent_train={bytes_to_mb(int(learner_stats['latent_train_state_est_bytes'])):.1f}MB")
                    mem_text = f" | {' '.join(mem_parts)}" if mem_parts else ""
                    print(f"[timing] frame={frames_processed}: {top_lines}{mem_text}")
                    inspect_parts: list[str] = []
                    if cuda_mem is not None:
                        inspect_parts.append(f"gpu_gap={cuda_mem['reserved_mb'] - cuda_mem['allocated_mb']:.1f}MB")
                        inspect_parts.append(f"gpu_free={cuda_mem['free_mb']:.1f}MB")
                    feature_debug = getattr(self.feature_extractor, "last_debug_info", None)
                    if isinstance(feature_debug, dict) and feature_debug:
                        backend = feature_debug.get("backend")
                        if backend:
                            inspect_parts.append(f"feat={backend}")
                        feature_shape = feature_debug.get("feature_shape")
                        if feature_shape:
                            inspect_parts.append(f"feature={feature_shape}")
                        sam_input_hw = feature_debug.get("sam_input_hw")
                        if sam_input_hw:
                            inspect_parts.append(f"sam_in={sam_input_hw}")
                        vlm_input_hw = feature_debug.get("vlm_input_hw")
                        if vlm_input_hw:
                            inspect_parts.append(f"vlm_in={vlm_input_hw}")
                        if feature_debug.get("vlm_resized"):
                            inspect_parts.append(f"vlm_scale={float(feature_debug.get('vlm_resize_scale', 1.0)):.3f}")
                        if "boxes" in feature_debug:
                            inspect_parts.append(f"boxes={int(feature_debug['boxes'])}")
                        if "clip_only" in feature_debug:
                            inspect_parts.append(f"clip_only={int(bool(feature_debug['clip_only']))}")
                        if int(feature_debug.get("sam_batch_size", 0)) > 0:
                            inspect_parts.append(f"sam_batch={int(feature_debug['sam_batch_size'])}")
                        if int(feature_debug.get("sam_decode_batches", 0)) > 0:
                            inspect_parts.append(f"sam_batches={int(feature_debug['sam_decode_batches'])}")
                        if float(feature_debug.get("image_embedding_repeat_mb", 0.0)) > 0.0:
                            inspect_parts.append(f"repeat_img={float(feature_debug['image_embedding_repeat_mb']):.1f}MB")
                        if float(feature_debug.get("prompt_embedding_repeat_mb", 0.0)) > 0.0:
                            inspect_parts.append(f"repeat_prompt={float(feature_debug['prompt_embedding_repeat_mb']):.1f}MB")
                        if float(feature_debug.get("sam_mask_mb", 0.0)) > 0.0:
                            inspect_parts.append(f"sam_mask={float(feature_debug['sam_mask_mb']):.1f}MB")
                        sam_mask_shape = feature_debug.get("sam_mask_shape")
                        if sam_mask_shape and sam_mask_shape != "0x0x0":
                            inspect_parts.append(f"sam_mask_shape={sam_mask_shape}")
                        if int(feature_debug.get("sam_mask_erosion_px", 0) or 0) > 0:
                            inspect_parts.append(f"sam_erode={int(feature_debug['sam_mask_erosion_px'])}px")
                        if feature_debug.get("depth_edge_filter_enabled"):
                            rejected_fraction = float(feature_debug.get("depth_edge_filter_rejected_fraction", 0.0) or 0.0)
                            inspect_parts.append(f"depth_drop={rejected_fraction:.1%}")
                    if inspect_parts:
                        print(f"[inspect] frame={frames_processed}: {' '.join(inspect_parts)}")

        if replay_prefetch_pool is not None:
            replay_prefetch_pool.shutdown(wait=True)


        mapping_wall_seconds = time.perf_counter() - run_start_t
        strict_refinement_summary = self._run_strict_observation_refinement()
        replay_buffer_stats_for_summary: dict[str, object] | None = None
        if self.replay_buffer is not None:
            replay_buffer_stats_for_summary = self.replay_buffer.stats()
            print(
                "[save] releasing replay buffer before export "
                f"capacity={replay_buffer_stats_for_summary.get('capacity')} "
                f"size={replay_buffer_stats_for_summary.get('size')} "
                f"feature_dim={replay_buffer_stats_for_summary.get('feature_dim')}"
            )
            self.replay_buffer = None
            gc.collect()

        print(
            "[save] starting export "
            f"voxels={len(self.voxel_map)} "
            f"output_dir={self.output_dir}"
        )
        export_start_t = time.perf_counter()
        export_stage_times: dict[str, float] = {}

        export_stage_start_t = time.perf_counter()
        print("[save] building export feature payload")
        export_options = _runtime_export_profile_options(getattr(self.config, "export_profile", "full"))
        omit_kitti_features = self._is_semantic_kitti_dataset()
        include_feature_means = not omit_kitti_features
        include_feature_history = bool(export_options["include_feature_history"]) and include_feature_means
        if omit_kitti_features:
            print(
                "[save] SemanticKITTI geometry/latent-only policy: omitting all voxel feature "
                "means, decoded features, auxiliary features, and feature history"
            )
        export_feature_payload, export_feature_metadata = self._build_export_feature_payload(
            include_decoded_features=self._include_decoded_export_features(export_options),
            include_voxel_feature_arrays=include_feature_means,
        )
        export_stage_times["build_export_feature_payload"] = time.perf_counter() - export_stage_start_t
        print(
            "[save] finished export feature payload "
            f"in {export_stage_times['build_export_feature_payload']:.2f}s"
        )

        export_stage_start_t = time.perf_counter()
        print(f"[save] writing map npz -> {self.output_dir / self.config.save_map_name}")
        map_path = self.voxel_map.export_npz(
            self.output_dir / self.config.save_map_name,
            extra_payload=export_feature_payload,
            feature_metadata=export_feature_metadata,
            include_feature_means=include_feature_means,
            include_feature_history=include_feature_history,
            compressed=bool(export_options["compressed"]),
        )
        export_stage_times["write_map_npz"] = time.perf_counter() - export_stage_start_t
        print(f"[save] wrote map npz in {export_stage_times['write_map_npz']:.2f}s")

        semantic_map_path = map_path
        occupancy_filter_summary = None
        export_stage_start_t = time.perf_counter()
        occupancy_export = self._export_rayfront_occupancy_semantic_map(
            path=self.output_dir / "voxel_map_rayfront_occupancy_filtered.npz",
            export_feature_payload=export_feature_payload,
            export_feature_metadata=export_feature_metadata,
            include_feature_means=include_feature_means,
            include_feature_history=include_feature_history,
            compressed=bool(export_options["compressed"]),
        )
        if occupancy_export is not None:
            semantic_map_path, occupancy_filter_summary = occupancy_export
            print(
                "[save] wrote RayFront occupancy-filtered semantic map "
                f"kept={occupancy_filter_summary['kept_voxel_count']}/"
                f"{occupancy_filter_summary['source_voxel_count']} -> {semantic_map_path}"
            )
        export_stage_times["write_rayfront_occupancy_map"] = (
            time.perf_counter() - export_stage_start_t
        )

        export_stage_start_t = time.perf_counter()
        print("[save] saving learner checkpoint")
        checkpoint_path = self.learner.save_checkpoint(self.output_dir / "dictionary_checkpoint.pt")
        export_stage_times["save_checkpoint"] = time.perf_counter() - export_stage_start_t
        print(f"[save] saved learner checkpoint in {export_stage_times['save_checkpoint']:.2f}s")

        export_stage_start_t = time.perf_counter()
        print("[save] saving decoder artifacts")
        decoder_artifacts = self._save_decoder_artifacts()
        export_stage_times["save_decoder_artifacts"] = time.perf_counter() - export_stage_start_t
        print(f"[save] saved decoder artifacts in {export_stage_times['save_decoder_artifacts']:.2f}s")

        artifact_export_wall_seconds = time.perf_counter() - export_start_t
        print(f"[save] export completed in {artifact_export_wall_seconds:.2f}s")
        summary: dict[str, object] = {
            "dataset_root": str(self.config.dataset_root),
            "dataset_loader": self.dataset.__class__.__name__,
            "dataset_type": str(getattr(self.dataset.intrinsics, "dataset_type", "unknown")),
            "output_dir": str(self.output_dir),
            "frames_planned": total,
            "frames_processed": frames_processed,
            "num_voxels": len(self.voxel_map),
            "latent_model": "voxel",
            "decoder_frozen": bool(self.config.freeze_decoder),
            "random_seed": int(self.config.random_seed),
            "voxel_backend": self.voxel_map.backend,
            "gpu_voxel_feature_aggregation": bool(
                self.config.gpu_voxel_feature_aggregation
            ),
            "profile_timing": bool(self.config.profile_timing),
            "performance_fast_paths": {
                "packed_voxel_keys": bool(self.config.packed_voxel_keys),
                "deferred_training_stats": bool(self.config.deferred_training_stats),
                "chunked_replay_buffer": bool(self.config.chunked_replay_buffer),
                "replay_buffer_chunk_rows": int(self.config.replay_buffer_chunk_rows),
                "input_prefetch": bool(self.config.input_prefetch),
                "replay_prefetch": bool(self.config.replay_prefetch),
                "fast_replay_sampling": bool(self.config.fast_replay_sampling),
                "disable_periodic_empty_cache": bool(
                    self.config.disable_periodic_empty_cache
                ),
                "decoder_dense_backend": str(self.config.decoder_dense_backend),
            },
            "feature_backend": self.feature_extractor.__class__.__name__,
            "map_path": str(map_path),
            "semantic_map_path": str(semantic_map_path),
            "checkpoint_path": str(checkpoint_path),
            "vlm_max_image_dim": None if self.effective_vlm_max_image_dim is None else int(self.effective_vlm_max_image_dim),
            "depth_edge_filter": bool(self.config.depth_edge_filter),
            "depth_edge_abs_threshold_m": float(self.config.depth_edge_abs_threshold_m),
            "depth_edge_rel_threshold": float(self.config.depth_edge_rel_threshold),
            "depth_edge_dilate_px": int(self.config.depth_edge_dilate_px),
            "sam_mask_erosion_px": int(self.config.sam_mask_erosion_px),
            "rerun_map_geometry": str(self.config.rerun_map_geometry),
            "export_profile": str(export_options["name"]),
        }
        if occupancy_filter_summary is not None:
            summary["rayfront_occupancy_filter"] = occupancy_filter_summary
        if self.configuration_warnings:
            summary["warnings"] = list(self.configuration_warnings)
        if export_feature_metadata:
            summary["feature_metadata"] = dict(export_feature_metadata)
        exported_feature_arrays: list[str] = []
        if include_feature_means and self.voxel_map.feature_means is not None:
            exported_feature_arrays.append("feature_means")
        exported_feature_arrays.extend(sorted(export_feature_payload.keys()))
        if exported_feature_arrays:
            summary["exported_feature_arrays"] = exported_feature_arrays
        if hasattr(self.dataset, "trajectory_debug_info"):
            summary["trajectory"] = self.dataset.trajectory_debug_info()
        if hasattr(self.dataset, "trajectory_debug_artifacts"):
            summary.update(self.dataset.trajectory_debug_artifacts(self.output_dir))
        if hasattr(self.dataset, "depth_debug_info"):
            summary["depth"] = self.dataset.depth_debug_info()
        if decoder_artifacts is not None:
            summary.update(decoder_artifacts)
        summary["artifact_export_stage_seconds"] = export_stage_times
        if self.pretrained_decoder_info is not None:
            summary["pretrained_decoder"] = dict(self.pretrained_decoder_info)
        summary["decoder_configuration"] = {
            "sparse_topk": int(self.config.decoder_sparse_topk),
            "sparse_training": bool(self.config.decoder_sparse_training),
            "voxel_balanced_feature_loss": bool(self.config.voxel_balanced_feature_loss),
            "robust_angular_feature_loss": bool(self.config.robust_angular_feature_loss),
            "angular_huber_beta": float(self.config.angular_huber_beta),
            "compressed_prior_robust_loss": bool(self.config.compressed_prior_robust_loss),
            "compressed_prior_temporal_weight": float(
                self.config.compressed_prior_temporal_weight
            ),
            "compressed_prior_min_observations": int(
                self.config.compressed_prior_min_observations
            ),
            "compressed_prior_consistency_floor": float(
                self.config.compressed_prior_consistency_floor
            ),
            "compressed_prior_consistency_power": float(
                self.config.compressed_prior_consistency_power
            ),
            "compressed_prior_consistency_min_weight": float(
                self.config.compressed_prior_consistency_min_weight
            ),
            "residual_weight_initial": float(self.config.decoder_residual_weight),
            "residual_trainable": bool(self.config.decoder_residual_trainable),
            "residual_weight_final": (
                float(torch.sigmoid(self.learner.decoder_residual_logit.detach()).item())
                if getattr(self.learner, "decoder_residual_logit", None) is not None
                else float(self.config.decoder_residual_weight)
            ),
            "projection_orthogonality_weight": float(self.config.projection_orthogonality_weight),
        }
        robust_fusion_summary = self._robust_fusion_summary()
        if robust_fusion_summary is not None:
            summary["robust_feature_fusion"] = robust_fusion_summary
        map_stats_summary, learner_stats_summary = _storage_debug()
        summary["storage_debug"] = {
            "voxel_map": map_stats_summary,
            "latent_map": learner_stats_summary,
        }
        replay_summary: dict[str, object] = {
            "samples_per_frame": int(self.config.replay_samples_per_frame),
            "source": str(self.config.replay_source),
        }
        if replay_buffer_stats_for_summary is not None:
            replay_summary["buffer"] = replay_buffer_stats_for_summary
            replay_summary["released_before_export"] = True
        elif self.replay_buffer is not None:
            replay_summary["buffer"] = self.replay_buffer.stats()
        elif str(self.config.replay_source).lower() == "observation_buffer":
            replay_summary["buffer"] = {
                "capacity": int(self.config.replay_buffer_capacity),
                "size": 0,
                "feature_dim": None,
                "total_added": 0,
            }
        summary["replay"] = replay_summary
        training_log = getattr(self, "training_log", [])
        if training_log:
            latest_train_stats = dict(training_log[-1])
            reset_total = latest_train_stats.get("dictionary_optimizer_state_resets_total")
            if reset_total is None:
                reset_total = sum(float(entry.get("dictionary_optimizer_state_resets", 0.0)) for entry in training_log)
            summary["training"] = {
                "updates": int(len(training_log)),
                "last": latest_train_stats,
                "dictionary_optimizer_state_resets_total": float(reset_total),
            }
        if strict_refinement_summary is not None:
            summary["strict_observation_refinement"] = dict(strict_refinement_summary)
        if hasattr(self.learner, "coefficient_stats"):
            summary["latent_support_stats"] = self.learner.coefficient_stats()
        if self.config.numerical_diagnostics or self.numerical_diagnostics_log:
            summary["numerical_diagnostics"] = {
                "enabled": bool(self.config.numerical_diagnostics),
                "every": int(self.config.numerical_diagnostics_every),
                "max_samples": int(self.config.numerical_diagnostics_max_samples),
                "assignment_topk": int(self.config.numerical_diagnostics_assignment_topk),
                "history": list(self.numerical_diagnostics_log),
                "last": None if not self.numerical_diagnostics_log else dict(self.numerical_diagnostics_log[-1]),
            }
        if self.last_feature_debug_info is not None:
            summary["last_feature_debug_info"] = dict(self.last_feature_debug_info)
        mapping_fps = (
            None
            if frames_processed <= 0 or mapping_wall_seconds <= 1e-9
            else float(frames_processed) / float(mapping_wall_seconds)
        )
        print(
            "[mapping] completed "
            f"frames={frames_processed} "
            f"wall={mapping_wall_seconds:.2f}s "
            f"fps={'na' if mapping_fps is None else f'{mapping_fps:.3f}'}"
        )
        pre_final_eval_wall_seconds = time.perf_counter() - run_start_t
        cuda_mem_final = _cuda_mem_mb()
        if bool(getattr(self.config, "semantic_fps_only", False)):
            print(
                "[final_eval] semantic/FPS-only mode: skipped feature reconstruction, "
                "and cosine/L2 metrics"
            )
            summary["final_evaluation"] = _build_semantic_fps_only_evaluation(
                config=self.config,
                voxel_map=self.voxel_map,
                frames_processed=frames_processed,
                mapping_wall_seconds=mapping_wall_seconds,
            )
            resources = summary["final_evaluation"]["resources"]
            latent_parameter_bytes = int(
                learner_stats_summary.get("latent_parameter_bytes", 0)
            )
            latent_support_index_bytes = int(
                learner_stats_summary.get("latent_support_index_bytes", 0)
            )
            latent_map_storage_bytes = int(
                latent_parameter_bytes + latent_support_index_bytes
            )
            resources.update(
                {
                    "cpu_rss_mb": _cpu_rss_mb(),
                    "gpu_allocated_mb": (
                        None
                        if cuda_mem_final is None
                        else float(cuda_mem_final["allocated_mb"])
                    ),
                    "gpu_reserved_mb": (
                        None
                        if cuda_mem_final is None
                        else float(cuda_mem_final["reserved_mb"])
                    ),
                    "gpu_peak_allocated_mb": (
                        None
                        if cuda_mem_final is None
                        else float(cuda_mem_final["max_allocated_mb"])
                    ),
                    "gpu_peak_reserved_mb": (
                        None
                        if cuda_mem_final is None
                        else float(cuda_mem_final["max_reserved_mb"])
                    ),
                    "latent_parameter_bytes": latent_parameter_bytes,
                    "latent_parameter_mb": bytes_to_mb(latent_parameter_bytes),
                    "latent_support_index_bytes": latent_support_index_bytes,
                    "latent_support_index_mb": bytes_to_mb(
                        latent_support_index_bytes
                    ),
                    "latent_map_storage_bytes": latent_map_storage_bytes,
                    "latent_map_storage_mb": bytes_to_mb(
                        latent_map_storage_bytes
                    ),
                }
            )
        else:
            final_eval_gt_feature_means, final_eval_voxel_ids, final_eval_target_info = (
                self._build_final_eval_targets()
            )
            final_eval_observation_stream_fn = None
            if str(self.config.final_eval_target).lower() == "reinfer_observation":
                final_eval_observation_stream_fn = lambda: (
                    (voxel_indices, frame_feature_means)
                    for voxel_indices, frame_feature_means, _ in self._iter_reinferred_frame_voxel_observations(
                        progress_desc="final eval reinfer_obs"
                    )
                )
            summary["final_evaluation"] = FinalEvaluationRunner(
                config=self.config,
                voxel_map=self.voxel_map,
                learner=self.learner,
                output_dir=self.output_dir,
            ).build(
                frames_processed=frames_processed,
                mapping_wall_seconds=mapping_wall_seconds,
                pre_final_eval_wall_seconds=pre_final_eval_wall_seconds,
                artifact_export_wall_seconds=artifact_export_wall_seconds,
                learner_stats_summary=learner_stats_summary,
                cpu_rss_mb=_cpu_rss_mb(),
                cuda_mem_final=cuda_mem_final,
                gt_feature_means=final_eval_gt_feature_means,
                gt_voxel_ids=final_eval_voxel_ids,
                observation_stream_fn=final_eval_observation_stream_fn,
                target_info=final_eval_target_info,
            )
        if bool(self.config.semantic_eval):
            dataset_type = str(getattr(self.dataset.intrinsics, "dataset_type", "")).lower()
            query_embeddings = None
            if dataset_type == "kitti_odometry":
                print("[semantic] started SemanticKITTI semantic eval")
                semantic_class_names, _ = semantic_kitti_eval_classes(
                    self.config.semantic_kitti_config,
                    self.config.semantic_exclude_classes,
                )
                query_embeddings = self._encode_semantic_query_embeddings(semantic_class_names)
            else:
                print("[semantic] started replica semantic eval")
            semantic_feature_arrays_available = (
                getattr(self.voxel_map, "feature_sums", None) is not None
                or any(
                    key in export_feature_payload
                    for key in (
                        "feature_means",
                        "feature_means_pca",
                        "decoded_feature_means",
                        "aligned_feature_means",
                        "dense_feature_means",
                    )
                )
            )
            if dataset_type == "kitti_odometry" and self._can_stream_decoded_semantic_features():
                semantic_eval = self._evaluate_semantic_map(
                    map_path=semantic_map_path,
                    output_dir=self.output_dir,
                    dataset_type=dataset_type,
                    query_embeddings=query_embeddings,
                    use_decoded_feature_stream=True,
                )
            elif semantic_feature_arrays_available:
                semantic_eval = self._evaluate_semantic_map(
                    map_path=semantic_map_path,
                    output_dir=self.output_dir,
                    dataset_type=dataset_type,
                    query_embeddings=query_embeddings,
                )
            else:
                semantic_eval_path = self.output_dir / "semantic_eval_results.json"
                semantic_eval = {
                    "enabled": True,
                    "dataset": "semantic_kitti" if dataset_type == "kitti_odometry" else "replica",
                    "status": "skipped",
                    "reason": "map_feature_history_disabled_no_export_feature_array",
                    "map_path": str(semantic_map_path),
                    "semantic_eval_path": str(semantic_eval_path),
                    "timings_s": {"total": 0.0},
                }
                semantic_eval_path.write_text(json.dumps(semantic_eval, indent=2), encoding="utf-8")
                print(
                    "[semantic] skipped saved-map semantic eval because no exported feature array is available; "
                    "reinfer_observation final eval will continue"
                )
            summary["final_evaluation"]["semantic_3d"] = semantic_eval
            phase_timings = summary["final_evaluation"].setdefault("phase_timings", {})
            if isinstance(phase_timings, dict):
                timings = semantic_eval.get("timings_s", {}) if isinstance(semantic_eval, dict) else {}
                semantic_seconds = float(timings.get("total", 0.0)) if isinstance(timings, dict) else 0.0
                phase_timings["semantic_3d"] = semantic_seconds
                phase_timings["total"] = float(phase_timings.get("total", 0.0)) + semantic_seconds
        print_final_evaluation(summary["final_evaluation"])
        if timing_enabled and frames_processed > 0:
            total_profiled = sum(stage_times_s.values())
            per_frame_ms = {k: (v / max(frames_processed, 1)) * 1000.0 for k, v in stage_times_s.items()}
            breakdown_pct = {
                k: (100.0 * v / total_profiled) if total_profiled > 1e-9 else 0.0
                for k, v in stage_times_s.items()
            }
            sorted_stages = sorted(stage_times_s.items(), key=lambda x: x[1], reverse=True)
            memory_profile: dict[str, float] = {}
            cpu_rss = _cpu_rss_mb()
            if cpu_rss is not None:
                memory_profile["cpu_rss_mb"] = cpu_rss
            cuda_mem = _cuda_mem_mb()
            if cuda_mem is not None:
                memory_profile.update(
                    {
                        "gpu_allocated_mb": cuda_mem["allocated_mb"],
                        "gpu_reserved_mb": cuda_mem["reserved_mb"],
                        "gpu_peak_allocated_mb": cuda_mem["max_allocated_mb"],
                        "gpu_peak_reserved_mb": cuda_mem["max_reserved_mb"],
                    }
                )
            map_stats, learner_stats = _storage_debug()
            memory_profile["voxel_map_storage"] = map_stats
            memory_profile["latent_storage"] = learner_stats
            summary["timing_profile"] = {
                "total_profiled_seconds": total_profiled,
                "stage_seconds": stage_times_s,
                "stage_ms_per_processed_frame": per_frame_ms,
                "stage_percent": breakdown_pct,
                "top_bottlenecks": [name for name, _ in sorted_stages[:3]],
                "memory": memory_profile,
            }

        summary_path = self.output_dir / "run_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
