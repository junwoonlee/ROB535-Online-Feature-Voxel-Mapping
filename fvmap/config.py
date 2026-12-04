from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from PIL import Image


@dataclass(slots=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    depth_scale: float
    depth_trunc: float
    dataset_type: str = "replica"

    @classmethod
    def replica_default(cls) -> "CameraIntrinsics":
        return cls(
            width=1200,
            height=680,
            fx=600.0,
            fy=600.0,
            cx=599.5,
            cy=339.5,
            depth_scale=6553.5,
            depth_trunc=12.0,
            dataset_type="replica",
        )

    @classmethod
    def from_kitti_odometry_sequence(cls, root: str | Path) -> "CameraIntrinsics":
        sequence_root = cls._find_kitti_odometry_sequence_root(Path(root).expanduser().resolve())
        if sequence_root is None:
            raise FileNotFoundError(f"Could not find a KITTI odometry sequence under {root}")

        calib_path = sequence_root / "calib.txt"
        lines = [line.strip() for line in calib_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        projection_values = None
        for line in lines:
            if line.startswith("P2:"):
                projection_values = [float(value) for value in line.split(":", maxsplit=1)[1].split()]
                break
        if projection_values is None or len(projection_values) != 12:
            raise ValueError(f"Could not parse P2 from KITTI calibration {calib_path}")

        image_dir = sequence_root / "image_2"
        image_path = next(image_dir.glob("*.png"), None)
        if image_path is None:
            image_path = next(image_dir.glob("*.jpg"), None)
        if image_path is None:
            raise FileNotFoundError(f"Could not infer KITTI image size from {image_dir}")
        with Image.open(image_path) as image:
            width, height = image.size

        return cls(
            width=int(width),
            height=int(height),
            fx=float(projection_values[0]),
            fy=float(projection_values[5]),
            cx=float(projection_values[2]),
            cy=float(projection_values[6]),
            depth_scale=256.0,
            depth_trunc=100.0,
            dataset_type="kitti_odometry",
        )

    @classmethod
    def from_caminfo(cls, path: str | Path) -> "CameraIntrinsics":
        path = Path(path)
        with path.open("r", encoding="utf-8") as handle:
            lines = [line.strip() for line in handle.readlines() if line.strip()]
        if len(lines) < 2:
            raise ValueError(f"Invalid caminfo file: {path}")

        tokens = lines[-1].split()
        if len(tokens) < 9:
            raise ValueError(f"Expected 9 values in caminfo, got {len(tokens)} from {path}")

        return cls(
            width=int(tokens[0]),
            height=int(tokens[1]),
            fx=float(tokens[2]),
            fy=float(tokens[3]),
            cx=float(tokens[4]),
            cy=float(tokens[5]),
            depth_scale=float(tokens[6]),
            depth_trunc=float(tokens[7]),
            dataset_type=tokens[8],
        )

    @classmethod
    def from_replica_cam_params_json(cls, path: str | Path) -> "CameraIntrinsics":
        path = Path(path)
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        camera = payload["camera"]
        source = payload.get("source", {})
        return cls(
            width=int(camera["w"]),
            height=int(camera["h"]),
            fx=float(camera["fx"]),
            fy=float(camera["fy"]),
            cx=float(camera["cx"]),
            cy=float(camera["cy"]),
            depth_scale=float(camera["scale"]),
            depth_trunc=float(camera.get("depth_trunc", 12.0)),
            dataset_type=str(source.get("dataset_type", "replica")),
        )

    @classmethod
    def from_dataset_root(cls, root: str | Path) -> "CameraIntrinsics":
        root = Path(root).expanduser().resolve()

        for candidate in (root / "cam_params.json", root.parent / "cam_params.json"):
            if candidate.exists():
                return cls.from_replica_cam_params_json(candidate)

        kitti_sequence = cls._find_kitti_odometry_sequence_root(root)
        if kitti_sequence is not None:
            return cls.from_kitti_odometry_sequence(kitti_sequence)
        return cls.replica_default()

    @classmethod
    def resolve_for_dataset(
        cls,
        dataset_root: str | Path,
        caminfo: str | Path | None = None,
    ) -> "CameraIntrinsics":
        if caminfo is not None:
            return cls.from_caminfo(caminfo)
        return cls.from_dataset_root(dataset_root)

    @staticmethod
    def _find_kitti_odometry_sequence_root(root: Path) -> Path | None:
        def _is_sequence(candidate: Path) -> bool:
            return (
                (candidate / "calib.txt").exists()
                and (candidate / "velodyne").exists()
                and (candidate / "image_2").exists()
            )

        if _is_sequence(root):
            return root
        sequences_dir = root / "sequences"
        if not sequences_dir.exists():
            return None
        candidates = [
            child
            for child in sequences_dir.iterdir()
            if child.is_dir() and _is_sequence(child)
        ]
        if len(candidates) == 1:
            return candidates[0]
        return None


@dataclass(slots=True)
class PipelineConfig:
    dataset_root: Path
    output_dir: Path = Path("outputs/fvmap")
    rebase_first_pose: bool = False
    voxel_size: float = 0.05
    latent_dim: int = 16
    dictionary_size: int = 2048
    device: str = "cuda"
    random_seed: int = 0
    backend: str = "auto"
    gpu_voxel_feature_aggregation: bool = True
    feature_backend: str = "auto"
    export_sam_maps: bool = False
    max_frames: int | None = None
    frame_stride: int = 1
    point_stride: int = 4
    kitti_depth_root: Path | None = None
    kitti_depth_scale: float | None = None
    depth_min: float = 0.1
    depth_edge_filter: bool = True
    depth_edge_abs_threshold_m: float = 0.08
    depth_edge_rel_threshold: float = 0.03
    depth_edge_dilate_px: int = 1
    rayfront_occupancy_filter: bool = False
    rayfront_occupancy_observation_weight: int = 7
    rayfront_occupancy_max_empty_count: int = 5
    rayfront_occupancy_max_occupied_count: int = 30
    rayfront_occupancy_semantic_threshold: int = 0
    rayfront_occupancy_surface_margin_voxels: float = 1.0
    robust_feature_fusion: bool = False
    robust_fusion_view_min_weight: float = 0.35
    robust_fusion_view_power: float = 1.0
    robust_fusion_sam_min_weight: float = 0.35
    robust_fusion_consistency_floor: float = 0.5
    robust_fusion_consistency_power: float = 2.0
    robust_fusion_consistency_min_weight: float = 0.1
    robust_fusion_train_target: str = "observation"
    angular_outlier_rejection: bool = False
    angular_outlier_cosine_threshold: float = 0.65
    angular_outlier_min_observations: int = 2
    sam_mask_erosion_px: int = 1
    vlm_max_image_dim: int | None = None
    train_steps_per_frame: int = 5
    train_every_frame: int = 1
    replay_samples_per_frame: int = 0
    replay_source: str = "observation_buffer"
    replay_buffer_capacity: int = 0
    chunked_replay_buffer: bool = True
    replay_buffer_chunk_rows: int = 65536
    store_map_feature_history: bool = True
    packed_voxel_keys: bool = True
    deferred_training_stats: bool = True
    input_prefetch: bool = True
    replay_prefetch: bool = True
    fast_replay_sampling: bool = False
    disable_periodic_empty_cache: bool = True
    profile_timing: bool = False
    profile_timing_every: int = 50
    numerical_diagnostics: bool = False
    numerical_diagnostics_every: int = 50
    numerical_diagnostics_max_samples: int = 2048
    numerical_diagnostics_assignment_topk: int = 8
    learning_rate: float = 1e-2
    dictionary_init_std: float = 1e-3
    temperature: float = 0.1
    decoder_sparse_topk: int = 16
    decoder_sparse_training: bool = False
    decoder_dense_backend: str = "auto"
    voxel_balanced_feature_loss: bool = False
    robust_angular_feature_loss: bool = False
    angular_huber_beta: float = 0.1
    compressed_prior_robust_loss: bool = False
    compressed_prior_temporal_weight: float = 0.25
    compressed_prior_min_observations: int = 2
    compressed_prior_consistency_floor: float = 0.5
    compressed_prior_consistency_power: float = 2.0
    compressed_prior_consistency_min_weight: float = 0.25
    decoder_residual_weight: float = 0.0
    decoder_residual_trainable: bool = False
    projection_orthogonality_weight: float = 0.0
    pretrained_decoder_path: Path | None = None
    pretrained_dictionary_path: Path | None = None
    pretrained_projection_path: Path | None = None
    freeze_decoder: bool = False
    rerun: bool = False
    rerun_feature_pca: bool = True
    rerun_every: int = 1
    rerun_map_geometry: str = "voxels"
    rerun_app_id: str = "fvmap"
    rerun_inspection_query: str | None = None
    rerun_inspection_source: str = "auto"
    rerun_inspection_canonical_words: str = "object,things"
    rerun_inspection_negative_words: str = ""
    rerun_inspection_temperature: float = 0.05
    max_rerun_points: int = 150000
    feature_map_size: int = 64
    semantic_decode_batch_size: int = 4096
    semantic_eval: bool = False
    semantic_vmap_root: Path = Path("data/vmap")
    semantic_official_gt_root: Path = Path("data/replica-semantic-gt")
    semantic_gt_source: str = "official"
    semantic_scene: str | None = None
    semantic_query_path: Path = Path("data/text_queries.zip")
    semantic_feature_array: str = "decoded_feature_means"
    semantic_exclude_classes: str = "other,other-leaf,undefined,floor,wall,ceiling,door,window"
    semantic_max_association_distance: float = 0.0
    semantic_gt_class_only: bool = True
    semantic_restrict_predictions_to_gt_classes: bool = True
    semantic_export_predictions: bool = False
    semantic_score_normalization: str = "zscore"
    semantic_score_center_alpha: float = 1.0
    semantic_score_std_beta: float = 0.5
    semantic_spatial_smoothing_k: int = 1
    semantic_spatial_smoothing_radius: float = 0.0
    semantic_auto_query_embeddings: bool = True
    semantic_kitti_config: Path | None = None
    semantic_kitti_label_root: Path | None = None
    semantic_gt_frame_stride: int | None = None
    semantic_gt_point_stride: int = 1
    semantic_gt_map_path: Path | None = None
    export_profile: str = "full"
    save_map_name: str = "voxel_map.npz"
    final_eval_target: str = "reinfer_observation"
    final_eval_frame_stride: int | None = None
    # Skip feature reconstruction metrics/plots and retain only semantic metrics + mapping FPS.
    semantic_fps_only: bool = True
    strict_observation_refine_epochs: int = 0
    strict_observation_refine_steps_per_frame: int = 1
    strict_observation_refine_update_dictionary: bool = False
    show_progress: bool = True
    intrinsics: CameraIntrinsics = field(default_factory=CameraIntrinsics.replica_default)

    def resolved_output_dir(self) -> Path:
        return self.output_dir.expanduser().resolve()
