#!/usr/bin/env python3
"""Online feature voxel mapping: command-line entry point."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from fvmap.config import CameraIntrinsics, PipelineConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Online feature voxel mapping for open-vocabulary 3D perception (Replica / SemanticKITTI)."
    )
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/fvmap"))
    parser.add_argument("--caminfo", type=Path, default=None)
    parser.add_argument(
        "--rebase-first-pose",
        action="store_true",
        help="Rebase the full trajectory by the first frame so each run starts at identity pose.",
    )
    parser.add_argument("--voxel-size", type=float, default=0.05)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--dictionary-size", type=int, default=2048)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--random-seed", "--seed", dest="random_seed", type=int, default=0)
    parser.add_argument("--backend", choices=["auto", "fvdb", "hash"], default="auto")
    parser.add_argument(
        "--gpu-voxel-feature-aggregation",
        dest="gpu_voxel_feature_aggregation",
        action="store_true",
        default=True,
        help=(
            "Aggregate sampled point features into per-frame voxel means on the "
            "active torch device before copying them to CPU (default). This preserves the "
            "voxel target definition while avoiding full-dimensional NumPy "
            "np.add.at reduction."
        ),
    )
    parser.add_argument(
        "--no-gpu-voxel-feature-aggregation",
        dest="gpu_voxel_feature_aggregation",
        action="store_false",
        help="Use the legacy NumPy voxel-feature reduction path.",
    )
    parser.add_argument(
        "--feature-backend",
        choices=["auto", "langslam", "hf", "rayfront_naradio", "dummy"],
        default="auto",
        help="Image feature backend: `langslam` = CLIP (MaskCLIP) + MobileSAMV2 mask pooling, `hf` = HuggingFace CLIP fallback, `rayfront_naradio` = RADIO/NARADIO (requires RAYFRONTS_REPO), `auto` = langslam then hf.",
    )
    parser.add_argument(
        "--export-sam-maps",
        action="store_true",
        default=False,
        help=(
            "Export auxiliary SAM-derived voxel maps alongside the primary feature map. "
            "This writes a SAM-only support map and, when the primary map uses SAM pooling, "
            "also writes the dense non-SAM foundation feature map. Disabled by default."
        ),
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--point-stride", type=int, default=4)
    parser.add_argument(
        "--kitti-depth-root",
        type=Path,
        default=None,
        help=(
            "Optional external KITTI depth root. Accepts roots like "
            "foundation_stereo_depth, foundation_stereo_depth/00, or foundation_stereo_depth/00/depth. "
            "When unset, KITTI depth is projected from Velodyne."
        ),
    )
    parser.add_argument(
        "--kitti-depth-scale",
        type=float,
        default=None,
        help=(
            "Raw integer depth units per meter for --kitti-depth-root. "
            "Unset reuses the KITTI convention 256.0; floating depth arrays are interpreted as meters."
        ),
    )
    parser.add_argument("--depth-min", type=float, default=0.1)
    parser.add_argument(
        "--enable-depth-edge-filter",
        dest="depth_edge_filter",
        action="store_true",
        default=True,
        help="Reject depth samples near image-space depth discontinuities before feature sampling. Enabled by default.",
    )
    parser.add_argument(
        "--disable-depth-edge-filter",
        dest="depth_edge_filter",
        action="store_false",
        help="Disable image-space depth discontinuity rejection.",
    )
    parser.add_argument(
        "--depth-edge-abs-threshold-m",
        type=float,
        default=0.08,
        help="Absolute depth jump threshold, in meters, for depth-edge rejection.",
    )
    parser.add_argument(
        "--depth-edge-rel-threshold",
        type=float,
        default=0.03,
        help="Relative depth jump threshold for depth-edge rejection.",
    )
    parser.add_argument(
        "--depth-edge-dilate-px",
        type=int,
        default=1,
        help="Pixel dilation radius around rejected depth edges.",
    )
    parser.add_argument(
        "--rayfront-occupancy-filter",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Accumulate RayFront-style hit/free occupancy evidence and evaluate an export that removes "
            "semantic voxels whose evidence is at or below the configured threshold."
        ),
    )
    parser.add_argument("--rayfront-occupancy-observation-weight", type=int, default=7)
    parser.add_argument("--rayfront-occupancy-max-empty-count", type=int, default=5)
    parser.add_argument("--rayfront-occupancy-max-occupied-count", type=int, default=30)
    parser.add_argument("--rayfront-occupancy-semantic-threshold", type=int, default=0)
    parser.add_argument("--rayfront-occupancy-surface-margin-voxels", type=float, default=1.0)
    parser.add_argument(
        "--robust-feature-fusion",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use query-free view, SAM-interior, and temporal feature-consistency weights for voxel fusion.",
    )
    parser.add_argument("--robust-fusion-view-min-weight", type=float, default=0.35)
    parser.add_argument("--robust-fusion-view-power", type=float, default=1.0)
    parser.add_argument("--robust-fusion-sam-min-weight", type=float, default=0.35)
    parser.add_argument("--robust-fusion-consistency-floor", type=float, default=0.5)
    parser.add_argument("--robust-fusion-consistency-power", type=float, default=2.0)
    parser.add_argument("--robust-fusion-consistency-min-weight", type=float, default=0.1)
    parser.add_argument(
        "--robust-fusion-train-target",
        choices=["observation", "map_mean"],
        default="observation",
    )
    parser.add_argument(
        "--angular-outlier-rejection",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--angular-outlier-cosine-threshold", type=float, default=0.65)
    parser.add_argument("--angular-outlier-min-observations", type=int, default=2)
    parser.add_argument(
        "--sam-mask-erosion-px",
        type=int,
        default=1,
        help="Pixel erosion radius applied to SAM masks before SAM pooling and SAM pooling.",
    )
    parser.add_argument(
        "--vlm-max-image-dim",
        type=int,
        default=None,
        help="Resize the RGB image before VLM feature extraction so its longest side is at most this many pixels.",
    )
    parser.add_argument("--train-steps-per-frame", type=int, default=5)
    parser.add_argument(
        "--train-every-frame",
        type=int,
        default=1,
        metavar="N",
        help="Only optimize dictionary/latents every N processed frames (keyframe training). Default: 1.",
    )
    parser.add_argument(
        "--replay-samples-per-frame",
        type=int,
        default=0,
        help="Number of historical voxel-feature samples to mix into each optimization step (0 disables replay).",
    )
    parser.add_argument(
        "--replay-source",
        choices=["map_mean", "observation_buffer"],
        default="observation_buffer",
        help="Historical replay source: sample from accumulated voxel feature means (`map_mean`) or from a replay buffer of past per-frame voxel observations (`observation_buffer`).",
    )
    parser.add_argument(
        "--replay-buffer-capacity",
        type=int,
        default=0,
        help="When --replay-source observation_buffer: maximum number of historical voxel observations stored in the replay buffer. Use 0 for unlimited history.",
    )
    parser.add_argument(
        "--chunked-replay-buffer",
        dest="chunked_replay_buffer",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-chunked-replay-buffer",
        dest="chunked_replay_buffer",
        action="store_false",
    )
    parser.add_argument("--replay-buffer-chunk-rows", type=int, default=65536)
    parser.add_argument(
        "--packed-voxel-keys", dest="packed_voxel_keys", action="store_true", default=True
    )
    parser.add_argument(
        "--no-packed-voxel-keys", dest="packed_voxel_keys", action="store_false"
    )
    parser.add_argument(
        "--deferred-training-stats",
        dest="deferred_training_stats",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-deferred-training-stats",
        dest="deferred_training_stats",
        action="store_false",
    )
    parser.add_argument(
        "--input-prefetch", dest="input_prefetch", action="store_true", default=True
    )
    parser.add_argument(
        "--no-input-prefetch", dest="input_prefetch", action="store_false"
    )
    parser.add_argument(
        "--replay-prefetch", dest="replay_prefetch", action="store_true", default=True
    )
    parser.add_argument(
        "--no-replay-prefetch", dest="replay_prefetch", action="store_false"
    )
    parser.add_argument("--fast-replay-sampling", action="store_true")
    parser.add_argument(
        "--disable-periodic-empty-cache",
        dest="disable_periodic_empty_cache",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--enable-periodic-empty-cache",
        dest="disable_periodic_empty_cache",
        action="store_false",
    )
    parser.add_argument(
        "--voxel-balanced-feature-loss",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Keep raw MSE+cosine targets but average losses within each voxel before "
            "averaging over unique voxels."
        ),
    )
    parser.add_argument(
        "--robust-angular-feature-loss",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Replace MSE+cosine reconstruction with Huberized normalized cosine distance.",
    )
    parser.add_argument(
        "--angular-huber-beta",
        type=float,
        default=0.1,
        help="Smooth-L1 transition beta for --robust-angular-feature-loss.",
    )
    parser.add_argument(
        "--compressed-prior-robust-loss",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Keep raw MSE+cosine supervision, but confidence-weight observations using "
            "the detached previous compressed decode and add a weak temporal anchor."
        ),
    )
    parser.add_argument("--compressed-prior-temporal-weight", type=float, default=0.25)
    parser.add_argument("--compressed-prior-min-observations", type=int, default=2)
    parser.add_argument("--compressed-prior-consistency-floor", type=float, default=0.5)
    parser.add_argument("--compressed-prior-consistency-power", type=float, default=2.0)
    parser.add_argument("--compressed-prior-consistency-min-weight", type=float, default=0.25)
    parser.add_argument(
        "--disable-map-feature-history",
        "--no-map-feature-history",
        dest="store_map_feature_history",
        action="store_false",
        default=True,
        help=(
            "Do not retain accumulated full-dimensional voxel feature sums/means in the map. "
            "Use with --replay-source observation_buffer and --final-eval-target reinfer_observation to reduce CPU memory."
        ),
    )
    parser.add_argument(
        "--profile-timing",
        dest="profile_timing",
        action="store_true",
        default=False,
        help="Measure per-stage runtime and report bottlenecks in run summary.",
    )
    parser.add_argument(
        "--no-profile-timing",
        dest="profile_timing",
        action="store_false",
        help="Disable per-stage timing profiler.",
    )
    parser.add_argument(
        "--profile-timing-every",
        type=int,
        default=50,
        metavar="N",
        help="When timing is enabled, print live timing stats every N processed frames.",
    )
    parser.add_argument(
        "--numerical-diagnostics",
        dest="numerical_diagnostics",
        action="store_true",
        default=False,
        help="Log periodic conditioning/rank diagnostics for the local decoder subproblems.",
    )
    parser.add_argument("--no-numerical-diagnostics", dest="numerical_diagnostics", action="store_false", help=argparse.SUPPRESS)
    parser.add_argument(
        "--numerical-diagnostics-every",
        type=int,
        default=50,
        metavar="N",
        help="When numerical diagnostics are enabled, report them every N processed frames.",
    )
    parser.add_argument(
        "--numerical-diagnostics-max-samples",
        type=int,
        default=2048,
        metavar="N",
        help="Cap decoder numerical analysis to at most N samples per report.",
    )
    parser.add_argument(
        "--numerical-diagnostics-assignment-topk",
        type=int,
        default=8,
        metavar="K",
        help="Use the top-K assignment support per sample when forming the effective dictionary least-squares matrix.",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-2)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument(
        "--decoder-sparse-topk",
        type=int,
        default=16,
        help="Keep the top-K dictionary atoms during decoding (default: 16; 0 uses all atoms).",
    )
    decoder_training = parser.add_mutually_exclusive_group()
    decoder_training.add_argument(
        "--decoder-dense-training",
        dest="decoder_dense_training",
        action="store_true",
        help="Train with the dense decoder and apply top-K only during decoding (default).",
    )
    decoder_training.add_argument(
        "--decoder-sparse-training",
        dest="decoder_dense_training",
        action="store_false",
        help="Apply decoder top-K during training as an ablation.",
    )
    parser.set_defaults(decoder_dense_training=True)
    parser.add_argument(
        "--decoder-dense-backend",
        choices=["torch", "triton", "auto"],
        default="auto",
        help="Dense decoder softmax backend. Triton is tiled/JIT compiled and auto falls back to PyTorch.",
    )
    parser.add_argument("--decoder-residual-weight", type=float, default=0.0)
    parser.add_argument("--decoder-residual-trainable", action="store_true")
    parser.add_argument("--projection-orthogonality-weight", type=float, default=0.0)
    parser.add_argument(
        "--pretrained-decoder-path",
        type=Path,
        default=None,
        help="Optional decoder payload/checkpoint used to initialize the projection matrix and dictionary before online updates.",
    )
    parser.add_argument(
        "--pretrained-dictionary-path",
        type=Path,
        default=None,
        help="Optional tensor file containing a pretrained dictionary. Must be paired with --pretrained-projection-path.",
    )
    parser.add_argument(
        "--pretrained-projection-path",
        type=Path,
        default=None,
        help="Optional tensor file containing a pretrained projection matrix. Must be paired with --pretrained-dictionary-path.",
    )
    parser.add_argument(
        "--freeze-decoder",
        action="store_true",
        help="Keep the projection matrix and dictionary fixed during online learning. Intended for use with pretrained decoder weights.",
    )
    parser.add_argument(
        "--no-freeze-decoder",
        dest="freeze_decoder",
        action="store_false",
        help=argparse.SUPPRESS,
    )
    parser.set_defaults(freeze_decoder=False)
    parser.add_argument(
        "--enable-rerun",
        action="store_true",
        help="Stream to Rerun. PCA-colored voxels are logged on each Rerun step unless disabled.",
    )
    parser.add_argument("--disable-rerun", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--no-rerun-pca",
        action="store_true",
        help="Rerun: skip decode+PCA; only RGB voxels (faster).",
    )
    parser.add_argument("--rerun-every", type=int, default=1)
    parser.add_argument(
        "--rerun-map-geometry",
        choices=["points", "voxels"],
        default="voxels",
        help="Rerun: render map overlays as voxel centers (`points`) or full voxel cells (`voxels`).",
    )
    parser.add_argument(
        "--rerun-inspection-query",
        type=str,
        default=None,
        help="Optional text query visualized in Rerun as a semantic heatmap over the map, e.g. 'car'. Disabled by default.",
    )
    parser.add_argument(
        "--rerun-inspection-source",
        choices=["auto", "decoded", "feature_means", "both"],
        default="auto",
        help="Feature source used for --rerun-inspection-query: prefer decoded latent features, raw feature_means, auto-select decoded then feature_means, or log both overlays.",
    )
    parser.add_argument(
        "--rerun-inspection-canonical-words",
        type=str,
        default="object,things",
        help="Comma-separated canonical words prepended to the Rerun inspection query (CLIP softmax relevancy).",
    )
    parser.add_argument(
        "--rerun-inspection-negative-words",
        type=str,
        default="",
        help="Comma-separated negative words inserted before the positive Rerun inspection query.",
    )
    parser.add_argument(
        "--rerun-inspection-temperature",
        type=float,
        default=0.05,
        help="Softmax temperature used by the Rerun inspection query visualization.",
    )
    parser.add_argument("--feature-map-size", type=int, default=64)
    parser.add_argument(
        "--semantic-decode-batch-size",
        type=int,
        default=4096,
        help="Chunk size used when decoding full-map semantic features for export or rerun PCA to avoid GPU OOM.",
    )
    parser.add_argument(
        "--semantic-eval",
        action="store_true",
        help="Evaluate 3D semantic accuracy/mIoU. Uses Replica vmap meshes or SemanticKITTI scan labels based on dataset type.",
    )
    parser.add_argument(
        "--semantic-vmap-root",
        type=Path,
        default=Path("data/vmap"),
        help="Replica-only root of the vmap dataset containing room_0/office_0 semantic meshes.",
    )
    parser.add_argument(
        "--semantic-official-gt-root",
        type=Path,
        default=Path("data/replica-semantic-gt"),
        help="Replica-only official FindAnything/ConceptGraphs semantic GT root.",
    )
    parser.add_argument(
        "--semantic-gt-source",
        choices=["official", "vmap"],
        default="official",
        help="Replica semantic GT protocol. official matches the FindAnything paper-style GT.",
    )
    parser.add_argument(
        "--semantic-scene",
        type=str,
        default=None,
        help="vmap semantic scene directory name. Defaults to inferring room0->room_0, office0->office_0.",
    )
    parser.add_argument(
        "--semantic-query-path",
        type=Path,
        default=Path("data/text_queries.zip"),
        help="Directory or .zip containing CLIP text query embeddings named <class>.txt. SemanticKITTI can auto-encode class queries when this is absent.",
    )
    parser.add_argument(
        "--semantic-feature-array",
        choices=[
            "auto",
            "feature_means",
            "features",
            "feature_means_pca",
            "decoded_feature_means",
            "aligned_feature_means",
            "dense_feature_means",
        ],
        default="decoded_feature_means",
        help=(
            "Feature array inside voxel_map.npz used for semantic classification. "
            "Default decoded_feature_means (raw feature_means are not used for metrics)."
        ),
    )
    parser.add_argument(
        "--semantic-exclude-classes",
        type=str,
        default="other,other-leaf,undefined,floor,wall,ceiling,door,window",
        help="Comma-separated semantic class names ignored for semantic metrics.",
    )
    parser.add_argument(
        "--semantic-max-association-distance",
        type=float,
        default=0.0,
        help="Optional max nearest-GT distance in meters for semantic eval. <=0 disables this filter.",
    )
    parser.add_argument(
        "--semantic-all-classes",
        dest="semantic_gt_class_only",
        action="store_false",
        default=True,
        help="Compute semantic means over all non-excluded classes instead of only GT-present classes.",
    )
    parser.add_argument(
        "--semantic-restrict-predictions-to-gt-classes",
        dest="semantic_restrict_predictions_to_gt_classes",
        action="store_true",
        default=True,
        help="For SemanticKITTI GT-present metrics, mask semantic predictions to GT-present classes before argmax.",
    )
    parser.add_argument(
        "--semantic-allow-all-prediction-classes",
        dest="semantic_restrict_predictions_to_gt_classes",
        action="store_false",
        help="Predict over every non-excluded semantic class even when metric means use only GT-present classes.",
    )
    parser.add_argument(
        "--semantic-export-predictions",
        action="store_true",
        default=False,
        help="Write semantic voxel predictions and nearest GT labels to semantic_predictions.npz.",
    )
    parser.add_argument(
        "--semantic-score-normalization",
        choices=["none", "center", "zscore"],
        default="zscore",
        help="Normalize per-class text-query scores before argmax (Replica/SemanticKITTI). Default: zscore.",
    )
    parser.add_argument(
        "--semantic-score-center-alpha",
        type=float,
        default=1.0,
        help="Replica semantic score normalization strength for subtracting per-scene class mean scores.",
    )
    parser.add_argument(
        "--semantic-score-std-beta",
        type=float,
        default=0.5,
        help="Replica zscore normalization exponent for dividing by per-scene class score std.",
    )
    parser.add_argument(
        "--semantic-spatial-smoothing-k",
        type=int,
        default=1,
        help="Replica semantic eval only: k-nearest voxel label vote after score argmax. <=1 disables smoothing.",
    )
    parser.add_argument(
        "--semantic-spatial-smoothing-radius",
        type=float,
        default=0.0,
        help="Replica semantic eval only: max neighbor radius in meters for kNN smoothing. <=0 uses unrestricted kNN.",
    )
    parser.add_argument(
        "--semantic-disable-auto-query-embeddings",
        dest="semantic_auto_query_embeddings",
        action="store_false",
        default=True,
        help="For SemanticKITTI, do not encode class text queries from the active feature backend.",
    )
    parser.add_argument(
        "--semantic-kitti-config",
        type=Path,
        default=None,
        help="Optional PRBonn semantic-kitti.yaml. Built-in SemanticKITTI learning maps are used when omitted.",
    )
    parser.add_argument(
        "--semantic-kitti-label-root",
        type=Path,
        default=None,
        help=(
            "Optional SemanticKITTI labels root. Accepts a labels directory, dataset root, "
            "or data_odometry_labels root; auto-detected when omitted."
        ),
    )
    parser.add_argument(
        "--semantic-gt-frame-stride",
        type=int,
        default=None,
        help="Frame stride for building the SemanticKITTI 3D GT voxel map. Unset reuses --frame-stride.",
    )
    parser.add_argument(
        "--semantic-gt-point-stride",
        type=int,
        default=1,
        help="Point stride for building the SemanticKITTI 3D GT voxel map.",
    )
    parser.add_argument(
        "--semantic-gt-map-path",
        type=Path,
        default=None,
        help="Optional cache/output path for the SemanticKITTI 3D GT voxel map.",
    )
    parser.add_argument(
        "--final-eval-target",
        choices=["map_mean", "reinfer", "reinfer_observation"],
        default="reinfer_observation",
        help="Final evaluation target source: reuse stored voxel_map.feature_means (`map_mean`), re-run frame feature extraction and average onto the final voxel grid (`reinfer`), or score each frame's voxel observation directly without cross-frame accumulation (`reinfer_observation`).",
    )
    parser.add_argument(
        "--final-eval-frame-stride",
        type=int,
        default=None,
        help=(
            "Frame stride used only by final reinference evaluation. "
            "Unset reuses --frame-stride; use 1 to evaluate all raw frames while mapping/training keyframes."
        ),
    )
    parser.add_argument(
        "--semantic-fps-only",
        dest="semantic_fps_only",
        action="store_true",
        default=True,
        help=(
            "Evaluate only semantic metrics and frame-loop FPS (default). Skips final feature "
            "reconstruction and cosine/L2 feature losses."
        ),
    )
    parser.add_argument(
        "--full-feature-final-eval",
        dest="semantic_fps_only",
        action="store_false",
        help="Opt in to final feature reinference and cosine/L2 feature-reconstruction metrics.",
    )
    parser.add_argument(
        "--strict-observation-refine-epochs",
        type=int,
        default=0,
        help=(
            "After mapping, run this many extra optimization passes over the same reinfer_observation "
            "stream used by strict final eval. This does not affect frame-loop FPS; 0 disables it."
        ),
    )
    parser.add_argument(
        "--strict-observation-refine-steps-per-frame",
        type=int,
        default=1,
        help="Gradient steps per reinferred frame-observation batch during strict-observation refinement.",
    )
    parser.add_argument(
        "--strict-observation-refine-update-dictionary",
        action="store_true",
        default=False,
        help=(
            "Allow the post-map strict-observation refinement pass to refresh the streaming dictionary. "
            "By default the learned dictionary is optimized by gradients but not re-copied/reset."
        ),
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bar over planned frames.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    intrinsics = CameraIntrinsics.resolve_for_dataset(args.dataset_root, args.caminfo)
    rerun = bool(getattr(args, "enable_rerun", False)) and not bool(getattr(args, "disable_rerun", False))
    config = PipelineConfig(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        rebase_first_pose=args.rebase_first_pose,
        voxel_size=args.voxel_size,
        latent_dim=args.latent_dim,
        dictionary_size=args.dictionary_size,
        device=args.device,
        random_seed=args.random_seed,
        backend=args.backend,
        gpu_voxel_feature_aggregation=bool(args.gpu_voxel_feature_aggregation),
        feature_backend=args.feature_backend,
        export_sam_maps=args.export_sam_maps,
        max_frames=args.max_frames,
        frame_stride=args.frame_stride,
        point_stride=args.point_stride,
        kitti_depth_root=args.kitti_depth_root,
        kitti_depth_scale=args.kitti_depth_scale,
        depth_min=args.depth_min,
        depth_edge_filter=args.depth_edge_filter,
        depth_edge_abs_threshold_m=args.depth_edge_abs_threshold_m,
        depth_edge_rel_threshold=args.depth_edge_rel_threshold,
        depth_edge_dilate_px=args.depth_edge_dilate_px,
        rayfront_occupancy_filter=bool(args.rayfront_occupancy_filter),
        rayfront_occupancy_observation_weight=args.rayfront_occupancy_observation_weight,
        rayfront_occupancy_max_empty_count=args.rayfront_occupancy_max_empty_count,
        rayfront_occupancy_max_occupied_count=args.rayfront_occupancy_max_occupied_count,
        rayfront_occupancy_semantic_threshold=args.rayfront_occupancy_semantic_threshold,
        rayfront_occupancy_surface_margin_voxels=args.rayfront_occupancy_surface_margin_voxels,
        robust_feature_fusion=bool(args.robust_feature_fusion),
        robust_fusion_view_min_weight=args.robust_fusion_view_min_weight,
        robust_fusion_view_power=args.robust_fusion_view_power,
        robust_fusion_sam_min_weight=args.robust_fusion_sam_min_weight,
        robust_fusion_consistency_floor=args.robust_fusion_consistency_floor,
        robust_fusion_consistency_power=args.robust_fusion_consistency_power,
        robust_fusion_consistency_min_weight=args.robust_fusion_consistency_min_weight,
        robust_fusion_train_target=args.robust_fusion_train_target,
        angular_outlier_rejection=bool(args.angular_outlier_rejection),
        angular_outlier_cosine_threshold=args.angular_outlier_cosine_threshold,
        angular_outlier_min_observations=args.angular_outlier_min_observations,
        sam_mask_erosion_px=args.sam_mask_erosion_px,
        vlm_max_image_dim=args.vlm_max_image_dim,
        train_steps_per_frame=args.train_steps_per_frame,
        train_every_frame=args.train_every_frame,
        replay_samples_per_frame=args.replay_samples_per_frame,
        replay_source=args.replay_source,
        replay_buffer_capacity=args.replay_buffer_capacity,
        chunked_replay_buffer=bool(args.chunked_replay_buffer),
        replay_buffer_chunk_rows=args.replay_buffer_chunk_rows,
        packed_voxel_keys=bool(args.packed_voxel_keys),
        deferred_training_stats=bool(args.deferred_training_stats),
        input_prefetch=bool(args.input_prefetch),
        replay_prefetch=bool(args.replay_prefetch),
        fast_replay_sampling=bool(args.fast_replay_sampling),
        disable_periodic_empty_cache=bool(args.disable_periodic_empty_cache),
        voxel_balanced_feature_loss=bool(args.voxel_balanced_feature_loss),
        robust_angular_feature_loss=bool(args.robust_angular_feature_loss),
        angular_huber_beta=args.angular_huber_beta,
        compressed_prior_robust_loss=bool(args.compressed_prior_robust_loss),
        compressed_prior_temporal_weight=args.compressed_prior_temporal_weight,
        compressed_prior_min_observations=args.compressed_prior_min_observations,
        compressed_prior_consistency_floor=args.compressed_prior_consistency_floor,
        compressed_prior_consistency_power=args.compressed_prior_consistency_power,
        compressed_prior_consistency_min_weight=args.compressed_prior_consistency_min_weight,
        store_map_feature_history=args.store_map_feature_history,
        profile_timing=args.profile_timing,
        profile_timing_every=args.profile_timing_every,
        numerical_diagnostics=args.numerical_diagnostics,
        numerical_diagnostics_every=args.numerical_diagnostics_every,
        numerical_diagnostics_max_samples=args.numerical_diagnostics_max_samples,
        numerical_diagnostics_assignment_topk=args.numerical_diagnostics_assignment_topk,
        learning_rate=args.learning_rate,
        temperature=args.temperature,
        decoder_sparse_topk=args.decoder_sparse_topk,
        decoder_sparse_training=not bool(args.decoder_dense_training),
        decoder_dense_backend=args.decoder_dense_backend,
        decoder_residual_weight=args.decoder_residual_weight,
        decoder_residual_trainable=bool(args.decoder_residual_trainable),
        projection_orthogonality_weight=args.projection_orthogonality_weight,
        pretrained_decoder_path=args.pretrained_decoder_path,
        pretrained_dictionary_path=args.pretrained_dictionary_path,
        pretrained_projection_path=args.pretrained_projection_path,
        freeze_decoder=args.freeze_decoder,
        rerun=rerun,
        rerun_feature_pca=not args.no_rerun_pca,
        rerun_every=args.rerun_every,
        rerun_map_geometry=args.rerun_map_geometry,
        rerun_inspection_query=args.rerun_inspection_query,
        rerun_inspection_source=args.rerun_inspection_source,
        rerun_inspection_canonical_words=args.rerun_inspection_canonical_words,
        rerun_inspection_negative_words=args.rerun_inspection_negative_words,
        rerun_inspection_temperature=args.rerun_inspection_temperature,
        feature_map_size=args.feature_map_size,
        semantic_decode_batch_size=args.semantic_decode_batch_size,
        semantic_eval=args.semantic_eval,
        semantic_vmap_root=args.semantic_vmap_root,
        semantic_official_gt_root=args.semantic_official_gt_root,
        semantic_gt_source=args.semantic_gt_source,
        semantic_scene=args.semantic_scene,
        semantic_query_path=args.semantic_query_path,
        semantic_feature_array=args.semantic_feature_array,
        semantic_exclude_classes=args.semantic_exclude_classes,
        semantic_max_association_distance=args.semantic_max_association_distance,
        semantic_gt_class_only=args.semantic_gt_class_only,
        semantic_restrict_predictions_to_gt_classes=args.semantic_restrict_predictions_to_gt_classes,
        semantic_export_predictions=args.semantic_export_predictions,
        semantic_score_normalization=args.semantic_score_normalization,
        semantic_score_center_alpha=args.semantic_score_center_alpha,
        semantic_score_std_beta=args.semantic_score_std_beta,
        semantic_spatial_smoothing_k=args.semantic_spatial_smoothing_k,
        semantic_spatial_smoothing_radius=args.semantic_spatial_smoothing_radius,
        semantic_auto_query_embeddings=args.semantic_auto_query_embeddings,
        semantic_kitti_config=args.semantic_kitti_config,
        semantic_kitti_label_root=args.semantic_kitti_label_root,
        semantic_gt_frame_stride=args.semantic_gt_frame_stride,
        semantic_gt_point_stride=args.semantic_gt_point_stride,
        semantic_gt_map_path=args.semantic_gt_map_path,
        final_eval_target=args.final_eval_target,
        final_eval_frame_stride=args.final_eval_frame_stride,
        semantic_fps_only=args.semantic_fps_only,
        strict_observation_refine_epochs=args.strict_observation_refine_epochs,
        strict_observation_refine_steps_per_frame=args.strict_observation_refine_steps_per_frame,
        strict_observation_refine_update_dictionary=args.strict_observation_refine_update_dictionary,
        show_progress=not args.no_progress,
        intrinsics=intrinsics,
    )

    from fvmap.pipeline import MappingPipeline

    summary = MappingPipeline(config).run()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
