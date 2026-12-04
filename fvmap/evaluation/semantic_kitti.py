from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from fvmap.datasets.kitti_odometry import KittiOdometryDataset
from fvmap.evaluation.replica_semantic import (
    _jsonify,
    compact_semantic_result,
    evaluate_semantic_arrays,
    evaluate_semantic_arrays_streaming,
    load_text_query_embeddings,
    parse_feature_metadata,
    resolve_existing_path,
    resolve_feature_array,
    split_class_csv,
)
from fvmap.geometry import voxel_centers_from_ijk


SEMANTIC_KITTI_LABELS = {
    0: "unlabeled",
    1: "outlier",
    10: "car",
    11: "bicycle",
    13: "bus",
    15: "motorcycle",
    16: "on-rails",
    18: "truck",
    20: "other-vehicle",
    30: "person",
    31: "bicyclist",
    32: "motorcyclist",
    40: "road",
    44: "parking",
    48: "sidewalk",
    49: "other-ground",
    50: "building",
    51: "fence",
    52: "other-structure",
    60: "lane-marking",
    70: "vegetation",
    71: "trunk",
    72: "terrain",
    80: "pole",
    81: "traffic-sign",
    99: "other-object",
    252: "moving-car",
    253: "moving-bicyclist",
    254: "moving-person",
    255: "moving-motorcyclist",
    256: "moving-on-rails",
    257: "moving-bus",
    258: "moving-truck",
    259: "moving-other-vehicle",
}

SEMANTIC_KITTI_LEARNING_MAP = {
    0: 0,
    1: 0,
    10: 1,
    11: 2,
    13: 5,
    15: 3,
    16: 5,
    18: 4,
    20: 5,
    30: 6,
    31: 7,
    32: 8,
    40: 9,
    44: 10,
    48: 11,
    49: 12,
    50: 13,
    51: 14,
    52: 0,
    60: 9,
    70: 15,
    71: 16,
    72: 17,
    80: 18,
    81: 19,
    99: 0,
    252: 1,
    253: 7,
    254: 6,
    255: 8,
    256: 5,
    257: 5,
    258: 4,
    259: 5,
}

SEMANTIC_KITTI_LEARNING_MAP_INV = {
    0: 0,
    1: 10,
    2: 11,
    3: 15,
    4: 18,
    5: 20,
    6: 30,
    7: 31,
    8: 32,
    9: 40,
    10: 44,
    11: 48,
    12: 49,
    13: 50,
    14: 51,
    15: 70,
    16: 71,
    17: 72,
    18: 80,
    19: 81,
}

SEMANTIC_KITTI_LEARNING_IGNORE = {
    0: True,
    1: False,
    2: False,
    3: False,
    4: False,
    5: False,
    6: False,
    7: False,
    8: False,
    9: False,
    10: False,
    11: False,
    12: False,
    13: False,
    14: False,
    15: False,
    16: False,
    17: False,
    18: False,
    19: False,
}

SEMANTIC_KITTI_PROMPTS = {
    "car": "car",
    "bicycle": "bicycle",
    "motorcycle": "motorcycle",
    "truck": "truck",
    "other-vehicle": "vehicle",
    "person": "person",
    "bicyclist": "person riding a bicycle",
    "motorcyclist": "person riding a motorcycle",
    "road": "road",
    "parking": "parking area",
    "sidewalk": "sidewalk",
    "other-ground": "ground",
    "building": "building",
    "fence": "fence",
    "vegetation": "vegetation",
    "trunk": "tree trunk",
    "terrain": "terrain",
    "pole": "pole",
    "traffic-sign": "traffic sign",
}

SEMANTIC_KITTI_MOVING_CLASSES = (
    "moving-car",
    "moving-bicyclist",
    "moving-person",
    "moving-motorcyclist",
    "moving-on-rails",
    "moving-bus",
    "moving-truck",
    "moving-other-vehicle",
)

SEMANTIC_KITTI_OTHER_CLASSES = (
    "other-vehicle",
    "other-ground",
    "other-structure",
    "other-object",
)

SEMANTIC_KITTI_STATIC_OPEN_VOCAB_EXCLUDE_CLASSES = (
    "unlabeled",
    "outlier",
    *SEMANTIC_KITTI_MOVING_CLASSES,
    *SEMANTIC_KITTI_OTHER_CLASSES,
)


def _maybe_scalar_string(value: object) -> str:
    if isinstance(value, np.ndarray):
        value = value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def semantic_kitti_prompt(class_name: str) -> str:
    return SEMANTIC_KITTI_PROMPTS.get(class_name, class_name.replace("-", " "))


def _normalize_int_dict(value: object) -> dict[int, int]:
    if not isinstance(value, Mapping):
        return {}
    return {int(key): int(item) for key, item in value.items()}


def _normalize_label_dict(value: object) -> dict[int, str]:
    if not isinstance(value, Mapping):
        return {}
    return {int(key): str(item) for key, item in value.items()}


def _normalize_ignore_dict(value: object) -> dict[int, bool]:
    if not isinstance(value, Mapping):
        return {}
    return {int(key): bool(item) for key, item in value.items()}


def load_semantic_kitti_config(config_path: Path | str | None = None) -> dict[str, object]:
    if config_path is None or str(config_path).strip() == "":
        return {
            "source": "builtin_semantic_kitti_api_config",
            "labels": dict(SEMANTIC_KITTI_LABELS),
            "learning_map": dict(SEMANTIC_KITTI_LEARNING_MAP),
            "learning_map_inv": dict(SEMANTIC_KITTI_LEARNING_MAP_INV),
            "learning_ignore": dict(SEMANTIC_KITTI_LEARNING_IGNORE),
        }

    path = resolve_existing_path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"SemanticKITTI config not found: {path}")
    import yaml

    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    labels = _normalize_label_dict(payload.get("labels"))
    learning_map = _normalize_int_dict(payload.get("learning_map"))
    learning_map_inv = _normalize_int_dict(payload.get("learning_map_inv"))
    learning_ignore = _normalize_ignore_dict(payload.get("learning_ignore"))
    if not labels or not learning_map or not learning_map_inv or not learning_ignore:
        raise ValueError(f"SemanticKITTI config is missing labels/learning maps: {path}")
    return {
        "source": str(path),
        "labels": labels,
        "learning_map": learning_map,
        "learning_map_inv": learning_map_inv,
        "learning_ignore": learning_ignore,
    }


def semantic_kitti_eval_classes(
    config_path: Path | str | None = None,
    exclude_classes: str | Sequence[str] | None = None,
) -> tuple[list[str], np.ndarray]:
    config = load_semantic_kitti_config(config_path)
    labels = config["labels"]
    learning_map_inv = config["learning_map_inv"]
    learning_ignore = config["learning_ignore"]
    if not isinstance(labels, dict) or not isinstance(learning_map_inv, dict) or not isinstance(learning_ignore, dict):
        raise ValueError("Invalid SemanticKITTI config payload")

    excluded = set(split_class_csv(exclude_classes))
    class_names: list[str] = []
    learning_ids: list[int] = []
    for learning_id in sorted(int(key) for key in learning_map_inv.keys()):
        if bool(learning_ignore.get(int(learning_id), False)):
            continue
        raw_label = int(learning_map_inv[int(learning_id)])
        class_name = str(labels.get(raw_label, raw_label))
        if class_name in excluded:
            continue
        class_names.append(class_name)
        learning_ids.append(int(learning_id))
    return class_names, np.asarray(learning_ids, dtype=np.int32)


def _learning_remap_array(learning_map: Mapping[int, int]) -> np.ndarray:
    max_raw = max(int(key) for key in learning_map.keys())
    remap = np.zeros((max_raw + 1,), dtype=np.int32)
    for raw_label, learning_id in learning_map.items():
        remap[int(raw_label)] = int(learning_id)
    return remap


def _learning_ignore_array(learning_ignore: Mapping[int, bool]) -> np.ndarray:
    max_learning = max(int(key) for key in learning_ignore.keys())
    ignore = np.ones((max_learning + 1,), dtype=bool)
    for learning_id, value in learning_ignore.items():
        ignore[int(learning_id)] = bool(value)
    return ignore


def _raw_labels_for_excluded_classes(
    labels: Mapping[int, str],
    exclude_classes: str | Sequence[str] | None,
) -> tuple[set[int], list[str]]:
    excluded_names = set(split_class_csv(exclude_classes))
    if not excluded_names:
        return set(), []
    raw_labels = {
        int(raw_label)
        for raw_label, name in labels.items()
        if str(name) in excluded_names
    }
    matched_names = sorted(
        str(labels[raw_label])
        for raw_label in raw_labels
        if raw_label in labels
    )
    return raw_labels, matched_names


def _cache_key_for_gt_map(
    *,
    dataset: KittiOdometryDataset,
    label_dir: Path,
    config_source: str,
    voxel_size: float,
    origin: np.ndarray,
    max_frames: int | None,
    frame_stride: int,
    point_stride: int,
    excluded_raw_labels: Sequence[int] = (),
    excluded_raw_class_names: Sequence[str] = (),
) -> dict[str, object]:
    return {
        "version": 3,
        "dataset_root": str(dataset.sequence_root),
        "sequence_id": str(dataset.sequence_id),
        "label_dir": str(label_dir),
        "semantic_config": str(config_source),
        "voxel_size": float(voxel_size),
        "origin": [float(value) for value in np.asarray(origin, dtype=np.float32).reshape(3)],
        "max_frames": None if max_frames is None else int(max_frames),
        "frame_stride": int(frame_stride),
        "point_stride": int(point_stride),
        "excluded_raw_labels": [int(value) for value in sorted(excluded_raw_labels)],
        "excluded_raw_class_names": [str(value) for value in sorted(excluded_raw_class_names)],
    }


def _filename_token(value: object) -> str:
    token = str(value)
    return (
        token.replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
        .replace(".", "p")
        .replace("-", "m")
        .replace(" ", "")
    )


def _default_gt_map_path(
    *,
    dataset: KittiOdometryDataset,
    label_dir: Path,
    cache_key: dict[str, object],
) -> Path:
    cache_root = (
        label_dir.parent / "semantic_gt_maps"
        if label_dir.name == "labels"
        else dataset.sequence_root / "semantic_gt_maps"
    )
    digest = hashlib.sha1(json.dumps(cache_key, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    max_frames = cache_key.get("max_frames")
    frame_token = "all" if max_frames is None else str(int(max_frames))
    raw_origin = cache_key.get("origin", [0.0, 0.0, 0.0])
    if isinstance(raw_origin, Sequence) and not isinstance(raw_origin, (str, bytes)):
        origin_token = "_".join(_filename_token(f"{float(value):.6g}") for value in raw_origin)
    else:
        origin_token = "unknown"
    voxel_token = _filename_token(f"{float(cache_key['voxel_size']):.6g}")
    name = (
        f"semantic_kitti_gt_seq{dataset.sequence_id}"
        f"_voxel{voxel_token}"
        f"_origin{origin_token}"
        f"_frames{frame_token}"
        f"_fstride{int(cache_key['frame_stride'])}"
        f"_pstride{int(cache_key['point_stride'])}"
        f"_{digest}.npz"
    )
    return cache_root / name


def _load_cached_gt_map(path: Path, cache_key: dict[str, object]) -> tuple[np.ndarray, np.ndarray, dict[str, object]] | None:
    if not path.exists():
        return None
    expected = json.dumps(cache_key, sort_keys=True)
    try:
        with np.load(path, allow_pickle=False) as payload:
            cached_key = _maybe_scalar_string(payload["semantic_kitti_cache_key_json"])
            if cached_key != expected:
                return None
            centers = np.asarray(payload["centers"], dtype=np.float32).reshape((-1, 3))
            learning_labels = np.asarray(payload["learning_labels"], dtype=np.int32).reshape((-1,))
            metadata = json.loads(_maybe_scalar_string(payload["metadata_json"]))
    except Exception:
        return None
    metadata["cache_hit"] = True
    metadata["gt_map_path"] = str(path)
    return centers, learning_labels, metadata


def build_semantic_kitti_gt_map(
    *,
    dataset: KittiOdometryDataset,
    output_dir: Path | str,
    voxel_size: float,
    origin: np.ndarray | Sequence[float] = (0.0, 0.0, 0.0),
    label_root: Path | str | None = None,
    config_path: Path | str | None = None,
    max_frames: int | None = None,
    frame_stride: int = 1,
    point_stride: int = 1,
    exclude_classes: str | Sequence[str] | None = None,
    gt_map_path: Path | str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    if not isinstance(dataset, KittiOdometryDataset):
        raise TypeError(f"SemanticKITTI GT map requires KittiOdometryDataset, got {type(dataset).__name__}")

    start_t = time.perf_counter()
    explicit_gt_map_path = gt_map_path is not None
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    voxel_size = float(voxel_size)
    if voxel_size <= 0.0:
        raise ValueError(f"voxel_size must be positive, got {voxel_size}")
    origin_arr = np.asarray(origin, dtype=np.float32).reshape(3)
    frame_stride = max(1, int(frame_stride))
    point_stride = max(1, int(point_stride))

    label_dir = dataset.resolve_semantic_label_dir(label_root)
    config = load_semantic_kitti_config(config_path)
    labels = config["labels"]
    learning_map = config["learning_map"]
    learning_ignore = config["learning_ignore"]
    if not isinstance(labels, dict) or not isinstance(learning_map, dict) or not isinstance(learning_ignore, dict):
        raise ValueError("Invalid SemanticKITTI config payload")
    remap = _learning_remap_array(learning_map)
    ignore = _learning_ignore_array(learning_ignore)
    max_learning_id = int(max(int(value) for value in learning_map.values()))
    excluded_raw_labels, excluded_raw_class_names = _raw_labels_for_excluded_classes(labels, exclude_classes)
    excluded_raw_label_array = np.asarray(sorted(excluded_raw_labels), dtype=np.int32)

    cache_key = _cache_key_for_gt_map(
        dataset=dataset,
        label_dir=label_dir,
        config_source=str(config["source"]),
        voxel_size=voxel_size,
        origin=origin_arr,
        max_frames=max_frames,
        frame_stride=frame_stride,
        point_stride=point_stride,
        excluded_raw_labels=excluded_raw_labels,
        excluded_raw_class_names=excluded_raw_class_names,
    )
    gt_map_path = (
        Path(gt_map_path).expanduser().resolve()
        if gt_map_path is not None
        else _default_gt_map_path(dataset=dataset, label_dir=label_dir, cache_key=cache_key).resolve()
    )
    cached = _load_cached_gt_map(gt_map_path, cache_key)
    if cached is not None:
        return cached

    vote_counts: dict[tuple[int, int, int], np.ndarray] = {}
    raw_point_count = 0
    strided_point_count = 0
    labeled_point_count = 0
    ignored_point_count = 0
    learning_ignored_point_count = 0
    excluded_raw_point_count = 0
    frames_processed = 0
    missing_label_frames = 0
    planned_frames = dataset.planned_frame_count(max_frames=max_frames, stride=frame_stride)

    for frame in dataset.iter_frames(max_frames=max_frames, stride=frame_stride):
        try:
            points_velodyne, raw_labels = dataset.load_labeled_velodyne_for_frame(frame, label_root=label_dir)
        except FileNotFoundError:
            missing_label_frames += 1
            continue

        frames_processed += 1
        raw_point_count += int(points_velodyne.shape[0])
        if point_stride > 1:
            points_velodyne = points_velodyne[::point_stride]
            raw_labels = raw_labels[::point_stride]
        strided_point_count += int(points_velodyne.shape[0])
        semantic_labels = (np.asarray(raw_labels, dtype=np.uint32) & np.uint32(0xFFFF)).astype(np.int32, copy=False)
        in_remap = (semantic_labels >= 0) & (semantic_labels < remap.shape[0])
        learning_labels = np.zeros_like(semantic_labels, dtype=np.int32)
        learning_labels[in_remap] = remap[semantic_labels[in_remap]]
        explicitly_excluded = np.zeros_like(semantic_labels, dtype=bool)
        if excluded_raw_label_array.size:
            explicitly_excluded = np.isin(semantic_labels, excluded_raw_label_array)
        in_ignore = (learning_labels >= 0) & (learning_labels < ignore.shape[0])
        keep = (~explicitly_excluded) & in_ignore & ~ignore[learning_labels]
        excluded_raw_point_count += int(explicitly_excluded.sum())
        learning_ignored_point_count += int((~explicitly_excluded & ~keep).sum())
        ignored_point_count += int(learning_labels.shape[0] - int(keep.sum()))
        if not bool(keep.any()):
            continue

        points_world = dataset.transform_velodyne_to_world(frame, points_velodyne[keep])
        kept_learning_labels = learning_labels[keep].astype(np.int32, copy=False)
        labeled_point_count += int(points_world.shape[0])
        coords = np.floor((points_world - origin_arr[None, :]) / voxel_size + 0.5).astype(np.int32)
        coord_label = np.empty((coords.shape[0], 4), dtype=np.int32)
        coord_label[:, :3] = coords
        coord_label[:, 3] = kept_learning_labels
        unique_pairs, counts = np.unique(coord_label, axis=0, return_counts=True)
        for row, count in zip(unique_pairs, counts, strict=False):
            key = (int(row[0]), int(row[1]), int(row[2]))
            label = int(row[3])
            existing = vote_counts.get(key)
            if existing is None:
                existing = np.zeros((max_learning_id + 1,), dtype=np.int64)
                vote_counts[key] = existing
            existing[label] += int(count)

    if vote_counts:
        coords = np.asarray(list(vote_counts.keys()), dtype=np.int32).reshape((-1, 3))
        counts_matrix = np.stack([vote_counts[(int(x), int(y), int(z))] for x, y, z in coords], axis=0)
        learning_labels = np.argmax(counts_matrix, axis=1).astype(np.int32, copy=False)
        observation_counts = counts_matrix.sum(axis=1).astype(np.int64, copy=False)
        top_counts = counts_matrix[np.arange(counts_matrix.shape[0]), learning_labels].astype(np.int64, copy=False)
        order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0]))
        coords = coords[order]
        learning_labels = learning_labels[order]
        observation_counts = observation_counts[order]
        top_counts = top_counts[order]
        centers = voxel_centers_from_ijk(coords, voxel_size, origin_arr).astype(np.float32, copy=False)
    else:
        coords = np.zeros((0, 3), dtype=np.int32)
        learning_labels = np.zeros((0,), dtype=np.int32)
        observation_counts = np.zeros((0,), dtype=np.int64)
        top_counts = np.zeros((0,), dtype=np.int64)
        centers = np.zeros((0, 3), dtype=np.float32)

    metadata = {
        **cache_key,
        "cache_hit": False,
        "gt_map_path": str(gt_map_path),
        "gt_map_path_source": "explicit" if explicit_gt_map_path else "dataset_sequence_cache",
        "source": "semantic_kitti_labeled_scan_voxel_majority",
        "planned_frame_count": int(planned_frames),
        "frames_processed": int(frames_processed),
        "missing_label_frames": int(missing_label_frames),
        "raw_point_count": int(raw_point_count),
        "strided_point_count": int(strided_point_count),
        "labeled_point_count": int(labeled_point_count),
        "ignored_point_count": int(ignored_point_count),
        "learning_ignored_point_count": int(learning_ignored_point_count),
        "excluded_raw_point_count": int(excluded_raw_point_count),
        "excluded_raw_labels": [int(value) for value in sorted(excluded_raw_labels)],
        "excluded_raw_class_names": list(excluded_raw_class_names),
        "gt_voxel_count": int(centers.shape[0]),
        "load_wall_seconds": float(time.perf_counter() - start_t),
    }
    gt_map_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        gt_map_path,
        centers=centers,
        ijk=coords,
        learning_labels=learning_labels,
        observation_counts=observation_counts,
        top_counts=top_counts,
        semantic_kitti_cache_key_json=np.asarray(json.dumps(cache_key, sort_keys=True)),
        metadata_json=np.asarray(json.dumps(_jsonify(metadata), sort_keys=True)),
    )
    return centers, learning_labels, metadata


def _merge_query_embeddings(
    *,
    query_path: Path | str | None,
    query_embeddings: Mapping[str, np.ndarray] | None,
) -> tuple[dict[str, np.ndarray], list[str], str | None]:
    merged: dict[str, np.ndarray] = {}
    warnings: list[str] = []
    auto_source = None
    if query_embeddings is not None:
        for raw_name, value in query_embeddings.items():
            merged[str(raw_name)] = np.asarray(value, dtype=np.float32).reshape(-1)
        auto_source = "encoded_by_active_feature_backend"

    if query_path is None or str(query_path).strip() == "":
        return merged, warnings, auto_source

    try:
        loaded = load_text_query_embeddings(query_path)
    except FileNotFoundError as exc:
        if not merged:
            raise
        warnings.append(str(exc))
    else:
        merged.update(loaded)
    return merged, warnings, auto_source


def evaluate_semantic_kitti_semantics(
    *,
    map_path: Path | str,
    output_dir: Path | str | None = None,
    dataset: KittiOdometryDataset,
    query_path: Path | str | None = None,
    query_embeddings: Mapping[str, np.ndarray] | None = None,
    feature_array: str = "decoded_feature_means",
    exclude_classes: str | Sequence[str] | None = None,
    max_association_distance: float = 0.0,
    gt_class_only: bool = True,
    export_predictions: bool = False,
    config_path: Path | str | None = None,
    label_root: Path | str | None = None,
    gt_max_frames: int | None = None,
    gt_frame_stride: int = 1,
    gt_point_stride: int = 1,
    gt_map_path: Path | str | None = None,
    restrict_predictions_to_gt_classes: bool = True,
    score_normalization: str = "zscore",
    score_center_alpha: float = 1.0,
    score_std_beta: float = 0.5,
    spatial_smoothing_k: int = 1,
    spatial_smoothing_radius: float = 0.0,
) -> dict[str, object]:
    start_t = time.perf_counter()
    map_path = Path(map_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve() if output_dir is not None else map_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    semantic_path = output_dir / "semantic_eval_results.json"

    with np.load(map_path, allow_pickle=True) as payload:
        centers = np.asarray(payload["centers"], dtype=np.float32).reshape((-1, 3))
        origin = np.asarray(payload["origin"], dtype=np.float32).reshape(3) if "origin" in payload else np.zeros((3,), dtype=np.float32)
        voxel_size = float(np.asarray(payload["voxel_size"]).reshape(())) if "voxel_size" in payload else 0.05
        metadata = parse_feature_metadata(payload)
        selected_feature_array, feature_means, feature_semantics = resolve_feature_array(
            payload,
            metadata,
            feature_array,
        )

    if centers.shape[0] == 0 or feature_means.shape[0] == 0:
        result = {
            "enabled": True,
            "dataset": "semantic_kitti",
            "status": "skipped",
            "reason": "empty_feature_map",
            "map_path": str(map_path),
            "feature_source": selected_feature_array,
            "feature_semantics": feature_semantics,
            "semantic_eval_path": str(semantic_path),
            "timings_s": {"total": float(time.perf_counter() - start_t)},
        }
        semantic_path.write_text(json.dumps(_jsonify(result), indent=2), encoding="utf-8")
        return compact_semantic_result(result)

    class_names_all, learning_ids_all = semantic_kitti_eval_classes(config_path, exclude_classes)
    merged_queries, query_warnings, auto_query_source = _merge_query_embeddings(
        query_path=query_path,
        query_embeddings=query_embeddings,
    )
    class_names: list[str] = []
    class_learning_ids: list[int] = []
    missing_query_classes: list[str] = []
    for name, learning_id in zip(class_names_all, learning_ids_all, strict=False):
        if name in merged_queries:
            class_names.append(name)
            class_learning_ids.append(int(learning_id))
        else:
            missing_query_classes.append(name)
    if not class_names:
        raise RuntimeError(
            "No SemanticKITTI semantic classes have query embeddings. "
            "Use a text-capable feature backend such as --feature-backend hf/langslam or pass --semantic-query-path."
        )
    class_features = np.stack([merged_queries[name] for name in class_names]).astype(np.float32, copy=False)

    gt_centers, gt_learning_labels, gt_stats = build_semantic_kitti_gt_map(
        dataset=dataset,
        output_dir=output_dir,
        voxel_size=voxel_size,
        origin=origin,
        label_root=label_root,
        config_path=config_path,
        max_frames=gt_max_frames,
        frame_stride=gt_frame_stride,
        point_stride=gt_point_stride,
        exclude_classes=exclude_classes,
        gt_map_path=gt_map_path,
    )
    if gt_centers.shape[0] == 0:
        result = {
            "enabled": True,
            "dataset": "semantic_kitti",
            "status": "no_valid_gt",
            "map_path": str(map_path),
            "sequence": str(dataset.sequence_id),
            "dataset_root": str(dataset.sequence_root),
            "query_path": None if query_path is None or str(query_path).strip() == "" else str(query_path),
            "auto_query_source": auto_query_source,
            "query_warnings": query_warnings,
            "missing_query_classes": missing_query_classes,
            "feature_source": selected_feature_array,
            "feature_semantics": feature_semantics,
            "class_names": class_names,
            "excluded_classes": split_class_csv(exclude_classes),
            "voxel_count": int(centers.shape[0]),
            "semantic_gt": gt_stats,
            "semantic_eval_path": str(semantic_path),
            "timings_s": {"total": float(time.perf_counter() - start_t)},
        }
        semantic_path.write_text(json.dumps(_jsonify(result), indent=2), encoding="utf-8")
        return compact_semantic_result(result)

    max_learning = max(int(gt_learning_labels.max(initial=0)), max(class_learning_ids))
    learning_to_eval = np.full((max_learning + 1,), -1, dtype=np.int32)
    for eval_index, learning_id in enumerate(class_learning_ids):
        if 0 <= int(learning_id) < learning_to_eval.shape[0]:
            learning_to_eval[int(learning_id)] = int(eval_index)
    gt_labels = np.full(gt_learning_labels.shape, -1, dtype=np.int32)
    in_range = (gt_learning_labels >= 0) & (gt_learning_labels < learning_to_eval.shape[0])
    gt_labels[in_range] = learning_to_eval[gt_learning_labels[in_range]]

    eval_arrays = evaluate_semantic_arrays(
        centers=centers,
        feature_means=feature_means,
        gt_points=gt_centers,
        gt_labels=gt_labels,
        class_names=class_names,
        class_features=class_features,
        max_association_distance=max_association_distance,
        gt_class_only=gt_class_only,
        restrict_predictions_to_gt_classes=restrict_predictions_to_gt_classes,
        score_normalization=score_normalization,
        score_center_alpha=score_center_alpha,
        score_std_beta=score_std_beta,
        spatial_smoothing_k=spatial_smoothing_k,
        spatial_smoothing_radius=spatial_smoothing_radius,
    )
    metrics = eval_arrays["metrics"]
    distances = np.asarray(eval_arrays["nearest_gt_distance"], dtype=np.float32)
    pred_scores = np.asarray(eval_arrays["pred_scores"], dtype=np.float32)
    keep_mask = np.asarray(eval_arrays["keep_mask"], dtype=bool)

    prediction_path = None
    if export_predictions:
        prediction_path = output_dir / "semantic_predictions.npz"
        np.savez_compressed(
            prediction_path,
            centers=centers,
            pred_class=np.asarray(eval_arrays["pred_labels"], dtype=np.int32),
            pred_scores=np.asarray(eval_arrays["pred_scores"], dtype=np.float32),
            nearest_gt_class=np.asarray(eval_arrays["nearest_gt_labels"], dtype=np.int32),
            nearest_gt_distance=distances,
            keep_mask=keep_mask,
            class_names=np.asarray(class_names),
            semantic_kitti_learning_ids=np.asarray(class_learning_ids, dtype=np.int32),
            prediction_class_mask=np.asarray(eval_arrays["prediction_class_mask"], dtype=bool),
        )

    timings = dict(eval_arrays["timings_s"])
    timings["total"] = float(time.perf_counter() - start_t)
    result = {
        "enabled": True,
        "dataset": "semantic_kitti",
        "status": "ok" if int(metrics["samples"]) > 0 else "no_valid_samples",
        "map_path": str(map_path),
        "sequence": str(dataset.sequence_id),
        "dataset_root": str(dataset.sequence_root),
        "query_path": None if query_path is None or str(query_path).strip() == "" else str(query_path),
        "auto_query_source": auto_query_source,
        "query_warnings": query_warnings,
        "missing_query_classes": missing_query_classes,
        "feature_source": selected_feature_array,
        "feature_semantics": feature_semantics,
        "class_names": class_names,
        "semantic_kitti_learning_ids": [int(value) for value in class_learning_ids],
        "excluded_classes": split_class_csv(exclude_classes),
        "gt_class_only": bool(gt_class_only),
        "restrict_predictions_to_gt_classes": bool(eval_arrays["restrict_predictions_to_gt_classes"]),
        "gt_present_class_names": [
            class_names[int(idx)]
            for idx in np.unique(gt_labels[gt_labels >= 0]).astype(np.int64, copy=False)
        ],
        "prediction_class_names": [
            class_names[int(idx)]
            for idx in np.asarray(eval_arrays["prediction_class_ids"], dtype=np.int64)
        ],
        "prediction_class_count": int(np.count_nonzero(np.asarray(eval_arrays["prediction_class_mask"], dtype=bool))),
        "max_association_distance": None if float(max_association_distance) <= 0.0 else float(max_association_distance),
        "voxel_count": int(centers.shape[0]),
        "associated_voxel_count": int(centers.shape[0]),
        "evaluated_voxel_count": int(keep_mask.sum()),
        "ignored_voxel_count": int(centers.shape[0] - int(keep_mask.sum())),
        "ignored_voxel_fraction": float(centers.shape[0] - int(keep_mask.sum())) / float(max(1, centers.shape[0])),
        "semantic_gt": gt_stats,
        "nearest_gt_distance": {
            "mean": float(np.mean(distances)) if distances.size else None,
            "median": float(np.median(distances)) if distances.size else None,
            "p95": float(np.percentile(distances, 95.0)) if distances.size else None,
            "max": float(np.max(distances)) if distances.size else None,
        },
        "prediction_similarity": {
            "mean_top1": float(np.mean(pred_scores)) if pred_scores.size else None,
            "median_top1": float(np.median(pred_scores)) if pred_scores.size else None,
            "min_top1": float(np.min(pred_scores)) if pred_scores.size else None,
            "max_top1": float(np.max(pred_scores)) if pred_scores.size else None,
        },
        "score_normalization": eval_arrays["score_normalization"],
        "spatial_smoothing": eval_arrays["spatial_smoothing"],
        "metrics": metrics,
        "confusion_matrix": eval_arrays["confusion_matrix"],
        "prediction_path": None if prediction_path is None else str(prediction_path),
        "timings_s": timings,
        "semantic_eval_path": str(semantic_path),
    }
    semantic_path.write_text(json.dumps(_jsonify(result), indent=2), encoding="utf-8")
    return compact_semantic_result(result)


def evaluate_semantic_kitti_semantics_streaming(
    *,
    map_path: Path | str,
    output_dir: Path | str | None = None,
    dataset: KittiOdometryDataset,
    centers: np.ndarray,
    origin: np.ndarray,
    voxel_size: float,
    feature_chunks_fn,
    feature_count: int,
    feature_source: str,
    feature_semantics: str,
    query_path: Path | str | None = None,
    query_embeddings: Mapping[str, np.ndarray] | None = None,
    exclude_classes: str | Sequence[str] | None = None,
    max_association_distance: float = 0.0,
    gt_class_only: bool = True,
    export_predictions: bool = False,
    config_path: Path | str | None = None,
    label_root: Path | str | None = None,
    gt_max_frames: int | None = None,
    gt_frame_stride: int = 1,
    gt_point_stride: int = 1,
    gt_map_path: Path | str | None = None,
    restrict_predictions_to_gt_classes: bool = True,
    score_normalization: str = "zscore",
    score_center_alpha: float = 1.0,
    score_std_beta: float = 0.5,
    spatial_smoothing_k: int = 1,
    spatial_smoothing_radius: float = 0.0,
) -> dict[str, object]:
    start_t = time.perf_counter()
    map_path = Path(map_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve() if output_dir is not None else map_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    semantic_path = output_dir / "semantic_eval_results.json"

    centers = np.asarray(centers, dtype=np.float32).reshape((-1, 3))
    origin = np.asarray(origin, dtype=np.float32).reshape(3)
    feature_count = int(feature_count)
    if centers.shape[0] == 0 or feature_count == 0:
        result = {
            "enabled": True,
            "dataset": "semantic_kitti",
            "status": "skipped",
            "reason": "empty_feature_map",
            "map_path": str(map_path),
            "feature_source": str(feature_source),
            "feature_semantics": str(feature_semantics),
            "semantic_eval_path": str(semantic_path),
            "timings_s": {"total": float(time.perf_counter() - start_t)},
        }
        semantic_path.write_text(json.dumps(_jsonify(result), indent=2), encoding="utf-8")
        return compact_semantic_result(result)

    class_names_all, learning_ids_all = semantic_kitti_eval_classes(config_path, exclude_classes)
    merged_queries, query_warnings, auto_query_source = _merge_query_embeddings(
        query_path=query_path,
        query_embeddings=query_embeddings,
    )
    class_names: list[str] = []
    class_learning_ids: list[int] = []
    missing_query_classes: list[str] = []
    for name, learning_id in zip(class_names_all, learning_ids_all, strict=False):
        if name in merged_queries:
            class_names.append(name)
            class_learning_ids.append(int(learning_id))
        else:
            missing_query_classes.append(name)
    if not class_names:
        raise RuntimeError(
            "No SemanticKITTI semantic classes have query embeddings. "
            "Use a text-capable feature backend such as --feature-backend hf/langslam or pass --semantic-query-path."
        )
    class_features = np.stack([merged_queries[name] for name in class_names]).astype(np.float32, copy=False)

    gt_centers, gt_learning_labels, gt_stats = build_semantic_kitti_gt_map(
        dataset=dataset,
        output_dir=output_dir,
        voxel_size=float(voxel_size),
        origin=origin,
        label_root=label_root,
        config_path=config_path,
        max_frames=gt_max_frames,
        frame_stride=gt_frame_stride,
        point_stride=gt_point_stride,
        exclude_classes=exclude_classes,
        gt_map_path=gt_map_path,
    )
    if gt_centers.shape[0] == 0:
        result = {
            "enabled": True,
            "dataset": "semantic_kitti",
            "status": "no_valid_gt",
            "map_path": str(map_path),
            "sequence": str(dataset.sequence_id),
            "dataset_root": str(dataset.sequence_root),
            "query_path": None if query_path is None or str(query_path).strip() == "" else str(query_path),
            "auto_query_source": auto_query_source,
            "query_warnings": query_warnings,
            "missing_query_classes": missing_query_classes,
            "feature_source": str(feature_source),
            "feature_semantics": str(feature_semantics),
            "class_names": class_names,
            "excluded_classes": split_class_csv(exclude_classes),
            "voxel_count": int(centers.shape[0]),
            "semantic_gt": gt_stats,
            "semantic_eval_path": str(semantic_path),
            "timings_s": {"total": float(time.perf_counter() - start_t)},
        }
        semantic_path.write_text(json.dumps(_jsonify(result), indent=2), encoding="utf-8")
        return compact_semantic_result(result)

    max_learning = max(int(gt_learning_labels.max(initial=0)), max(class_learning_ids))
    learning_to_eval = np.full((max_learning + 1,), -1, dtype=np.int32)
    for eval_index, learning_id in enumerate(class_learning_ids):
        if 0 <= int(learning_id) < learning_to_eval.shape[0]:
            learning_to_eval[int(learning_id)] = int(eval_index)
    gt_labels = np.full(gt_learning_labels.shape, -1, dtype=np.int32)
    in_range = (gt_learning_labels >= 0) & (gt_learning_labels < learning_to_eval.shape[0])
    gt_labels[in_range] = learning_to_eval[gt_learning_labels[in_range]]

    eval_arrays = evaluate_semantic_arrays_streaming(
        centers=centers,
        feature_chunks_fn=feature_chunks_fn,
        feature_dim=int(class_features.shape[1]),
        feature_count=feature_count,
        gt_points=gt_centers,
        gt_labels=gt_labels,
        class_names=class_names,
        class_features=class_features,
        max_association_distance=max_association_distance,
        gt_class_only=gt_class_only,
        restrict_predictions_to_gt_classes=restrict_predictions_to_gt_classes,
        score_normalization=score_normalization,
        score_center_alpha=score_center_alpha,
        score_std_beta=score_std_beta,
        spatial_smoothing_k=spatial_smoothing_k,
        spatial_smoothing_radius=spatial_smoothing_radius,
    )
    metrics = eval_arrays["metrics"]
    distances = np.asarray(eval_arrays["nearest_gt_distance"], dtype=np.float32)
    pred_scores = np.asarray(eval_arrays["pred_scores"], dtype=np.float32)
    keep_mask = np.asarray(eval_arrays["keep_mask"], dtype=bool)

    prediction_path = None
    if export_predictions:
        prediction_path = output_dir / "semantic_predictions.npz"
        np.savez_compressed(
            prediction_path,
            centers=centers,
            pred_class=np.asarray(eval_arrays["pred_labels"], dtype=np.int32),
            pred_scores=np.asarray(eval_arrays["pred_scores"], dtype=np.float32),
            nearest_gt_class=np.asarray(eval_arrays["nearest_gt_labels"], dtype=np.int32),
            nearest_gt_distance=distances,
            keep_mask=keep_mask,
            class_names=np.asarray(class_names),
            semantic_kitti_learning_ids=np.asarray(class_learning_ids, dtype=np.int32),
            prediction_class_mask=np.asarray(eval_arrays["prediction_class_mask"], dtype=bool),
        )

    timings = dict(eval_arrays["timings_s"])
    timings["total"] = float(time.perf_counter() - start_t)
    result = {
        "enabled": True,
        "dataset": "semantic_kitti",
        "status": "ok" if int(metrics["samples"]) > 0 else "no_valid_samples",
        "map_path": str(map_path),
        "sequence": str(dataset.sequence_id),
        "dataset_root": str(dataset.sequence_root),
        "query_path": None if query_path is None or str(query_path).strip() == "" else str(query_path),
        "auto_query_source": auto_query_source,
        "query_warnings": query_warnings,
        "missing_query_classes": missing_query_classes,
        "feature_source": str(feature_source),
        "feature_semantics": str(feature_semantics),
        "class_names": class_names,
        "semantic_kitti_learning_ids": [int(value) for value in class_learning_ids],
        "excluded_classes": split_class_csv(exclude_classes),
        "gt_class_only": bool(gt_class_only),
        "restrict_predictions_to_gt_classes": bool(eval_arrays["restrict_predictions_to_gt_classes"]),
        "gt_present_class_names": [
            class_names[int(idx)]
            for idx in np.unique(gt_labels[gt_labels >= 0]).astype(np.int64, copy=False)
        ],
        "prediction_class_names": [
            class_names[int(idx)]
            for idx in np.asarray(eval_arrays["prediction_class_ids"], dtype=np.int64)
        ],
        "prediction_class_count": int(np.count_nonzero(np.asarray(eval_arrays["prediction_class_mask"], dtype=bool))),
        "max_association_distance": None if float(max_association_distance) <= 0.0 else float(max_association_distance),
        "voxel_count": int(centers.shape[0]),
        "associated_voxel_count": int(centers.shape[0]),
        "evaluated_voxel_count": int(keep_mask.sum()),
        "ignored_voxel_count": int(centers.shape[0] - int(keep_mask.sum())),
        "ignored_voxel_fraction": float(centers.shape[0] - int(keep_mask.sum())) / float(max(1, centers.shape[0])),
        "semantic_gt": gt_stats,
        "nearest_gt_distance": {
            "mean": float(np.mean(distances)) if distances.size else None,
            "median": float(np.median(distances)) if distances.size else None,
            "p95": float(np.percentile(distances, 95.0)) if distances.size else None,
            "max": float(np.max(distances)) if distances.size else None,
        },
        "prediction_similarity": {
            "mean_top1": float(np.mean(pred_scores)) if pred_scores.size else None,
            "median_top1": float(np.median(pred_scores)) if pred_scores.size else None,
            "min_top1": float(np.min(pred_scores)) if pred_scores.size else None,
            "max_top1": float(np.max(pred_scores)) if pred_scores.size else None,
        },
        "score_normalization": eval_arrays["score_normalization"],
        "spatial_smoothing": eval_arrays["spatial_smoothing"],
        "metrics": metrics,
        "confusion_matrix": eval_arrays["confusion_matrix"],
        "prediction_path": None if prediction_path is None else str(prediction_path),
        "timings_s": timings,
        "semantic_eval_path": str(semantic_path),
    }
    semantic_path.write_text(json.dumps(_jsonify(result), indent=2), encoding="utf-8")
    return compact_semantic_result(result)
