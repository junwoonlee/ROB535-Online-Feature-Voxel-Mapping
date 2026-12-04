from __future__ import annotations

from collections.abc import Sequence
import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np


DEFAULT_REPLICA_SEMANTIC_EXCLUDE_CLASSES = "other,other-leaf,undefined,floor,wall,ceiling,door,window"
DEFAULT_REPLICA_SEMANTIC_QUERY_PATH = Path("data/text_queries.zip")
DEFAULT_REPLICA_SEMANTIC_GT_SOURCE = "official"
DEFAULT_REPLICA_OFFICIAL_GT_ROOT = Path("data/replica-semantic-gt")

_OFFICIAL_REPLICA_CLASSES = [
    "other",
    "backpack",
    "base-cabinet",
    "basket",
    "bathtub",
    "beam",
    "beanbag",
    "bed",
    "bench",
    "bike",
    "bin",
    "blanket",
    "blinds",
    "book",
    "bottle",
    "box",
    "bowl",
    "camera",
    "cabinet",
    "candle",
    "chair",
    "chopping-board",
    "clock",
    "cloth",
    "clothing",
    "coaster",
    "comforter",
    "computer-keyboard",
    "cup",
    "cushion",
    "curtain",
    "ceiling",
    "cooktop",
    "countertop",
    "desk",
    "desk-organizer",
    "desktop-computer",
    "door",
    "exercise-ball",
    "faucet",
    "floor",
    "handbag",
    "hair-dryer",
    "handrail",
    "indoor-plant",
    "knife-block",
    "kitchen-utensil",
    "lamp",
    "laptop",
    "major-appliance",
    "mat",
    "microwave",
    "monitor",
    "mouse",
    "nightstand",
    "pan",
    "panel",
    "paper-towel",
    "phone",
    "picture",
    "pillar",
    "pillow",
    "pipe",
    "plant-stand",
    "plate",
    "pot",
    "rack",
    "refrigerator",
    "remote-control",
    "scarf",
    "sculpture",
    "shelf",
    "shoe",
    "shower-stall",
    "sink",
    "small-appliance",
    "sofa",
    "stair",
    "stool",
    "switch",
    "table",
    "table-runner",
    "tablet",
    "tissue-paper",
    "toilet",
    "toothbrush",
    "towel",
    "tv-screen",
    "tv-stand",
    "umbrella",
    "utensil-holder",
    "vase",
    "vent",
    "wall",
    "wall-cabinet",
    "wall-plug",
    "wardrobe",
    "window",
    "rug",
    "logo",
    "bag",
    "set-of-clothing",
]
_OFFICIAL_REPLICA_EXISTING_CLASS_IDS = [
    0,
    3,
    7,
    8,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    22,
    23,
    26,
    29,
    31,
    34,
    35,
    37,
    40,
    44,
    47,
    52,
    54,
    56,
    59,
    60,
    61,
    62,
    63,
    64,
    65,
    70,
    71,
    76,
    78,
    79,
    80,
    82,
    83,
    87,
    88,
    91,
    92,
    93,
    95,
    97,
    98,
]

SUPPORTED_FEATURE_ARRAYS = {
    "auto",
    "feature_means",
    "features",
    "feature_means_pca",
    "decoded_feature_means",
    "aligned_feature_means",
    "dense_feature_means",
}

_PLY_NUMPY_TYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def _jsonify(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(v) for v in value]
    return value


def split_class_csv(raw: str | Sequence[str] | None) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [item.strip() for item in raw.split(",") if item.strip()]
    return [str(item).strip() for item in raw if str(item).strip()]


def resolve_existing_path(path: Path | str) -> Path:
    resolved = Path(path).expanduser()
    if resolved.exists() or resolved.is_absolute():
        return resolved.resolve()

    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / resolved,
        Path.cwd() / resolved,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return (repo_root / resolved).resolve()


def infer_vmap_scene_name(dataset_root: Path | str | None, explicit_scene: str | None) -> str:
    if explicit_scene:
        return explicit_scene
    if dataset_root is None:
        raise ValueError("--semantic-scene is required when dataset_root is not available")
    stem = Path(dataset_root).expanduser().resolve().name
    if stem.startswith("room") and stem[4:].isdigit():
        return f"room_{stem[4:]}"
    if stem.startswith("office") and stem[6:].isdigit():
        return f"office_{stem[6:]}"
    return stem


def infer_replica_scene_id(dataset_root: Path | str | None, explicit_scene: str | None) -> str:
    scene = str(explicit_scene).strip() if explicit_scene else ""
    if scene == "":
        if dataset_root is None:
            raise ValueError("--semantic-scene is required when dataset_root is not available")
        scene = Path(dataset_root).expanduser().resolve().name
    if scene.startswith("room_") and scene[5:].isdigit():
        return f"room{scene[5:]}"
    if scene.startswith("office_") and scene[7:].isdigit():
        return f"office{scene[7:]}"
    return scene


def replica_scene_dir_name(scene: str) -> str:
    scene = str(scene).strip()
    if scene.startswith("room") and scene[4:].isdigit():
        return f"room_{scene[4:]}"
    if scene.startswith("office") and scene[6:].isdigit():
        return f"office_{scene[6:]}"
    return scene


def _official_replica_constants() -> tuple[list[str], list[int]]:
    return list(_OFFICIAL_REPLICA_CLASSES), list(_OFFICIAL_REPLICA_EXISTING_CLASS_IDS)


def official_replica_existing_class_names() -> list[str]:
    all_classes, existing_class_ids = _official_replica_constants()
    return [all_classes[int(idx)] for idx in existing_class_ids]


def build_official_replica_class_bank(
    query_embeddings: dict[str, np.ndarray],
    exclude_classes: str | Sequence[str] | None = DEFAULT_REPLICA_SEMANTIC_EXCLUDE_CLASSES,
) -> tuple[list[str], np.ndarray, dict[str, int], dict[str, object]]:
    excluded = set(split_class_csv(exclude_classes))
    class_names = [
        name
        for name in official_replica_existing_class_names()
        if name in query_embeddings and name not in excluded
    ]
    if not class_names:
        raise RuntimeError("No official Replica semantic classes remain after query/exclude filtering")
    class_features = np.stack([query_embeddings[name] for name in class_names]).astype(np.float32, copy=False)
    return class_names, class_features, {name: idx for idx, name in enumerate(class_names)}, {
        "class_source": "FindAnything/ConceptGraphs REPLICA_EXISTING_CLASSES",
        "excluded_classes": sorted(excluded),
        "queried_class_count": int(len(class_names)),
    }


def load_official_replica_semantic_gt_points(
    gt_root: Path | str,
    scene: str,
    class_to_index: dict[str, int],
    *,
    sequence: str = "Sequence_1",
    apply_first_pose: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("Official Replica GT semantic evaluation requires h5py.") from exc

    start_t = time.perf_counter()
    root = resolve_existing_path(gt_root)
    scene_id = infer_replica_scene_id(None, scene)
    scene_dir = replica_scene_dir_name(scene_id)
    sequence_root = root / scene_dir / sequence
    pointcloud_root = sequence_root / "saved-maps-gt" / "pointclouds"
    points_path = pointcloud_root / "pc_points.h5"
    embeddings_path = pointcloud_root / "pc_embeddings.h5"
    trajectory_path = sequence_root / "traj_w_c.txt"
    if not points_path.exists():
        raise FileNotFoundError(f"Official Replica GT points not found: {points_path}")
    if not embeddings_path.exists():
        raise FileNotFoundError(f"Official Replica GT embeddings not found: {embeddings_path}")
    if not trajectory_path.exists():
        raise FileNotFoundError(f"Official Replica GT trajectory not found: {trajectory_path}")

    with h5py.File(points_path, "r") as handle:
        if "pc_points" not in handle:
            raise KeyError(f"{points_path} does not contain /pc_points")
        gt_points = np.asarray(handle["pc_points"], dtype=np.float32)

    with h5py.File(embeddings_path, "r") as handle:
        if "pc_embeddings" not in handle:
            raise KeyError(f"{embeddings_path} does not contain /pc_embeddings")
        embeddings = handle["pc_embeddings"]
        raw_labels = np.empty((int(embeddings.shape[0]),), dtype=np.int32)
        chunk_size = 131072
        for start in range(0, raw_labels.shape[0], chunk_size):
            end = min(start + chunk_size, raw_labels.shape[0])
            raw_labels[start:end] = np.asarray(embeddings[start:end]).argmax(axis=1).astype(
                np.int32,
                copy=False,
            )

    if gt_points.shape[0] != raw_labels.shape[0]:
        raise ValueError(
            "Official Replica GT points/labels row mismatch: "
            f"points={gt_points.shape[0]}, labels={raw_labels.shape[0]}"
        )

    if apply_first_pose:
        gt_poses = np.loadtxt(trajectory_path).reshape((-1, 4, 4)).astype(np.float32, copy=False)
        if gt_poses.shape[0] == 0:
            raise ValueError(f"Official Replica GT trajectory is empty: {trajectory_path}")
        first_pose = gt_poses[0]
        gt_points = (gt_points @ first_pose[:3, :3].T + first_pose[:3, 3]).astype(np.float32, copy=False)
    else:
        first_pose = None

    all_classes, existing_class_ids = _official_replica_constants()
    raw_to_eval = np.full((max(len(all_classes), int(raw_labels.max(initial=0)) + 1),), -1, dtype=np.int32)
    mapped_raw_class_count = 0
    for raw_class_id in existing_class_ids:
        name = all_classes[int(raw_class_id)]
        if name in class_to_index:
            raw_to_eval[int(raw_class_id)] = int(class_to_index[name])
            mapped_raw_class_count += 1
    gt_labels = raw_to_eval[raw_labels].astype(np.int32, copy=False)
    valid_labels = gt_labels >= 0

    return gt_points, gt_labels, {
        "gt_source": "official_findanything_replica_semantic_h5",
        "gt_root": str(root),
        "scene": scene_id,
        "scene_dir": scene_dir,
        "sequence": sequence,
        "pointcloud_root": str(pointcloud_root),
        "points_path": str(points_path),
        "embeddings_path": str(embeddings_path),
        "trajectory_path": str(trajectory_path),
        "alignment": "gt_points_transformed_by_first_traj_w_c_pose" if apply_first_pose else "raw_gt_points",
        "first_pose": None if first_pose is None else first_pose,
        "point_count": int(gt_points.shape[0]),
        "metric_point_count": int(valid_labels.sum()),
        "ignored_or_unqueried_point_count": int((~valid_labels).sum()),
        "mapped_raw_class_count": int(mapped_raw_class_count),
        "load_wall_seconds": float(time.perf_counter() - start_t),
    }


def parse_feature_metadata(payload: np.lib.npyio.NpzFile) -> dict[str, object]:
    if "feature_metadata_json" not in payload:
        return {}
    raw = payload["feature_metadata_json"]
    if isinstance(raw, np.ndarray):
        raw = raw.item()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    if not isinstance(raw, str) or raw.strip() == "":
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _pca_reconstruct_features_if_available(
    payload: np.lib.npyio.NpzFile,
    features: np.ndarray,
    *,
    array_name: str,
) -> tuple[np.ndarray, str]:
    if "pca_mean" not in payload or "pca_components" not in payload:
        return features, array_name
    mean = np.asarray(payload["pca_mean"], dtype=np.float32).reshape((-1,))
    components = np.asarray(payload["pca_components"], dtype=np.float32)
    if components.ndim != 2:
        return features, array_name
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim != 2:
        arr = arr.reshape((arr.shape[0], -1))
    if arr.shape[1] != components.shape[0] or mean.shape[0] != components.shape[1]:
        return arr, array_name
    reconstructed = (arr @ components + mean[None, :]).astype(np.float32, copy=False)
    return reconstructed, f"{array_name}_pca_reconstructed"


def resolve_feature_array(
    payload: np.lib.npyio.NpzFile,
    metadata: dict[str, object],
    feature_array: str,
) -> tuple[str, np.ndarray, str]:
    requested = str(feature_array).strip().lower()
    if requested not in SUPPORTED_FEATURE_ARRAYS:
        raise ValueError(f"Unsupported feature array {feature_array!r}; expected one of {sorted(SUPPORTED_FEATURE_ARRAYS)}")

    base_semantics = str(metadata.get("feature_semantics", "")).strip()
    map_feature_array = str(metadata.get("map_feature_array", "")).strip()
    map_semantics = str(metadata.get("map_feature_semantics", base_semantics)).strip()
    query_feature_array = str(metadata.get("query_feature_array", "")).strip()
    query_semantics = str(metadata.get("query_feature_semantics", "")).strip()
    # Prefer decoded latents for metrics; raw feature_means are last-resort only.
    auto_candidates = [
        (
            "decoded_feature_means",
            str(metadata.get("decoded_feature_semantics", base_semantics)).strip(),
        ),
        (query_feature_array, query_semantics),
        (
            "aligned_feature_means",
            str(metadata.get("aligned_feature_semantics", base_semantics)).strip(),
        ),
        (map_feature_array, map_semantics),
        (
            "features",
            str(metadata.get("feature_semantics", base_semantics)).strip(),
        ),
        (
            "feature_means_pca",
            str(metadata.get("feature_semantics", base_semantics)).strip(),
        ),
        (
            "dense_feature_means",
            str(metadata.get("dense_feature_semantics", base_semantics)).strip(),
        ),
        ("feature_means", base_semantics),
    ]
    if requested != "auto":
        semantics_by_array = {
            "feature_means": base_semantics,
            "features": base_semantics,
            "feature_means_pca": str(metadata.get("map_feature_semantics", base_semantics)).strip(),
            "decoded_feature_means": str(metadata.get("decoded_feature_semantics", base_semantics)).strip(),
            "aligned_feature_means": str(metadata.get("aligned_feature_semantics", base_semantics)).strip(),
            "dense_feature_means": str(metadata.get("dense_feature_semantics", base_semantics)).strip(),
        }
        auto_candidates = [(requested, semantics_by_array.get(requested, base_semantics))]

    seen: set[str] = set()
    for array_name, semantics in auto_candidates:
        array_name = str(array_name).strip()
        if array_name == "" or array_name in seen:
            continue
        seen.add(array_name)
        if array_name in payload:
            features = np.asarray(payload[array_name], dtype=np.float32)
        else:
            continue
        if features.ndim != 2:
            features = features.reshape((features.shape[0], -1))
        features, selected_name = _pca_reconstruct_features_if_available(
            payload,
            features,
            array_name=array_name,
        )
        return selected_name, features.astype(np.float32, copy=False), str(semantics).strip()
    raise ValueError(f"{payload.files} does not contain a usable feature array for {feature_array!r}")


def load_text_query_embeddings(query_path: Path | str) -> dict[str, np.ndarray]:
    path = resolve_existing_path(query_path)
    if not path.exists():
        raise FileNotFoundError(f"Semantic query path not found: {path}")

    embeddings: dict[str, np.ndarray] = {}

    def add_embedding(name: str, text: str) -> None:
        values = np.genfromtxt(io.StringIO(text), delimiter=",", dtype=np.float32)
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        if values.size == 0:
            raise ValueError(f"Semantic query embedding is empty: {name}")
        embeddings[name] = values

    if path.is_dir():
        for item in sorted(path.glob("*.txt")):
            add_embedding(item.stem, item.read_text(encoding="utf-8"))
    elif path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                if not name.endswith(".txt"):
                    continue
                add_embedding(Path(name).stem, archive.read(name).decode("utf-8"))
    else:
        raise ValueError(f"Semantic query path must be a directory or .zip file: {path}")

    if not embeddings:
        raise RuntimeError(f"No semantic query embeddings found under {path}")

    dims = {int(value.shape[0]) for value in embeddings.values()}
    if len(dims) != 1:
        raise ValueError(f"Semantic query embeddings have inconsistent dimensions: {sorted(dims)}")
    return embeddings


def _read_ply_header(handle) -> tuple[str, list[dict[str, object]]]:
    first = handle.readline().decode("ascii", errors="strict").strip()
    if first != "ply":
        raise ValueError("Expected a PLY file header")

    ply_format = ""
    elements: list[dict[str, object]] = []
    current: dict[str, object] | None = None
    while True:
        raw = handle.readline()
        if raw == b"":
            raise ValueError("Unexpected EOF before PLY end_header")
        line = raw.decode("ascii", errors="strict").strip()
        if line == "end_header":
            break
        if line == "" or line.startswith("comment "):
            continue
        parts = line.split()
        if parts[:1] == ["format"] and len(parts) >= 2:
            ply_format = parts[1]
        elif parts[:1] == ["element"] and len(parts) >= 3:
            current = {"name": parts[1], "count": int(parts[2]), "properties": []}
            elements.append(current)
        elif parts[:1] == ["property"] and current is not None:
            properties = current["properties"]
            if not isinstance(properties, list):
                raise ValueError("Invalid PLY property accumulator")
            if len(parts) >= 5 and parts[1] == "list":
                properties.append(
                    {
                        "kind": "list",
                        "name": parts[4],
                        "count_type": parts[2],
                        "item_type": parts[3],
                    }
                )
            elif len(parts) >= 3:
                properties.append({"kind": "scalar", "name": parts[2], "type": parts[1]})
    if ply_format == "":
        raise ValueError("PLY header does not declare a format")
    return ply_format, elements


def _ply_type_dtype(type_name: str, endian: str = "<") -> np.dtype:
    normalized = str(type_name).strip()
    if normalized not in _PLY_NUMPY_TYPES:
        raise ValueError(f"Unsupported PLY property type: {type_name}")
    dtype_code = _PLY_NUMPY_TYPES[normalized]
    if dtype_code.endswith("1"):
        return np.dtype(dtype_code)
    return np.dtype(f"{endian}{dtype_code}")


def _ply_element(elements: list[dict[str, object]], name: str) -> dict[str, object]:
    for element in elements:
        if element.get("name") == name:
            return element
    raise ValueError(f"PLY file has no {name!r} element")


def _read_ascii_semantic_mesh(handle, elements: list[dict[str, object]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vertex_element = _ply_element(elements, "vertex")
    face_element = _ply_element(elements, "face")
    vertex_props = list(vertex_element.get("properties", []))
    face_props = list(face_element.get("properties", []))
    vertex_count = int(vertex_element["count"])
    face_count = int(face_element["count"])

    scalar_vertex_names = [str(prop["name"]) for prop in vertex_props if prop.get("kind") == "scalar"]
    try:
        x_idx = scalar_vertex_names.index("x")
        y_idx = scalar_vertex_names.index("y")
        z_idx = scalar_vertex_names.index("z")
    except ValueError as exc:
        raise ValueError("PLY vertex element must contain x/y/z scalar properties") from exc

    vertices = np.empty((vertex_count, 3), dtype=np.float32)
    for row in range(vertex_count):
        line = handle.readline().decode("ascii", errors="strict")
        parts = line.split()
        vertices[row] = (float(parts[x_idx]), float(parts[y_idx]), float(parts[z_idx]))

    vertex_indices = np.empty((face_count, 3), dtype=np.int64)
    face_object_ids = np.empty((face_count,), dtype=np.int64)
    for row in range(face_count):
        parts = handle.readline().decode("ascii", errors="strict").split()
        cursor = 0
        row_indices: list[int] | None = None
        object_id: int | None = None
        for prop in face_props:
            if prop.get("kind") == "list":
                count = int(parts[cursor])
                cursor += 1
                values = [int(value) for value in parts[cursor : cursor + count]]
                cursor += count
                if prop.get("name") == "vertex_indices":
                    row_indices = values[:3]
            else:
                value = int(parts[cursor])
                cursor += 1
                if prop.get("name") == "object_id":
                    object_id = value
        if row_indices is None or len(row_indices) < 3:
            raise ValueError("PLY face element must contain triangular vertex_indices")
        if object_id is None:
            raise ValueError("PLY face element must contain object_id")
        vertex_indices[row] = row_indices[:3]
        face_object_ids[row] = int(object_id)
    return vertices, vertex_indices, face_object_ids


def _read_binary_semantic_mesh(handle, elements: list[dict[str, object]], *, endian: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vertex_element = _ply_element(elements, "vertex")
    face_element = _ply_element(elements, "face")
    vertex_props = list(vertex_element.get("properties", []))
    face_props = list(face_element.get("properties", []))
    vertex_count = int(vertex_element["count"])
    face_count = int(face_element["count"])

    vertex_dtype_fields = []
    for prop in vertex_props:
        if prop.get("kind") != "scalar":
            raise ValueError("Binary semantic mesh reader expects scalar vertex properties")
        vertex_dtype_fields.append((str(prop["name"]), _ply_type_dtype(str(prop["type"]), endian)))
    vertex_dtype = np.dtype(vertex_dtype_fields)
    vertices_raw = np.fromfile(handle, dtype=vertex_dtype, count=vertex_count)
    if vertices_raw.shape[0] != vertex_count:
        raise ValueError("Unexpected EOF while reading PLY vertices")
    for key in ("x", "y", "z"):
        if key not in vertices_raw.dtype.names:
            raise ValueError("PLY vertex element must contain x/y/z scalar properties")
    vertices = np.column_stack(
        [
            np.asarray(vertices_raw["x"], dtype=np.float32),
            np.asarray(vertices_raw["y"], dtype=np.float32),
            np.asarray(vertices_raw["z"], dtype=np.float32),
        ]
    )

    if (
        len(face_props) == 2
        and face_props[0].get("kind") == "list"
        and face_props[0].get("name") == "vertex_indices"
        and face_props[0].get("count_type") in {"uchar", "uint8"}
        and face_props[0].get("item_type") in {"uint", "uint32", "int", "int32"}
        and face_props[1].get("kind") == "scalar"
        and face_props[1].get("name") == "object_id"
    ):
        face_start = handle.tell()
        index_dtype = _ply_type_dtype(str(face_props[0]["item_type"]), endian)
        object_id_dtype = _ply_type_dtype(str(face_props[1]["type"]), endian)
        fixed_face_dtype = np.dtype(
            [
                ("vertex_count", np.dtype("u1")),
                ("vertex_indices", index_dtype, (3,)),
                ("object_id", object_id_dtype),
            ]
        )
        faces = np.fromfile(handle, dtype=fixed_face_dtype, count=face_count)
        if faces.shape[0] != face_count:
            raise ValueError("Unexpected EOF while reading PLY faces")
        if np.all(faces["vertex_count"] == 3):
            return (
                vertices,
                np.asarray(faces["vertex_indices"], dtype=np.int64),
                np.asarray(faces["object_id"], dtype=np.int64),
            )
        handle.seek(face_start)

    vertex_indices = np.empty((face_count, 3), dtype=np.int64)
    face_object_ids = np.empty((face_count,), dtype=np.int64)
    for row in range(face_count):
        row_indices: np.ndarray | None = None
        object_id: int | None = None
        for prop in face_props:
            if prop.get("kind") == "list":
                count_dtype = _ply_type_dtype(str(prop["count_type"]), endian)
                count_arr = np.fromfile(handle, dtype=count_dtype, count=1)
                if count_arr.shape[0] != 1:
                    raise ValueError("Unexpected EOF while reading PLY face list count")
                count = int(count_arr[0])
                item_dtype = _ply_type_dtype(str(prop["item_type"]), endian)
                values = np.fromfile(handle, dtype=item_dtype, count=count)
                if values.shape[0] != count:
                    raise ValueError("Unexpected EOF while reading PLY face list values")
                if prop.get("name") == "vertex_indices":
                    row_indices = np.asarray(values[:3], dtype=np.int64)
            else:
                value_dtype = _ply_type_dtype(str(prop["type"]), endian)
                value_arr = np.fromfile(handle, dtype=value_dtype, count=1)
                if value_arr.shape[0] != 1:
                    raise ValueError("Unexpected EOF while reading PLY face scalar")
                if prop.get("name") == "object_id":
                    object_id = int(value_arr[0])
        if row_indices is None or row_indices.shape[0] < 3:
            raise ValueError("PLY face element must contain triangular vertex_indices")
        if object_id is None:
            raise ValueError("PLY face element must contain object_id")
        vertex_indices[row] = row_indices[:3]
        face_object_ids[row] = int(object_id)
    return vertices, vertex_indices, face_object_ids


def _read_semantic_mesh_ply_fallback(mesh_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with mesh_path.open("rb") as handle:
        ply_format, elements = _read_ply_header(handle)
        if ply_format == "ascii":
            return _read_ascii_semantic_mesh(handle, elements)
        if ply_format == "binary_little_endian":
            return _read_binary_semantic_mesh(handle, elements, endian="<")
        if ply_format == "binary_big_endian":
            return _read_binary_semantic_mesh(handle, elements, endian=">")
    raise ValueError(f"Unsupported PLY format for semantic eval: {ply_format}")


def _read_semantic_mesh_ply(mesh_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        from plyfile import PlyData
    except ImportError:
        return _read_semantic_mesh_ply_fallback(mesh_path)

    ply = PlyData.read(str(mesh_path), mmap=True)
    vertices_raw = ply["vertex"].data
    vertices = np.column_stack(
        [
            np.asarray(vertices_raw["x"], dtype=np.float32),
            np.asarray(vertices_raw["y"], dtype=np.float32),
            np.asarray(vertices_raw["z"], dtype=np.float32),
        ]
    )
    faces_raw = ply["face"].data
    if "object_id" not in faces_raw.dtype.names:
        raise ValueError(f"Semantic mesh has no face object_id property: {mesh_path}")
    face_object_ids = np.asarray(faces_raw["object_id"], dtype=np.int64)
    vertex_indices_raw = np.asarray(faces_raw["vertex_indices"])
    if vertex_indices_raw.dtype == object:
        vertex_indices = np.stack(vertex_indices_raw).astype(np.int64, copy=False)
    else:
        vertex_indices = vertex_indices_raw.astype(np.int64, copy=False)
    return vertices, vertex_indices, face_object_ids


def load_vmap_semantic_gt_points(
    scene_root: Path | str,
    class_to_index: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    scene_root = Path(scene_root).expanduser().resolve()
    info_path = scene_root / "habitat" / "info_semantic.json"
    mesh_path = scene_root / "habitat" / "mesh_semantic.ply"
    if not info_path.exists():
        raise FileNotFoundError(f"vmap semantic info file not found: {info_path}")
    if not mesh_path.exists():
        raise FileNotFoundError(f"vmap semantic mesh not found: {mesh_path}")

    with info_path.open("r", encoding="utf-8") as handle:
        info = json.load(handle)

    classes_by_id = {
        int(item["id"]): str(item["name"])
        for item in info.get("classes", [])
        if "id" in item and "name" in item
    }
    object_to_class_name: dict[int, str] = {}
    for object_id, class_id in enumerate(info.get("id_to_label", [])):
        class_id_int = int(class_id)
        if class_id_int in classes_by_id:
            object_to_class_name[int(object_id)] = classes_by_id[class_id_int]
    for item in info.get("objects", []):
        if "id" in item and "class_name" in item:
            object_to_class_name[int(item["id"])] = str(item["class_name"])

    if not object_to_class_name:
        raise RuntimeError(f"No object_id to class mapping found in {info_path}")

    start_t = time.perf_counter()
    vertices, vertex_indices, face_object_ids = _read_semantic_mesh_ply(mesh_path)
    if vertex_indices.ndim != 2 or vertex_indices.shape[1] < 3:
        raise ValueError(f"Expected triangular face vertex indices in {mesh_path}, got {vertex_indices.shape}")

    max_object_id = int(max(int(face_object_ids.max(initial=0)), max(object_to_class_name.keys())))
    object_to_eval_index = np.full((max_object_id + 1,), -1, dtype=np.int32)
    object_has_class_name = np.zeros((max_object_id + 1,), dtype=bool)
    mapped_object_count = 0
    for object_id, class_name in object_to_class_name.items():
        if 0 <= object_id <= max_object_id:
            object_has_class_name[object_id] = True
            if class_name in class_to_index:
                object_to_eval_index[object_id] = int(class_to_index[class_name])
                mapped_object_count += 1

    face_eval_labels = np.full(face_object_ids.shape, -1, dtype=np.int32)
    in_range = (face_object_ids >= 0) & (face_object_ids <= max_object_id)
    face_eval_labels[in_range] = object_to_eval_index[face_object_ids[in_range]]
    known_faces = np.zeros(face_object_ids.shape, dtype=bool)
    known_faces[in_range] = object_has_class_name[face_object_ids[in_range]]
    if not np.any(known_faces):
        raise RuntimeError(f"No semantic mesh faces have known object classes in {mesh_path}")

    gt_points = vertices[vertex_indices[known_faces, :3]].mean(axis=1).astype(np.float32, copy=False)
    gt_labels = face_eval_labels[known_faces].astype(np.int32, copy=False)
    load_wall_seconds = time.perf_counter() - start_t
    return gt_points, gt_labels, {
        "scene_root": str(scene_root),
        "info_path": str(info_path),
        "mesh_path": str(mesh_path),
        "point_source": "semantic_mesh_face_centroids",
        "mesh_vertex_count": int(vertices.shape[0]),
        "mesh_face_count": int(face_object_ids.shape[0]),
        "semantic_face_count": int(known_faces.sum()),
        "metric_face_count": int((gt_labels >= 0).sum()),
        "ignored_or_unqueried_face_count": int((gt_labels < 0).sum()),
        "unknown_object_face_count": int((~known_faces).sum()),
        "mapped_object_count": int(mapped_object_count),
        "load_wall_seconds": float(load_wall_seconds),
    }


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(
        numerator.astype(np.float64, copy=False),
        denominator.astype(np.float64, copy=False),
        out=np.full_like(numerator, np.nan, dtype=np.float64),
        where=denominator > 0,
    )


def _finite_mean(values: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(values)
    if not np.any(valid):
        return None
    return float(values[valid].mean())


def _finite_value(value: float) -> float | None:
    return None if not np.isfinite(value) else float(value)


def semantic_metrics_from_confusion(
    confusion: np.ndarray,
    class_names: list[str],
    metric_class_ids: np.ndarray,
    ignored_prediction_gt_counts: np.ndarray | None = None,
) -> dict[str, object]:
    confusion = np.asarray(confusion, dtype=np.int64)
    metric_class_ids = np.asarray(metric_class_ids, dtype=np.int64)
    ignored_counts = (
        np.zeros((confusion.shape[0],), dtype=np.int64)
        if ignored_prediction_gt_counts is None
        else np.asarray(ignored_prediction_gt_counts, dtype=np.int64).reshape((-1,))
    )
    if ignored_counts.shape[0] != confusion.shape[0]:
        raise ValueError("ignored_prediction_gt_counts must have one entry per GT class")
    if np.any(ignored_counts < 0):
        raise ValueError("ignored_prediction_gt_counts cannot contain negative values")
    total = int(confusion.sum() + ignored_counts.sum())
    true_positive = np.diag(confusion).astype(np.float64)
    gt_count = confusion.sum(axis=1).astype(np.float64) + ignored_counts.astype(np.float64)
    pred_count = confusion.sum(axis=0).astype(np.float64)
    union = gt_count + pred_count - true_positive
    iou = _safe_ratio(true_positive, union)
    recall = _safe_ratio(true_positive, gt_count)
    precision = _safe_ratio(true_positive, pred_count)
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.full_like(precision, np.nan, dtype=np.float64),
        where=np.isfinite(precision) & np.isfinite(recall) & ((precision + recall) > 0),
    )

    metric_iou = iou[metric_class_ids]
    metric_recall = recall[metric_class_ids]
    metric_precision = precision[metric_class_ids]
    metric_f1 = f1[metric_class_ids]
    metric_gt_count = gt_count[metric_class_ids]
    valid_iou = np.isfinite(metric_iou)
    weighted_iou = None
    if np.any(valid_iou) and float(metric_gt_count[valid_iou].sum()) > 0.0:
        weighted_iou = float(
            np.sum(metric_gt_count[valid_iou] * metric_iou[valid_iou])
            / np.sum(metric_gt_count[valid_iou])
        )

    class_metrics = []
    for idx in metric_class_ids:
        idx_int = int(idx)
        class_metrics.append(
            {
                "class_id": idx_int,
                "class_name": class_names[idx_int],
                "gt_count": int(gt_count[idx_int]),
                "pred_count": int(pred_count[idx_int]),
                "true_positive": int(true_positive[idx_int]),
                "iou": _finite_value(float(iou[idx_int])),
                "recall": _finite_value(float(recall[idx_int])),
                "precision": _finite_value(float(precision[idx_int])),
                "f1score": _finite_value(float(f1[idx_int])),
            }
        )

    mean_recall = _finite_mean(metric_recall)
    return {
        "samples": total,
        "accuracy": None if total <= 0 else float(true_positive.sum() / float(total)),
        "miou": _finite_mean(metric_iou),
        "mrecall": mean_recall,
        "macc": mean_recall,
        "mprecision": _finite_mean(metric_precision),
        "mf1score": _finite_mean(metric_f1),
        "fmiou": weighted_iou,
        "metric_class_count": int(metric_class_ids.shape[0]),
        "ignored_prediction_count": int(ignored_counts.sum()),
        "class_metrics": class_metrics,
    }


def _nearest_gt_labels(
    centers: np.ndarray,
    gt_points: np.ndarray,
    gt_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        centers_arr = np.asarray(centers, dtype=np.float32)
        gt_points_arr = np.asarray(gt_points, dtype=np.float32)
        nearest_indices = np.empty((centers_arr.shape[0],), dtype=np.int64)
        distances = np.empty((centers_arr.shape[0],), dtype=np.float32)
        chunk_size = 8192
        for start in range(0, centers_arr.shape[0], chunk_size):
            end = min(start + chunk_size, centers_arr.shape[0])
            delta = centers_arr[start:end, None, :] - gt_points_arr[None, :, :]
            dist2 = np.sum(delta * delta, axis=2)
            chunk_indices = np.argmin(dist2, axis=1).astype(np.int64, copy=False)
            nearest_indices[start:end] = chunk_indices
            distances[start:end] = np.sqrt(dist2[np.arange(end - start), chunk_indices]).astype(np.float32, copy=False)
    else:
        tree = cKDTree(gt_points)
        try:
            distances, nearest_indices = tree.query(centers, k=1, workers=-1)
        except TypeError:
            distances, nearest_indices = tree.query(centers, k=1)
        distances = np.asarray(distances, dtype=np.float32)
        nearest_indices = np.asarray(nearest_indices, dtype=np.int64)
    nearest_labels = gt_labels[nearest_indices].astype(np.int32, copy=False)
    return distances, nearest_labels


def normalize_semantic_scores(
    similarities: np.ndarray,
    *,
    prediction_class_mask: np.ndarray | None = None,
    mode: str = "none",
    center_alpha: float = 1.0,
    std_beta: float = 0.5,
) -> tuple[np.ndarray, dict[str, object]]:
    """Apply unsupervised per-scene class score normalization before argmax."""
    normalized_mode = str(mode).strip().lower().replace("-", "_")
    if normalized_mode in {"", "none", "off", "false", "0"}:
        return similarities, {"mode": "none"}
    if normalized_mode not in {"center", "zscore"}:
        raise ValueError("semantic score normalization must be one of: none, center, zscore")

    scores = np.asarray(similarities, dtype=np.float32).copy()
    class_mask = (
        np.ones((scores.shape[1],), dtype=bool)
        if prediction_class_mask is None
        else np.asarray(prediction_class_mask, dtype=bool).reshape((-1,))
    )
    if class_mask.shape[0] != scores.shape[1]:
        raise ValueError("prediction_class_mask length must match the number of semantic classes")
    active_class_ids = np.flatnonzero(class_mask)
    if active_class_ids.size == 0:
        return scores, {
            "mode": normalized_mode,
            "center_alpha": float(center_alpha),
            "std_beta": float(std_beta),
            "active_class_count": 0,
        }

    active_scores = scores[:, active_class_ids]
    finite_active = np.isfinite(active_scores)
    finite_counts = finite_active.sum(axis=0).astype(np.int64, copy=False)
    nonfinite_score_count = int(active_scores.size - int(finite_active.sum()))
    finite_sums = np.where(finite_active, active_scores, 0.0).sum(axis=0, dtype=np.float64)
    class_mean = np.zeros((active_class_ids.size,), dtype=np.float32)
    valid_mean = finite_counts > 0
    class_mean[valid_mean] = (finite_sums[valid_mean] / finite_counts[valid_mean]).astype(np.float32, copy=False)
    scores[:, active_class_ids] = active_scores - float(center_alpha) * class_mean[None, :]

    class_std = None
    if normalized_mode == "zscore":
        centered_for_std = np.where(finite_active, active_scores - class_mean[None, :], 0.0)
        variance = np.zeros((active_class_ids.size,), dtype=np.float64)
        variance[valid_mean] = np.sum(centered_for_std[:, valid_mean] ** 2, axis=0, dtype=np.float64) / finite_counts[valid_mean]
        class_std = np.sqrt(variance).astype(np.float32, copy=False)
        class_std = np.clip(class_std, 1e-6, None)
        scores[:, active_class_ids] /= class_std[None, :] ** float(std_beta)

    scores[:, ~class_mask] = -np.inf
    scores[~np.isfinite(scores)] = -np.inf
    stats: dict[str, object] = {
        "mode": normalized_mode,
        "center_alpha": float(center_alpha),
        "std_beta": float(std_beta) if normalized_mode == "zscore" else 0.0,
        "active_class_count": int(active_class_ids.size),
        "nonfinite_score_count": nonfinite_score_count,
        "all_nonfinite_class_count": int(np.count_nonzero(finite_counts == 0)),
        "class_mean_min": float(np.min(class_mean)) if class_mean.size else None,
        "class_mean_max": float(np.max(class_mean)) if class_mean.size else None,
    }
    if class_std is not None and class_std.size:
        stats["class_std_min"] = float(np.min(class_std))
        stats["class_std_max"] = float(np.max(class_std))
    return scores, stats


def apply_rayfront_official_score_filter(
    similarities: np.ndarray,
    *,
    temperature: float = 100.0,
    prompt_denoising_threshold: float = 0.5,
    prediction_threshold: float = 0.1,
    chunk_size: int = 10000,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Reproduce RayFront's semantic softmax, prompt denoising, and rejection."""
    scores = np.asarray(similarities, dtype=np.float32)
    if scores.ndim != 2:
        raise ValueError("similarities must be a two-dimensional point-by-class array")
    if scores.shape[1] == 0:
        raise ValueError("similarities must contain at least one semantic class")
    temperature = float(temperature)
    prompt_threshold = float(prompt_denoising_threshold)
    prediction_threshold = float(prediction_threshold)
    chunk_size = int(chunk_size)
    if temperature <= 0.0:
        raise ValueError("RayFront softmax temperature must be positive")
    if not 0.0 <= prompt_threshold <= 1.0:
        raise ValueError("RayFront prompt denoising threshold must be in [0, 1]")
    if not 0.0 <= prediction_threshold <= 1.0:
        raise ValueError("RayFront prediction threshold must be in [0, 1]")
    if chunk_size <= 0:
        raise ValueError("RayFront prediction chunk size must be positive")

    pred_labels = np.full((scores.shape[0],), -1, dtype=np.int32)
    pred_scores = np.zeros((scores.shape[0],), dtype=np.float32)
    low_confidence_class_events = 0
    chunks = 0
    for start in range(0, scores.shape[0], chunk_size):
        end = min(start + chunk_size, scores.shape[0])
        logits = temperature * scores[start:end]
        row_max = np.max(logits, axis=1, keepdims=True)
        finite_row = np.isfinite(row_max[:, 0])
        probabilities = np.zeros_like(logits, dtype=np.float32)
        if np.any(finite_row):
            shifted = logits[finite_row] - row_max[finite_row]
            exponentials = np.exp(shifted).astype(np.float32, copy=False)
            denominator = exponentials.sum(axis=1, keepdims=True)
            probabilities[finite_row] = exponentials / np.clip(denominator, 1e-30, None)

        class_max = probabilities.max(axis=0)
        low_confidence_classes = class_max < prompt_threshold
        low_confidence_class_events += int(low_confidence_classes.sum())
        filtered_probabilities = probabilities.copy()
        filtered_probabilities[:, low_confidence_classes] = -np.inf
        chunk_labels = np.argmax(filtered_probabilities, axis=1).astype(np.int32, copy=False)
        chunk_scores = np.max(filtered_probabilities, axis=1).astype(np.float32, copy=False)
        accepted = np.isfinite(chunk_scores) & (chunk_scores >= prediction_threshold)
        pred_labels[start:end][accepted] = chunk_labels[accepted]
        pred_scores[start:end] = np.where(np.isfinite(chunk_scores), chunk_scores, 0.0)
        chunks += 1

    ignored_count = int(np.count_nonzero(pred_labels < 0))
    return pred_labels, pred_scores, {
        "mode": "rayfront_official",
        "softmax_temperature": temperature,
        "prompt_denoising_threshold": prompt_threshold,
        "prediction_threshold": prediction_threshold,
        "chunk_size": chunk_size,
        "chunk_count": int(chunks),
        "low_confidence_class_events": int(low_confidence_class_events),
        "ignored_prediction_count": ignored_count,
        "ignored_prediction_fraction": float(ignored_count) / float(max(1, scores.shape[0])),
    }


def smooth_semantic_predictions(
    *,
    centers: np.ndarray,
    pred_labels: np.ndarray,
    pred_scores: np.ndarray,
    num_classes: int,
    k: int = 1,
    radius: float = 0.0,
) -> tuple[np.ndarray, dict[str, object]]:
    if int(k) <= 1:
        return pred_labels, {
            "enabled": False,
            "k": int(k),
            "radius": None if float(radius) <= 0.0 else float(radius),
        }

    try:
        from scipy.spatial import cKDTree
    except ImportError as exc:
        raise ImportError("Semantic spatial smoothing requires scipy.") from exc

    centers = np.asarray(centers, dtype=np.float32).reshape((-1, 3))
    pred_labels = np.asarray(pred_labels, dtype=np.int32).reshape((-1,))
    pred_scores = np.asarray(pred_scores, dtype=np.float32).reshape((-1,))
    if centers.shape[0] != pred_labels.shape[0] or pred_scores.shape[0] != pred_labels.shape[0]:
        raise ValueError("centers, pred_labels, and pred_scores must have matching row counts")

    query_k = min(max(2, int(k)), int(centers.shape[0]))
    if centers.shape[0] == 0:
        return pred_labels, {
            "enabled": True,
            "k": int(query_k),
            "radius": None if float(radius) <= 0.0 else float(radius),
            "changed_voxel_count": 0,
        }

    tree = cKDTree(centers)
    query_kwargs: dict[str, object] = {"k": query_k}
    max_radius = float(radius)
    if max_radius > 0.0:
        query_kwargs["distance_upper_bound"] = max_radius
    try:
        _, neighbor_indices = tree.query(centers, workers=-1, **query_kwargs)
    except TypeError:
        _, neighbor_indices = tree.query(centers, **query_kwargs)
    neighbor_indices = np.asarray(neighbor_indices)
    if neighbor_indices.ndim == 1:
        neighbor_indices = neighbor_indices[:, None]

    smoothed = pred_labels.copy()
    changed = 0
    valid_limit = int(centers.shape[0])
    class_count = max(1, int(num_classes))
    for row, neighbors in enumerate(neighbor_indices):
        valid_neighbors = neighbors[neighbors < valid_limit]
        if valid_neighbors.size <= 1:
            continue
        labels = pred_labels[valid_neighbors]
        local_scores = pred_scores[valid_neighbors]
        weights = np.maximum(local_scores - np.min(local_scores) + 1e-3, 1e-3)
        votes = np.bincount(labels, weights=weights, minlength=class_count)
        label = int(np.argmax(votes))
        if label != int(smoothed[row]):
            changed += 1
            smoothed[row] = label

    return smoothed, {
        "enabled": True,
        "k": int(query_k),
        "radius": None if max_radius <= 0.0 else max_radius,
        "changed_voxel_count": int(changed),
        "changed_voxel_fraction": float(changed) / float(max(1, pred_labels.shape[0])),
    }


def evaluate_semantic_arrays(
    *,
    centers: np.ndarray,
    feature_means: np.ndarray,
    gt_points: np.ndarray,
    gt_labels: np.ndarray,
    class_names: list[str],
    class_features: np.ndarray,
    max_association_distance: float = 0.0,
    gt_class_only: bool = True,
    restrict_predictions_to_gt_classes: bool = False,
    score_normalization: str = "zscore",
    score_center_alpha: float = 1.0,
    score_std_beta: float = 0.5,
    spatial_smoothing_k: int = 1,
    spatial_smoothing_radius: float = 0.0,
    rayfront_official_score_filter: bool = False,
    rayfront_softmax_temperature: float = 100.0,
    rayfront_prompt_denoising_threshold: float = 0.5,
    rayfront_prediction_threshold: float = 0.1,
    rayfront_prediction_chunk_size: int = 10000,
) -> dict[str, object]:
    centers = np.asarray(centers, dtype=np.float32).reshape((-1, 3))
    feature_means = np.asarray(feature_means, dtype=np.float32)
    if feature_means.ndim != 2:
        feature_means = feature_means.reshape((feature_means.shape[0], -1))
    gt_points = np.asarray(gt_points, dtype=np.float32).reshape((-1, 3))
    gt_labels = np.asarray(gt_labels, dtype=np.int32).reshape((-1,))
    class_features = np.asarray(class_features, dtype=np.float32)
    if class_features.ndim != 2:
        class_features = class_features.reshape((len(class_names), -1))
    if centers.shape[0] != feature_means.shape[0]:
        raise ValueError("centers and feature_means must have the same number of rows")
    if gt_points.shape[0] != gt_labels.shape[0]:
        raise ValueError("gt_points and gt_labels must have the same number of rows")
    if len(class_names) != class_features.shape[0]:
        raise ValueError("class_names and class_features must have the same number of rows")
    if int(feature_means.shape[1]) != int(class_features.shape[1]):
        raise ValueError(
            "Semantic query embedding dim does not match map feature dim: "
            f"queries={class_features.shape[1]}, map={feature_means.shape[1]}"
        )

    class_features = class_features / np.clip(
        np.linalg.norm(class_features, axis=1, keepdims=True),
        1e-12,
        None,
    )
    normalized_features = feature_means / np.clip(
        np.linalg.norm(feature_means, axis=1, keepdims=True),
        1e-12,
        None,
    )
    gt_present_class_ids = np.unique(gt_labels[gt_labels >= 0]).astype(np.int64, copy=False)
    prediction_class_mask = np.ones((len(class_names),), dtype=bool)
    if restrict_predictions_to_gt_classes and gt_class_only:
        prediction_class_mask[:] = False
        prediction_class_mask[gt_present_class_ids] = True
    pred_labels = np.empty((normalized_features.shape[0],), dtype=np.int32)
    pred_scores = np.empty((normalized_features.shape[0],), dtype=np.float32)
    classify_start_t = time.perf_counter()
    all_similarities = np.empty((normalized_features.shape[0], class_features.shape[0]), dtype=np.float32)
    chunk_size = 65536
    for start in range(0, normalized_features.shape[0], chunk_size):
        end = min(start + chunk_size, normalized_features.shape[0])
        similarities = normalized_features[start:end] @ class_features.T
        if not bool(prediction_class_mask.all()):
            similarities[:, ~prediction_class_mask] = -np.inf
        all_similarities[start:end] = similarities.astype(np.float32, copy=False)
    all_similarities, score_normalization_stats = normalize_semantic_scores(
        all_similarities,
        prediction_class_mask=prediction_class_mask,
        mode=score_normalization,
        center_alpha=score_center_alpha,
        std_beta=score_std_beta,
    )
    if rayfront_official_score_filter:
        if int(spatial_smoothing_k) > 1:
            raise ValueError("RayFront official score filtering cannot be combined with spatial smoothing")
        pred_labels[:], pred_scores[:], score_filter_stats = apply_rayfront_official_score_filter(
            all_similarities,
            temperature=rayfront_softmax_temperature,
            prompt_denoising_threshold=rayfront_prompt_denoising_threshold,
            prediction_threshold=rayfront_prediction_threshold,
            chunk_size=rayfront_prediction_chunk_size,
        )
    else:
        pred_labels[:] = np.argmax(all_similarities, axis=1).astype(np.int32, copy=False)
        pred_scores[:] = np.max(all_similarities, axis=1).astype(np.float32, copy=False)
        score_filter_stats = {"mode": "none", "ignored_prediction_count": 0}
    pred_labels, spatial_smoothing_stats = smooth_semantic_predictions(
        centers=centers,
        pred_labels=pred_labels,
        pred_scores=pred_scores,
        num_classes=len(class_names),
        k=spatial_smoothing_k,
        radius=spatial_smoothing_radius,
    )
    classify_wall_seconds = time.perf_counter() - classify_start_t

    associate_start_t = time.perf_counter()
    distances, nearest_gt_labels = _nearest_gt_labels(centers, gt_points, gt_labels)
    association_wall_seconds = time.perf_counter() - associate_start_t

    keep_mask = nearest_gt_labels >= 0
    keep_mask &= np.isfinite(pred_scores)
    max_distance = float(max_association_distance)
    if max_distance > 0.0:
        keep_mask &= distances <= max_distance
    kept_pred = pred_labels[keep_mask]
    kept_gt = nearest_gt_labels[keep_mask]

    num_classes = len(class_names)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    valid_prediction = kept_pred >= 0
    if np.any(valid_prediction):
        np.add.at(
            confusion,
            (
                kept_gt[valid_prediction].astype(np.int64),
                kept_pred[valid_prediction].astype(np.int64),
            ),
            1,
        )
    ignored_prediction_gt_counts = np.bincount(
        kept_gt[~valid_prediction].astype(np.int64),
        minlength=num_classes,
    ).astype(np.int64, copy=False)

    if gt_class_only:
        metric_class_ids = gt_present_class_ids
    else:
        metric_class_ids = np.arange(num_classes, dtype=np.int64)
    metrics = semantic_metrics_from_confusion(
        confusion,
        class_names,
        metric_class_ids,
        ignored_prediction_gt_counts=ignored_prediction_gt_counts,
    )
    percent_metrics = {
        f"{key}_percent": None if value is None else float(value) * 100.0
        for key, value in metrics.items()
        if key in {"accuracy", "miou", "mrecall", "macc", "mprecision", "mf1score", "fmiou"}
    }

    return {
        "pred_labels": pred_labels,
        "pred_scores": pred_scores,
        "nearest_gt_labels": nearest_gt_labels,
        "nearest_gt_distance": distances.astype(np.float32, copy=False),
        "keep_mask": keep_mask,
        "prediction_class_mask": prediction_class_mask.astype(bool, copy=False),
        "prediction_class_ids": np.flatnonzero(prediction_class_mask).astype(np.int32, copy=False),
        "restrict_predictions_to_gt_classes": bool(restrict_predictions_to_gt_classes and gt_class_only),
        "confusion_matrix": confusion,
        "metrics": {
            **metrics,
            **percent_metrics,
        },
        "score_normalization": score_normalization_stats,
        "score_filter": score_filter_stats,
        "ignored_prediction_gt_counts": ignored_prediction_gt_counts,
        "spatial_smoothing": spatial_smoothing_stats,
        "timings_s": {
            "classify": float(classify_wall_seconds),
            "associate": float(association_wall_seconds),
        },
    }


def evaluate_semantic_arrays_streaming(
    *,
    centers: np.ndarray,
    feature_chunks_fn,
    feature_dim: int,
    feature_count: int,
    gt_points: np.ndarray,
    gt_labels: np.ndarray,
    class_names: list[str],
    class_features: np.ndarray,
    max_association_distance: float = 0.0,
    gt_class_only: bool = True,
    restrict_predictions_to_gt_classes: bool = False,
    score_normalization: str = "zscore",
    score_center_alpha: float = 1.0,
    score_std_beta: float = 0.5,
    spatial_smoothing_k: int = 1,
    spatial_smoothing_radius: float = 0.0,
) -> dict[str, object]:
    centers = np.asarray(centers, dtype=np.float32).reshape((-1, 3))
    gt_points = np.asarray(gt_points, dtype=np.float32).reshape((-1, 3))
    gt_labels = np.asarray(gt_labels, dtype=np.int32).reshape((-1,))
    class_features = np.asarray(class_features, dtype=np.float32)
    if class_features.ndim != 2:
        class_features = class_features.reshape((len(class_names), -1))
    feature_dim = int(feature_dim)
    feature_count = int(feature_count)
    if centers.shape[0] != feature_count:
        raise ValueError("centers and streamed features must have the same number of rows")
    if gt_points.shape[0] != gt_labels.shape[0]:
        raise ValueError("gt_points and gt_labels must have the same number of rows")
    if len(class_names) != class_features.shape[0]:
        raise ValueError("class_names and class_features must have the same number of rows")
    if feature_dim != int(class_features.shape[1]):
        raise ValueError(
            "Semantic query embedding dim does not match map feature dim: "
            f"queries={class_features.shape[1]}, map={feature_dim}"
        )

    class_features = class_features / np.clip(
        np.linalg.norm(class_features, axis=1, keepdims=True),
        1e-12,
        None,
    )
    gt_present_class_ids = np.unique(gt_labels[gt_labels >= 0]).astype(np.int64, copy=False)
    prediction_class_mask = np.ones((len(class_names),), dtype=bool)
    if restrict_predictions_to_gt_classes and gt_class_only:
        prediction_class_mask[:] = False
        prediction_class_mask[gt_present_class_ids] = True
    active_class_ids = np.flatnonzero(prediction_class_mask).astype(np.int64, copy=False)

    normalized_mode = str(score_normalization).strip().lower().replace("-", "_")
    if normalized_mode in {"", "none", "off", "false", "0"}:
        normalized_mode = "none"
    if normalized_mode not in {"none", "center", "zscore"}:
        raise ValueError("semantic score normalization must be one of: none, center, zscore")

    classify_start_t = time.perf_counter()
    score_normalization_stats: dict[str, object]
    if normalized_mode == "none":
        class_mean = np.zeros((active_class_ids.size,), dtype=np.float32)
        class_std = np.ones((active_class_ids.size,), dtype=np.float32)
        score_normalization_stats = {"mode": "none"}
    elif active_class_ids.size == 0:
        class_mean = np.zeros((0,), dtype=np.float32)
        class_std = np.ones((0,), dtype=np.float32)
        score_normalization_stats = {
            "mode": normalized_mode,
            "center_alpha": float(score_center_alpha),
            "std_beta": float(score_std_beta),
            "active_class_count": 0,
        }
    else:
        finite_counts = np.zeros((active_class_ids.size,), dtype=np.int64)
        finite_sums = np.zeros((active_class_ids.size,), dtype=np.float64)
        finite_sumsq = np.zeros((active_class_ids.size,), dtype=np.float64)
        nonfinite_score_count = 0
        rows_seen = 0
        active_features = class_features[active_class_ids]
        for chunk in feature_chunks_fn():
            features = np.asarray(chunk, dtype=np.float32)
            if features.ndim != 2:
                features = features.reshape((features.shape[0], -1))
            if features.shape[1] != feature_dim:
                raise ValueError(f"Streamed feature chunk dim mismatch: got {features.shape[1]}, expected {feature_dim}")
            rows_seen += int(features.shape[0])
            normalized_features = features / np.clip(
                np.linalg.norm(features, axis=1, keepdims=True),
                1e-12,
                None,
            )
            active_scores = normalized_features @ active_features.T
            finite_active = np.isfinite(active_scores)
            finite_counts += finite_active.sum(axis=0).astype(np.int64, copy=False)
            nonfinite_score_count += int(active_scores.size - int(finite_active.sum()))
            finite_scores = np.where(finite_active, active_scores, 0.0)
            finite_sums += finite_scores.sum(axis=0, dtype=np.float64)
            finite_sumsq += (finite_scores * finite_scores).sum(axis=0, dtype=np.float64)
        if rows_seen != feature_count:
            raise ValueError(f"Streamed feature count mismatch: got {rows_seen}, expected {feature_count}")

        class_mean = np.zeros((active_class_ids.size,), dtype=np.float32)
        valid_mean = finite_counts > 0
        class_mean[valid_mean] = (finite_sums[valid_mean] / finite_counts[valid_mean]).astype(np.float32, copy=False)
        class_std = np.ones((active_class_ids.size,), dtype=np.float32)
        if normalized_mode == "zscore":
            variance = np.zeros((active_class_ids.size,), dtype=np.float64)
            variance[valid_mean] = (
                finite_sumsq[valid_mean] / finite_counts[valid_mean]
            ) - (class_mean[valid_mean].astype(np.float64) ** 2)
            variance = np.maximum(variance, 0.0)
            class_std = np.sqrt(variance).astype(np.float32, copy=False)
            class_std = np.clip(class_std, 1e-6, None)
        score_normalization_stats = {
            "mode": normalized_mode,
            "center_alpha": float(score_center_alpha),
            "std_beta": float(score_std_beta) if normalized_mode == "zscore" else 0.0,
            "active_class_count": int(active_class_ids.size),
            "nonfinite_score_count": int(nonfinite_score_count),
            "all_nonfinite_class_count": int(np.count_nonzero(finite_counts == 0)),
            "class_mean_min": float(np.min(class_mean)) if class_mean.size else None,
            "class_mean_max": float(np.max(class_mean)) if class_mean.size else None,
        }
        if normalized_mode == "zscore" and class_std.size:
            score_normalization_stats["class_std_min"] = float(np.min(class_std))
            score_normalization_stats["class_std_max"] = float(np.max(class_std))

    pred_labels = np.empty((feature_count,), dtype=np.int32)
    pred_scores = np.empty((feature_count,), dtype=np.float32)
    rows_seen = 0
    for chunk in feature_chunks_fn():
        features = np.asarray(chunk, dtype=np.float32)
        if features.ndim != 2:
            features = features.reshape((features.shape[0], -1))
        if features.shape[1] != feature_dim:
            raise ValueError(f"Streamed feature chunk dim mismatch: got {features.shape[1]}, expected {feature_dim}")
        start = rows_seen
        end = start + int(features.shape[0])
        rows_seen = end
        normalized_features = features / np.clip(
            np.linalg.norm(features, axis=1, keepdims=True),
            1e-12,
            None,
        )
        similarities = normalized_features @ class_features.T
        if active_class_ids.size > 0 and normalized_mode != "none":
            similarities[:, active_class_ids] -= float(score_center_alpha) * class_mean[None, :]
            if normalized_mode == "zscore":
                similarities[:, active_class_ids] /= class_std[None, :] ** float(score_std_beta)
        if not bool(prediction_class_mask.all()):
            similarities[:, ~prediction_class_mask] = -np.inf
        similarities[~np.isfinite(similarities)] = -np.inf
        pred_labels[start:end] = np.argmax(similarities, axis=1).astype(np.int32, copy=False)
        pred_scores[start:end] = np.max(similarities, axis=1).astype(np.float32, copy=False)
    if rows_seen != feature_count:
        raise ValueError(f"Streamed feature count mismatch: got {rows_seen}, expected {feature_count}")

    pred_labels, spatial_smoothing_stats = smooth_semantic_predictions(
        centers=centers,
        pred_labels=pred_labels,
        pred_scores=pred_scores,
        num_classes=len(class_names),
        k=spatial_smoothing_k,
        radius=spatial_smoothing_radius,
    )
    classify_wall_seconds = time.perf_counter() - classify_start_t

    associate_start_t = time.perf_counter()
    distances, nearest_gt_labels = _nearest_gt_labels(centers, gt_points, gt_labels)
    association_wall_seconds = time.perf_counter() - associate_start_t

    keep_mask = nearest_gt_labels >= 0
    keep_mask &= np.isfinite(pred_scores)
    max_distance = float(max_association_distance)
    if max_distance > 0.0:
        keep_mask &= distances <= max_distance
    kept_pred = pred_labels[keep_mask]
    kept_gt = nearest_gt_labels[keep_mask]

    num_classes = len(class_names)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    if kept_gt.size > 0:
        np.add.at(confusion, (kept_gt.astype(np.int64), kept_pred.astype(np.int64)), 1)

    if gt_class_only:
        metric_class_ids = gt_present_class_ids
    else:
        metric_class_ids = np.arange(num_classes, dtype=np.int64)
    metrics = semantic_metrics_from_confusion(confusion, class_names, metric_class_ids)
    percent_metrics = {
        f"{key}_percent": None if value is None else float(value) * 100.0
        for key, value in metrics.items()
        if key in {"accuracy", "miou", "mrecall", "macc", "mprecision", "mf1score", "fmiou"}
    }

    return {
        "pred_labels": pred_labels,
        "pred_scores": pred_scores,
        "nearest_gt_labels": nearest_gt_labels,
        "nearest_gt_distance": distances.astype(np.float32, copy=False),
        "keep_mask": keep_mask,
        "prediction_class_mask": prediction_class_mask.astype(bool, copy=False),
        "prediction_class_ids": active_class_ids.astype(np.int32, copy=False),
        "restrict_predictions_to_gt_classes": bool(restrict_predictions_to_gt_classes and gt_class_only),
        "confusion_matrix": confusion,
        "metrics": {
            **metrics,
            **percent_metrics,
        },
        "score_normalization": score_normalization_stats,
        "spatial_smoothing": spatial_smoothing_stats,
        "timings_s": {
            "classify": float(classify_wall_seconds),
            "associate": float(association_wall_seconds),
        },
    }


def compact_semantic_result(result: dict[str, object]) -> dict[str, object]:
    compact_metrics = dict(result.get("metrics", {})) if isinstance(result.get("metrics"), dict) else {}
    compact_metrics.pop("class_metrics", None)
    compact_result = {
        **result,
        "metrics": compact_metrics,
        "class_metrics_path": result.get("semantic_eval_path"),
        "confusion_matrix_path": result.get("semantic_eval_path"),
    }
    confusion = result.get("confusion_matrix")
    if isinstance(confusion, np.ndarray):
        compact_result["confusion_matrix_shape"] = list(confusion.shape)
    elif isinstance(confusion, list):
        compact_result["confusion_matrix_shape"] = [len(confusion), len(confusion[0]) if confusion else 0]
    compact_result.pop("confusion_matrix", None)
    return _jsonify(compact_result)


def evaluate_replica_semantics(
    *,
    map_path: Path | str,
    output_dir: Path | str | None = None,
    dataset_root: Path | str | None = None,
    vmap_root: Path | str = Path("data/vmap"),
    official_gt_root: Path | str = DEFAULT_REPLICA_OFFICIAL_GT_ROOT,
    semantic_gt_source: str = DEFAULT_REPLICA_SEMANTIC_GT_SOURCE,
    semantic_scene: str | None = None,
    query_path: Path | str = DEFAULT_REPLICA_SEMANTIC_QUERY_PATH,
    feature_array: str = "decoded_feature_means",
    exclude_classes: str | Sequence[str] | None = DEFAULT_REPLICA_SEMANTIC_EXCLUDE_CLASSES,
    max_association_distance: float = 0.0,
    gt_class_only: bool = True,
    export_predictions: bool = False,
    score_normalization: str = "zscore",
    score_center_alpha: float = 1.0,
    score_std_beta: float = 0.5,
    spatial_smoothing_k: int = 1,
    spatial_smoothing_radius: float = 0.0,
    rayfront_official_score_filter: bool = False,
    rayfront_softmax_temperature: float = 100.0,
    rayfront_prompt_denoising_threshold: float = 0.5,
    rayfront_prediction_threshold: float = 0.1,
    rayfront_prediction_chunk_size: int = 10000,
) -> dict[str, object]:
    start_t = time.perf_counter()
    map_path = Path(map_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve() if output_dir is not None else map_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    semantic_path = output_dir / "semantic_eval_results.json"

    with np.load(map_path, allow_pickle=True) as payload:
        if "centers" in payload:
            centers = np.asarray(payload["centers"], dtype=np.float32).reshape((-1, 3))
            geometry_source = "centers"
        elif "points" in payload:
            centers = np.asarray(payload["points"], dtype=np.float32).reshape((-1, 3))
            geometry_source = "points"
        else:
            raise KeyError(f"{map_path} does not contain centers or points for Replica semantic eval")
        metadata = parse_feature_metadata(payload)
        selected_feature_array, feature_means, feature_semantics = resolve_feature_array(
            payload,
            metadata,
            feature_array,
        )

    if centers.shape[0] == 0 or feature_means.shape[0] == 0:
        result = {
            "enabled": True,
            "status": "skipped",
            "reason": "empty_feature_map",
            "map_path": str(map_path),
            "geometry_source": geometry_source,
            "feature_source": selected_feature_array,
            "feature_semantics": feature_semantics,
            "semantic_eval_path": str(semantic_path),
            "timings_s": {"total": float(time.perf_counter() - start_t)},
        }
        semantic_path.write_text(json.dumps(_jsonify(result), indent=2), encoding="utf-8")
        return compact_semantic_result(result)

    query_embeddings = load_text_query_embeddings(query_path)
    query_dim = next(iter(query_embeddings.values())).shape[0]
    if int(feature_means.shape[1]) != int(query_dim):
        raise ValueError(
            "Semantic query embedding dim does not match map feature dim: "
            f"queries={query_dim}, map={feature_means.shape[1]}"
        )

    excluded = set(split_class_csv(exclude_classes))
    normalized_gt_source = str(semantic_gt_source).strip().lower()
    if normalized_gt_source in {"official", "official_gt", "findanything", "paper"}:
        normalized_gt_source = "official"
    elif normalized_gt_source in {"vmap", "habitat"}:
        normalized_gt_source = "vmap"
    else:
        raise ValueError("semantic_gt_source must be 'official' or 'vmap'")

    if normalized_gt_source == "official":
        semantic_scene_name = infer_replica_scene_id(dataset_root, semantic_scene)
        class_names, class_features, class_to_index, class_bank_stats = build_official_replica_class_bank(
            query_embeddings,
            exclude_classes=exclude_classes,
        )
        resolved_official_gt_root = resolve_existing_path(official_gt_root)
        gt_points, gt_labels, gt_stats = load_official_replica_semantic_gt_points(
            resolved_official_gt_root,
            semantic_scene_name,
            class_to_index,
        )
        scene_root = resolved_official_gt_root / replica_scene_dir_name(semantic_scene_name)
        resolved_vmap_root = None
        info_path = None
    else:
        semantic_scene_name = infer_vmap_scene_name(dataset_root, semantic_scene)
        resolved_vmap_root = resolve_existing_path(vmap_root)
        scene_root = resolved_vmap_root / semantic_scene_name
        if not scene_root.exists():
            raise FileNotFoundError(f"vmap semantic scene root not found: {scene_root}")
        info_path = scene_root / "habitat" / "info_semantic.json"
        with info_path.open("r", encoding="utf-8") as handle:
            info = json.load(handle)
        info_class_names = [
            str(item["name"])
            for item in sorted(info.get("classes", []), key=lambda item: int(item.get("id", 0)))
            if "name" in item
        ]
        class_names = [
            name
            for name in info_class_names
            if name in query_embeddings and name not in excluded
        ]
        if not class_names:
            raise RuntimeError(f"No semantic classes remain after query/exclude filtering for scene {semantic_scene_name}")
        class_to_index = {name: idx for idx, name in enumerate(class_names)}
        class_features = np.stack([query_embeddings[name] for name in class_names]).astype(np.float32, copy=False)
        class_bank_stats = {
            "class_source": "vmap habitat info_semantic.json",
            "excluded_classes": sorted(excluded),
            "queried_class_count": int(len(class_names)),
        }
        gt_points, gt_labels, gt_stats = load_vmap_semantic_gt_points(scene_root, class_to_index)

    eval_arrays = evaluate_semantic_arrays(
        centers=centers,
        feature_means=feature_means,
        gt_points=gt_points,
        gt_labels=gt_labels,
        class_names=class_names,
        class_features=class_features,
        max_association_distance=max_association_distance,
        gt_class_only=gt_class_only,
        restrict_predictions_to_gt_classes=normalized_gt_source == "official",
        score_normalization=score_normalization,
        score_center_alpha=score_center_alpha,
        score_std_beta=score_std_beta,
        spatial_smoothing_k=spatial_smoothing_k,
        spatial_smoothing_radius=spatial_smoothing_radius,
        rayfront_official_score_filter=rayfront_official_score_filter,
        rayfront_softmax_temperature=rayfront_softmax_temperature,
        rayfront_prompt_denoising_threshold=rayfront_prompt_denoising_threshold,
        rayfront_prediction_threshold=rayfront_prediction_threshold,
        rayfront_prediction_chunk_size=rayfront_prediction_chunk_size,
    )
    max_distance = float(max_association_distance)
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
            nearest_gt_class=np.asarray(eval_arrays["nearest_gt_labels"], dtype=np.int32),
            nearest_gt_distance=distances,
            keep_mask=keep_mask,
            class_names=np.asarray(class_names),
        )

    timings = dict(eval_arrays["timings_s"])
    timings["total"] = float(time.perf_counter() - start_t)
    result = {
        "enabled": True,
        "status": "ok" if int(metrics["samples"]) > 0 else "no_valid_samples",
        "evaluator": "replica_semantic_official_gt" if normalized_gt_source == "official" else "replica_semantic_vmap",
        "eval_protocol": (
            "FindAnything official Replica semantic GT H5 + text query embeddings"
            if normalized_gt_source == "official"
            else "vmap habitat semantic mesh + text query embeddings"
        ),
        "map_path": str(map_path),
        "scene": semantic_scene_name,
        "semantic_gt_source": normalized_gt_source,
        "official_gt_root": None if normalized_gt_source != "official" else str(resolve_existing_path(official_gt_root)),
        "vmap_root": None if resolved_vmap_root is None else str(resolved_vmap_root),
        "scene_root": str(scene_root),
        "semantic_info_path": None if info_path is None else str(info_path),
        "query_path": str(resolve_existing_path(query_path)),
        "geometry_source": geometry_source,
        "feature_source": selected_feature_array,
        "feature_semantics": feature_semantics,
        "class_names": class_names,
        "excluded_classes": sorted(excluded),
        "class_bank": class_bank_stats,
        "gt_class_only": bool(gt_class_only),
        "max_association_distance": None if max_distance <= 0.0 else max_distance,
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
        "score_filter": eval_arrays["score_filter"],
        "spatial_smoothing": eval_arrays["spatial_smoothing"],
        "metrics": metrics,
        "confusion_matrix": eval_arrays["confusion_matrix"],
        "prediction_path": None if prediction_path is None else str(prediction_path),
        "timings_s": timings,
        "semantic_eval_path": str(semantic_path),
    }
    semantic_path.write_text(json.dumps(_jsonify(result), indent=2), encoding="utf-8")
    return compact_semantic_result(result)
