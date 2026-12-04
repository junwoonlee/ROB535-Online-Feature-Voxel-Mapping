from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fvmap.evaluation.replica_semantic import (
    _read_semantic_mesh_ply_fallback,
    evaluate_replica_semantics,
    semantic_metrics_from_confusion,
)


class ReplicaSemanticEvalTest(unittest.TestCase):
    def test_metrics_from_confusion_matches_findanything_protocol(self) -> None:
        confusion = np.asarray(
            [
                [1, 0],
                [1, 1],
            ],
            dtype=np.int64,
        )

        metrics = semantic_metrics_from_confusion(
            confusion,
            ["chair", "table"],
            np.asarray([0, 1], dtype=np.int64),
        )

        self.assertEqual(metrics["samples"], 3)
        self.assertAlmostEqual(float(metrics["accuracy"]), 2.0 / 3.0, places=6)
        self.assertAlmostEqual(float(metrics["miou"]), 0.5, places=6)
        self.assertAlmostEqual(float(metrics["fmiou"]), 0.5, places=6)
        self.assertEqual(metrics["metric_class_count"], 2)
        self.assertEqual(len(metrics["class_metrics"]), 2)

    def test_evaluate_replica_semantics_writes_findanything_style_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_root = root / "Replica" / "room0"
            scene_root = root / "vmap" / "room_0" / "habitat"
            query_dir = root / "queries"
            output_dir = root / "out"
            dataset_root.mkdir(parents=True)
            scene_root.mkdir(parents=True)
            query_dir.mkdir()

            (query_dir / "chair.txt").write_text("1.0,0.0\n", encoding="utf-8")
            (query_dir / "table.txt").write_text("0.0,1.0\n", encoding="utf-8")
            (query_dir / "floor.txt").write_text("0.0,-1.0\n", encoding="utf-8")
            (scene_root / "info_semantic.json").write_text(
                json.dumps(
                    {
                        "classes": [
                            {"id": 0, "name": "chair"},
                            {"id": 1, "name": "table"},
                            {"id": 2, "name": "floor"},
                        ],
                        "id_to_label": [0, 1, 2],
                    }
                ),
                encoding="utf-8",
            )
            (scene_root / "mesh_semantic.ply").write_text(
                "\n".join(
                    [
                        "ply",
                        "format ascii 1.0",
                        "element vertex 6",
                        "property float x",
                        "property float y",
                        "property float z",
                        "element face 2",
                        "property list uchar int vertex_indices",
                        "property int object_id",
                        "end_header",
                        "0 0 0",
                        "1 0 0",
                        "0 1 0",
                        "10 0 0",
                        "11 0 0",
                        "10 1 0",
                        "3 0 1 2 0",
                        "3 3 4 5 1",
                    ]
                ),
                encoding="utf-8",
            )

            map_path = output_dir / "voxel_map.npz"
            output_dir.mkdir()
            np.savez(
                map_path,
                centers=np.asarray(
                    [
                        [0.33, 0.33, 0.0],
                        [10.33, 0.33, 0.0],
                        [10.35, 0.32, 0.0],
                    ],
                    dtype=np.float32,
                ),
                feature_means=np.asarray(
                    [
                        [1.0, 0.0],
                        [0.0, 1.0],
                        [1.0, 0.0],
                    ],
                    dtype=np.float32,
                ),
                feature_metadata_json=np.asarray(json.dumps({"feature_semantics": "synthetic_clip"})),
            )

            compact = evaluate_replica_semantics(
                map_path=map_path,
                output_dir=output_dir,
                dataset_root=dataset_root,
                vmap_root=root / "vmap",
                query_path=query_dir,
                feature_array="feature_means",
                exclude_classes="floor",
            )

            result_path = output_dir / "semantic_eval_results.json"
            result = json.loads(result_path.read_text(encoding="utf-8"))

        self.assertEqual(compact["status"], "ok")
        self.assertEqual(compact["scene"], "room_0")
        self.assertEqual(compact["feature_source"], "feature_means")
        self.assertEqual(compact["metrics"]["samples"], 3)
        self.assertAlmostEqual(float(compact["metrics"]["accuracy"]), 2.0 / 3.0, places=6)
        self.assertEqual(compact["confusion_matrix_shape"], [2, 2])
        self.assertNotIn("confusion_matrix", compact)
        self.assertEqual(result["confusion_matrix"], [[1, 0], [1, 1]])
        self.assertEqual(len(result["metrics"]["class_metrics"]), 2)

    def test_binary_ply_fallback_reads_replica_semantic_mesh_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mesh_semantic.ply"
            header = "\n".join(
                [
                    "ply",
                    "format binary_little_endian 1.0",
                    "element vertex 3",
                    "property float x",
                    "property float y",
                    "property float z",
                    "property float nx",
                    "property float ny",
                    "property float nz",
                    "property uchar red",
                    "property uchar green",
                    "property uchar blue",
                    "element face 1",
                    "property list uint8 uint32 vertex_indices",
                    "property uint16 object_id",
                    "end_header",
                    "",
                ]
            ).encode("ascii")
            vertices = b"".join(
                struct.pack(
                    "<ffffffBBB",
                    float(x),
                    float(y),
                    float(z),
                    0.0,
                    0.0,
                    1.0,
                    255,
                    0,
                    0,
                )
                for x, y, z in [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
            )
            face = struct.pack("<BIIIH", 3, 0, 1, 2, 7)
            path.write_bytes(header + vertices + face)

            vertices_np, indices_np, object_ids_np = _read_semantic_mesh_ply_fallback(path)

        np.testing.assert_allclose(
            vertices_np,
            np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        )
        np.testing.assert_array_equal(indices_np, np.asarray([[0, 1, 2]], dtype=np.int64))
        np.testing.assert_array_equal(object_ids_np, np.asarray([7], dtype=np.int64))


if __name__ == "__main__":
    unittest.main()
