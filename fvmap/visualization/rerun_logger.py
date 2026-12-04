from __future__ import annotations

import numpy as np

from fvmap.visualization.pca_utils import deserialize_pca_state, fit_pca_state, pca_rgb


class RerunLogger:
    def __init__(self, app_id: str = "fvmap", enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self._trajectory: list[np.ndarray] = []
        self._named_trajectories: dict[str, list[np.ndarray]] = {}
        self._pca_state: dict[str, np.ndarray] | None = None
        self.rr = None
        if not self.enabled:
            return
        try:
            import rerun as rr

            rr.init(app_id, spawn=True)
            self.rr = rr
        except Exception:
            self.enabled = False

    def _set_frame_time(self, frame_idx: int) -> None:
        if not self.enabled or self.rr is None:
            return
        rr = self.rr
        if hasattr(rr, "set_time_sequence"):
            rr.set_time_sequence("frame", int(frame_idx))
            return
        if hasattr(rr, "set_time"):
            rr.set_time("frame", sequence=int(frame_idx))

    def _fit_pca_state(self, features: np.ndarray) -> None:
        self._pca_state = fit_pca_state(features)

    def _pca_rgb(self, features: np.ndarray) -> np.ndarray:
        if features.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.uint8)
        if self._pca_state is None:
            self._fit_pca_state(features.astype(np.float32))
        return pca_rgb(features, self._pca_state)

    def set_pca_state(self, state: dict[str, object] | dict[str, np.ndarray] | None) -> None:
        if state is None:
            return
        if "mean" not in state:
            return
        self._pca_state = deserialize_pca_state(state)  # type: ignore[arg-type]

    @staticmethod
    def _safe_entity_name(value: str) -> str:
        text = "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in str(value).strip())
        return text if text else "query"

    @staticmethod
    def _query_heatmap_rgb(scores: np.ndarray) -> np.ndarray:
        values = np.asarray(scores, dtype=np.float32).reshape((-1,))
        if values.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.uint8)
        finite = np.isfinite(values)
        if not bool(finite.any()):
            return np.zeros((values.shape[0], 3), dtype=np.uint8)

        normalized = np.zeros_like(values, dtype=np.float32)
        finite_values = values[finite]
        score_min = float(np.min(finite_values))
        score_max = float(np.max(finite_values))
        if score_max > score_min:
            normalized[finite] = (finite_values - score_min) / max(score_max - score_min, 1e-6)
        normalized = np.clip(normalized, 0.0, 1.0)

        anchors_x = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
        anchors_rgb = np.asarray(
            [
                [0.0, 0.0, 4.0],
                [59.0, 15.0, 112.0],
                [140.0, 41.0, 129.0],
                [221.0, 73.0, 104.0],
                [252.0, 253.0, 191.0],
            ],
            dtype=np.float32,
        )
        red = np.interp(normalized, anchors_x, anchors_rgb[:, 0])
        green = np.interp(normalized, anchors_x, anchors_rgb[:, 1])
        blue = np.interp(normalized, anchors_x, anchors_rgb[:, 2])
        return np.stack([red, green, blue], axis=1).astype(np.uint8)

    @staticmethod
    def _normalize_map_geometry(map_geometry: str) -> str:
        geometry = str(map_geometry).strip().lower()
        if geometry not in {"points", "voxels"}:
            raise ValueError(f"Unsupported rerun map geometry: {map_geometry}")
        return geometry

    @staticmethod
    def _uniform_box_sizes(count: int, voxel_size: float) -> np.ndarray:
        return np.full((int(count), 3), float(voxel_size), dtype=np.float32)

    def _log_map_geometry(
        self,
        path: str,
        points: np.ndarray,
        colors: np.ndarray,
        *,
        radii: float,
        voxel_size: float,
        map_geometry: str,
    ) -> None:
        if not self.enabled or self.rr is None or points.shape[0] == 0:
            return

        rr = self.rr
        points = np.asarray(points, dtype=np.float32)
        colors = np.asarray(colors)
        geometry = self._normalize_map_geometry(map_geometry)
        if geometry == "voxels":
            rr.log(
                path,
                rr.Boxes3D(
                    centers=points,
                    sizes=self._uniform_box_sizes(points.shape[0], voxel_size),
                    colors=colors,
                    radii=max(float(radii) * 0.15, 0.001),
                ),
            )
            return

        rr.log(path, rr.Points3D(points, colors=colors, radii=radii))

    @staticmethod
    def _make_depth_overlay(rgb: np.ndarray, depth_m: np.ndarray) -> np.ndarray:
        import cv2

        rgb_u8 = np.asarray(rgb, dtype=np.uint8)
        depth = np.asarray(depth_m, dtype=np.float32)
        if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
            raise ValueError(f"Expected RGB image with shape HxWx3, got {rgb_u8.shape}")
        if depth.ndim != 2:
            raise ValueError(f"Expected depth image with shape HxW, got {depth.shape}")
        if rgb_u8.shape[:2] != depth.shape[:2]:
            raise ValueError(
                f"RGB/depth shape mismatch for overlay: rgb={rgb_u8.shape[:2]} depth={depth.shape[:2]}"
            )

        depth_mask = np.isfinite(depth) & (depth > 0.0)
        if not bool(depth_mask.any()):
            return rgb_u8.copy()

        max_depth = float(depth[depth_mask].max())
        if max_depth <= 1e-9:
            return rgb_u8.copy()

        normalized = np.zeros(depth.shape, dtype=np.uint8)
        normalized[depth_mask] = np.clip((255.0 * depth[depth_mask] / max_depth), 0.0, 255.0).astype(np.uint8)
        colors_bgr = cv2.applyColorMap(normalized, cv2.COLORMAP_HSV)

        # Sparse LiDAR projections benefit from thicker dots so the scan pattern
        # is easy to inspect in the viewer; dense depth falls back to blending.
        if int(depth_mask.sum()) <= 120000:
            overlay_bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
            rows, cols = np.nonzero(depth_mask)
            for row, col in zip(rows, cols):
                cv2.circle(
                    overlay_bgr,
                    (int(col), int(row)),
                    1,
                    colors_bgr[int(row), int(col)].tolist(),
                    1,
                )
            return cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)

        colors_rgb = cv2.cvtColor(colors_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        overlay = rgb_u8.astype(np.float32, copy=True)
        overlay[depth_mask] = (0.2 * overlay[depth_mask]) + (0.8 * colors_rgb[depth_mask])
        return np.clip(overlay, 0.0, 255.0).astype(np.uint8)

    def _log_named_pose(
        self,
        point_path: str,
        trajectory_path: str,
        pose: np.ndarray,
        color: np.ndarray,
        radius: float,
    ) -> None:
        if not self.enabled or self.rr is None:
            return
        rr = self.rr
        position = pose[:3, 3].astype(np.float32)
        history = self._named_trajectories.setdefault(trajectory_path, [])
        history.append(position)
        rr.log(point_path, rr.Points3D(position[None, :], colors=color[None, :].astype(np.uint8), radii=radius))
        if len(history) >= 2:
            rr.log(trajectory_path, rr.LineStrips3D([np.stack(history, axis=0)], colors=color[None, :].astype(np.uint8)))

    def _log_pose_axes(self, path: str, pose: np.ndarray, axis_length: float = 0.18) -> None:
        if not self.enabled or self.rr is None:
            return
        rr = self.rr
        origin = pose[:3, 3].astype(np.float32)
        rotation = pose[:3, :3].astype(np.float32)
        endpoints = [
            origin + (rotation @ (np.asarray([axis_length, 0.0, 0.0], dtype=np.float32))),
            origin + (rotation @ (np.asarray([0.0, axis_length, 0.0], dtype=np.float32))),
            origin + (rotation @ (np.asarray([0.0, 0.0, axis_length], dtype=np.float32))),
        ]
        rr.log(
            path,
            rr.LineStrips3D(
                [
                    np.stack([origin, endpoints[0]], axis=0),
                    np.stack([origin, endpoints[1]], axis=0),
                    np.stack([origin, endpoints[2]], axis=0),
                ],
                colors=np.asarray(
                    [
                        [255, 64, 64],
                        [64, 255, 64],
                        [64, 128, 255],
                    ],
                    dtype=np.uint8,
                ),
            ),
        )

    def log_frame(
        self,
        frame_idx: int,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        c2w: np.ndarray,
        extra_poses: list[dict[str, object]] | None = None,
    ) -> None:
        if not self.enabled or self.rr is None:
            return
        rr = self.rr
        self._set_frame_time(frame_idx)
        rr.log("frame/rgb", rr.Image(rgb))

        depth_vis = depth_m.astype(np.float32)
        if depth_vis.size > 0:
            finite = depth_vis[depth_vis > 0]
            if finite.size > 0:
                depth_vis = np.clip(depth_vis / float(finite.max()), 0.0, 1.0)
        rr.log("frame/depth", rr.Image((depth_vis * 255.0).astype(np.uint8)))
        rr.log("frame/depth_overlay", rr.Image(self._make_depth_overlay(rgb, depth_m)))

        position = c2w[:3, 3].astype(np.float32)
        self._trajectory.append(position)
        rr.log("world/camera", rr.Points3D(position[None, :], colors=np.array([[255, 64, 64]], dtype=np.uint8), radii=0.05))
        if len(self._trajectory) >= 2:
            rr.log("world/trajectory", rr.LineStrips3D([np.stack(self._trajectory, axis=0)]))
        self._log_pose_axes("world/camera_axes", c2w)
        if extra_poses:
            for payload in extra_poses:
                pose = np.asarray(payload["pose"], dtype=np.float32)
                point_path = str(payload.get("point_path", f"world/{payload.get('name', 'extra_pose')}"))
                trajectory_path = str(payload.get("trajectory_path", f"{point_path}_trajectory"))
                axes_path = str(payload.get("axes_path", f"{point_path}_axes"))
                color = np.asarray(payload.get("color", np.asarray([64, 200, 255], dtype=np.uint8)), dtype=np.uint8).reshape(3)
                radius = float(payload.get("radius", 0.045))
                self._log_named_pose(
                    point_path=point_path,
                    trajectory_path=trajectory_path,
                    pose=pose,
                    color=color,
                    radius=radius,
                )
                self._log_pose_axes(
                    axes_path,
                    pose,
                    axis_length=float(payload.get("axis_length", 0.18)),
                )

    def log_voxel_map(
        self,
        frame_idx: int,
        points: np.ndarray,
        colors: np.ndarray,
        decoded_features: np.ndarray | None = None,
        gt_features: np.ndarray | None = None,
        feature_pca_state: dict[str, object] | dict[str, np.ndarray] | None = None,
        require_shared_pca_state: bool = False,
        voxel_size: float = 0.05,
        map_geometry: str = "voxels",
        radii: float = 0.01,
        max_points: int = 150000,
    ) -> None:
        """Logs RGB map, optional decoded/GT PCA maps, and optional decode-vs-GT error map."""
        if not self.enabled or self.rr is None or points.shape[0] == 0:
            return
        self._set_frame_time(frame_idx)
        self.set_pca_state(feature_pca_state)
        map_geometry = self._normalize_map_geometry(map_geometry)
        rgb_colors = np.clip(colors * 255.0, 0, 255).astype(np.uint8)
        if require_shared_pca_state and self._pca_state is None:
            self._log_map_geometry(
                "world/map/rgb",
                points,
                rgb_colors,
                radii=radii,
                voxel_size=voxel_size,
                map_geometry=map_geometry,
            )
            return

        if points.shape[0] > max_points:
            ids = np.linspace(0, points.shape[0] - 1, max_points, dtype=np.int64)
            points = points[ids]
            rgb_colors = rgb_colors[ids]
            if decoded_features is not None:
                decoded_features = decoded_features[ids]
            if gt_features is not None:
                gt_features = gt_features[ids]

        self._log_map_geometry(
            "world/map/rgb",
            points,
            rgb_colors,
            radii=radii,
            voxel_size=voxel_size,
            map_geometry=map_geometry,
        )
        if self._pca_state is None and gt_features is not None and gt_features.shape[0] > 0:
            # Anchor PCA colors to GT features first for stable apples-to-apples comparison.
            self._fit_pca_state(gt_features)
        if gt_features is not None and gt_features.shape[0] > 0:
            self._log_map_geometry(
                "world/map/gt_feature_pca",
                points,
                self._pca_rgb(gt_features),
                radii=radii,
                voxel_size=voxel_size,
                map_geometry=map_geometry,
            )
        if decoded_features is not None and decoded_features.shape[0] > 0:
            self._log_map_geometry(
                "world/map/feature_pca",
                points,
                self._pca_rgb(decoded_features),
                radii=radii,
                voxel_size=voxel_size,
                map_geometry=map_geometry,
            )
        if (
            decoded_features is not None
            and gt_features is not None
            and decoded_features.shape[0] > 0
            and gt_features.shape[0] == decoded_features.shape[0]
        ):
            dec = decoded_features.astype(np.float32)
            gt = gt_features.astype(np.float32)
            dec_n = np.linalg.norm(dec, axis=1)
            gt_n = np.linalg.norm(gt, axis=1)
            denom = np.clip(dec_n * gt_n, 1e-6, None)
            cosine = np.sum(dec * gt, axis=1) / denom
            err = np.clip((1.0 - cosine) * 0.5, 0.0, 1.0)
            err_colors = np.stack(
                [
                    (err * 255.0),               # red high when mismatch is large
                    ((1.0 - err) * 255.0),       # green high when aligned
                    np.zeros_like(err),
                ],
                axis=1,
            ).astype(np.uint8)
            self._log_map_geometry(
                "world/map/feature_cosine_error",
                points,
                err_colors,
                radii=radii,
                voxel_size=voxel_size,
                map_geometry=map_geometry,
            )

    def log_query_map(
        self,
        frame_idx: int,
        points: np.ndarray,
        scores: np.ndarray,
        *,
        query_name: str,
        source_name: str,
        voxel_size: float = 0.05,
        map_geometry: str = "voxels",
        radii: float = 0.01,
        max_points: int = 150000,
    ) -> None:
        if not self.enabled or self.rr is None:
            return

        vis_points = np.asarray(points, dtype=np.float32)
        vis_scores = np.asarray(scores, dtype=np.float32).reshape((-1,))
        if vis_points.shape[0] == 0 or vis_points.shape[0] != vis_scores.shape[0]:
            return

        self._set_frame_time(frame_idx)
        if vis_points.shape[0] > max_points:
            ids = np.linspace(0, vis_points.shape[0] - 1, max_points, dtype=np.int64)
            vis_points = vis_points[ids]
            vis_scores = vis_scores[ids]

        path = (
            f"world/map/query/{self._safe_entity_name(source_name)}/"
            f"{self._safe_entity_name(query_name)}"
        )
        self._log_map_geometry(
            path,
            vis_points,
            self._query_heatmap_rgb(vis_scores),
            radii=radii,
            voxel_size=voxel_size,
            map_geometry=map_geometry,
        )
