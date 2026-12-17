"""Multi-view weighted DLT triangulation matching OpenCap coordinate conventions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from motion2mechanics.camera.projection import CameraModel
from motion2mechanics.pose.keypoints import KeypointSequence2D
from motion2mechanics.provenance.types import ProvenanceTag

OPENCAP_FACE_KEYPOINTS = frozenset({"Nose", "REye", "LEye", "REar", "LEar"})


@dataclass(frozen=True)
class TriangulationResult:
    """3D keypoint reconstruction output in SI meters (OpenSim world frame)."""

    time_s: np.ndarray
    points_m: np.ndarray  # (T, K_out, 3)
    marker_names: tuple[str, ...]
    reprojection_err_px: np.ndarray  # (T, K_in, C)
    missing_mask: np.ndarray  # (T, K_in)
    interpolated_fraction: float
    provenance: ProvenanceTag = ProvenanceTag.ESTIMATED_FROM_VIDEO


def _rotation_matrix_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    def _rot(axis: str, deg: float) -> np.ndarray:
        th = np.deg2rad(deg)
        c, s = np.cos(th), np.sin(th)
        if axis == "x":
            return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
        if axis == "y":
            return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    return _rot("z", rz_deg) @ _rot("y", ry_deg) @ _rot("x", rx_deg)


def _linear_interp_short_gaps(values: np.ndarray, max_gap_frames: int) -> tuple[np.ndarray, float]:
    """Interpolate NaN gaps strictly shorter than or equal to max_gap_frames."""
    arr = values.copy()
    n_frames, n_markers, _ = arr.shape
    filled_count = 0
    total_missing = 0
    t_idx = np.arange(n_frames)

    for m in range(n_markers):
        missing = ~np.all(np.isfinite(arr[:, m, :]), axis=1)
        n_miss = int(np.sum(missing))
        total_missing += n_miss
        if n_miss == 0 or n_miss == n_frames:
            continue
        valid = ~missing
        # Identify contiguous missing runs
        padded = np.concatenate([[False], missing, [False]])
        starts = np.where(~padded[:-1] & padded[1:])[0]
        ends = np.where(padded[:-1] & ~padded[1:])[0]
        for s, e in zip(starts, ends):
            if (e - s) <= max_gap_frames and s > 0 and e < n_frames:
                for ax in range(3):
                    arr[s:e, m, ax] = np.interp(t_idx[s:e], t_idx[valid], arr[valid, m, ax])
                filled_count += e - s

    denom = max(1, n_frames * n_markers)
    return arr, float(filled_count / denom)


def triangulate_multiview_dlt(
    cameras: dict[str, CameraModel],
    views: dict[str, KeypointSequence2D],
    fps_hz: float = 60.0,
    checkerboard_placement: str = "Lying",
    drop_face_markers: bool = True,
    max_interp_gap_frames: int = 5,
    min_confidence: float = 0.05,
) -> TriangulationResult:
    """Triangulate multi-view 2D keypoints into OpenSim Y-up meters via weighted DLT."""
    cam_names = sorted(set(cameras.keys()) & set(views.keys()))
    if len(cam_names) < 2:
        raise ValueError(f"Need >=2 matching cameras for triangulation, got {cam_names}")

    n_frames = min(views[c].xy_px.shape[0] for c in cam_names)
    kp_names = views[cam_names[0]].keypoint_names
    n_kpts = len(kp_names)

    undist_xy: dict[str, np.ndarray] = {}
    proj_mats: list[np.ndarray] = []
    for c in cam_names:
        seq = views[c]
        pts = seq.xy_px[:n_frames]
        if not seq.is_undistorted:
            pts = cameras[c].undistort_points(pts)
        undist_xy[c] = pts
        proj_mats.append(cameras[c].projection_matrix)

    pts3d_mm = np.full((n_frames, n_kpts, 3), np.nan, dtype=np.float64)
    reproj_err = np.full((n_frames, n_kpts, len(cam_names)), np.nan, dtype=np.float64)
    missing_mask = np.zeros((n_frames, n_kpts), dtype=bool)

    for t in range(n_frames):
        for k in range(n_kpts):
            rows = []
            used_cams: list[tuple[int, float, float]] = []
            for ci, c in enumerate(cam_names):
                u, v = undist_xy[c][t, k]
                w = float(views[c].confidence[t, k])
                if not (np.isfinite(u) and np.isfinite(v) and np.isfinite(w)) or w < min_confidence:
                    continue
                p_mat = proj_mats[ci]
                rows.append(w * (u * p_mat[2] - p_mat[0]))
                rows.append(w * (v * p_mat[2] - p_mat[1]))
                used_cams.append((ci, float(u), float(v)))

            if len(used_cams) < 2:
                missing_mask[t, k] = True
                continue

            a_mat = np.vstack(rows)
            if not np.all(np.isfinite(a_mat)):
                missing_mask[t, k] = True
                continue
            _, _, vh = np.linalg.svd(a_mat)
            homog = vh[-1]
            if abs(homog[3]) < 1e-12:
                missing_mask[t, k] = True
                continue
            xyz = homog[:3] / homog[3]
            pts3d_mm[t, k] = xyz

            for ci, u_obs, v_obs in used_cams:
                uv_proj = cameras[cam_names[ci]].project_points_mm(xyz[None, :])[0]
                if np.all(np.isfinite(uv_proj)):
                    reproj_err[t, k, ci] = float(np.hypot(uv_proj[0] - u_obs, uv_proj[1] - v_obs))

    # Convert mm -> SI meters and rotate into OpenSim Y-up world coordinates.
    pts3d_m = pts3d_mm / 1000.0
    if checkerboard_placement.lower() == "lying":
        rot_mat = _rotation_matrix_xyz(90.0, 90.0, 0.0)
    else:
        rot_mat = _rotation_matrix_xyz(0.0, 0.0, 0.0)
    pts3d_m = pts3d_m @ rot_mat.T

    if max_interp_gap_frames > 0:
        pts3d_m, interp_frac = _linear_interp_short_gaps(pts3d_m, max_interp_gap_frames)
    else:
        interp_frac = 0.0

    if drop_face_markers:
        keep_idx = [i for i, name in enumerate(kp_names) if name not in OPENCAP_FACE_KEYPOINTS]
        out_names = tuple(kp_names[i] for i in keep_idx)
        pts_out = pts3d_m[:, keep_idx, :]
    else:
        out_names = kp_names
        pts_out = pts3d_m

    time_s = np.arange(n_frames, dtype=np.float64) / float(fps_hz)
    return TriangulationResult(
        time_s=time_s,
        points_m=pts_out,
        marker_names=out_names,
        reprojection_err_px=reproj_err,
        missing_mask=missing_mask,
        interpolated_fraction=interp_frac,
    )
