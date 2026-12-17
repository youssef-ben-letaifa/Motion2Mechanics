"""Reproducible perturbations on 2D pose views for robustness and QC benchmarking."""

from __future__ import annotations

import numpy as np

from motion2mechanics.pose.keypoints import KeypointSequence2D

LOWER_BODY_KEYPOINTS = (
    "RHip",
    "RKnee",
    "RAnkle",
    "LHip",
    "LKnee",
    "LAnkle",
    "LBigToe",
    "LSmallToe",
    "LHeel",
    "RBigToe",
    "RSmallToe",
    "RHeel",
)


def apply_camera_desync(
    views: dict[str, KeypointSequence2D],
    target_camera: str,
    shift_frames: int,
) -> dict[str, KeypointSequence2D]:
    """Shift one camera view in time by `shift_frames` while keeping length identical via edge clamp."""
    if target_camera not in views:
        raise KeyError(f"Camera {target_camera!r} not in views")
    if shift_frames == 0:
        return dict(views)

    out = dict(views)
    seq = views[target_camera]
    n_frames = seq.xy_px.shape[0]
    idx = np.clip(np.arange(n_frames) - shift_frames, 0, n_frames - 1)
    out[target_camera] = KeypointSequence2D(
        camera=seq.camera,
        xy_px=seq.xy_px[idx].copy(),
        confidence=seq.confidence[idx].copy(),
        keypoint_names=seq.keypoint_names,
        is_undistorted=seq.is_undistorted,
        provenance=seq.provenance,
    )
    return out


def apply_keypoint_dropout(
    views: dict[str, KeypointSequence2D],
    dropout_rate: float,
    seed: int = 42,
    lower_body_only: bool = True,
) -> dict[str, KeypointSequence2D]:
    """Randomly mask keypoints across frames/cameras to simulate occlusion."""
    if not (0.0 <= dropout_rate < 1.0):
        raise ValueError(f"dropout_rate must be in [0, 1), got {dropout_rate}")
    if dropout_rate == 0.0:
        return dict(views)

    rng = np.random.default_rng(seed)
    out: dict[str, KeypointSequence2D] = {}
    for cam, seq in views.items():
        xy = seq.xy_px.copy()
        conf = seq.confidence.copy()
        k_mask = np.array(
            [not lower_body_only or (name in LOWER_BODY_KEYPOINTS) for name in seq.keypoint_names],
            dtype=bool,
        )
        drop = rng.random(conf.shape) < dropout_rate
        drop &= k_mask[None, :]
        xy[drop] = np.nan
        conf[drop] = 0.0
        out[cam] = KeypointSequence2D(
            camera=cam,
            xy_px=xy,
            confidence=conf,
            keypoint_names=seq.keypoint_names,
            is_undistorted=seq.is_undistorted,
            provenance=seq.provenance,
        )
    return out


def apply_pixel_jitter(
    views: dict[str, KeypointSequence2D],
    sigma_px: float,
    seed: int = 42,
) -> dict[str, KeypointSequence2D]:
    """Add isotropic Gaussian pixel noise to detected 2D keypoints."""
    if sigma_px < 0.0:
        raise ValueError(f"sigma_px must be non-negative, got {sigma_px}")
    if sigma_px == 0.0:
        return dict(views)

    rng = np.random.default_rng(seed)
    out: dict[str, KeypointSequence2D] = {}
    for cam, seq in views.items():
        xy = seq.xy_px.copy()
        valid = np.all(np.isfinite(xy), axis=2)
        noise = rng.normal(0.0, sigma_px, size=xy.shape)
        xy[valid] = xy[valid] + noise[valid]
        out[cam] = KeypointSequence2D(
            camera=cam,
            xy_px=xy,
            confidence=seq.confidence.copy(),
            keypoint_names=seq.keypoint_names,
            is_undistorted=seq.is_undistorted,
            provenance=seq.provenance,
        )
    return out
