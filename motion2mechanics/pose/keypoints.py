"""2D pose keypoint loading and normalization for OpenCap MMPose/OpenPose outputs."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from motion2mechanics.provenance.types import ProvenanceTag

OPENPOSE_BODY25_NAMES: tuple[str, ...] = (
    "Nose",
    "Neck",
    "RShoulder",
    "RElbow",
    "RWrist",
    "LShoulder",
    "LElbow",
    "LWrist",
    "midHip",
    "RHip",
    "RKnee",
    "RAnkle",
    "LHip",
    "LKnee",
    "LAnkle",
    "REye",
    "LEye",
    "REar",
    "LEar",
    "LBigToe",
    "LSmallToe",
    "LHeel",
    "RBigToe",
    "RSmallToe",
    "RHeel",
)


@dataclass(frozen=True)
class KeypointSequence2D:
    """Normalized 2D pose keypoint sequence for one camera view."""

    camera: str
    xy_px: np.ndarray  # shape (T, K, 2)
    confidence: np.ndarray  # shape (T, K)
    keypoint_names: tuple[str, ...]
    is_undistorted: bool
    provenance: ProvenanceTag = ProvenanceTag.ESTIMATED_FROM_VIDEO

    def __post_init__(self) -> None:
        if self.xy_px.ndim != 3 or self.xy_px.shape[2] != 2:
            raise ValueError(f"xy_px must have shape (T, K, 2), got {self.xy_px.shape}")
        if self.confidence.shape != self.xy_px.shape[:2]:
            raise ValueError(
                f"confidence shape {self.confidence.shape} must match xy_px[:2] {self.xy_px.shape[:2]}"
            )
        if len(self.keypoint_names) != self.xy_px.shape[1]:
            raise ValueError("keypoint_names count must match keypoint dimension K")


def load_opencap_raw_pkl(camera: str, pkl_path: Path) -> KeypointSequence2D:
    """Load per-frame OpenCap MMPose/OpenPose .pkl keypoints `(T, 25, 3)`."""
    with Path(pkl_path).open("rb") as handle:
        frames = pickle.load(handle)

    n_frames = len(frames)
    n_kpts = len(OPENPOSE_BODY25_NAMES)
    xy = np.full((n_frames, n_kpts, 2), np.nan, dtype=np.float64)
    conf = np.zeros((n_frames, n_kpts), dtype=np.float64)

    for t, people in enumerate(frames):
        if not people:
            continue
        person = people[0]
        arr = np.asarray(person["pose_keypoints_2d"], dtype=np.float64).reshape(-1, 3)
        k_use = min(n_kpts, arr.shape[0])
        xy[t, :k_use, :] = arr[:k_use, :2]
        conf[t, :k_use] = arr[:k_use, 2]
        # OpenCap encodes missing keypoints as (0, 0, 0).
        zero_mask = (xy[t, :, 0] == 0.0) & (xy[t, :, 1] == 0.0) & (conf[t, :] <= 0.0)
        xy[t, zero_mask, :] = np.nan

    return KeypointSequence2D(
        camera=camera,
        xy_px=xy,
        confidence=conf,
        keypoint_names=OPENPOSE_BODY25_NAMES,
        is_undistorted=False,
    )


def load_opencap_sync_pkl(sync_pkl_path: Path) -> dict[str, KeypointSequence2D]:
    """Load undistorted synchronized multi-view keypoints from OpenCap sync_*.pkl."""
    with Path(sync_pkl_path).open("rb") as handle:
        payload = pickle.load(handle)

    kp2d_dict, conf_dict, kp_names = payload[0], payload[1], tuple(payload[2])
    out: dict[str, KeypointSequence2D] = {}
    for cam, arr in kp2d_dict.items():
        # OpenCap stores (K, T, 2) and (K, T); transpose to canonical (T, K, 2) and (T, K).
        xy = np.transpose(np.asarray(arr, dtype=np.float64), (1, 0, 2))
        conf = np.nan_to_num(np.transpose(np.asarray(conf_dict[cam], dtype=np.float64), (1, 0)), nan=0.0)
        missing = (~np.isfinite(xy[:, :, 0])) | (~np.isfinite(xy[:, :, 1])) | ((xy[:, :, 0] == 0.0) & (xy[:, :, 1] == 0.0))
        xy[missing] = np.nan
        conf[missing] = 0.0
        out[cam] = KeypointSequence2D(
            camera=cam,
            xy_px=xy,
            confidence=conf,
            keypoint_names=kp_names,
            is_undistorted=True,
        )
    return out
