"""Coordinate frames, rigid transforms, and explicit SI unit conversions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# OpenSim/OpenCap world frame: +Y up, +X anterior/forward (lab-aligned), +Z right (right-handed).
OPENSIM_WORLD_FRAME = "opensim_y_up_right_handed"
CAMERA_OPTICAL_FRAME = "camera_x_right_y_down_z_forward"

_LENGTH_TO_METERS = {
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "cm": 0.01,
    "mm": 0.001,
}


def length_to_meters(values: np.ndarray, unit: str) -> np.ndarray:
    """Explicitly convert length coordinates from `unit` to SI meters."""
    key = unit.strip().lower()
    if key not in _LENGTH_TO_METERS:
        raise ValueError(f"Unsupported length unit: {unit!r}")
    return np.asarray(values, dtype=np.float64) * _LENGTH_TO_METERS[key]


def deg_to_rad(values: np.ndarray) -> np.ndarray:
    """Convert angles from degrees to SI radians."""
    return np.deg2rad(np.asarray(values, dtype=np.float64))


def rad_to_deg(values: np.ndarray) -> np.ndarray:
    """Convert angles from SI radians to degrees for presentation."""
    return np.rad2deg(np.asarray(values, dtype=np.float64))


@dataclass(frozen=True)
class RigidTransform:
    """Proper 3D rigid transformation p_target = R @ p_source + t."""

    rotation: np.ndarray
    translation: np.ndarray
    source_frame: str
    target_frame: str

    def __post_init__(self) -> None:
        r = np.asarray(self.rotation, dtype=np.float64)
        t = np.asarray(self.translation, dtype=np.float64)
        if r.shape != (3, 3):
            raise ValueError(f"rotation must have shape (3, 3), got {r.shape}")
        if t.shape != (3,):
            raise ValueError(f"translation must have shape (3,), got {t.shape}")
        ortho_err = float(np.max(np.abs(r.T @ r - np.eye(3))))
        det = float(np.linalg.det(r))
        if ortho_err > 1e-4 or abs(det - 1.0) > 1e-4:
            raise ValueError(
                f"rotation must be a valid SO(3) matrix (ortho_err={ortho_err:.2e}, det={det:.4f})"
            )

    def apply(self, points: np.ndarray) -> np.ndarray:
        """Transform `(..., 3)` points from source_frame to target_frame."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.shape[-1] != 3:
            raise ValueError(f"points last axis must be 3, got {pts.shape}")
        return pts @ self.rotation.T + self.translation

    def inverse(self) -> RigidTransform:
        """Return the exact inverse transform."""
        r_inv = self.rotation.T
        t_inv = -(r_inv @ self.translation)
        return RigidTransform(
            rotation=r_inv,
            translation=t_inv,
            source_frame=self.target_frame,
            target_frame=self.source_frame,
        )
