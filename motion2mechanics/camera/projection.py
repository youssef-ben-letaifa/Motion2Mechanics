"""Camera intrinsic/extrinsic parameter wrapper and 2D projection residuals."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraModel:
    """Pinhole camera model with OpenCap intrinsic/extrinsic arrays (translation in mm)."""

    name: str
    intrinsic_mat: np.ndarray  # (3, 3)
    rotation: np.ndarray  # (3, 3)
    translation_mm: np.ndarray  # (3, 1)
    distortion: np.ndarray  # (1, 5) or (5,)
    image_size_wh: tuple[int, int]

    @classmethod
    def from_opencap_dict(cls, name: str, params: dict[str, np.ndarray]) -> CameraModel:
        k = np.asarray(params["intrinsicMat"], dtype=np.float64)
        r = np.asarray(params["rotation"], dtype=np.float64)
        t = np.asarray(params["translation"], dtype=np.float64).reshape(3, 1)
        d = np.asarray(params.get("distortion", np.zeros((1, 5))), dtype=np.float64).reshape(-1)
        sz = np.asarray(params.get("imageSize", [[0], [0]])).reshape(-1)
        return cls(
            name=name,
            intrinsic_mat=k,
            rotation=r,
            translation_mm=t,
            distortion=d,
            image_size_wh=(int(sz[0]), int(sz[1])),
        )

    @property
    def projection_matrix(self) -> np.ndarray:
        """3x4 projection matrix mapping 3D world mm points to homogeneous pixel coordinates."""
        return self.intrinsic_mat @ np.hstack([self.rotation, self.translation_mm])

    def undistort_points(self, points_px: np.ndarray) -> np.ndarray:
        """Undistort `(..., 2)` raw pixel coordinates into ideal pinhole pixel coordinates."""
        pts = np.asarray(points_px, dtype=np.float64)
        orig_shape = pts.shape
        flat = pts.reshape(-1, 1, 2)
        valid = np.all(np.isfinite(flat[:, 0, :]), axis=1)
        out = np.full_like(flat, np.nan)
        if np.any(valid):
            und = cv2.undistortPoints(
                flat[valid], self.intrinsic_mat, self.distortion, P=self.intrinsic_mat
            )
            out[valid] = und
        return out.reshape(orig_shape)

    def project_points_mm(self, points_3d_mm: np.ndarray) -> np.ndarray:
        """Project `(N, 3)` 3D camera-world coordinates (mm) to `(N, 2)` pixel coordinates."""
        pts = np.asarray(points_3d_mm, dtype=np.float64)
        homog = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
        proj = homog @ self.projection_matrix.T
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = proj[:, :2] / proj[:, 2:3]
        return uv
