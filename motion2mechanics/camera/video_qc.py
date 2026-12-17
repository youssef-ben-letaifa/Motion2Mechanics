"""Video file integrity, sharpness, brightness, and multi-view sync checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoMetrics:
    """Frame-level quality summary for one video stream."""

    camera: str
    path: Path
    readable: bool
    frame_count: int
    sampled_frames: int
    fps: float
    width_px: int
    height_px: int
    mean_laplacian_var: float
    min_laplacian_var: float
    mean_luma: float
    clipped_fraction: float


def inspect_video_file(
    camera: str,
    video_path: Path,
    sample_stride: int = 5,
    gaussian_blur_sigma: float = 0.0,
) -> VideoMetrics:
    """Inspect a video stream with OpenCV and compute sharpness and exposure metrics."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return VideoMetrics(
            camera=camera,
            path=video_path,
            readable=False,
            frame_count=0,
            sampled_frames=0,
            fps=0.0,
            width_px=0,
            height_px=0,
            mean_laplacian_var=0.0,
            min_laplacian_var=0.0,
            mean_luma=0.0,
            clipped_fraction=1.0,
        )

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    lap_vars: list[float] = []
    lumas: list[float] = []
    clipped_fracs: list[float] = []
    idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % max(1, sample_stride) == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if gaussian_blur_sigma > 0.0:
                    gray = cv2.GaussianBlur(gray, (0, 0), sigmaX=gaussian_blur_sigma)
                lap_vars.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
                lumas.append(float(np.mean(gray)))
                clipped = float(np.mean((gray <= 5) | (gray >= 250)))
                clipped_fracs.append(clipped)
            idx += 1
    finally:
        cap.release()

    return VideoMetrics(
        camera=camera,
        path=video_path,
        readable=idx > 0,
        frame_count=idx,
        sampled_frames=len(lap_vars),
        fps=fps,
        width_px=width,
        height_px=height,
        mean_laplacian_var=float(np.mean(lap_vars)) if lap_vars else 0.0,
        min_laplacian_var=float(np.min(lap_vars)) if lap_vars else 0.0,
        mean_luma=float(np.mean(lumas)) if lumas else 0.0,
        clipped_fraction=float(np.mean(clipped_fracs)) if clipped_fracs else 0.0,
    )
