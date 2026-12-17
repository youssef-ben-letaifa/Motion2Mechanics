"""Video file integrity, sharpness, brightness, and multi-view sync checks."""

from __future__ import annotations

import itertools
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


def match_videos_to_keypoints(
    video_paths: dict[str, Path],
    keypoint_xys: dict[str, np.ndarray],
    n_samples: int = 20,
) -> tuple[dict[str, str], bool]:
    """Match each camera's 2D keypoints to the visually aligned video via motion-centroid distance."""
    kp_cams = sorted(k for k in keypoint_xys if keypoint_xys[k].size > 0)
    vid_cams = sorted(v for v in video_paths if Path(video_paths[v]).is_file())
    if len(kp_cams) < 2 or len(kp_cams) != len(vid_cams):
        return ({c: c for c in kp_cams}, False)

    vid_centroids: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    sample_indices_by_vid: dict[str, np.ndarray] = {}

    for vcam in vid_cams:
        cap = cv2.VideoCapture(str(video_paths[vcam]))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total < 10:
            cap.release()
            return ({c: c for c in kp_cams}, False)
        sidx = np.linspace(5, total - 5, min(n_samples, total - 10), dtype=int)
        sample_indices_by_vid[vcam] = sidx
        frames: list[np.ndarray] = []
        for fi in sidx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32))
        cap.release()
        if len(frames) < 4:
            return ({c: c for c in kp_cams}, False)
        arr = np.stack(frames, axis=0)
        bg = np.median(arr, axis=0)
        cxs = np.full(len(frames), np.nan, dtype=float)
        for i in range(len(frames)):
            diff = np.abs(arr[i] - bg)
            thresh = max(20.0, float(np.percentile(diff, 95)))
            _, xs_i = np.where(diff > thresh)
            if xs_i.size > 0:
                cxs[i] = float(np.median(xs_i))
        vid_centroids[vcam] = (sidx[: len(frames)], cxs)

    cost: dict[tuple[str, str], float] = {}
    for kcam in kp_cams:
        kp_arr = keypoint_xys[kcam]
        for vcam in vid_cams:
            sidx, v_x = vid_centroids[vcam]
            valid_idx = sidx[sidx < kp_arr.shape[0]]
            if valid_idx.size == 0:
                cost[(kcam, vcam)] = 1e6
                continue
            kp_x = np.nanmedian(kp_arr[valid_idx, :, 0], axis=1)
            both = np.isfinite(kp_x) & np.isfinite(v_x[: valid_idx.size])
            if not np.any(both):
                cost[(kcam, vcam)] = 1e6
            else:
                cost[(kcam, vcam)] = float(np.mean(np.abs(kp_x[both] - v_x[: valid_idx.size][both])))

    best_perm: tuple[str, ...] | None = None
    best_cost = float("inf")
    if len(kp_cams) <= 4:
        for perm in itertools.permutations(vid_cams):
            c_tot = sum(cost[(k, v)] for k, v in zip(kp_cams, perm))
            if c_tot < best_cost:
                best_cost = c_tot
                best_perm = perm
        mapping = dict(zip(kp_cams, best_perm or vid_cams))
    else:
        mapping = {k: min(vid_cams, key=lambda v: cost[(k, v)]) for k in kp_cams}

    swapped = any(k != v for k, v in mapping.items())
    return mapping, swapped
