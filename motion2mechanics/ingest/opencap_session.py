"""Reader for OpenCap synchronized multi-camera sessions and reference outputs."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from motion2mechanics.ingest.opensim_formats import MotionTable, TRCData, read_mot_or_sto, read_trc


@dataclass(frozen=True)
class OpenCapSession:
    """Validated paths and parsed metadata for an OpenCap local session."""

    session_dir: Path
    trial_name: str
    metadata: dict[str, Any]
    camera_names: tuple[str, ...]
    video_paths: dict[str, Path]
    camera_params: dict[str, dict[str, np.ndarray]]
    keypoint_pkl_paths: dict[str, Path]
    sync_pkl_path: Path | None
    model_osim_path: Path | None
    reference_trc_path: Path | None
    reference_mot_path: Path | None

    @property
    def subject_height_m(self) -> float:
        return float(self.metadata["height_m"])

    @property
    def subject_mass_kg(self) -> float:
        return float(self.metadata["mass_kg"])

    @property
    def checkerboard_placement(self) -> str:
        cb = self.metadata.get("checkerBoard", {})
        return str(cb.get("placement", "Lying"))


def load_opencap_session(session_dir: Path, trial_name: str = "walk") -> OpenCapSession:
    """Load an OpenCap session directory and validate required walking trial artifacts."""
    root = Path(session_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"OpenCap session directory not found: {root}")

    meta_path = root / "sessionMetadata.yaml"
    if not meta_path.is_file():
        raise FileNotFoundError(f"sessionMetadata.yaml missing in {root}")
    metadata = yaml.safe_load(meta_path.read_text(encoding="utf-8"))

    videos_root = root / "Videos"
    if not videos_root.is_dir():
        raise FileNotFoundError(f"Videos directory missing in {root}")

    cam_dirs = sorted(d for d in videos_root.iterdir() if d.is_dir() and d.name.startswith("Cam"))
    if len(cam_dirs) < 2:
        raise ValueError(f"Expected >=2 camera directories in {videos_root}, found {len(cam_dirs)}")

    camera_names = tuple(d.name for d in cam_dirs)
    video_paths: dict[str, Path] = {}
    camera_params: dict[str, dict[str, np.ndarray]] = {}
    keypoint_pkl_paths: dict[str, Path] = {}

    for cam_dir in cam_dirs:
        cam = cam_dir.name
        calib_path = cam_dir / "cameraIntrinsicsExtrinsics.pickle"
        if not calib_path.is_file():
            raise FileNotFoundError(f"Missing camera calibration file: {calib_path}")
        with calib_path.open("rb") as handle:
            camera_params[cam] = pickle.load(handle)

        trial_media_dir = cam_dir / "InputMedia" / trial_name
        vids = list(trial_media_dir.glob("*")) if trial_media_dir.is_dir() else []
        vids = [v for v in vids if v.suffix.lower() in (".mov", ".mp4", ".avi", ".qt")]
        if not vids:
            raise FileNotFoundError(f"No video found for {cam} trial {trial_name!r} in {trial_media_dir}")
        video_paths[cam] = vids[0]

        mmpose_candidates = list((cam_dir / "OutputPkl_mmpose_0.8" / trial_name).glob("*.pkl"))
        if mmpose_candidates:
            keypoint_pkl_paths[cam] = mmpose_candidates[0]
        else:
            fallback = cam_dir / "OutputPkl" / f"{trial_name}_keypoints.pkl"
            if fallback.is_file():
                keypoint_pkl_paths[cam] = fallback

    sync_pkl = root / "OutputReference" / f"sync_{trial_name}_output.pkl"
    ref_trc = root / "OutputReference" / f"{trial_name}.trc"
    ref_mot = root / "OutputReference" / f"{trial_name}.mot"
    osim_candidates = sorted((root / "OpenSimData" / "Model").glob("*.osim"))

    return OpenCapSession(
        session_dir=root,
        trial_name=trial_name,
        metadata=metadata,
        camera_names=camera_names,
        video_paths=video_paths,
        camera_params=camera_params,
        keypoint_pkl_paths=keypoint_pkl_paths,
        sync_pkl_path=sync_pkl if sync_pkl.is_file() else None,
        model_osim_path=osim_candidates[0] if osim_candidates else None,
        reference_trc_path=ref_trc if ref_trc.is_file() else None,
        reference_mot_path=ref_mot if ref_mot.is_file() else None,
    )


def load_reference_outputs(session: OpenCapSession) -> tuple[TRCData | None, MotionTable | None]:
    """Load OpenCap reference .trc and .mot files when present."""
    trc = read_trc(session.reference_trc_path) if session.reference_trc_path else None
    mot = read_mot_or_sto(session.reference_mot_path) if session.reference_mot_path else None
    return trc, mot
