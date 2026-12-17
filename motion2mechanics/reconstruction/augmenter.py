"""Pure-NumPy/h5py execution of OpenCap MarkerAugmenter LSTM v0.3."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from motion2mechanics.provenance.types import ProvenanceTag

LOWER_FEATURES_V03: tuple[str, ...] = (
    "Neck",
    "RShoulder",
    "LShoulder",
    "RHip",
    "LHip",
    "RKnee",
    "LKnee",
    "RAnkle",
    "LAnkle",
    "RHeel",
    "LHeel",
    "RSmallToe",
    "LSmallToe",
    "RBigToe",
    "LBigToe",
)

LOWER_RESPONSES_V03: tuple[str, ...] = (
    "r.ASIS_study",
    "L.ASIS_study",
    "r.PSIS_study",
    "L.PSIS_study",
    "r_knee_study",
    "r_mknee_study",
    "r_ankle_study",
    "r_mankle_study",
    "r_toe_study",
    "r_5meta_study",
    "r_calc_study",
    "L_knee_study",
    "L_mknee_study",
    "L_ankle_study",
    "L_mankle_study",
    "L_toe_study",
    "L_calc_study",
    "L_5meta_study",
    "r_shoulder_study",
    "L_shoulder_study",
    "C7_study",
    "r_thigh1_study",
    "r_thigh2_study",
    "r_thigh3_study",
    "L_thigh1_study",
    "L_thigh2_study",
    "L_thigh3_study",
    "r_sh1_study",
    "r_sh2_study",
    "r_sh3_study",
    "L_sh1_study",
    "L_sh2_study",
    "L_sh3_study",
    "RHJC_study",
    "LHJC_study",
)

UPPER_FEATURES_V03: tuple[str, ...] = (
    "Neck",
    "RShoulder",
    "LShoulder",
    "RElbow",
    "LElbow",
    "RWrist",
    "LWrist",
)

UPPER_RESPONSES_V03: tuple[str, ...] = (
    "r_lelbow_study",
    "r_melbow_study",
    "r_lwrist_study",
    "r_mwrist_study",
    "L_lelbow_study",
    "L_melbow_study",
    "L_lwrist_study",
    "L_mwrist_study",
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _run_keras_lstm_sequential(model_dir: Path, x: np.ndarray) -> np.ndarray:
    cfg = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    layers = cfg["config"]["layers"]
    with h5py.File(model_dir / "weights.h5", "r") as hf:
        cur = x.astype(np.float64)
        for layer in layers:
            cname = layer["class_name"]
            lname = layer["config"]["name"]
            if cname == "InputLayer":
                continue
            if cname == "LSTM":
                grp = hf[lname][lname]
                cell_key = next(iter(grp.keys()))
                cell = grp[cell_key]
                w = np.asarray(cell["kernel:0"], dtype=np.float64)
                u = np.asarray(cell["recurrent_kernel:0"], dtype=np.float64)
                b = np.asarray(cell["bias:0"], dtype=np.float64)
                units = int(layer["config"]["units"])
                n_frames = cur.shape[0]
                h = np.zeros(units, dtype=np.float64)
                c = np.zeros(units, dtype=np.float64)
                out = np.zeros((n_frames, units), dtype=np.float64)
                xw = cur @ w + b
                for t in range(n_frames):
                    z = xw[t] + h @ u
                    i_g = _sigmoid(z[:units])
                    f_g = _sigmoid(z[units : 2 * units])
                    c_cand = np.tanh(z[2 * units : 3 * units])
                    o_g = _sigmoid(z[3 * units :])
                    c = f_g * c + i_g * c_cand
                    h = o_g * np.tanh(c)
                    out[t] = h
                cur = out
            elif cname == "TimeDistributed":
                grp = hf[lname][lname]
                w = np.asarray(grp["kernel:0"], dtype=np.float64)
                b = np.asarray(grp["bias:0"], dtype=np.float64)
                cur = cur @ w + b
            else:
                raise ValueError(f"Unsupported Keras layer type in MarkerAugmenter: {cname}")
    return cur


@dataclass(frozen=True)
class AugmentedMarkersResult:
    """Combined triangulated + LSTM-augmented 3D markers with explicit per-marker provenance."""

    markers_m: np.ndarray  # (T, M_total, 3)
    marker_names: tuple[str, ...]
    marker_provenance: dict[str, ProvenanceTag]
    floor_y_offset_m: float


class MarkerAugmenterV03:
    """Pure-NumPy inference adapter for OpenCap LSTM v0.3_lower and v0.3_upper."""

    def __init__(self, lstm_root: Path) -> None:
        self.lstm_root = Path(lstm_root)
        self.lower_dir = self.lstm_root / "v0.3_lower"
        self.upper_dir = self.lstm_root / "v0.3_upper"
        for sub in (self.lower_dir, self.upper_dir):
            if not (sub / "weights.h5").is_file():
                raise FileNotFoundError(f"MarkerAugmenter weights missing in {sub}")

    def augment(
        self,
        markers_m: np.ndarray,
        marker_names: tuple[str, ...],
        subject_height_m: float,
        subject_mass_kg: float,
        align_floor_y: bool = True,
    ) -> AugmentedMarkersResult:
        """Predict dense _study anatomical markers from triangulated 3D video keypoints."""
        if subject_height_m <= 0 or subject_mass_kg <= 0:
            raise ValueError("subject_height_m and subject_mass_kg must be positive")

        name_to_idx = {n: i for i, n in enumerate(marker_names)}
        if "midHip" not in name_to_idx:
            raise ValueError("MarkerAugmenter requires 'midHip' reference marker")

        # Fill isolated NaNs along time per marker before LSTM sequence pass so NaNs do not propagate.
        clean_in = markers_m.copy()
        n_frames = clean_in.shape[0]
        t_idx = np.arange(n_frames)
        for m in range(clean_in.shape[1]):
            valid = np.all(np.isfinite(clean_in[:, m, :]), axis=1)
            if not np.all(valid):
                if np.any(valid):
                    for ax in range(3):
                        clean_in[:, m, ax] = np.interp(t_idx, t_idx[valid], clean_in[valid, m, ax])
                else:
                    clean_in[:, m, :] = 0.0

        ref = clean_in[:, name_to_idx["midHip"], :]
        specs = (
            (self.lower_dir, LOWER_FEATURES_V03, LOWER_RESPONSES_V03),
            (self.upper_dir, UPPER_FEATURES_V03, UPPER_RESPONSES_V03),
        )

        pred_blocks: list[np.ndarray] = []
        pred_names: list[str] = []

        for model_dir, feat_names, resp_names in specs:
            feat = np.hstack([clean_in[:, name_to_idx[m], :] - ref for m in feat_names])
            feat = feat / subject_height_m
            feat = np.hstack(
                [
                    feat,
                    np.full((n_frames, 1), subject_height_m, dtype=np.float64),
                    np.full((n_frames, 1), subject_mass_kg, dtype=np.float64),
                ]
            )
            mean = np.load(model_dir / "mean.npy", allow_pickle=True)
            std = np.load(model_dir / "std.npy", allow_pickle=True)
            feat = (feat - mean) / std
            raw_out = _run_keras_lstm_sequential(model_dir, feat)
            unnorm = raw_out * subject_height_m
            unnorm = unnorm.reshape(n_frames, len(resp_names), 3) + ref[:, None, :]
            pred_blocks.append(unnorm)
            pred_names.extend(resp_names)

        all_pred = np.concatenate(pred_blocks, axis=1)
        combined = np.concatenate([clean_in, all_pred], axis=1)
        combined_names = marker_names + tuple(pred_names)

        y_offset = 0.0
        if align_floor_y:
            min_y = float(np.nanmin(all_pred[:, :, 1]))
            y_offset = -(min_y - 0.01)
            combined[:, :, 1] += y_offset

        provenance = {name: ProvenanceTag.ESTIMATED_FROM_VIDEO for name in marker_names}
        for name in pred_names:
            provenance[name] = ProvenanceTag.PREDICTED_MODEL

        return AugmentedMarkersResult(
            markers_m=combined,
            marker_names=combined_names,
            marker_provenance=provenance,
            floor_y_offset_m=y_offset,
        )
