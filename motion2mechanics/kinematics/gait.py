"""Gait cycle event detection, normalization, and kinematic error metrics."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

if TYPE_CHECKING:
    from motion2mechanics.ingest.opensim_formats import MotionTable

LOWER_LIMB_JOINT_COLUMNS: tuple[str, ...] = (
    "pelvis_tilt",
    "pelvis_list",
    "pelvis_rotation",
    "hip_flexion_r",
    "hip_adduction_r",
    "hip_rotation_r",
    "knee_angle_r",
    "ankle_angle_r",
    "hip_flexion_l",
    "hip_adduction_l",
    "hip_rotation_l",
    "knee_angle_l",
    "ankle_angle_l",
)


@dataclass(frozen=True)
class GaitEventsResult:
    """Heel-strike and toe-off indices with explicit detection method and validity."""

    detected: bool
    method: str
    heel_strikes_s: tuple[float, ...]
    toe_offs_s: tuple[float, ...]
    heel_strike_indices: tuple[int, ...]
    toe_off_indices: tuple[int, ...]
    note: str = ""


def detect_gait_events_from_grf(
    time_s: np.ndarray,
    vertical_grf_n: np.ndarray,
    threshold_n: float = 20.0,
    min_stance_s: float = 0.25,
) -> GaitEventsResult:
    """Detect heel-strike and toe-off times from measured vertical ground-reaction force."""
    if time_s.size < 10:
        return GaitEventsResult(False, "grf_threshold", (), (), (), (), "Recording too short for gait events")

    contact = vertical_grf_n > threshold_n
    rising = np.where((~contact[:-1]) & contact[1:])[0] + 1
    falling = np.where(contact[:-1] & (~contact[1:]))[0] + 1

    dt = float(np.median(np.diff(time_s)))
    min_samples = max(1, round(min_stance_s / dt)) if dt > 0 else 1

    filtered_hs: list[int] = []
    for idx in rising:
        if not filtered_hs or (idx - filtered_hs[-1]) >= min_samples:
            filtered_hs.append(int(idx))

    filtered_to: list[int] = []
    for idx in falling:
        if not filtered_to or (idx - filtered_to[-1]) >= min_samples:
            filtered_to.append(int(idx))

    detected = len(filtered_hs) >= 2
    note = "" if detected else "Fewer than 2 heel-strikes detected above GRF threshold"
    return GaitEventsResult(
        detected=detected,
        method=f"measured_grf_threshold_{threshold_n:.1f}N",
        heel_strikes_s=tuple(float(time_s[i]) for i in filtered_hs),
        toe_offs_s=tuple(float(time_s[i]) for i in filtered_to),
        heel_strike_indices=tuple(filtered_hs),
        toe_off_indices=tuple(filtered_to),
        note=note,
    )


def detect_gait_events_kinematic(
    time_s: np.ndarray,
    heel_pos_m: np.ndarray,
    pelvis_pos_m: np.ndarray,
    min_stride_s: float = 0.6,
) -> GaitEventsResult:
    """Detect candidate gait events via anterior-posterior heel excursion relative to pelvis."""
    if time_s.size < 20 or not (np.any(np.isfinite(heel_pos_m)) and np.any(np.isfinite(pelvis_pos_m))):
        return GaitEventsResult(False, "kinematic_ap_excursion", (), (), (), (), "Insufficient valid trajectory")

    rel = heel_pos_m - pelvis_pos_m
    # Choose primary horizontal progression axis in X/Z plane (largest variance)
    horiz_var = [float(np.nanvar(rel[:, 0])), float(np.nanvar(rel[:, 2]))]
    axis = 0 if horiz_var[0] >= horiz_var[1] else 2
    signal = rel[:, axis]
    if np.nanstd(signal) < 0.05:
        return GaitEventsResult(
            False,
            "kinematic_ap_excursion",
            (),
            (),
            (),
            (),
            "Heel AP excursion < 0.05 m; no cyclic gait strides detected",
        )

    dt = float(np.median(np.diff(time_s)))
    min_dist = max(5, round(min_stride_s / dt)) if dt > 0 else 10
    hs_peaks, _ = find_peaks(signal, distance=min_dist, prominence=0.05)
    to_peaks, _ = find_peaks(-signal, distance=min_dist, prominence=0.05)

    # Check if progression direction was negative (swap if inverted by walking direction)
    if len(hs_peaks) < 2 and len(to_peaks) >= 2:
        hs_peaks, to_peaks = to_peaks, hs_peaks

    detected = len(hs_peaks) >= 2
    note = "" if detected else "Fewer than 2 kinematic gait heel-strikes detected"
    return GaitEventsResult(
        detected=detected,
        method="kinematic_ap_excursion",
        heel_strikes_s=tuple(float(time_s[i]) for i in hs_peaks),
        toe_offs_s=tuple(float(time_s[i]) for i in to_peaks),
        heel_strike_indices=tuple(int(i) for i in hs_peaks),
        toe_off_indices=tuple(int(i) for i in to_peaks),
        note=note,
    )


def normalize_gait_cycles(
    values: np.ndarray,
    heel_strike_indices: tuple[int, ...],
    n_points: int = 101,
) -> np.ndarray | None:
    """Resample complete strides between consecutive heel-strikes to (n_cycles, n_points, C)."""
    if len(heel_strike_indices) < 2:
        return None
    grid = np.linspace(0.0, 1.0, n_points)
    cycles: list[np.ndarray] = []
    for s, e in itertools.pairwise(heel_strike_indices):
        if e - s < 5:
            continue
        seg = values[s : e + 1]
        src = np.linspace(0.0, 1.0, seg.shape[0])
        interp = np.column_stack([np.interp(grid, src, seg[:, c]) for c in range(seg.shape[1])])
        cycles.append(interp)
    if not cycles:
        return None
    return np.stack(cycles, axis=0)


def compute_kinematic_errors(
    pred: MotionTable,
    ref: MotionTable,
    columns: tuple[str, ...] = LOWER_LIMB_JOINT_COLUMNS,
) -> dict[str, dict[str, float]]:
    """Compute per-joint MAE, RMSE, and RMS jerk comparing predicted vs reference angles."""
    pred_map = {c: idx for idx, c in enumerate(pred.columns)}
    ref_map = {c: idx for idx, c in enumerate(ref.columns)}
    shared = [c for c in columns if c in pred_map and c in ref_map]
    if not shared:
        raise ValueError("No shared joint columns between predicted and reference MotionTables")

    t_start = max(float(pred.time_s[0]), float(ref.time_s[0]))
    t_end = min(float(pred.time_s[-1]), float(ref.time_s[-1]))
    mask = (ref.time_s >= t_start) & (ref.time_s <= t_end)
    t_eval = ref.time_s[mask]
    dt = float(np.median(np.diff(t_eval))) if t_eval.size > 1 else 1.0

    per_joint: dict[str, dict[str, float]] = {}
    rmses: list[float] = []
    maes: list[float] = []
    jerks: list[float] = []

    for col in shared:
        p_raw = pred.data[:, pred_map[col]]
        if not pred.in_degrees:
            p_raw = np.rad2deg(p_raw)
        r_raw = ref.data[mask, ref_map[col]]
        if not ref.in_degrees:
            r_raw = np.rad2deg(r_raw)

        p_interp = np.interp(t_eval, pred.time_s, p_raw)
        diff = p_interp - r_raw
        mae = float(np.mean(np.abs(diff)))
        rmse = float(np.sqrt(np.mean(diff**2)))
        jerk = float(np.sqrt(np.mean(np.diff(p_interp, n=3) ** 2)) / (dt**3)) if t_eval.size > 4 else 0.0
        per_joint[col] = {"mae_deg": mae, "rmse_deg": rmse, "rms_jerk_deg_s3": jerk}
        rmses.append(rmse)
        maes.append(mae)
        jerks.append(jerk)

    per_joint["_summary"] = {
        "mean_mae_deg": float(np.mean(maes)),
        "mean_rmse_deg": float(np.mean(rmses)),
        "max_rmse_deg": float(np.max(rmses)),
        "mean_rms_jerk_deg_s3": float(np.mean(jerks)),
    }
    return per_joint


def lowpass_filter_signals(
    time_s: np.ndarray,
    data: np.ndarray,
    cutoff_hz: float = 6.0,
    order: int = 4,
) -> np.ndarray:
    """Apply zero-phase Butterworth low-pass filtering along axis 0 (returns copy if short)."""
    arr = np.asarray(data, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
        squeeze = True
    else:
        squeeze = False
    if time_s.size < 16 or arr.shape[0] < 16:
        return arr[:, 0].copy() if squeeze else arr.copy()
    dt = float(np.median(np.diff(time_s)))
    if dt <= 0.0:
        return arr[:, 0].copy() if squeeze else arr.copy()
    fs = 1.0 / dt
    nyquist = 0.5 * fs
    if cutoff_hz <= 0.0 or cutoff_hz >= nyquist:
        return arr[:, 0].copy() if squeeze else arr.copy()
    b, a = butter(order, cutoff_hz / nyquist, btype="low")
    padlen = 3 * max(len(a), len(b))
    if arr.shape[0] <= padlen:
        return arr[:, 0].copy() if squeeze else arr.copy()
    out = np.empty_like(arr)
    for col in range(arr.shape[1]):
        series = arr[:, col]
        if np.any(~np.isfinite(series)):
            idx = np.arange(series.size)
            valid = np.isfinite(series)
            if np.sum(valid) < 2:
                out[:, col] = series
                continue
            series = np.interp(idx, idx[valid], series[valid])
        out[:, col] = filtfilt(b, a, series)
    return out[:, 0] if squeeze else out


def compute_spatiotemporal_gait_metrics(
    time_s: np.ndarray,
    heel_strike_indices: tuple[int, ...],
    toe_off_indices: tuple[int, ...],
) -> dict[str, float]:
    """Compute stride time (s), cadence (steps/min), and stance fraction (%) from events."""
    if len(heel_strike_indices) < 2:
        return {
            "n_strides": 0.0,
            "stride_time_s": float("nan"),
            "cadence_steps_per_min": float("nan"),
            "stance_pct": float("nan"),
        }
    stride_durations: list[float] = []
    stance_pcts: list[float] = []
    to_arr = np.asarray(toe_off_indices, dtype=int)
    for hs_a, hs_b in itertools.pairwise(heel_strike_indices):
        dur = float(time_s[hs_b] - time_s[hs_a])
        if dur <= 0.0:
            continue
        stride_durations.append(dur)
        within = to_arr[(to_arr > hs_a) & (to_arr < hs_b)]
        if within.size > 0:
            stance_dur = float(time_s[int(within[0])] - time_s[hs_a])
            stance_pcts.append(100.0 * stance_dur / dur)
    if not stride_durations:
        return {
            "n_strides": 0.0,
            "stride_time_s": float("nan"),
            "cadence_steps_per_min": float("nan"),
            "stance_pct": float("nan"),
        }
    mean_stride = float(np.mean(stride_durations))
    return {
        "n_strides": float(len(stride_durations)),
        "stride_time_s": mean_stride,
        "cadence_steps_per_min": float(120.0 / mean_stride),
        "stance_pct": float(np.mean(stance_pcts)) if stance_pcts else float("nan"),
    }
