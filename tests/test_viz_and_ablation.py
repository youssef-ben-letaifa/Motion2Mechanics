"""Tests for Butterworth filtering, spatiotemporal gait metrics, LOPO ablation, and 3D visuals."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from plotly.graph_objects import Figure

from motion2mechanics.evaluation.track_a_benchmark import run_track_a_ablation_and_lopo
from motion2mechanics.ingest.opensim_formats import TRCData
from motion2mechanics.kinematics.gait import (
    compute_spatiotemporal_gait_metrics,
    lowpass_filter_signals,
)
from motion2mechanics.visualization.viz3d import (
    build_track_a_3d_figure,
    save_interactive_3d_html,
)


def test_lowpass_filter_attenuates_high_frequency_noise_and_handles_short_arrays() -> None:
    fs = 60.0
    t = np.arange(180) / fs
    clean = 20.0 * np.sin(2.0 * np.pi * 1.0 * t)
    noisy = clean + 4.0 * np.sin(2.0 * np.pi * 22.0 * t)
    filtered = lowpass_filter_signals(t, noisy, cutoff_hz=6.0)
    assert filtered.shape == noisy.shape
    err_raw = float(np.sqrt(np.mean((noisy[20:-20] - clean[20:-20]) ** 2)))
    err_filt = float(np.sqrt(np.mean((filtered[20:-20] - clean[20:-20]) ** 2)))
    assert err_filt < 0.25 * err_raw

    short_t = np.arange(10) / fs
    short_x = np.ones((10, 2))
    out_short = lowpass_filter_signals(short_t, short_x, cutoff_hz=6.0)
    assert np.allclose(out_short, short_x)


def test_compute_spatiotemporal_gait_metrics() -> None:
    t = np.linspace(0.0, 3.0, 301)  # dt = 0.01 s
    hs = (0, 100, 200)  # exact 1.0 s stride -> 120.0 steps/min
    to = (60, 160)  # exact 60.0% stance
    metrics = compute_spatiotemporal_gait_metrics(t, hs, to)
    assert metrics["n_strides"] == 2.0
    assert abs(metrics["stride_time_s"] - 1.0) < 1e-6
    assert abs(metrics["cadence_steps_per_min"] - 120.0) < 1e-6
    assert abs(metrics["stance_pct"] - 60.0) < 1e-6

    empty_m = compute_spatiotemporal_gait_metrics(t, (0,), ())
    assert empty_m["n_strides"] == 0.0
    assert np.isnan(empty_m["stride_time_s"])


def test_run_track_a_ablation_and_lopo_synthetic(tmp_path: Path) -> None:
    rows = [
        {
            "condition_id": "baseline",
            "family": "baseline",
            "severity_param": 0.0,
            "desync_frames": 0,
            "dropout_rate": 0.0,
            "pixel_jitter_px": 0.0,
            "mean_2d_conf": 0.90,
            "conf_risk_only": 0.10,
            "reproj_err_px": 2.0,
            "missing_marker_rate": 0.0,
            "bone_length_cv_pct": 3.0,
            "ik_marker_rms_mm": 16.0,
            "composite_risk_score": 0.08,
            "overall_severity": "pass",
            "marker_rmse_vs_ref_mm": 2.1,
            "joint_mae_deg": 1.9,
            "joint_rmse_deg": 2.2,
            "joint_max_rmse_deg": 3.5,
            "rms_jerk_deg_s3": 120.0,
        }
    ]
    for fam, vals in (("desync", (1.0, 2.0, 4.0, 6.0)), ("dropout", (0.05, 0.15, 0.25)), ("jitter", (2.0, 5.0, 10.0))):
        for v in vals:
            bad = (fam == "desync" and v >= 3.0) or (fam == "jitter" and v >= 5.0)
            rows.append(
                {
                    "condition_id": f"{fam}_{v}",
                    "family": fam,
                    "severity_param": float(v),
                    "desync_frames": int(v) if fam == "desync" else 0,
                    "dropout_rate": float(v) if fam == "dropout" else 0.0,
                    "pixel_jitter_px": float(v) if fam == "jitter" else 0.0,
                    "mean_2d_conf": 0.88,
                    "conf_risk_only": 0.12,
                    "reproj_err_px": 9.0 if bad else 2.4,
                    "missing_marker_rate": float(v) if fam == "dropout" else 0.0,
                    "bone_length_cv_pct": 6.5 if bad else 3.2,
                    "ik_marker_rms_mm": 24.0 if bad else 17.2,
                    "composite_risk_score": 0.65 if bad else 0.15,
                    "overall_severity": "warn" if bad else "pass",
                    "marker_rmse_vs_ref_mm": 12.0 if bad else 2.5,
                    "joint_mae_deg": 4.2 if bad else 2.1,
                    "joint_rmse_deg": 5.0 if bad else 2.4,
                    "joint_max_rmse_deg": 8.0 if bad else 3.8,
                    "rms_jerk_deg_s3": 800.0 if fam == "jitter" else 180.0,
                }
            )
    pd.DataFrame(rows).to_csv(tmp_path / "track_a_perturbations.csv", index=False)
    rep = run_track_a_ablation_and_lopo(tmp_path, error_threshold_deg=3.0)
    assert rep["stage_ablation"]["reproj_err_px"]["auroc"] > 0.9
    assert rep["lopo_cv_physical_3"]["pooled_oof_auroc"] > 0.85
    assert (tmp_path / "track_a_ablation_lopo.json").is_file()


def test_build_track_a_3d_figure_and_save_html(tmp_path: Path) -> None:
    names = ("Neck", "midHip", "RHip", "RKnee", "RAnkle", "RHeel", "LHip", "LKnee", "LAnkle", "LHeel", "r_knee_study")
    pts = np.zeros((20, len(names), 3), dtype=float)
    pts[:, :, 1] = 1.0
    pts[:, 0, 0] = np.linspace(0.0, 1.0, 20)
    trc = TRCData(
        time_s=np.arange(20) / 60.0,
        markers_m=pts,
        marker_names=names,
        data_rate_hz=60.0,
        original_units="m",
    )
    fig = build_track_a_3d_figure(trc, max_frames=10, stride=1)
    assert isinstance(fig, Figure)
    assert len(fig.frames) == 10
    html_path = save_interactive_3d_html(fig, tmp_path / "scene.html")
    assert html_path.is_file()
    assert html_path.stat().st_size > 10000


def test_match_videos_to_keypoints_detects_swapped_cameras(tmp_path: Path) -> None:
    import cv2

    from motion2mechanics.camera.video_qc import match_videos_to_keypoints

    w, h, n = 160, 120, 24
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    p0 = tmp_path / "cam0.avi"
    p1 = tmp_path / "cam1.avi"
    w0 = cv2.VideoWriter(str(p0), fourcc, 30.0, (w, h))
    w1 = cv2.VideoWriter(str(p1), fourcc, 30.0, (w, h))

    # Cam0 video moves right-to-left (130 -> 30); Cam1 video moves left-to-right (30 -> 130)
    xs_0 = np.linspace(130, 30, n)
    xs_1 = np.linspace(30, 130, n)
    for x0, x1 in zip(xs_0, xs_1):
        f0 = np.zeros((h, w, 3), dtype=np.uint8)
        f1 = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.circle(f0, (round(x0), 60), 10, (255, 255, 255), -1)
        cv2.circle(f1, (round(x1), 60), 10, (255, 255, 255), -1)
        w0.write(f0)
        w1.write(f1)
    w0.release()
    w1.release()

    # Keypoints intentionally match opposite videos
    kp0 = np.repeat(np.column_stack([xs_1, np.full(n, 60.0)])[:, None, :], 3, axis=1)
    kp1 = np.repeat(np.column_stack([xs_0, np.full(n, 60.0)])[:, None, :], 3, axis=1)
    mapping, swapped = match_videos_to_keypoints({"Cam0": p0, "Cam1": p1}, {"Cam0": kp0, "Cam1": kp1})
    assert swapped is True
    assert mapping == {"Cam0": "Cam1", "Cam1": "Cam0"}
