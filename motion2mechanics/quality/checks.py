"""Stage-wise biomechanical quality control and uncertainty scoring (Option A)."""

from __future__ import annotations

import numpy as np

from motion2mechanics.camera.video_qc import VideoMetrics
from motion2mechanics.ingest.addb_b3d import AddBTrialData
from motion2mechanics.ingest.opensim_formats import MotionTable
from motion2mechanics.pose.keypoints import KeypointSequence2D
from motion2mechanics.provenance.types import (
    QualitySeverity,
    SessionQAReport,
    StageQCResult,
    WorkflowTrack,
)
from motion2mechanics.reconstruction.triangulation import TriangulationResult

LOWER_LIMB_SEGMENTS: tuple[tuple[str, str], ...] = (
    ("RHip", "RKnee"),
    ("RKnee", "RAnkle"),
    ("LHip", "LKnee"),
    ("LKnee", "LAnkle"),
)

STUDY_LOWER_LIMB_SEGMENTS: tuple[tuple[str, str], ...] = (
    ("RHJC_study", "r_knee_study"),
    ("r_knee_study", "r_ankle_study"),
    ("LHJC_study", "L_knee_study"),
    ("L_knee_study", "L_ankle_study"),
)

ADDB_SEGMENTS: tuple[tuple[str, str], ...] = (
    ("RASI", "RLEP"),
    ("RLEP", "RLML"),
    ("LASI", "LLEP"),
    ("LLEP", "LLML"),
)


def _severity_from_risk(risk: float, warn_thr: float = 0.25, fail_thr: float = 0.60) -> QualitySeverity:
    if risk >= fail_thr:
        return QualitySeverity.FAIL
    if risk >= warn_thr:
        return QualitySeverity.WARN
    return QualitySeverity.PASS


def compute_bone_length_cv(
    markers_m: np.ndarray,
    marker_names: tuple[str, ...],
    segments: tuple[tuple[str, str], ...] = LOWER_LIMB_SEGMENTS,
) -> dict[str, float]:
    """Compute segment length coefficient of variation (%) across frames."""
    idx_map = {n: i for i, n in enumerate(marker_names)}
    cvs: dict[str, float] = {}
    for a, b in segments:
        if a not in idx_map or b not in idx_map:
            continue
        diff = markers_m[:, idx_map[a], :] - markers_m[:, idx_map[b], :]
        dists = np.linalg.norm(diff, axis=1)
        valid = np.isfinite(dists) & (dists > 0.05)
        if np.sum(valid) >= 5:
            mean_len = float(np.mean(dists[valid]))
            std_len = float(np.std(dists[valid]))
            cvs[f"{a}_{b}_cv_pct"] = float((std_len / mean_len) * 100.0)
    return cvs


def assess_video_stage(video_metrics: list[VideoMetrics]) -> StageQCResult:
    """Assess video readability, frame-count/FPS consistency, blur, and exposure."""
    if not video_metrics:
        return StageQCResult(
            stage="video",
            severity=QualitySeverity.FAIL,
            risk_score=1.0,
            warnings=("No video streams inspected",),
        )

    warnings: list[str] = []
    unreadable = [m.camera for m in video_metrics if not m.readable]
    if unreadable:
        warnings.append(f"Unreadable video streams: {unreadable}")

    counts = [m.frame_count for m in video_metrics if m.readable]
    fps_vals = [m.fps for m in video_metrics if m.readable and m.fps > 0]
    min_lap = min((m.min_laplacian_var for m in video_metrics if m.readable), default=0.0)
    mean_lap = float(np.mean([m.mean_laplacian_var for m in video_metrics if m.readable])) if counts else 0.0
    max_clipped = max((m.clipped_fraction for m in video_metrics if m.readable), default=1.0)
    count_spread = (max(counts) - min(counts)) if counts else 0
    fps_spread = (max(fps_vals) - min(fps_vals)) if fps_vals else 0.0

    if count_spread > 15:
        warnings.append(f"Camera frame-count mismatch of {count_spread} frames")
    if fps_spread > 0.5:
        warnings.append(f"Camera FPS mismatch of {fps_spread:.2f} Hz")
    if mean_lap < 60.0:
        warnings.append(f"Low video sharpness (mean Laplacian variance {mean_lap:.1f})")
    if max_clipped > 0.15:
        warnings.append(f"Exposure clipping detected ({max_clipped:.1%} clipped pixels)")

    blur_risk = float(np.clip((80.0 - mean_lap) / 70.0, 0.0, 1.0)) if counts else 1.0
    sync_risk = float(np.clip(count_spread / 30.0, 0.0, 1.0))
    risk = float(np.clip(0.5 * blur_risk + 0.3 * sync_risk + 0.2 * max_clipped, 0.0, 1.0))
    if unreadable:
        risk = 1.0

    return StageQCResult(
        stage="video",
        severity=_severity_from_risk(risk),
        risk_score=risk,
        metrics={
            "mean_laplacian_var": mean_lap,
            "min_laplacian_var": float(min_lap),
            "frame_count_spread": float(count_spread),
            "fps_spread_hz": float(fps_spread),
            "max_clipped_fraction": float(max_clipped),
        },
        warnings=tuple(warnings),
    )


def assess_pose2d_stage(
    views: dict[str, KeypointSequence2D],
    low_conf_threshold: float = 0.30,
    jump_px_threshold: float = 60.0,
) -> StageQCResult:
    """Assess 2D pose keypoint confidence, missing rate, and temporal pixel jumps."""
    warnings: list[str] = []
    confs: list[float] = []
    low_rates: list[float] = []
    jump_rates: list[float] = []

    for cam, seq in views.items():
        c = np.nan_to_num(seq.confidence, nan=0.0)
        confs.append(float(np.mean(c)))
        low_rate = float(np.mean(c < low_conf_threshold))
        low_rates.append(low_rate)

        diffs = np.linalg.norm(np.diff(seq.xy_px, axis=0), axis=2)
        valid_diffs = diffs[np.isfinite(diffs)]
        jump_rate = float(np.mean(valid_diffs > jump_px_threshold)) if valid_diffs.size else 1.0
        jump_rates.append(jump_rate)

        if low_rate > 0.15:
            warnings.append(f"{cam}: {low_rate:.1%} keypoints below confidence {low_conf_threshold:.2f}")
        if jump_rate > 0.03:
            warnings.append(f"{cam}: {jump_rate:.1%} frame jumps exceed {jump_px_threshold:.0f} px")

    mean_conf = float(np.mean(confs)) if confs else 0.0
    max_low_rate = float(np.max(low_rates)) if low_rates else 1.0
    max_jump_rate = float(np.max(jump_rates)) if jump_rates else 1.0

    risk = float(
        np.clip(
            0.45 * max_low_rate / 0.35 + 0.35 * np.clip((0.75 - mean_conf) / 0.45, 0.0, 1.0) + 0.20 * max_jump_rate / 0.10,
            0.0,
            1.0,
        )
    )
    return StageQCResult(
        stage="pose_2d",
        severity=_severity_from_risk(risk),
        risk_score=risk,
        metrics={
            "mean_confidence": mean_conf,
            "max_low_conf_rate": max_low_rate,
            "max_jump_outlier_rate": max_jump_rate,
        },
        warnings=tuple(warnings),
    )


def assess_triangulation_stage(tri: TriangulationResult) -> StageQCResult:
    """Assess 3D triangulation reprojection residuals and missing/interpolated marker rates."""
    valid_err = tri.reprojection_err_px[np.isfinite(tri.reprojection_err_px)]
    mean_err = float(np.mean(valid_err)) if valid_err.size else 999.0
    p95_err = float(np.percentile(valid_err, 95)) if valid_err.size else 999.0
    missing_rate = float(np.mean(tri.missing_mask))

    warnings: list[str] = []
    if mean_err > 12.0:
        warnings.append(f"High triangulation reprojection residual ({mean_err:.1f} px mean, {p95_err:.1f} px p95)")
    if missing_rate > 0.05:
        warnings.append(f"Missing 3D triangulation rate {missing_rate:.1%}")
    if tri.interpolated_fraction > 0.02:
        warnings.append(f"Linear gap interpolation applied to {tri.interpolated_fraction:.1%} marker-frames")

    reproj_risk = float(np.clip((mean_err - 2.2) / 4.5, 0.0, 1.0))
    miss_risk = float(np.clip(missing_rate / 0.35, 0.0, 1.0))
    risk = float(np.clip(0.75 * reproj_risk + 0.25 * miss_risk, 0.0, 1.0))

    return StageQCResult(
        stage="triangulation",
        severity=_severity_from_risk(risk),
        risk_score=risk,
        metrics={
            "mean_reproj_err_px": mean_err,
            "p95_reproj_err_px": p95_err,
            "missing_marker_rate": missing_rate,
            "interpolated_fraction": float(tri.interpolated_fraction),
        },
        warnings=tuple(warnings),
    )


def assess_kinematics_stage(
    markers_m: np.ndarray,
    marker_names: tuple[str, ...],
    mot: MotionTable,
    ik_rms_m: np.ndarray,
    segments: tuple[tuple[str, str], ...] = LOWER_LIMB_SEGMENTS,
) -> StageQCResult:
    """Assess bone-length invariance, OpenSim IK marker RMS, and joint-angle smoothness."""
    cvs = compute_bone_length_cv(markers_m, marker_names, segments=segments)
    mean_bone_cv = float(np.mean(list(cvs.values()))) if cvs else 0.0
    mean_ik_rms_mm = float(np.mean(ik_rms_m) * 1000.0) if ik_rms_m.size else 0.0
    max_ik_rms_mm = float(np.max(ik_rms_m) * 1000.0) if ik_rms_m.size else 0.0

    # Check knee flexion plausibility (healthy human knee angle stays roughly within [-10, 145] deg)
    col_map = {c: idx for idx, c in enumerate(mot.columns)}
    knee_out_of_range = 0.0
    for col in ("knee_angle_r", "knee_angle_l"):
        if col in col_map:
            vals = mot.data[:, col_map[col]]
            if not mot.in_degrees:
                vals = np.rad2deg(vals)
            knee_out_of_range = max(knee_out_of_range, float(np.mean((vals < -15.0) | (vals > 145.0))))

    warnings: list[str] = []
    if mean_bone_cv > 3.5:
        warnings.append(f"Bone-length variability elevated (mean CV {mean_bone_cv:.2f}%)")
    if mean_ik_rms_mm > 30.0:
        warnings.append(f"OpenSim IK marker RMS elevated ({mean_ik_rms_mm:.1f} mm mean, {max_ik_rms_mm:.1f} mm max)")
    if knee_out_of_range > 0.0:
        warnings.append(f"Implausible knee angle ROM observed in {knee_out_of_range:.1%} frames")

    cv_risk = float(np.clip((mean_bone_cv - 3.5) / 2.5, 0.0, 1.0))
    ik_risk = float(np.clip((mean_ik_rms_mm - 17.0) / 10.0, 0.0, 1.0))
    risk = float(np.clip(0.42 * cv_risk + 0.50 * ik_risk + 0.08 * float(knee_out_of_range > 0.0), 0.0, 1.0))

    metrics = {
        "mean_bone_length_cv_pct": mean_bone_cv,
        "ik_mean_marker_rms_mm": mean_ik_rms_mm,
        "ik_max_marker_rms_mm": max_ik_rms_mm,
        "knee_rom_violation_rate": knee_out_of_range,
    }
    metrics.update(cvs)
    return StageQCResult(
        stage="kinematics",
        severity=_severity_from_risk(risk),
        risk_score=risk,
        metrics=metrics,
        warnings=tuple(warnings),
    )


def assess_physics_stage(trial_data: AddBTrialData) -> StageQCResult:
    """Assess AddBiomechanics MissingGRFReason flags and normalized root residuals (Track B only)."""
    bw_n = max(1.0, trial_data.subject.mass_kg * 9.80665)
    bwh_nm = max(1.0, bw_n * trial_data.subject.height_m)

    clean_frac = trial_data.trial.clean_grf_fraction
    flagged_frac = 1.0 - clean_frac
    mean_lin_pct_bw = float(np.mean(trial_data.linear_residual_n) / bw_n * 100.0)
    mean_ang_pct_bwh = float(np.mean(trial_data.angular_residual_nm) / bwh_nm * 100.0)

    warnings: list[str] = []
    if flagged_frac > 0.01:
        warnings.append(
            f"{flagged_frac:.1%} frames flagged by AddBiomechanics MissingGRFReason ({trial_data.trial.missing_grf_counts})"
        )
    if mean_lin_pct_bw > 5.0:
        warnings.append(f"Mean root linear residual {mean_lin_pct_bw:.2f}% BW exceeds 5% BW guideline")
    if mean_ang_pct_bwh > 2.0:
        warnings.append(f"Mean root angular residual {mean_ang_pct_bwh:.2f}% BW*H exceeds 2% guideline")

    risk = float(
        np.clip(
            0.50 * flagged_frac / 0.40 + 0.30 * np.clip(mean_lin_pct_bw / 10.0, 0.0, 1.0) + 0.20 * np.clip(mean_ang_pct_bwh / 5.0, 0.0, 1.0),
            0.0,
            1.0,
        )
    )
    return StageQCResult(
        stage="physics",
        severity=_severity_from_risk(risk),
        risk_score=risk,
        metrics={
            "clean_grf_fraction": clean_frac,
            "flagged_grf_fraction": flagged_frac,
            "mean_linear_residual_pct_bw": mean_lin_pct_bw,
            "mean_angular_residual_pct_bwh": mean_ang_pct_bwh,
        },
        warnings=tuple(warnings),
    )


def aggregate_qa_report(
    run_id: str,
    track: WorkflowTrack,
    subject_id: str,
    trial_id: str,
    stages: list[StageQCResult],
    provenance_summary: dict[str, str],
    notes: tuple[str, ...] = (),
) -> SessionQAReport:
    """Aggregate stage QC results into a unified SessionQAReport."""
    if not stages:
        raise ValueError("At least one StageQCResult is required")
    stage_weights = {
        "video": 0.10,
        "pose_2d": 0.15,
        "triangulation": 0.45,
        "kinematics": 0.40,
        "physics": 0.45,
    }
    weights = np.array([stage_weights.get(s.stage, 0.25) for s in stages], dtype=np.float64)
    scores = np.array([s.risk_score for s in stages], dtype=np.float64)
    composite = float(np.sum(weights * scores) / np.sum(weights))
    if any(s.severity == QualitySeverity.FAIL for s in stages):
        overall = QualitySeverity.FAIL
    elif any(s.severity == QualitySeverity.WARN for s in stages):
        overall = QualitySeverity.WARN
    else:
        overall = QualitySeverity.PASS

    return SessionQAReport(
        run_id=run_id,
        track=track,
        subject_id=subject_id,
        trial_id=trial_id,
        overall_severity=overall,
        composite_risk_score=composite,
        stages=tuple(stages),
        provenance_summary=provenance_summary,
        notes=notes,
    )
