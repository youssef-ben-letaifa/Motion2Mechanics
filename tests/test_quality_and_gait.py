"""Tests for stage-wise QC functions, gait event detection, and pipeline error boundaries."""

from pathlib import Path

import numpy as np
import pytest

from motion2mechanics.camera.video_qc import VideoMetrics
from motion2mechanics.ingest.opensim_formats import MotionTable
from motion2mechanics.kinematics.gait import (
    detect_gait_events_from_grf,
    detect_gait_events_kinematic,
    normalize_gait_cycles,
)
from motion2mechanics.pipelines import TrackARunConfig, run_track_a_pipeline
from motion2mechanics.provenance import QualitySeverity, WorkflowTrack
from motion2mechanics.quality import (
    aggregate_qa_report,
    assess_kinematics_stage,
    assess_video_stage,
)


def test_video_stage_flags_blur_and_sync_mismatch() -> None:
    good = [
        VideoMetrics("Cam0", Path("c0.mov"), True, 300, 30, 60.0, 720, 1280, 350.0, 220.0, 128.0, 0.01),
        VideoMetrics("Cam1", Path("c1.mov"), True, 300, 30, 60.0, 720, 1280, 340.0, 210.0, 125.0, 0.01),
    ]
    assert assess_video_stage(good).severity == QualitySeverity.PASS

    bad = [
        VideoMetrics("Cam0", Path("c0.mov"), True, 300, 30, 60.0, 720, 1280, 20.0, 10.0, 128.0, 0.20),
        VideoMetrics("Cam1", Path("c1.mov"), True, 260, 26, 58.0, 720, 1280, 25.0, 12.0, 125.0, 0.20),
    ]
    res = assess_video_stage(bad)
    assert res.severity == QualitySeverity.FAIL
    assert len(res.warnings) >= 3


def test_kinematics_stage_and_weighted_aggregation() -> None:
    n = 40
    markers = np.zeros((n, 2, 3))
    markers[:, 1, 1] = 0.4 + np.linspace(0.0, 0.15, n)  # huge length drift
    mot = MotionTable(
        "m",
        np.linspace(0.0, 1.0, n),
        np.full((n, 1), 160.0),  # implausible knee ROM > 145 deg
        ("knee_angle_r",),
        in_degrees=True,
    )
    kin = assess_kinematics_stage(
        markers,
        ("RHJC_study", "r_knee_study"),
        mot,
        np.full(n, 0.035),
        segments=(("RHJC_study", "r_knee_study"),),
    )
    assert kin.severity == QualitySeverity.FAIL
    assert kin.metrics["knee_rom_violation_rate"] == 1.0

    qa = aggregate_qa_report(
        "r1",
        WorkflowTrack.VIDEO_TO_KINEMATICS,
        "s1",
        "t1",
        [kin],
        {"joint_angles": "opensim_ik"},
    )
    assert qa.overall_severity == QualitySeverity.FAIL
    assert pytest.approx(qa.composite_risk_score) == kin.risk_score


def test_gait_event_detection_grf_and_kinematic() -> None:
    t = np.linspace(0.0, 3.0, 301)
    vgrf = np.where((np.sin(2.0 * np.pi * t) > 0.0), 800.0, 0.0)
    grf_ev = detect_gait_events_from_grf(t, vgrf, threshold_n=20.0)
    assert grf_ev.detected is True
    assert len(grf_ev.heel_strikes_s) >= 2

    heel = np.column_stack([0.35 * np.sin(2.0 * np.pi * t), np.zeros_like(t), np.zeros_like(t)])
    pelvis = np.zeros_like(heel)
    kin_ev = detect_gait_events_kinematic(t, heel, pelvis)
    assert kin_ev.detected is True
    cycles = normalize_gait_cycles(vgrf[:, None], grf_ev.heel_strike_indices)
    assert cycles is not None and cycles.shape[1:] == (101, 1)

    flat = detect_gait_events_kinematic(t, np.zeros_like(heel), pelvis)
    assert flat.detected is False


def test_track_a_raises_when_configured_augmenter_dir_missing(tmp_path: Path) -> None:
    session_dir = Path("data/opencap_test_data/Data/sync_2-cameras")
    if not session_dir.is_dir():
        pytest.skip("OpenCap test data not downloaded")
    with pytest.raises(FileNotFoundError, match="MarkerAugmenter"):
        run_track_a_pipeline(
            TrackARunConfig(
                session_dir=session_dir,
                output_dir=tmp_path,
                augmenter_lstm_dir=tmp_path / "missing_lstm",
                inspect_videos=False,
            )
        )
