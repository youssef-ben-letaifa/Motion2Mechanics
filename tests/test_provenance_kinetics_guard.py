"""Tests for strict provenance boundaries and kinetics force-plate guards."""

import pytest

from motion2mechanics.kinetics import ProvenanceViolationError, require_measured_external_forces
from motion2mechanics.provenance import QualitySeverity, StageQCResult, WorkflowTrack


def test_kinetics_guard_refuses_video_only_track() -> None:
    with pytest.raises(ProvenanceViolationError, match="do not measure ground-reaction forces"):
        require_measured_external_forces(WorkflowTrack.VIDEO_TO_KINEMATICS, has_measured_force_plates=False)


def test_kinetics_guard_allows_track_b_with_force_plates() -> None:
    require_measured_external_forces(WorkflowTrack.MOCAP_TO_BIOMECHANICS, has_measured_force_plates=True)


def test_stage_qc_result_validates_risk_bounds() -> None:
    with pytest.raises(ValueError, match="risk_score"):
        StageQCResult(stage="video", severity=QualitySeverity.FAIL, risk_score=1.5)
