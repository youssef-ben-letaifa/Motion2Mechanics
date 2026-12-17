"""Core domain types and provenance labels for Motion2Mechanics."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class WorkflowTrack(str, Enum):
    """Separates video-derived kinematics from optical mocap/force-plate biomechanics."""

    VIDEO_TO_KINEMATICS = "track_a_video_to_kinematics"
    MOCAP_TO_BIOMECHANICS = "track_b_mocap_to_biomechanics"


class ProvenanceTag(str, Enum):
    """Explicit physical provenance attached to every biomechanical signal."""

    MEASURED = "measured"
    ESTIMATED_FROM_VIDEO = "estimated_from_video"
    OPENSIM_IK = "opensim_ik"
    OPENSIM_ID = "opensim_id"
    PREDICTED_MODEL = "predicted_model"
    SIMULATED_MODEL_DERIVED = "simulated_model_derived"


class QualitySeverity(str, Enum):
    """Outcome severity for a quality-control stage or check."""

    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


@dataclass(frozen=True)
class TimeSeriesSignal:
    """Typed SI-unit time-series container with explicit coordinate frame and provenance."""

    name: str
    time_s: np.ndarray
    values: np.ndarray
    columns: tuple[str, ...]
    unit: str
    coordinate_frame: str
    provenance: ProvenanceTag
    source: str

    def __post_init__(self) -> None:
        if self.time_s.ndim != 1:
            raise ValueError(f"{self.name}: time_s must be 1D, got shape {self.time_s.shape}")
        if self.values.ndim != 2:
            raise ValueError(f"{self.name}: values must be 2D, got shape {self.values.shape}")
        if self.values.shape[0] != self.time_s.shape[0]:
            raise ValueError(
                f"{self.name}: row count mismatch ({self.values.shape[0]} vs {self.time_s.shape[0]})"
            )
        if self.values.shape[1] != len(self.columns):
            raise ValueError(
                f"{self.name}: column count mismatch ({self.values.shape[1]} vs {len(self.columns)})"
            )


@dataclass(frozen=True)
class StageQCResult:
    """Quality-control output for one pipeline stage."""

    stage: str
    severity: QualitySeverity
    risk_score: float
    metrics: dict[str, float] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not (0.0 <= self.risk_score <= 1.0):
            raise ValueError(f"risk_score must be in [0, 1], got {self.risk_score}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "severity": self.severity.value,
            "risk_score": float(self.risk_score),
            "metrics": {k: float(v) for k, v in self.metrics.items()},
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class SessionQAReport:
    """Aggregated quality-control report across all executed stages."""

    run_id: str
    track: WorkflowTrack
    subject_id: str
    trial_id: str
    overall_severity: QualitySeverity
    composite_risk_score: float
    stages: tuple[StageQCResult, ...]
    provenance_summary: dict[str, str]
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "track": self.track.value,
            "subject_id": self.subject_id,
            "trial_id": self.trial_id,
            "overall_severity": self.overall_severity.value,
            "composite_risk_score": float(self.composite_risk_score),
            "stages": [stage.to_dict() for stage in self.stages],
            "provenance_summary": dict(self.provenance_summary),
            "notes": list(self.notes),
            "disclaimer": "Research software output only. Not a certified medical or diagnostic device.",
        }
