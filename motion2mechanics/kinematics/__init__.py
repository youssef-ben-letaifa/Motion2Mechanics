"""Coordinate frames, SI unit conversions, gait events, and kinematic metrics."""

from motion2mechanics.kinematics.frames import (
    CAMERA_OPTICAL_FRAME,
    OPENSIM_WORLD_FRAME,
    RigidTransform,
    deg_to_rad,
    length_to_meters,
    rad_to_deg,
)
from motion2mechanics.kinematics.gait import (
    LOWER_LIMB_JOINT_COLUMNS,
    GaitEventsResult,
    compute_kinematic_errors,
    detect_gait_events_from_grf,
    detect_gait_events_kinematic,
    normalize_gait_cycles,
)

__all__ = [
    "CAMERA_OPTICAL_FRAME",
    "LOWER_LIMB_JOINT_COLUMNS",
    "OPENSIM_WORLD_FRAME",
    "GaitEventsResult",
    "RigidTransform",
    "compute_kinematic_errors",
    "deg_to_rad",
    "detect_gait_events_from_grf",
    "detect_gait_events_kinematic",
    "length_to_meters",
    "normalize_gait_cycles",
    "rad_to_deg",
]
