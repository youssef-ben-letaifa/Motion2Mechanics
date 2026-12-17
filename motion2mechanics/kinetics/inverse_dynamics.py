"""Kinetics and OpenSim Inverse Dynamics with strict measured-force provenance guards."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import opensim as osim

from motion2mechanics.ingest.addb_b3d import AddBTrialData, export_addb_trial_opensim
from motion2mechanics.opensim.api_adapter import register_geometry_dir, run_inverse_dynamics
from motion2mechanics.provenance.types import ProvenanceTag, WorkflowTrack

GRAVITY_M_S2 = 9.80665


class ProvenanceViolationError(RuntimeError):
    """Raised when kinetics or ground-reaction forces are requested without valid force inputs."""


def require_measured_external_forces(
    track: WorkflowTrack,
    has_measured_force_plates: bool,
) -> None:
    """Enforce that joint moments are never computed or labeled from unvalidated video alone."""
    if track == WorkflowTrack.VIDEO_TO_KINEMATICS and not has_measured_force_plates:
        raise ProvenanceViolationError(
            "Video-only Track A runs do not measure ground-reaction forces; "
            "refusing to compute or label inverse-dynamics joint moments without measured force plates."
        )
    if not has_measured_force_plates:
        raise ProvenanceViolationError(
            "Measured external force-plate inputs are absent; inverse dynamics cannot be executed."
        )


@dataclass(frozen=True)
class KineticsAuditResult:
    """Comparison of OpenSim 4.6 Inverse Dynamics against AddBiomechanics dynamics pass."""

    trial_name: str
    n_frames: int
    clean_grf_fraction: float
    joint_moment_rmse_nm: dict[str, float]
    joint_moment_rmse_pct_bwh: dict[str, float]
    mean_moment_rmse_nm: float
    mean_moment_rmse_pct_bwh: float
    clean_frame_moment_rmse_nm: float | None
    flagged_frame_moment_rmse_nm: float | None
    provenance: ProvenanceTag = ProvenanceTag.OPENSIM_ID


def evaluate_addb_trial_kinetics(
    trial_data: AddBTrialData,
    lowpass_cutoff_hz: float = -1.0,
) -> KineticsAuditResult:
    """Reproduce OpenSim 4.6 Inverse Dynamics for an AddBiomechanics trial and audit residuals."""
    require_measured_external_forces(
        WorkflowTrack.MOCAP_TO_BIOMECHANICS,
        has_measured_force_plates=trial_data.trial.num_force_plates > 0,
    )

    register_geometry_dir()
    with tempfile.TemporaryDirectory(prefix="m2m_kinetics_", ignore_cleanup_errors=True) as tmp_dir:
        tmp = Path(tmp_dir)
        osim_path = tmp / f"{trial_data.trial.name}.osim"
        osim_path.write_text(trial_data.model_osim_text, encoding="utf-8")

        model = osim.Model(str(osim_path))
        state = model.initSystem()
        free_coords = tuple(
            model.getCoordinateSet().get(i).getName()
            for i in range(model.getCoordinateSet().getSize())
            if not model.getCoordinateSet().get(i).isDependent(state)
        )

        exported = export_addb_trial_opensim(trial_data, tmp, free_coords)
        coords_path = exported["addb_mot"]

        bodies = trial_data.subject.ground_contact_bodies
        force_prefixes = tuple(f"{b}_force_v" for b in bodies)
        point_prefixes = tuple(f"{b}_force_p" for b in bodies)
        torque_prefixes = tuple(f"{b}_torque_" for b in bodies)

        id_res = run_inverse_dynamics(
            model_path=osim_path,
            coordinates_mot_path=coords_path,
            external_loads_mot_path=exported["grf_mot"],
            applied_to_bodies=bodies,
            force_prefixes=force_prefixes,
            point_prefixes=point_prefixes,
            torque_prefixes=torque_prefixes,
            output_sto_path=tmp / f"{trial_data.trial.name}_id.sto",
            lowpass_cutoff_hz=lowpass_cutoff_hz,
        )

    bw_n = trial_data.subject.mass_kg * GRAVITY_M_S2
    bwh_nm = bw_n * trial_data.subject.height_m
    id_map = {c: idx for idx, c in enumerate(id_res.torques_table.columns)}

    # Trim 8 boundary samples where numerical spline derivatives have boundary artifacts.
    n_frames = trial_data.time_s.shape[0]
    sl = slice(8, -8) if n_frames > 32 else slice(0, n_frames)
    reasons = np.array(trial_data.missing_grf_reasons[sl])
    clean_mask = reasons == "notMissingGRF"
    flagged_mask = ~clean_mask

    target_joints = (
        "hip_flexion_r",
        "hip_adduction_r",
        "knee_angle_r",
        "ankle_angle_r",
        "hip_flexion_l",
        "hip_adduction_l",
        "knee_angle_l",
        "ankle_angle_l",
    )
    rmse_nm: dict[str, float] = {}
    rmse_bwh: dict[str, float] = {}
    clean_joint_rmses: list[float] = []
    flagged_joint_rmses: list[float] = []

    for di, cname in enumerate(free_coords):
        if cname not in target_joints:
            continue
        col_key = f"{cname}_moment"
        if col_key not in id_map:
            continue
        diff = id_res.torques_table.data[sl, id_map[col_key]] - trial_data.tau_nm[sl, di]
        err = float(np.sqrt(np.mean(diff**2)))
        rmse_nm[cname] = err
        rmse_bwh[cname] = float((err / bwh_nm) * 100.0) if bwh_nm > 0 else 0.0
        if np.any(clean_mask):
            clean_joint_rmses.append(float(np.sqrt(np.mean(diff[clean_mask] ** 2))))
        if np.any(flagged_mask):
            flagged_joint_rmses.append(float(np.sqrt(np.mean(diff[flagged_mask] ** 2))))

    clean_rmse = float(np.mean(clean_joint_rmses)) if clean_joint_rmses else None
    flagged_rmse = float(np.mean(flagged_joint_rmses)) if flagged_joint_rmses else None

    return KineticsAuditResult(
        trial_name=trial_data.trial.name,
        n_frames=n_frames,
        clean_grf_fraction=trial_data.trial.clean_grf_fraction,
        joint_moment_rmse_nm=rmse_nm,
        joint_moment_rmse_pct_bwh=rmse_bwh,
        mean_moment_rmse_nm=float(np.mean(list(rmse_nm.values()))) if rmse_nm else 0.0,
        mean_moment_rmse_pct_bwh=float(np.mean(list(rmse_bwh.values()))) if rmse_bwh else 0.0,
        clean_frame_moment_rmse_nm=clean_rmse,
        flagged_frame_moment_rmse_nm=flagged_rmse,
    )
