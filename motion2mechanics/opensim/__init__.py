"""OpenSim integration package."""

from motion2mechanics.opensim.api_adapter import (
    IDRunResult,
    IKRunResult,
    ModelSummary,
    inspect_model,
    register_geometry_dir,
    run_inverse_dynamics,
    run_inverse_kinematics,
    write_ik_compatible_mot,
)
from motion2mechanics.opensim.cli_adapter import OpenSimCLIRun, find_opensim_cmd, run_opensim_cmd

__all__ = [
    "IDRunResult",
    "IKRunResult",
    "ModelSummary",
    "OpenSimCLIRun",
    "find_opensim_cmd",
    "inspect_model",
    "register_geometry_dir",
    "run_inverse_dynamics",
    "run_inverse_kinematics",
    "run_opensim_cmd",
    "write_ik_compatible_mot",
]
