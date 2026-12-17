"""OpenSim 4.6 Python API adapter for model inspection, Inverse Kinematics, and Inverse Dynamics."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import opensim as osim

from motion2mechanics.ingest.opensim_formats import (
    MotionTable,
    read_mot_or_sto,
    read_trc,
    write_mot,
)

DEFAULT_GEOMETRY_DIR = Path(r"C:\OpenSim 4.6\Geometry")


def register_geometry_dir(geometry_dir: Path | None = None) -> None:
    """Register OpenSim Geometry search paths once for cleaner model loading."""
    candidates = [
        geometry_dir,
        Path(os.environ["OPENSIM_HOME"]) / "Geometry" if "OPENSIM_HOME" in os.environ else None,
        DEFAULT_GEOMETRY_DIR,
    ]
    for path in candidates:
        if path is not None and path.is_dir():
            osim.ModelVisualizer.addDirToGeometrySearchPaths(str(path))
            return


@dataclass(frozen=True)
class ModelSummary:
    """Summary of an OpenSim musculoskeletal model."""

    name: str
    num_bodies: int
    num_joints: int
    num_coordinates: int
    num_markers: int
    num_muscles: int
    body_names: tuple[str, ...]
    coordinate_names: tuple[str, ...]
    marker_names: tuple[str, ...]


@dataclass(frozen=True)
class IKRunResult:
    """Outputs and error metrics from an OpenSim InverseKinematicsTool run."""

    motion_table: MotionTable
    marker_error_rms_m: np.ndarray
    marker_error_max_m: np.ndarray
    mean_rms_m: float
    max_rms_m: float
    output_mot_path: Path


@dataclass(frozen=True)
class IDRunResult:
    """Outputs from an OpenSim InverseDynamicsTool run with external loads."""

    torques_table: MotionTable
    output_sto_path: Path


def inspect_model(model_path: Path) -> ModelSummary:
    """Load an .osim model and summarize its bodies, coordinates, markers, and muscles."""
    register_geometry_dir()
    model = osim.Model(str(model_path))
    body_set = model.getBodySet()
    coord_set = model.getCoordinateSet()
    marker_set = model.getMarkerSet()
    muscles = model.getMuscles()
    return ModelSummary(
        name=model.getName(),
        num_bodies=body_set.getSize(),
        num_joints=model.getJointSet().getSize(),
        num_coordinates=coord_set.getSize(),
        num_markers=marker_set.getSize(),
        num_muscles=muscles.getSize(),
        body_names=tuple(body_set.get(i).getName() for i in range(body_set.getSize())),
        coordinate_names=tuple(coord_set.get(i).getName() for i in range(coord_set.getSize())),
        marker_names=tuple(marker_set.get(i).getName() for i in range(marker_set.getSize())),
    )


def run_inverse_kinematics(
    model_path: Path,
    trc_path: Path,
    output_mot_path: Path,
    start_time_s: float | None = None,
    end_time_s: float | None = None,
    marker_weights: dict[str, float] | None = None,
    setup_xml_path: Path | None = None,
    report_errors: bool = True,
) -> IKRunResult:
    """Run OpenSim 4.6 InverseKinematicsTool on a .trc marker file."""
    register_geometry_dir()
    trc = read_trc(trc_path)
    t0 = float(trc.time_s[0]) if start_time_s is None else float(start_time_s)
    t1 = float(trc.time_s[-1]) if end_time_s is None else float(end_time_s)

    model = osim.Model(str(model_path))
    model_markers = {
        model.getMarkerSet().get(i).getName() for i in range(model.getMarkerSet().getSize())
    }
    trc_markers = set(trc.marker_names)
    matched_markers = sorted(model_markers & trc_markers)
    if not matched_markers:
        raise ValueError(
            f"No overlapping markers between model ({len(model_markers)}) and TRC ({len(trc_markers)})"
        )

    output_mot_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="m2m_ik_", ignore_cleanup_errors=True) as tmp_dir:
        tmp_path = Path(tmp_dir)
        ik = osim.InverseKinematicsTool()
        ik.setName("motion2mechanics_ik")
        ik.setModel(model)
        ik.setMarkerDataFileName(str(trc_path.resolve()))
        ik.setStartTime(t0)
        ik.setEndTime(t1)
        ik.setOutputMotionFileName(str(output_mot_path.resolve()))
        ik.set_report_errors(report_errors)
        ik.set_report_marker_locations(False)

        task_set = ik.getIKTaskSet()
        for name in matched_markers:
            task = osim.IKMarkerTask()
            task.setName(name)
            w = 1.0 if marker_weights is None else float(marker_weights.get(name, 1.0))
            task.setApply(w > 0.0)
            task.setWeight(max(w, 0.0))
            task_set.cloneAndAppend(task)

        if setup_xml_path is not None:
            setup_xml_path.parent.mkdir(parents=True, exist_ok=True)
            ik.printToXML(str(setup_xml_path.resolve()))

        # OpenSim writes _ik_marker_errors.sto into the current directory or results dir.
        ik.setResultsDir(str(tmp_path))
        old_cwd = Path.cwd()
        try:
            os.chdir(tmp_path)
            ok = ik.run()
        finally:
            os.chdir(old_cwd)
        if not ok:
            raise RuntimeError(f"OpenSim InverseKinematicsTool failed for {trc_path}")

        err_candidates = list(tmp_path.glob("*marker_errors.sto"))
        if err_candidates:
            err_table = read_mot_or_sto(err_candidates[0])
            col_map = {c: idx for idx, c in enumerate(err_table.columns)}
            rms_col = err_table.data[:, col_map["marker_error_RMS"]] if "marker_error_RMS" in col_map else np.zeros(len(err_table.time_s))
            max_col = err_table.data[:, col_map["marker_error_max"]] if "marker_error_max" in col_map else np.zeros(len(err_table.time_s))
        else:
            rms_col = np.zeros(len(trc.time_s))
            max_col = np.zeros(len(trc.time_s))

    mot_table = read_mot_or_sto(output_mot_path)
    return IKRunResult(
        motion_table=mot_table,
        marker_error_rms_m=rms_col,
        marker_error_max_m=max_col,
        mean_rms_m=float(np.mean(rms_col)) if rms_col.size else 0.0,
        max_rms_m=float(np.max(rms_col)) if rms_col.size else 0.0,
        output_mot_path=output_mot_path,
    )


def run_inverse_dynamics(
    model_path: Path,
    coordinates_mot_path: Path,
    external_loads_mot_path: Path,
    applied_to_bodies: tuple[str, ...],
    force_prefixes: tuple[str, ...],
    point_prefixes: tuple[str, ...],
    torque_prefixes: tuple[str, ...],
    output_sto_path: Path,
    lowpass_cutoff_hz: float = 6.0,
) -> IDRunResult:
    """Run OpenSim 4.6 InverseDynamicsTool with explicit measured external forces."""
    if not (len(applied_to_bodies) == len(force_prefixes) == len(point_prefixes) == len(torque_prefixes)):
        raise ValueError("External force specifications must all have matching lengths")
    if not applied_to_bodies:
        raise ValueError("Inverse dynamics requires at least one measured external force source")

    register_geometry_dir()
    coords = read_mot_or_sto(coordinates_mot_path)
    output_sto_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="m2m_id_", ignore_cleanup_errors=True) as tmp_dir:
        tmp_path = Path(tmp_dir)
        ext_loads = osim.ExternalLoads()
        ext_loads.setDataFileName(str(external_loads_mot_path.resolve()))
        for idx, body_name in enumerate(applied_to_bodies):
            ef = osim.ExternalForce()
            ef.setName(f"external_force_{idx}_{body_name}")
            ef.set_applied_to_body(body_name)
            ef.set_force_expressed_in_body("ground")
            ef.set_point_expressed_in_body("ground")
            ef.set_force_identifier(force_prefixes[idx])
            ef.set_point_identifier(point_prefixes[idx])
            ef.set_torque_identifier(torque_prefixes[idx])
            ext_loads.cloneAndAppend(ef)

        ext_xml = tmp_path / "external_loads.xml"
        ext_loads.printToXML(str(ext_xml))

        id_tool = osim.InverseDynamicsTool()
        id_tool.setName("motion2mechanics_id")
        id_tool.setModelFileName(str(model_path.resolve()))
        id_tool.setCoordinatesFileName(str(coordinates_mot_path.resolve()))
        id_tool.setExternalLoadsFileName(str(ext_xml))
        id_tool.setStartTime(float(coords.time_s[0]))
        id_tool.setEndTime(float(coords.time_s[-1]))
        if lowpass_cutoff_hz > 0:
            id_tool.setLowpassCutoffFrequency(float(lowpass_cutoff_hz))
        id_tool.setResultsDir(str(output_sto_path.parent.resolve()))
        id_tool.setOutputGenForceFileName(output_sto_path.name)

        excluded = osim.ArrayStr()
        excluded.append("Muscles")
        id_tool.setExcludedForces(excluded)

        old_cwd = Path.cwd()
        try:
            os.chdir(tmp_path)
            ok = id_tool.run()
        finally:
            os.chdir(old_cwd)
        if not ok:
            raise RuntimeError(f"OpenSim InverseDynamicsTool failed for {coordinates_mot_path}")

    torques = read_mot_or_sto(output_sto_path)
    return IDRunResult(torques_table=torques, output_sto_path=output_sto_path)


def write_ik_compatible_mot(
    path: Path,
    name: str,
    time_s: np.ndarray,
    positions_rad: np.ndarray,
    coord_names: tuple[str, ...],
) -> Path:
    """Export SI coordinate arrays to an OpenSim .mot file with degrees for rotational DOFs."""
    from motion2mechanics.ingest.opensim_formats import coordinate_angles_to_degrees

    deg_arr = coordinate_angles_to_degrees(positions_rad, coord_names)
    return write_mot(path, name=name, time_s=time_s, data=deg_arr, columns=coord_names, in_degrees=True)
