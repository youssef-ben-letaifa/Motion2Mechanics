"""Pure-Python Protobuf reader for AddBiomechanics / NimblePhysics .b3d archives."""

from __future__ import annotations

import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from motion2mechanics.ingest.opensim_formats import write_mot, write_trc
from motion2mechanics.provenance.types import ProvenanceTag

_PROTO_DIR = Path(__file__).resolve().parent / "_proto"
if str(_PROTO_DIR) not in sys.path:
    sys.path.insert(0, str(_PROTO_DIR))

import SubjectOnDisk_pb2 as _pb


@dataclass(frozen=True)
class TrialSummary:
    """Header-level metadata and GRF quality summary for one .b3d trial segment."""

    trial_index: int
    name: str
    original_name: str
    split_index: int
    length: int
    timestep_s: float
    sample_rate_hz: float
    num_force_plates: int
    trial_type: str
    detected_features: tuple[str, ...]
    clean_grf_frames: int
    clean_grf_fraction: float
    missing_grf_counts: dict[str, int]


@dataclass(frozen=True)
class SubjectMetadata:
    """Top-level subject metadata extracted from a .b3d header."""

    path: Path
    version: int
    num_dofs: int
    num_trials: int
    biological_sex: str
    height_m: float
    mass_kg: float
    age_years: int
    passes: tuple[str, ...]
    ground_contact_bodies: tuple[str, ...]
    marker_names: tuple[str, ...]
    href: str
    notes: str
    trials: tuple[TrialSummary, ...]


@dataclass(frozen=True)
class AddBTrialData:
    """Decoded frame arrays for one trial segment and processing pass."""

    subject: SubjectMetadata
    trial: TrialSummary
    pass_index: int
    pass_name: str
    time_s: np.ndarray
    markers_m: np.ndarray  # (T, M, 3), provenance: measured
    raw_fp_force_n: np.ndarray  # (T, P, 3), provenance: measured
    raw_fp_cop_m: np.ndarray  # (T, P, 3), provenance: measured
    raw_fp_torque_nm: np.ndarray  # (T, P, 3), provenance: measured
    pos_rad: np.ndarray  # (T, D), provenance: simulated_model_derived
    vel_rad_s: np.ndarray  # (T, D)
    acc_rad_s2: np.ndarray  # (T, D)
    tau_nm: np.ndarray  # (T, D)
    ground_contact_force_n: np.ndarray  # (T, C, 3)
    ground_contact_cop_m: np.ndarray  # (T, C, 3)
    ground_contact_torque_nm: np.ndarray  # (T, C, 3)
    root_residual_wrench: np.ndarray  # (T, 6) -> [torque(3), force(3)] in root frame
    missing_grf_reasons: tuple[str, ...]
    marker_rms_m: np.ndarray
    linear_residual_n: np.ndarray
    angular_residual_nm: np.ndarray
    model_osim_text: str


class AddBSubjectReader:
    """Non-destructive random-access reader for AddBiomechanics .b3d files."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f".b3d file not found: {self.path}")

        with self.path.open("rb") as handle:
            header_size = struct.unpack("<q", handle.read(8))[0]
            header_bytes = handle.read(header_size)

        self._header = _pb.SubjectOnDiskHeader()
        self._header.ParseFromString(header_bytes)
        self._data_start = 8 + header_size
        self._num_passes = len(self._header.passes)
        self._frame_stride = (
            self._header.raw_sensor_frame_size
            + self._num_passes * self._header.processing_pass_frame_size
        )
        self._trial_start_frames: list[int] = []
        cursor = 0
        for th in self._header.trial_header:
            self._trial_start_frames.append(cursor)
            cursor += th.trial_length

    def metadata(self) -> SubjectMetadata:
        """Return header metadata and per-trial GRF quality breakdowns."""
        trials: list[TrialSummary] = []
        for idx, th in enumerate(self._header.trial_header):
            counts: dict[str, int] = {}
            for code in th.missing_GRF_reason:
                label = _pb.MissingGRFReason.Name(code)
                counts[label] = counts.get(label, 0) + 1
            clean = counts.get("notMissingGRF", 0)
            frac = float(clean / th.trial_length) if th.trial_length > 0 else 0.0
            dt = float(th.trial_timestep)
            trials.append(
                TrialSummary(
                    trial_index=idx,
                    name=th.name,
                    original_name=th.original_name,
                    split_index=th.split_index,
                    length=th.trial_length,
                    timestep_s=dt,
                    sample_rate_hz=(1.0 / dt) if dt > 0 else 0.0,
                    num_force_plates=th.num_force_plates,
                    trial_type=_pb.BasicTrialType.Name(th.trial_type),
                    detected_features=tuple(
                        _pb.DetectedTrialFeature.Name(x) for x in th.detected_trial_feature
                    ),
                    clean_grf_frames=clean,
                    clean_grf_fraction=frac,
                    missing_grf_counts=counts,
                )
            )

        return SubjectMetadata(
            path=self.path,
            version=self._header.version,
            num_dofs=self._header.num_dofs,
            num_trials=len(self._header.trial_header),
            biological_sex=self._header.biological_sex,
            height_m=float(self._header.height_m),
            mass_kg=float(self._header.mass_kg),
            age_years=int(self._header.age_years),
            passes=tuple(_pb.ProcessingPassType.Name(p.pass_type) for p in self._header.passes),
            ground_contact_bodies=tuple(self._header.ground_contact_body),
            marker_names=tuple(self._header.marker_name),
            href=self._header.href,
            notes=self._header.notes,
            trials=tuple(trials),
        )

    def read_trial(
        self,
        trial_index: int,
        pass_index: int = -1,
        start_frame: int = 0,
        max_frames: int | None = None,
    ) -> AddBTrialData:
        """Read sensor and processing-pass frames for one trial segment."""
        meta = self.metadata()
        if not (0 <= trial_index < meta.num_trials):
            raise IndexError(f"trial_index {trial_index} out of range [0, {meta.num_trials})")
        resolved_pass = pass_index if pass_index >= 0 else self._num_passes + pass_index
        if not (0 <= resolved_pass < self._num_passes):
            raise IndexError(f"pass_index {pass_index} out of range")

        th = self._header.trial_header[trial_index]
        trial_summary = meta.trials[trial_index]
        if start_frame < 0 or start_frame >= th.trial_length:
            raise ValueError(f"start_frame {start_frame} invalid for length {th.trial_length}")
        end_frame = th.trial_length if max_frames is None else min(th.trial_length, start_frame + max_frames)
        n_frames = end_frame - start_frame
        n_markers = len(meta.marker_names)
        n_dofs = meta.num_dofs
        n_contacts = max(1, len(meta.ground_contact_bodies))
        n_plates = max(1, th.num_force_plates)

        markers = np.full((n_frames, n_markers, 3), np.nan, dtype=np.float64)
        raw_fp_force = np.zeros((n_frames, n_plates, 3), dtype=np.float64)
        raw_fp_cop = np.zeros((n_frames, n_plates, 3), dtype=np.float64)
        raw_fp_torque = np.zeros((n_frames, n_plates, 3), dtype=np.float64)
        pos = np.zeros((n_frames, n_dofs), dtype=np.float64)
        vel = np.zeros((n_frames, n_dofs), dtype=np.float64)
        acc = np.zeros((n_frames, n_dofs), dtype=np.float64)
        tau = np.zeros((n_frames, n_dofs), dtype=np.float64)
        gcf = np.zeros((n_frames, n_contacts, 3), dtype=np.float64)
        gccop = np.zeros((n_frames, n_contacts, 3), dtype=np.float64)
        gctorque = np.zeros((n_frames, n_contacts, 3), dtype=np.float64)
        root_res = np.zeros((n_frames, 6), dtype=np.float64)

        sensor_sz = self._header.raw_sensor_frame_size
        pass_sz = self._header.processing_pass_frame_size
        first_global_frame = self._trial_start_frames[trial_index] + start_frame

        sf = _pb.SubjectOnDiskSensorFrame()
        pf = _pb.SubjectOnDiskProcessingPassFrame()

        with self.path.open("rb") as handle:
            handle.seek(self._data_start + first_global_frame * self._frame_stride)
            for idx in range(n_frames):
                sf.ParseFromString(handle.read(sensor_sz))
                if sf.marker_obs:
                    markers[idx] = np.asarray(sf.marker_obs, dtype=np.float64).reshape(n_markers, 3)
                if th.num_force_plates > 0 and sf.raw_force_plate_force:
                    raw_fp_force[idx] = np.asarray(sf.raw_force_plate_force, dtype=np.float64).reshape(
                        th.num_force_plates, 3
                    )
                    raw_fp_cop[idx] = np.asarray(sf.raw_force_plate_cop, dtype=np.float64).reshape(
                        th.num_force_plates, 3
                    )
                    raw_fp_torque[idx] = np.asarray(sf.raw_force_plate_torque, dtype=np.float64).reshape(
                        th.num_force_plates, 3
                    )

                for p_idx in range(self._num_passes):
                    raw_pf = handle.read(pass_sz)
                    if p_idx == resolved_pass:
                        pf.ParseFromString(raw_pf)
                        pos[idx] = pf.pos
                        vel[idx] = pf.vel
                        acc[idx] = pf.acc
                        tau[idx] = pf.tau
                        if pf.ground_contact_force:
                            gcf[idx] = np.asarray(pf.ground_contact_force, dtype=np.float64).reshape(
                                n_contacts, 3
                            )
                            gccop[idx] = np.asarray(
                                pf.ground_contact_center_of_pressure, dtype=np.float64
                            ).reshape(n_contacts, 3)
                            gctorque[idx] = np.asarray(
                                pf.ground_contact_torque, dtype=np.float64
                            ).reshape(n_contacts, 3)
                        if pf.root_frame_residual:
                            root_res[idx] = pf.root_frame_residual

        pass_hdr = th.processing_pass_header[resolved_pass]
        kin_hdr = th.processing_pass_header[0]
        reasons = tuple(
            _pb.MissingGRFReason.Name(r) for r in th.missing_GRF_reason[start_frame:end_frame]
        )
        time_s = np.arange(start_frame, end_frame, dtype=np.float64) * th.trial_timestep

        marker_rms = (
            np.asarray(kin_hdr.marker_rms[start_frame:end_frame], dtype=np.float64)
            if kin_hdr.marker_rms
            else np.zeros(n_frames, dtype=np.float64)
        )
        lin_res = (
            np.asarray(pass_hdr.linear_residual[start_frame:end_frame], dtype=np.float64)
            if pass_hdr.linear_residual
            else np.linalg.norm(root_res[:, 3:6], axis=1)
        )
        ang_res = (
            np.asarray(pass_hdr.angular_residual[start_frame:end_frame], dtype=np.float64)
            if pass_hdr.angular_residual
            else np.linalg.norm(root_res[:, :3], axis=1)
        )

        return AddBTrialData(
            subject=meta,
            trial=trial_summary,
            pass_index=resolved_pass,
            pass_name=meta.passes[resolved_pass],
            time_s=time_s,
            markers_m=markers,
            raw_fp_force_n=raw_fp_force,
            raw_fp_cop_m=raw_fp_cop,
            raw_fp_torque_nm=raw_fp_torque,
            pos_rad=pos,
            vel_rad_s=vel,
            acc_rad_s2=acc,
            tau_nm=tau,
            ground_contact_force_n=gcf,
            ground_contact_cop_m=gccop,
            ground_contact_torque_nm=gctorque,
            root_residual_wrench=root_res,
            missing_grf_reasons=reasons,
            marker_rms_m=marker_rms,
            linear_residual_n=lin_res,
            angular_residual_nm=ang_res,
            model_osim_text=self._header.passes[resolved_pass].model_osim_text,
        )


def export_addb_trial_opensim(
    trial_data: AddBTrialData,
    out_dir: Path,
    coord_names: tuple[str, ...],
) -> dict[str, Path]:
    """Export an AddBiomechanics trial to OpenSim-compatible .osim, .trc, .mot, and GRF .mot files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    osim_path = out_dir / f"{trial_data.trial.name}.osim"
    osim_path.write_text(trial_data.model_osim_text, encoding="utf-8")

    trc_path = write_trc(
        out_dir / f"{trial_data.trial.name}_markers.trc",
        time_s=trial_data.time_s,
        markers_m=trial_data.markers_m,
        marker_names=trial_data.subject.marker_names,
        data_rate_hz=trial_data.trial.sample_rate_hz,
        output_units="m",
    )

    from motion2mechanics.opensim.api_adapter import write_ik_compatible_mot

    addb_mot_path = write_ik_compatible_mot(
        out_dir / f"{trial_data.trial.name}_addb_kinematics.mot",
        name=f"{trial_data.trial.name}_addb_pass_{trial_data.pass_name}",
        time_s=trial_data.time_s,
        positions_rad=trial_data.pos_rad,
        coord_names=coord_names,
    )

    grf_cols: list[str] = []
    grf_blocks: list[np.ndarray] = []
    for idx, body in enumerate(trial_data.subject.ground_contact_bodies):
        grf_cols.extend(
            [
                f"{body}_force_vx",
                f"{body}_force_vy",
                f"{body}_force_vz",
                f"{body}_force_px",
                f"{body}_force_py",
                f"{body}_force_pz",
                f"{body}_torque_x",
                f"{body}_torque_y",
                f"{body}_torque_z",
            ]
        )
        grf_blocks.extend(
            [
                trial_data.ground_contact_force_n[:, idx, :],
                trial_data.ground_contact_cop_m[:, idx, :],
                trial_data.ground_contact_torque_nm[:, idx, :],
            ]
        )

    grf_path = write_mot(
        out_dir / f"{trial_data.trial.name}_grf.mot",
        name=f"{trial_data.trial.name}_grf",
        time_s=trial_data.time_s,
        data=np.hstack(grf_blocks),
        columns=tuple(grf_cols),
        in_degrees=False,
    )

    return {
        "osim": osim_path,
        "trc": trc_path,
        "addb_mot": addb_mot_path,
        "grf_mot": grf_path,
        "provenance": {
            "markers": ProvenanceTag.MEASURED.value,
            "grf_dynamics_pass": ProvenanceTag.SIMULATED_MODEL_DERIVED.value,
            "addb_kinematics": ProvenanceTag.SIMULATED_MODEL_DERIVED.value,
        },
    }
