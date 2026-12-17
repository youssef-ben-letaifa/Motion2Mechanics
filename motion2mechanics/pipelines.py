"""End-to-end Track A and Track B pipelines with configurable QC and baseline modes."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from motion2mechanics.camera.projection import CameraModel
from motion2mechanics.camera.video_qc import VideoMetrics, inspect_video_file
from motion2mechanics.ingest.addb_b3d import (
    AddBSubjectReader,
    AddBTrialData,
    export_addb_trial_opensim,
)
from motion2mechanics.ingest.opencap_session import (
    OpenCapSession,
    load_opencap_session,
    load_reference_outputs,
)
from motion2mechanics.ingest.opensim_formats import MotionTable, write_trc
from motion2mechanics.kinematics.gait import (
    GaitEventsResult,
    compute_kinematic_errors,
    detect_gait_events_from_grf,
    detect_gait_events_kinematic,
)
from motion2mechanics.kinetics.inverse_dynamics import (
    KineticsAuditResult,
    evaluate_addb_trial_kinetics,
)
from motion2mechanics.opensim.api_adapter import IKRunResult, inspect_model, run_inverse_kinematics
from motion2mechanics.pose.keypoints import (
    KeypointSequence2D,
    load_opencap_raw_pkl,
    load_opencap_sync_pkl,
)
from motion2mechanics.pose.perturbations import (
    apply_camera_desync,
    apply_keypoint_dropout,
    apply_pixel_jitter,
)
from motion2mechanics.provenance.manifest import build_run_manifest, sha256_file, write_json
from motion2mechanics.provenance.types import ProvenanceTag, SessionQAReport, WorkflowTrack
from motion2mechanics.quality.checks import (
    ADDB_SEGMENTS,
    LOWER_LIMB_SEGMENTS,
    STUDY_LOWER_LIMB_SEGMENTS,
    aggregate_qa_report,
    assess_kinematics_stage,
    assess_physics_stage,
    assess_pose2d_stage,
    assess_triangulation_stage,
    assess_video_stage,
)
from motion2mechanics.reconstruction.augmenter import MarkerAugmenterV03
from motion2mechanics.reconstruction.triangulation import (
    TriangulationResult,
    triangulate_multiview_dlt,
)


@dataclass(frozen=True)
class TrackARunConfig:
    """Configuration for Track A video-to-kinematics execution."""

    session_dir: Path
    trial_name: str = "walk"
    output_dir: Path = Path("artifacts/runs")
    augmenter_lstm_dir: Path | None = Path("data/opencap_assets/MarkerAugmenter/LSTM")
    use_sync_keypoints: bool = True
    run_qc: bool = True
    inspect_videos: bool = True
    video_sample_stride: int = 10
    desync_camera: str = "Cam1"
    desync_frames: int = 0
    dropout_rate: float = 0.0
    pixel_jitter_px: float = 0.0
    blur_sigma: float = 0.0
    seed: int = 42
    run_id: str | None = None


@dataclass(frozen=True)
class TrackAResult:
    """Artifacts and metrics returned by a Track A pipeline execution."""

    run_id: str
    run_dir: Path
    session: OpenCapSession
    video_metrics: tuple[VideoMetrics, ...]
    views_2d: dict[str, KeypointSequence2D]
    triangulation: TriangulationResult
    ik_result: IKRunResult
    gait_events: GaitEventsResult
    qa_report: SessionQAReport
    kinematic_errors_vs_ref: dict[str, dict[str, float]] | None
    marker_rmse_vs_ref_mm: float | None
    trc_path: Path
    mot_path: Path
    qa_path: Path
    manifest_path: Path


def _align_views_to_common_length(views: dict[str, KeypointSequence2D]) -> dict[str, KeypointSequence2D]:
    min_len = min(seq.xy_px.shape[0] for seq in views.values())
    return {
        cam: KeypointSequence2D(
            camera=seq.camera,
            xy_px=seq.xy_px[:min_len],
            confidence=seq.confidence[:min_len],
            keypoint_names=seq.keypoint_names,
            is_undistorted=seq.is_undistorted,
            provenance=seq.provenance,
        )
        for cam, seq in views.items()
    }


def run_track_a_pipeline(cfg: TrackARunConfig) -> TrackAResult:
    """Execute Track A: synchronized video/pose -> 3D triangulation -> MarkerAugmenter -> OpenSim 4.6 IK."""
    run_id = cfg.run_id or f"track_a_{cfg.trial_name}_{uuid.uuid4().hex[:8]}"
    run_dir = Path(cfg.output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    session = load_opencap_session(cfg.session_dir, trial_name=cfg.trial_name)
    if session.model_osim_path is None:
        raise FileNotFoundError(f"No scaled OpenSim .osim model found in {session.session_dir}")

    cameras = {
        cam: CameraModel.from_opencap_dict(cam, params)
        for cam, params in session.camera_params.items()
    }

    video_metrics: list[VideoMetrics] = []
    fps_hz = 60.0
    if cfg.inspect_videos:
        for cam in session.camera_names:
            vm = inspect_video_file(
                cam,
                session.video_paths[cam],
                sample_stride=cfg.video_sample_stride,
                gaussian_blur_sigma=cfg.blur_sigma,
            )
            video_metrics.append(vm)
        valid_fps = [m.fps for m in video_metrics if m.readable and m.fps > 0]
        if valid_fps:
            fps_hz = float(np.median(valid_fps))

    if cfg.use_sync_keypoints and session.sync_pkl_path is not None:
        views = load_opencap_sync_pkl(session.sync_pkl_path)
    elif len(session.keypoint_pkl_paths) == len(session.camera_names):
        views = {
            cam: load_opencap_raw_pkl(cam, pkl_path)
            for cam, pkl_path in session.keypoint_pkl_paths.items()
        }
        views = _align_views_to_common_length(views)
    else:
        raise FileNotFoundError("Neither sync_*.pkl nor per-camera OutputPkl keypoints found")

    if cfg.desync_frames != 0 and cfg.desync_camera in views:
        views = apply_camera_desync(views, cfg.desync_camera, cfg.desync_frames)
    if cfg.dropout_rate > 0.0:
        views = apply_keypoint_dropout(views, cfg.dropout_rate, seed=cfg.seed, lower_body_only=True)
    if cfg.pixel_jitter_px > 0.0:
        views = apply_pixel_jitter(views, cfg.pixel_jitter_px, seed=cfg.seed)

    tri = triangulate_multiview_dlt(
        cameras=cameras,
        views=views,
        fps_hz=fps_hz,
        checkerboard_placement=session.checkerboard_placement,
        drop_face_markers=True,
        max_interp_gap_frames=5,
    )

    markers_m = tri.points_m
    marker_names = tri.marker_names
    provenance_summary: dict[str, str] = {
        "video": ProvenanceTag.MEASURED.value,
        "keypoints_2d": ProvenanceTag.ESTIMATED_FROM_VIDEO.value,
        "triangulated_markers_3d": ProvenanceTag.ESTIMATED_FROM_VIDEO.value,
        "joint_angles": ProvenanceTag.OPENSIM_IK.value,
        "ground_reaction_forces": "not_available_video_only",
        "joint_moments": "not_computed_requires_measured_forces",
    }

    if cfg.augmenter_lstm_dir is not None:
        if not (cfg.augmenter_lstm_dir / "v0.3_lower").is_dir() or not (cfg.augmenter_lstm_dir / "v0.3_upper").is_dir():
            raise FileNotFoundError(
                f"MarkerAugmenter v0.3 weights not found under {cfg.augmenter_lstm_dir}. "
                "Download them per REPRODUCIBILITY.md or set augmenter_lstm_dir=None."
            )
        augmenter = MarkerAugmenterV03(cfg.augmenter_lstm_dir)
        aug_res = augmenter.augment(
            markers_m=markers_m,
            marker_names=marker_names,
            subject_height_m=session.subject_height_m,
            subject_mass_kg=session.subject_mass_kg,
            align_floor_y=True,
        )
        markers_m = aug_res.markers_m
        marker_names = aug_res.marker_names
        provenance_summary["augmented_markers_3d"] = ProvenanceTag.PREDICTED_MODEL.value

    trc_path = write_trc(
        run_dir / f"{cfg.trial_name}_reconstructed.trc",
        time_s=tri.time_s,
        markers_m=markers_m,
        marker_names=marker_names,
        data_rate_hz=fps_hz,
        output_units="m",
    )
    mot_path = run_dir / f"{cfg.trial_name}_ik.mot"
    ik_res = run_inverse_kinematics(
        model_path=session.model_osim_path,
        trc_path=trc_path,
        output_mot_path=mot_path,
        setup_xml_path=run_dir / "ik_setup.xml",
    )

    # Detect candidate walking gait events from heel-vs-midHip excursion
    name_idx = {n: i for i, n in enumerate(marker_names)}
    if "RHeel" in name_idx and "midHip" in name_idx:
        gait_events = detect_gait_events_kinematic(
            tri.time_s,
            markers_m[:, name_idx["RHeel"], :],
            markers_m[:, name_idx["midHip"], :],
        )
    else:
        gait_events = GaitEventsResult(False, "unavailable", (), (), (), (), "Missing RHeel/midHip")

    ref_trc, ref_mot = load_reference_outputs(session)
    kin_errs = compute_kinematic_errors(ik_res.motion_table, ref_mot) if ref_mot is not None else None

    marker_rmse_mm: float | None = None
    if ref_trc is not None:
        ref_map = {n: i for i, n in enumerate(ref_trc.marker_names)}
        shared_m = [m for m in marker_names if m in ref_map]
        n_common = min(markers_m.shape[0], ref_trc.markers_m.shape[0])
        if shared_m and n_common > 0:
            sq = []
            for m in shared_m:
                d = markers_m[:n_common, name_idx[m], :] - ref_trc.markers_m[:n_common, ref_map[m], :]
                sq.append(np.sum(d**2, axis=1))
            marker_rmse_mm = float(np.sqrt(np.mean(np.concatenate(sq))) * 1000.0)

    stages = []
    if cfg.run_qc:
        if video_metrics:
            stages.append(assess_video_stage(video_metrics))
        stages.append(assess_pose2d_stage(views))
        stages.append(assess_triangulation_stage(tri))
        kin_segments = STUDY_LOWER_LIMB_SEGMENTS if "r_knee_study" in marker_names else LOWER_LIMB_SEGMENTS
        stages.append(
            assess_kinematics_stage(
                markers_m=markers_m,
                marker_names=marker_names,
                mot=ik_res.motion_table,
                ik_rms_m=ik_res.marker_error_rms_m,
                segments=kin_segments,
            )
        )
    else:
        stages.append(
            assess_pose2d_stage(views)  # minimal placeholder only if run_qc disabled externally
        )

    qa_report = aggregate_qa_report(
        run_id=run_id,
        track=WorkflowTrack.VIDEO_TO_KINEMATICS,
        subject_id=str(session.metadata.get("subjectID", "unknown")),
        trial_id=cfg.trial_name,
        stages=stages,
        provenance_summary=provenance_summary,
        notes=(
            f"Mode={'qc_scored' if cfg.run_qc else 'baseline'}",
            f"Perturbations: desync={cfg.desync_frames}, dropout={cfg.dropout_rate}, jitter={cfg.pixel_jitter_px}, blur={cfg.blur_sigma}",
        ),
    )

    qa_path = write_json(run_dir / "qa_report.json", qa_report.to_dict())
    manifest = build_run_manifest(
        run_id=run_id,
        track=WorkflowTrack.VIDEO_TO_KINEMATICS.value,
        inputs={
            "session_dir": str(session.session_dir),
            "trial_name": cfg.trial_name,
            "model_osim": str(session.model_osim_path),
        },
        outputs={
            "trc": str(trc_path),
            "mot": str(mot_path),
            "qa_report": str(qa_path),
            "marker_rmse_vs_ref_mm": marker_rmse_mm,
            "joint_rmse_vs_ref_deg": kin_errs["_summary"]["mean_rmse_deg"] if kin_errs else None,
        },
        config={
            "run_qc": cfg.run_qc,
            "desync_frames": cfg.desync_frames,
            "dropout_rate": cfg.dropout_rate,
            "pixel_jitter_px": cfg.pixel_jitter_px,
            "blur_sigma": cfg.blur_sigma,
            "seed": cfg.seed,
        },
    )
    manifest_path = write_json(run_dir / "manifest.json", manifest)

    return TrackAResult(
        run_id=run_id,
        run_dir=run_dir,
        session=session,
        video_metrics=tuple(video_metrics),
        views_2d=views,
        triangulation=tri,
        ik_result=ik_res,
        gait_events=gait_events,
        qa_report=qa_report,
        kinematic_errors_vs_ref=kin_errs,
        marker_rmse_vs_ref_mm=marker_rmse_mm,
        trc_path=trc_path,
        mot_path=mot_path,
        qa_path=qa_path,
        manifest_path=manifest_path,
    )


@dataclass(frozen=True)
class TrackBRunConfig:
    """Configuration for Track B AddBiomechanics .b3d trial audit and OpenSim reproduction."""

    b3d_path: Path
    trial_index: int
    output_dir: Path = Path("artifacts/runs")
    start_frame: int = 0
    max_frames: int | None = 600
    run_opensim_ik: bool = True
    run_opensim_id: bool = True
    run_id: str | None = None


@dataclass(frozen=True)
class TrackBResult:
    """Artifacts and biomechanics comparison outputs for one AddBiomechanics trial."""

    run_id: str
    run_dir: Path
    trial_data: AddBTrialData
    exported_files: dict[str, Any]
    ik_result: IKRunResult | None
    ik_vs_addb_rmse_deg: float | None
    ik_per_joint_rmse_deg: dict[str, float]
    kinetics_audit: KineticsAuditResult | None
    gait_events_r: GaitEventsResult
    gait_events_l: GaitEventsResult
    qa_report: SessionQAReport
    qa_path: Path
    manifest_path: Path


def run_track_b_pipeline(cfg: TrackBRunConfig) -> TrackBResult:
    """Execute Track B: decode .b3d trial -> export OpenSim -> reproduce IK/ID -> physics QC."""
    reader = AddBSubjectReader(cfg.b3d_path)
    trial_data = reader.read_trial(
        trial_index=cfg.trial_index,
        pass_index=-1,
        start_frame=cfg.start_frame,
        max_frames=cfg.max_frames,
    )
    run_id = cfg.run_id or f"track_b_{trial_data.trial.name}_{uuid.uuid4().hex[:8]}"
    run_dir = Path(cfg.output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Extract independent OpenSim coordinates from embedded .osim model
    tmp_osim = run_dir / f"{trial_data.trial.name}.osim"
    tmp_osim.write_text(trial_data.model_osim_text, encoding="utf-8")
    import opensim as osim

    model = osim.Model(str(tmp_osim))
    state = model.initSystem()
    free_coords = tuple(
        model.getCoordinateSet().get(i).getName()
        for i in range(model.getCoordinateSet().getSize())
        if not model.getCoordinateSet().get(i).isDependent(state)
    )
    exported = export_addb_trial_opensim(trial_data, run_dir, free_coords)
    summary = inspect_model(tmp_osim)

    ik_res: IKRunResult | None = None
    ik_mean_rmse: float | None = None
    ik_per_joint: dict[str, float] = {}
    if cfg.run_opensim_ik:
        ik_res = run_inverse_kinematics(
            model_path=tmp_osim,
            trc_path=exported["trc"],
            output_mot_path=run_dir / f"{trial_data.trial.name}_opensim_ik.mot",
            setup_xml_path=run_dir / "ik_setup.xml",
        )
        addb_mot = MotionTable(
            name="addb_dynamics",
            time_s=trial_data.time_s,
            data=trial_data.pos_rad,
            columns=free_coords,
            in_degrees=False,
        )
        errs = compute_kinematic_errors(ik_res.motion_table, addb_mot)
        ik_mean_rmse = errs["_summary"]["mean_rmse_deg"]
        ik_per_joint = {k: v["rmse_deg"] for k, v in errs.items() if k != "_summary"}

    kinetics_audit: KineticsAuditResult | None = None
    if cfg.run_opensim_id and trial_data.trial.num_force_plates > 0:
        kinetics_audit = evaluate_addb_trial_kinetics(trial_data, lowpass_cutoff_hz=-1.0)

    gait_r = detect_gait_events_from_grf(
        trial_data.time_s, trial_data.ground_contact_force_n[:, 0, 1], threshold_n=20.0
    )
    gait_l = (
        detect_gait_events_from_grf(
            trial_data.time_s, trial_data.ground_contact_force_n[:, 1, 1], threshold_n=20.0
        )
        if trial_data.ground_contact_force_n.shape[1] > 1
        else GaitEventsResult(False, "unavailable", (), (), (), (), "Single contact body only")
    )

    kin_stage = assess_kinematics_stage(
        markers_m=trial_data.markers_m,
        marker_names=trial_data.subject.marker_names,
        mot=ik_res.motion_table
        if ik_res is not None
        else MotionTable(
            "addb", trial_data.time_s, trial_data.pos_rad, free_coords, in_degrees=False
        ),
        ik_rms_m=ik_res.marker_error_rms_m if ik_res is not None else trial_data.marker_rms_m,
        segments=ADDB_SEGMENTS,
    )
    phys_stage = assess_physics_stage(trial_data)
    qa_report = aggregate_qa_report(
        run_id=run_id,
        track=WorkflowTrack.MOCAP_TO_BIOMECHANICS,
        subject_id=cfg.b3d_path.stem,
        trial_id=trial_data.trial.name,
        stages=[kin_stage, phys_stage],
        provenance_summary={
            "optical_markers": ProvenanceTag.MEASURED.value,
            "raw_force_plate": ProvenanceTag.MEASURED.value,
            "dynamics_pass_contact_wrenches": ProvenanceTag.SIMULATED_MODEL_DERIVED.value,
            "addb_kinematics_and_torques": ProvenanceTag.SIMULATED_MODEL_DERIVED.value,
            "opensim_reproduced_ik": ProvenanceTag.OPENSIM_IK.value,
            "opensim_reproduced_id": ProvenanceTag.OPENSIM_ID.value,
        },
        notes=(f"OpenSim model {summary.name} ({summary.num_bodies} bodies, {summary.num_coordinates} coords)",),
    )

    qa_path = write_json(run_dir / "qa_report.json", qa_report.to_dict())
    manifest = build_run_manifest(
        run_id=run_id,
        track=WorkflowTrack.MOCAP_TO_BIOMECHANICS.value,
        inputs={
            "b3d_path": str(cfg.b3d_path),
            "b3d_sha256": sha256_file(cfg.b3d_path),
            "trial_index": cfg.trial_index,
            "trial_name": trial_data.trial.name,
            "start_frame": cfg.start_frame,
            "n_frames": int(trial_data.time_s.shape[0]),
        },
        outputs={
            "qa_report": str(qa_path),
            "ik_vs_addb_mean_rmse_deg": ik_mean_rmse,
            "id_vs_addb_mean_rmse_nm": kinetics_audit.mean_moment_rmse_nm if kinetics_audit else None,
        },
        config={"run_opensim_ik": cfg.run_opensim_ik, "run_opensim_id": cfg.run_opensim_id},
    )
    manifest_path = write_json(run_dir / "manifest.json", manifest)

    return TrackBResult(
        run_id=run_id,
        run_dir=run_dir,
        trial_data=trial_data,
        exported_files=exported,
        ik_result=ik_res,
        ik_vs_addb_rmse_deg=ik_mean_rmse,
        ik_per_joint_rmse_deg=ik_per_joint,
        kinetics_audit=kinetics_audit,
        gait_events_r=gait_r,
        gait_events_l=gait_l,
        qa_report=qa_report,
        qa_path=qa_path,
        manifest_path=manifest_path,
    )
