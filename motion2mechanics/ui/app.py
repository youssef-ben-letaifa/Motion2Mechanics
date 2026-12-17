"""Streamlit local research workbench for Motion2Mechanics."""

from __future__ import annotations

import json
import zipfile
from io import BytesIO
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from motion2mechanics.camera.projection import CameraModel
from motion2mechanics.camera.video_qc import match_videos_to_keypoints
from motion2mechanics.ingest.addb_b3d import AddBSubjectReader
from motion2mechanics.ingest.opencap_session import load_opencap_session
from motion2mechanics.ingest.opensim_formats import read_mot_or_sto, read_trc
from motion2mechanics.kinematics.gait import (
    compute_spatiotemporal_gait_metrics,
    detect_gait_events_kinematic,
    lowpass_filter_signals,
)
from motion2mechanics.opensim.api_adapter import inspect_model
from motion2mechanics.pipelines import (
    TrackARunConfig,
    TrackBRunConfig,
    run_track_a_pipeline,
    run_track_b_pipeline,
)
from motion2mechanics.pose.keypoints import load_opencap_raw_pkl
from motion2mechanics.visualization.viz3d import (
    OPENCAP_POSE_EDGES,
    build_track_a_3d_figure,
    build_track_b_3d_figure,
)

st.set_page_config(page_title="Motion2Mechanics Workbench", layout="wide")

st.title("Motion2Mechanics Gait Biomechanics Workbench")
st.warning(
    "Research software only. Not a certified medical device and not intended for clinical diagnosis or patient treatment."
)

_WORKFLOW_OPTIONS = [
    "Track A: Video-to-Kinematics (OpenCap)",
    "Track B: Mocap-to-Biomechanics (AddBiomechanics)",
    "Saved Evaluation Results",
]
_VIEW_PARAM = str(st.query_params.get("view", "")).lower()
_VIEW_TO_IDX = {"track_a": 0, "track_b": 1, "eval": 2}
_default_idx = _VIEW_TO_IDX.get(_VIEW_PARAM, 0)

workflow = st.sidebar.radio("Workflow", _WORKFLOW_OPTIONS, index=_default_idx)


def _draw_2d_overlay(
    video_path: Path,
    xy_px: np.ndarray,
    conf: np.ndarray,
    keypoint_names: tuple[str, ...],
    frame_idx: int,
) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pts = xy_px[min(frame_idx, xy_px.shape[0] - 1)]
    cs = conf[min(frame_idx, conf.shape[0] - 1)]
    idx_map = {n: i for i, n in enumerate(keypoint_names)}
    for a, b in OPENCAP_POSE_EDGES:
        ia, ib = idx_map.get(a), idx_map.get(b)
        if ia is not None and ib is not None:
            pa, pb = pts[ia], pts[ib]
            if np.all(np.isfinite(pa)) and np.all(np.isfinite(pb)) and cs[ia] > 0.1 and cs[ib] > 0.1:
                cv2.line(rgb, (round(pa[0]), round(pa[1])), (round(pb[0]), round(pb[1])), (0, 229, 255), 3)
    for (u, v), c in zip(pts, cs):
        if np.isfinite(u) and np.isfinite(v) and c > 0.1:
            color = (0, 220, 120) if c >= 0.5 else (255, 165, 0)
            cv2.circle(rgb, (round(u), round(v)), 5, color, -1)
    return rgb


def _bundle_zip_bytes(paths: list[Path]) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in paths:
            if p.is_file():
                zf.write(p, arcname=p.name)
    return buf.getvalue()


if workflow.startswith("Track A"):
    st.header("Track A: Synchronized Video-to-Kinematics")
    st.caption(
        "Provenance: raw video (`measured`), 2D/3D keypoints (`estimated_from_video`), "
        "MarkerAugmenter v0.3 (`predicted_model`), OpenSim 4.6 IK (`opensim_ik`). "
        "Ground-reaction forces and joint moments are not available from video alone."
    )
    session_dir_str = st.sidebar.text_input(
        "OpenCap session directory",
        "data/opencap_test_data/Data/sync_2-cameras",
    )
    trial_name = st.sidebar.text_input("Trial name", "walk")
    desync = st.sidebar.slider("Simulated Cam1 desync (frames)", 0, 6, 0)
    dropout = st.sidebar.slider("Simulated keypoint dropout", 0.0, 0.30, 0.0, 0.05)
    jitter = st.sidebar.slider("Simulated 2D pixel jitter (px)", 0.0, 10.0, 0.0, 1.0)
    apply_lp = st.sidebar.checkbox("Apply 6 Hz zero-phase Butterworth filter", value=True)

    session_dir = Path(session_dir_str)
    if session_dir.is_dir():
        session = load_opencap_session(session_dir, trial_name=trial_name)
        cams = {c: CameraModel.from_opencap_dict(c, p) for c, p in session.camera_params.items()}
        c1, c2, c3 = st.columns(3)
        c1.metric("Subject height (m)", f"{session.subject_height_m:.2f}")
        c2.metric("Subject mass (kg)", f"{session.subject_mass_kg:.1f}")
        c3.metric("Cameras", ", ".join(session.camera_names))

        if session.model_osim_path:
            msum = inspect_model(session.model_osim_path)
            with st.expander(f"OpenSim model: {msum.name} ({msum.num_bodies} bodies, {msum.num_coordinates} DOFs)"):
                st.json(
                    {
                        "bodies": list(msum.body_names),
                        "coordinates": list(msum.coordinate_names[:18]),
                        "num_markers": msum.num_markers,
                        "num_muscles": msum.num_muscles,
                    }
                )

        if session.keypoint_pkl_paths:
            seqs = {
                c: load_opencap_raw_pkl(c, session.keypoint_pkl_paths[c])
                for c in session.camera_names
                if c in session.keypoint_pkl_paths
            }
            vid_map, vid_swapped = match_videos_to_keypoints(
                session.video_paths, {c: s.xy_px for c, s in seqs.items()}
            )
            if vid_swapped:
                st.warning(
                    "Upstream folder video mismatch detected: matching each camera's 2D keypoints "
                    "to its visually aligned video stream ("
                    + ", ".join(f"{k}->{v}" for k, v in sorted(vid_map.items()))
                    + ")."
                )
            seq0 = seqs[session.camera_names[0]]
            frame_idx = st.slider("Inspect video frame (all calibrated cameras)", 0, max(0, seq0.xy_px.shape[0] - 1), 250)
            vid_cols = st.columns(len(session.camera_names))
            for col_w, cam_name in zip(vid_cols, session.camera_names):
                seq = seqs[cam_name]
                vid_cam = vid_map.get(cam_name, cam_name)
                img = _draw_2d_overlay(session.video_paths[vid_cam], seq.xy_px, seq.confidence, seq.keypoint_names, frame_idx)
                if img is not None:
                    cap_txt = f"{cam_name} kpts on {vid_cam} frame #{frame_idx} (estimated_from_video)"
                    col_w.image(img, caption=cap_txt, width=320)

        if st.button("Run Track A Reconstruction + OpenSim 4.6 IK", type="primary"):
            with st.spinner("Running triangulation, MarkerAugmenter v0.3, and OpenSim 4.6 IK..."):
                res = run_track_a_pipeline(
                    TrackARunConfig(
                        session_dir=session_dir,
                        trial_name=trial_name,
                        desync_frames=desync,
                        dropout_rate=dropout,
                        pixel_jitter_px=jitter,
                    )
                )
            st.session_state["track_a_res"] = res

        # Load either live session run or precomputed baseline run so 3D view is immediately inspectable
        res = st.session_state.get("track_a_res")
        trc_path_to_show: Path | None = res.trc_path if res is not None else None
        mot_to_show = res.ik_result.motion_table if res is not None else None
        qa_dict = res.qa_report.to_dict() if res is not None else None
        label_source = f"Live Run ({res.run_id})" if res is not None else "Saved Baseline Artifact"

        if res is None:
            saved_base = Path("artifacts/eval/track_a_runs/baseline")
            if (saved_base / "walk_reconstructed.trc").is_file() and (saved_base / "walk_ik.mot").is_file():
                trc_path_to_show = saved_base / "walk_reconstructed.trc"
                mot_to_show = read_mot_or_sto(saved_base / "walk_ik.mot")
                if (saved_base / "qa_report.json").is_file():
                    qa_dict = json.loads((saved_base / "qa_report.json").read_text(encoding="utf-8"))

        if trc_path_to_show is not None and mot_to_show is not None:
            st.subheader(f"3D Interactive Skeleton + Kinematics ({label_source})")
            if qa_dict is not None:
                m1, m2, m3 = st.columns(3)
                m1.metric("Overall QA severity", str(qa_dict.get("overall_severity", "unknown")).upper())
                m2.metric("Composite risk score", f"{float(qa_dict.get('composite_risk_score', 0.0)):.3f}")
                trc_obj = read_trc(trc_path_to_show)
                m_idx = {n: i for i, n in enumerate(trc_obj.marker_names)}
                if "RHeel" in m_idx and "RHip" in m_idx and "LHip" in m_idx:
                    pelvis = 0.5 * (trc_obj.markers_m[:, m_idx["RHip"], :] + trc_obj.markers_m[:, m_idx["LHip"], :])
                    gev = detect_gait_events_kinematic(trc_obj.time_s, trc_obj.markers_m[:, m_idx["RHeel"], :], pelvis)
                    st_metrics = compute_spatiotemporal_gait_metrics(
                        trc_obj.time_s, gev.heel_strike_indices, gev.toe_off_indices
                    )
                    cad = st_metrics.get("cadence_steps_per_min", float("nan"))
                    m3.metric("Kinematic cadence", f"{cad:.1f} steps/min" if np.isfinite(cad) else "N/A")
                else:
                    m3.metric("Kinematic cadence", "N/A")
            else:
                trc_obj = read_trc(trc_path_to_show)

            col_3d, col_2d = st.columns([1.2, 1.0])
            with col_3d:
                fig_3d = build_track_a_3d_figure(
                    trc_obj,
                    cameras=cams,
                    checkerboard_placement=session.checkerboard_placement,
                    max_frames=120,
                    stride=3,
                )
                st.plotly_chart(fig_3d, use_container_width=True)

            with col_2d:
                joints = [j for j in ("hip_flexion_r", "knee_angle_r", "ankle_angle_r") if j in mot_to_show.columns]
                fig, ax = plt.subplots(figsize=(7.5, 4.8))
                col_map = {c: i for i, c in enumerate(mot_to_show.columns)}
                y_mat = (
                    lowpass_filter_signals(mot_to_show.time_s, mot_to_show.data, cutoff_hz=6.0)
                    if apply_lp
                    else mot_to_show.data
                )
                suffix = " (6 Hz LP)" if apply_lp else " (raw)"
                for j in joints:
                    ax.plot(mot_to_show.time_s, y_mat[:, col_map[j]], label=f"{j}{suffix}")
                ax.set_xlabel("Time (s)")
                ax.set_ylabel("Angle (deg)")
                ax.set_title("Right lower-limb kinematics (OpenSim 4.6 IK)")
                ax.legend(fontsize=8)
                ax.grid(alpha=0.25)
                st.pyplot(fig)
                plt.close(fig)

            if res is not None:
                st.download_button(
                    "Download OpenSim Output Bundle (.trc, .mot, QA JSON)",
                    data=_bundle_zip_bytes([res.trc_path, res.mot_path, res.qa_path, res.manifest_path]),
                    file_name=f"{res.run_id}_bundle.zip",
                    mime="application/zip",
                )
    else:
        st.info("Select an existing OpenCap session directory to begin.")

elif workflow.startswith("Track B"):
    st.header("Track B: AddBiomechanics Mocap-to-Biomechanics")
    st.caption(
        "Provenance: optical markers and force-plate GRF (`measured`), AddBiomechanics passes (`simulated_model_derived`), "
        "OpenSim 4.6 IK (`opensim_ik`), OpenSim 4.6 ID (`opensim_id`). Contains no RGB video."
    )
    b3d_str = st.sidebar.text_input(
        "AddBiomechanics .b3d path",
        "addb_dataset_publication/train/No_Arm/vanderZee2022_Formatted_No_Arm/p8/p8.b3d",
    )
    b3d_path = Path(b3d_str)
    if b3d_path.is_file():
        reader = AddBSubjectReader(b3d_path)
        meta = reader.metadata()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Subject height (m)", f"{meta.height_m:.2f}")
        c2.metric("Subject mass (kg)", f"{meta.mass_kg:.1f}")
        c3.metric("DOFs", meta.num_dofs)
        c4.metric("Trial segments", meta.num_trials)

        trial_options = {
            f"[{t.trial_index}] {t.name} (clean GRF {t.clean_grf_fraction:.1%})": t.trial_index
            for t in meta.trials
        }
        labels = list(trial_options.keys())
        default_trial_pos = next((i for i, t in enumerate(meta.trials) if t.trial_index == 133), min(5, len(labels) - 1))
        chosen_label = st.selectbox("Select trial segment", labels, index=default_trial_pos)
        chosen_idx = trial_options[chosen_label]
        max_frames = st.sidebar.slider("Window frames (120 Hz)", 200, 1200, 600, 100)

        preview_td = reader.read_trial(chosen_idx, max_frames=min(max_frames, 360))
        col_3d_b, col_2d_b = st.columns([1.2, 1.0])
        with col_3d_b:
            fig_3d_b = build_track_b_3d_figure(preview_td, max_frames=160, stride=2)
            st.plotly_chart(fig_3d_b, use_container_width=True)

        with col_2d_b:
            fig, ax_grf = plt.subplots(figsize=(7.5, 4.8))
            ax_grf.plot(preview_td.time_s, preview_td.ground_contact_force_n[:, 0, 1], color="#d62728", label="Right vGRF (measured)")
            if preview_td.ground_contact_force_n.shape[1] > 1:
                ax_grf.plot(preview_td.time_s, preview_td.ground_contact_force_n[:, 1, 1], color="#2ca02c", label="Left vGRF (measured)")
            ax_grf.set_xlabel("Time (s)")
            ax_grf.set_ylabel("Force (N)")
            ax_grf.set_title(f"Measured force-plate vertical GRF: {preview_td.trial.name}")
            ax_grf.legend(fontsize=8)
            ax_grf.grid(alpha=0.25)
            st.pyplot(fig)
            plt.close(fig)

        if st.button("Run OpenSim 4.6 IK + ID Audit", type="primary"):
            with st.spinner("Decoding .b3d and running OpenSim 4.6 IK + Inverse Dynamics..."):
                res_b = run_track_b_pipeline(
                    TrackBRunConfig(b3d_path=b3d_path, trial_index=chosen_idx, max_frames=max_frames)
                )
            st.session_state["track_b_res"] = res_b

        res_b = st.session_state.get("track_b_res")
        if res_b is not None:
            st.subheader(
                f"QA: {res_b.qa_report.overall_severity.value.upper()} | "
                f"IK RMSE={res_b.ik_vs_addb_rmse_deg:.2f} deg | "
                f"ID RMSE={res_b.kinetics_audit.mean_moment_rmse_nm:.2f} Nm"
            )
            for st_res in res_b.qa_report.stages:
                for w in st_res.warnings:
                    st.warning(f"[{st_res.stage}] {w}")

            if res_b.ik_result is not None:
                mot_b = res_b.ik_result.motion_table
                fig_ik, ax_ik = plt.subplots(figsize=(11, 3.4))
                cmap_b = {c: i for i, c in enumerate(mot_b.columns)}
                for j in ("hip_flexion_r", "knee_angle_r", "ankle_angle_r"):
                    if j in cmap_b:
                        ax_ik.plot(mot_b.time_s, mot_b.data[:, cmap_b[j]], label=j)
                ax_ik.set_xlabel("Time (s)")
                ax_ik.set_ylabel("Angle (deg)")
                ax_ik.set_title("OpenSim 4.6 IK joint angles (deg)")
                ax_ik.legend(fontsize=8)
                ax_ik.grid(alpha=0.25)
                st.pyplot(fig_ik)
                plt.close(fig_ik)

            st.download_button(
                "Download Track B OpenSim + QA Bundle",
                data=_bundle_zip_bytes(
                    [
                        res_b.exported_files["osim"],
                        res_b.exported_files["trc"],
                        res_b.exported_files["grf_mot"],
                        res_b.qa_path,
                        res_b.manifest_path,
                    ]
                ),
                file_name=f"{res_b.run_id}_bundle.zip",
                mime="application/zip",
            )
    else:
        st.info("Select an existing .b3d file to inspect.")

else:
    st.header("Saved Evaluation Results and Visual Diagnostics")
    eval_dir = Path("artifacts/eval")
    fig_dir = Path("artifacts/figures")

    track_a_sum = eval_dir / "track_a_summary.json"
    lopo_sum = eval_dir / "track_a_ablation_lopo.json"
    track_b_sum = eval_dir / "track_b_summary.json"
    k1, k2, k3, k4 = st.columns(4)
    if track_a_sum.is_file():
        ta = json.loads(track_a_sum.read_text(encoding="utf-8"))
        k1.metric("Track A Composite QC AUROC", f"{ta['auroc_composite_qc']:.3f}", f"vs 2D conf {ta['auroc_conf_only']:.3f}")
    if lopo_sum.is_file():
        lp = json.loads(lopo_sum.read_text(encoding="utf-8"))
        k2.metric("LOPO Physical-3 AUROC", f"{lp['lopo_cv_physical_3']['pooled_oof_auroc']:.3f}")
        if lp.get("butterworth_filter_ablation", {}).get("available"):
            bf = lp["butterworth_filter_ablation"]
            k3.metric("6 Hz LP Jerk Reduction", f"{bf['overall_mean_jerk_reduction_pct']:.1f}%", f"Jitter {bf['jitter_mean_delta_rmse_deg']:+.2f} deg")
    if track_b_sum.is_file():
        tb = json.loads(track_b_sum.read_text(encoding="utf-8"))
        k4.metric("Track B Clean IK / ID RMSE", f"{tb['clean_trials_ik_mean_rmse_deg']:.2f} deg", f"{tb['clean_trials_id_mean_rmse_nm']:.2f} Nm")

    figs = sorted(fig_dir.glob("*.png"))
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col_w, fig_p in zip(cols, figs[i : i + 2]):
            col_w.image(str(fig_p), caption=fig_p.name, use_container_width=True)

    with st.expander("Raw machine-readable JSON summaries"):
        for name in ("track_a_summary.json", "track_a_ablation_lopo.json", "track_b_summary.json"):
            p = eval_dir / name
            if p.is_file():
                st.subheader(name)
                st.json(json.loads(p.read_text(encoding="utf-8")))
