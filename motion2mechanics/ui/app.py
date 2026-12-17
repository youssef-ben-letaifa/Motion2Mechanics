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

from motion2mechanics.ingest.addb_b3d import AddBSubjectReader
from motion2mechanics.ingest.opencap_session import load_opencap_session
from motion2mechanics.ingest.opensim_formats import read_trc
from motion2mechanics.opensim.api_adapter import inspect_model
from motion2mechanics.pipelines import (
    TrackARunConfig,
    TrackBRunConfig,
    run_track_a_pipeline,
    run_track_b_pipeline,
)
from motion2mechanics.pose.keypoints import load_opencap_raw_pkl

st.set_page_config(page_title="Motion2Mechanics Workbench", layout="wide")

st.title("Motion2Mechanics Gait Biomechanics Workbench")
st.warning(
    "Research software only. Not a certified medical device and not intended for clinical diagnosis or patient treatment."
)

workflow = st.sidebar.radio(
    "Workflow",
    [
        "Track A: Video-to-Kinematics (OpenCap)",
        "Track B: Mocap-to-Biomechanics (AddBiomechanics)",
        "Saved Evaluation Results",
    ],
)


def _draw_2d_overlay(video_path: Path, xy_px: np.ndarray, conf: np.ndarray, frame_idx: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pts = xy_px[min(frame_idx, xy_px.shape[0] - 1)]
    cs = conf[min(frame_idx, conf.shape[0] - 1)]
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

    session_dir = Path(session_dir_str)
    if session_dir.is_dir():
        session = load_opencap_session(session_dir, trial_name=trial_name)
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
            cam_choice = st.selectbox("Inspect 2D keypoint overlay camera", list(session.camera_names))
            seq = load_opencap_raw_pkl(cam_choice, session.keypoint_pkl_paths[cam_choice])
            frame_idx = st.slider("Video frame", 0, max(0, seq.xy_px.shape[0] - 1), 60)
            img = _draw_2d_overlay(session.video_paths[cam_choice], seq.xy_px, seq.confidence, frame_idx)
            if img is not None:
                st.image(img, caption=f"{cam_choice} frame {frame_idx} (2D keypoints: estimated_from_video)", width=460)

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

        res = st.session_state.get("track_a_res")
        if res is not None:
            st.subheader(f"QA Summary: {res.qa_report.overall_severity.value.upper()} (risk={res.qa_report.composite_risk_score:.3f})")
            for st_res in res.qa_report.stages:
                if st_res.warnings:
                    for w in st_res.warnings:
                        st.warning(f"[{st_res.stage}] {w}")
            st.json(res.qa_report.to_dict())

            mot = res.ik_result.motion_table
            joints = [j for j in ("hip_flexion_r", "knee_angle_r", "ankle_angle_r") if j in mot.columns]
            fig, ax = plt.subplots(figsize=(9, 3.4))
            col_map = {c: i for i, c in enumerate(mot.columns)}
            for j in joints:
                ax.plot(mot.time_s, mot.data[:, col_map[j]], label=f"{j} (opensim_ik)")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Angle (deg)")
            ax.set_title("Track A right lower-limb kinematics (OpenSim 4.6 IK)")
            ax.legend()
            ax.grid(alpha=0.25)
            st.pyplot(fig)
            plt.close(fig)

            # 3D skeleton snapshot at mid-trial
            trc = read_trc(res.trc_path)
            t_mid = trc.markers_m.shape[0] // 2
            fig3d = plt.figure(figsize=(5.5, 4.2))
            ax3d = fig3d.add_subplot(111, projection="3d")
            pts = trc.markers_m[t_mid]
            ax3d.scatter(pts[:, 0], pts[:, 2], pts[:, 1], s=18, c="#1f77b4")
            ax3d.set_xlabel("X (m)")
            ax3d.set_ylabel("Z (m)")
            ax3d.set_zlabel("Y up (m)")
            ax3d.set_title(f"3D markers at t={trc.time_s[t_mid]:.2f}s (OpenSim world)")
            st.pyplot(fig3d)
            plt.close(fig3d)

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

        trial_options = {f"[{t.trial_index}] {t.name} (clean GRF {t.clean_grf_fraction:.1%})": t.trial_index for t in meta.trials}
        chosen_label = st.selectbox("Select trial segment", list(trial_options.keys()), index=min(5, len(trial_options) - 1))
        chosen_idx = trial_options[chosen_label]
        max_frames = st.sidebar.slider("Window frames (120 Hz)", 200, 1200, 400, 100)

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

            # Plot measured vertical GRF + gait cycles if detected
            td = res_b.trial_data
            fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
            axes[0].plot(td.time_s, td.ground_contact_force_n[:, 0, 1], label="Right vertical GRF (measured)")
            if td.ground_contact_force_n.shape[1] > 1:
                axes[0].plot(td.time_s, td.ground_contact_force_n[:, 1, 1], label="Left vertical GRF (measured)")
            axes[0].set_xlabel("Time (s)")
            axes[0].set_ylabel("Force (N)")
            axes[0].set_title("Ground-reaction forces (N)")
            axes[0].legend(fontsize=8)
            axes[0].grid(alpha=0.25)

            if res_b.ik_result is not None:
                mot_b = res_b.ik_result.motion_table
                cmap_b = {c: i for i, c in enumerate(mot_b.columns)}
                for j in ("hip_flexion_r", "knee_angle_r", "ankle_angle_r"):
                    if j in cmap_b:
                        axes[1].plot(mot_b.time_s, mot_b.data[:, cmap_b[j]], label=j)
                axes[1].set_xlabel("Time (s)")
                axes[1].set_ylabel("Angle (deg)")
                axes[1].set_title("OpenSim 4.6 IK joint angles (deg)")
                axes[1].legend(fontsize=8)
                axes[1].grid(alpha=0.25)
            st.pyplot(fig)
            plt.close(fig)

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
    st.header("Saved Evaluation Results and Figures")
    eval_dir = Path("artifacts/eval")
    fig_dir = Path("artifacts/figures")
    for name in ("track_a_summary.json", "track_b_summary.json"):
        p = eval_dir / name
        if p.is_file():
            st.subheader(name)
            st.json(json.loads(p.read_text(encoding="utf-8")))
    for fig_p in sorted(fig_dir.glob("*.png")):
        st.image(str(fig_p), caption=fig_p.name)
