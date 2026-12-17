"""Interactive 3D Plotly visualizations for Track A and Track B with strict provenance labels."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go

from motion2mechanics.camera.projection import CameraModel
from motion2mechanics.ingest.addb_b3d import AddBTrialData
from motion2mechanics.ingest.opensim_formats import TRCData
from motion2mechanics.reconstruction.triangulation import _rotation_matrix_xyz

OPENCAP_POSE_EDGES: tuple[tuple[str, str], ...] = (
    ("Neck", "RShoulder"),
    ("Neck", "LShoulder"),
    ("RShoulder", "RElbow"),
    ("RElbow", "RWrist"),
    ("LShoulder", "LElbow"),
    ("LElbow", "LWrist"),
    ("Neck", "midHip"),
    ("midHip", "RHip"),
    ("midHip", "LHip"),
    ("RHip", "RKnee"),
    ("RKnee", "RAnkle"),
    ("RAnkle", "RHeel"),
    ("RHeel", "RBigToe"),
    ("RAnkle", "RBigToe"),
    ("RBigToe", "RSmallToe"),
    ("LHip", "LKnee"),
    ("LKnee", "LAnkle"),
    ("LAnkle", "LHeel"),
    ("LHeel", "LBigToe"),
    ("LAnkle", "LBigToe"),
    ("LBigToe", "LSmallToe"),
)

OPENCAP_STUDY_EDGES: tuple[tuple[str, str], ...] = (
    ("r.ASIS_study", "L.ASIS_study"),
    ("r.ASIS_study", "r.PSIS_study"),
    ("L.ASIS_study", "L.PSIS_study"),
    ("r.PSIS_study", "L.PSIS_study"),
    ("C7_study", "r_shoulder_study"),
    ("C7_study", "L_shoulder_study"),
    ("RHJC_study", "r_knee_study"),
    ("r_knee_study", "r_ankle_study"),
    ("r_ankle_study", "r_calc_study"),
    ("r_calc_study", "r_toe_study"),
    ("r_ankle_study", "r_5meta_study"),
    ("LHJC_study", "L_knee_study"),
    ("L_knee_study", "L_ankle_study"),
    ("L_ankle_study", "L_calc_study"),
    ("L_calc_study", "L_toe_study"),
    ("L_ankle_study", "L_5meta_study"),
)

ADDB_P8_EDGES: tuple[tuple[str, str], ...] = (
    ("LASI", "RASI"),
    ("RASI", "SACR"),
    ("SACR", "LASI"),
    ("SACR", "RAC"),
    ("SACR", "LAC"),
    ("RAC", "LAC"),
    ("RAC", "REP"),
    ("REP", "RWR"),
    ("LAC", "LEP"),
    ("LEP", "LWR"),
    ("RASI", "RGTR"),
    ("RGTR", "RLEP"),
    ("RLEP", "RLML"),
    ("RLML", "RCAL"),
    ("RCAL", "R5TH"),
    ("RLML", "R5TH"),
    ("LASI", "LGTR"),
    ("LGTR", "LLEP"),
    ("LLEP", "LLML"),
    ("LLML", "LCAL"),
    ("LCAL", "L5TH"),
    ("LLML", "L5TH"),
)


def _opensim_to_plotly(pts: np.ndarray) -> np.ndarray:
    """Convert OpenSim Y-up (X, Y, Z) points (..., 3) to upright Plotly Z-up (X, Z, Y)."""
    out = np.empty_like(pts, dtype=float)
    out[..., 0] = pts[..., 0]
    out[..., 1] = pts[..., 2]
    out[..., 2] = pts[..., 1]
    return out


def _edge_segments(
    frame_pts_plotly: np.ndarray,
    name_to_idx: dict[str, int],
    edges: tuple[tuple[str, str], ...],
) -> tuple[list[float | None], list[float | None], list[float | None]]:
    xs: list[float | None] = []
    ys: list[float | None] = []
    zs: list[float | None] = []
    for a, b in edges:
        if a not in name_to_idx or b not in name_to_idx:
            continue
        pa = frame_pts_plotly[name_to_idx[a]]
        pb = frame_pts_plotly[name_to_idx[b]]
        if not (np.all(np.isfinite(pa)) and np.all(np.isfinite(pb))):
            continue
        xs.extend([float(pa[0]), float(pb[0]), None])
        ys.extend([float(pa[1]), float(pb[1]), None])
        zs.extend([float(pa[2]), float(pb[2]), None])
    return xs, ys, zs


def camera_world_pose_opensim(
    cam: CameraModel,
    checkerboard_placement: str = "Lying",
) -> tuple[np.ndarray, np.ndarray]:
    """Return camera optical center (m) and forward unit vector in OpenSim Y-up coordinates."""
    center_mm = -(cam.rotation.T @ cam.translation_mm).reshape(3)
    fwd_cam_world = (cam.rotation.T @ np.array([[0.0], [0.0], [1.0]])).reshape(3)
    if checkerboard_placement.lower() == "lying":
        rot_mat = _rotation_matrix_xyz(90.0, 90.0, 0.0)
    else:
        rot_mat = _rotation_matrix_xyz(0.0, 0.0, 0.0)
    center_osim = rot_mat @ (center_mm / 1000.0)
    fwd_osim = rot_mat @ fwd_cam_world
    norm = float(np.linalg.norm(fwd_osim))
    if norm > 0.0:
        fwd_osim = fwd_osim / norm
    return center_osim, fwd_osim


def _make_animation_controls(frame_names: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    updatemenus = [
        {
            "type": "buttons",
            "showactive": False,
            "x": 0.02,
            "y": 0.02,
            "xanchor": "left",
            "yanchor": "bottom",
            "buttons": [
                {
                    "label": "Play",
                    "method": "animate",
                    "args": [
                        None,
                        {
                            "frame": {"duration": 35, "redraw": True},
                            "fromcurrent": True,
                            "transition": {"duration": 0},
                        },
                    ],
                },
                {
                    "label": "Pause",
                    "method": "animate",
                    "args": [
                        [None],
                        {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"},
                    ],
                },
            ],
        }
    ]
    sliders = [
        {
            "active": 0,
            "y": 0.0,
            "x": 0.16,
            "len": 0.82,
            "pad": {"b": 8, "t": 10},
            "steps": [
                {
                    "args": [
                        [fn],
                        {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"},
                    ],
                    "label": fn,
                    "method": "animate",
                }
                for fn in frame_names
            ],
        }
    ]
    return updatemenus, sliders


def build_track_a_3d_figure(
    trc: TRCData,
    cameras: dict[str, CameraModel] | None = None,
    checkerboard_placement: str = "Lying",
    max_frames: int = 160,
    stride: int = 2,
    title: str = "Track A 3D Video Reconstruction vs MarkerAugmenter (No GRF Inferred)",
) -> go.Figure:
    """Build an interactive 3D Plotly skeleton animation for a Track A TRC trajectory."""
    n_total = trc.markers_m.shape[0]
    indices = np.arange(0, n_total, max(1, stride), dtype=int)[:max_frames]
    pts_plotly = _opensim_to_plotly(trc.markers_m)
    name_to_idx = {name: i for i, name in enumerate(trc.marker_names)}

    pose_idx = [i for i, n in enumerate(trc.marker_names) if not n.endswith("_study")]
    study_idx = [i for i, n in enumerate(trc.marker_names) if n.endswith("_study")]

    valid_all = pts_plotly[indices][np.isfinite(pts_plotly[indices]).all(axis=2)]
    floor_z = float(np.nanpercentile(valid_all[:, 2], 1)) if valid_all.size > 0 else 0.0

    def _frame_traces(fidx: int) -> list[go.Scatter3d]:
        p = pts_plotly[fidx]
        px, py, pz = _edge_segments(p, name_to_idx, OPENCAP_POSE_EDGES)
        sx, sy, sz = _edge_segments(p, name_to_idx, OPENCAP_STUDY_EDGES)
        t_list = [
            go.Scatter3d(
                x=px,
                y=py,
                z=pz,
                mode="lines",
                name="Pose skeleton (estimated_from_video)",
                line={"color": "#1f77b4", "width": 5},
            ),
            go.Scatter3d(
                x=p[pose_idx, 0],
                y=p[pose_idx, 1],
                z=p[pose_idx, 2],
                mode="markers",
                name="2D->3D keypoints (estimated_from_video)",
                text=[trc.marker_names[i] for i in pose_idx],
                hovertemplate="%{text}<br>x=%{x:.3f}m y=%{y:.3f}m z=%{z:.3f}m<extra>estimated_from_video</extra>",
                marker={"color": "#1f77b4", "size": 4.5},
            ),
        ]
        if study_idx:
            t_list.extend(
                [
                    go.Scatter3d(
                        x=sx,
                        y=sy,
                        z=sz,
                        mode="lines",
                        name="Augmenter skeleton (predicted_model)",
                        line={"color": "#ff7f0e", "width": 3, "dash": "dash"},
                    ),
                    go.Scatter3d(
                        x=p[study_idx, 0],
                        y=p[study_idx, 1],
                        z=p[study_idx, 2],
                        mode="markers",
                        name="Augmenter _study markers (predicted_model)",
                        text=[trc.marker_names[i] for i in study_idx],
                        hovertemplate="%{text}<br>x=%{x:.3f}m y=%{y:.3f}m z=%{z:.3f}m<extra>predicted_model</extra>",
                        marker={"color": "#ff7f0e", "size": 3.5, "symbol": "diamond"},
                    ),
                ]
            )
        return t_list

    static_traces: list[Any] = []
    if cameras:
        cam_xs, cam_ys, cam_zs, cam_txt = [], [], [], []
        ray_xs: list[float | None] = []
        ray_ys: list[float | None] = []
        ray_zs: list[float | None] = []
        for cname, cmod in sorted(cameras.items()):
            c_osim, f_osim = camera_world_pose_opensim(cmod, checkerboard_placement)
            c_pl = _opensim_to_plotly(c_osim[None, :])[0]
            end_pl = _opensim_to_plotly((c_osim + 0.8 * f_osim)[None, :])[0]
            cam_xs.append(float(c_pl[0]))
            cam_ys.append(float(c_pl[1]))
            cam_zs.append(float(c_pl[2]))
            cam_txt.append(f"{cname} ({c_pl[0]:.2f}, {c_pl[1]:.2f}, {c_pl[2]:.2f} m)")
            ray_xs.extend([float(c_pl[0]), float(end_pl[0]), None])
            ray_ys.extend([float(c_pl[1]), float(end_pl[1]), None])
            ray_zs.extend([float(c_pl[2]), float(end_pl[2]), None])
        static_traces.append(
            go.Scatter3d(
                x=cam_xs,
                y=cam_ys,
                z=cam_zs,
                mode="markers+text",
                text=sorted(cameras.keys()),
                hovertext=cam_txt,
                textposition="top center",
                name="Calibrated cameras (measured extrinsics)",
                marker={"color": "#111111", "size": 7, "symbol": "square"},
            )
        )
        static_traces.append(
            go.Scatter3d(
                x=ray_xs,
                y=ray_ys,
                z=ray_zs,
                mode="lines",
                name="Camera optical axes",
                line={"color": "#555555", "width": 2, "dash": "dot"},
            )
        )

    # Heel trajectories projected onto floor plane for gait path context
    for heel_name, col in (("RHeel", "rgba(214,39,40,0.55)"), ("LHeel", "rgba(44,160,44,0.55)")):
        if heel_name in name_to_idx:
            h_pts = pts_plotly[indices, name_to_idx[heel_name], :]
            static_traces.append(
                go.Scatter3d(
                    x=h_pts[:, 0],
                    y=h_pts[:, 1],
                    z=np.full(len(indices), floor_z),
                    mode="lines",
                    name=f"{heel_name} ground trace",
                    line={"color": col, "width": 3},
                )
            )

    init_dynamic = _frame_traces(int(indices[0]))
    n_dyn = len(init_dynamic)
    dynamic_indices = list(range(n_dyn))

    frame_names: list[str] = []
    frames: list[go.Frame] = []
    for fidx in indices:
        fname = f"{trc.time_s[fidx]:.2f}s"
        frame_names.append(fname)
        frames.append(go.Frame(data=_frame_traces(int(fidx)), name=fname, traces=dynamic_indices))

    updatemenus, sliders = _make_animation_controls(frame_names)

    # Compute symmetric padded cubic scene bounds around motion (+ floor, ignoring far cameras if desired)
    if valid_all.size > 0:
        lo = np.nanmin(valid_all, axis=0)
        hi = np.nanmax(valid_all, axis=0)
        center = 0.5 * (lo + hi)
        half = max(float(np.max(hi - lo)) * 0.65, 1.0)
        xr = [float(center[0] - half), float(center[0] + half)]
        yr = [float(center[1] - half), float(center[1] + half)]
        zr = [float(floor_z - 0.1), float(floor_z + 2.0 * half - 0.1)]
    else:
        xr, yr, zr = [-1.5, 1.5], [-1.5, 1.5], [0.0, 2.2]

    fig = go.Figure(data=init_dynamic + static_traces, frames=frames)
    fig.update_layout(
        title={"text": title, "font": {"size": 15}},
        height=660,
        margin={"l": 10, "r": 10, "t": 55, "b": 60},
        legend={"orientation": "h", "y": 1.02, "x": 0.0, "font": {"size": 10}},
        scene={
            "aspectmode": "cube",
            "xaxis": {"title": "World X (m)", "range": xr},
            "yaxis": {"title": "World Z lateral (m)", "range": yr},
            "zaxis": {"title": "World Y vertical (m)", "range": zr},
            "camera": {"eye": {"x": 1.45, "y": -1.45, "z": 0.85}},
        },
        updatemenus=updatemenus,
        sliders=sliders,
    )
    return fig


def build_track_b_3d_figure(
    trial: AddBTrialData,
    max_frames: int = 240,
    stride: int = 2,
    title: str | None = None,
) -> go.Figure:
    """Build interactive 3D Plotly skeleton + measured 3D GRF vectors for an AddBiomechanics trial."""
    n_total = trial.markers_m.shape[0]
    indices = np.arange(0, n_total, max(1, stride), dtype=int)[:max_frames]
    pts_plotly = _opensim_to_plotly(trial.markers_m)
    cop_plotly = _opensim_to_plotly(trial.ground_contact_cop_m)
    force_plotly = _opensim_to_plotly(trial.ground_contact_force_n)
    name_to_idx = {name: i for i, name in enumerate(trial.subject.marker_names)}

    body_scale = 1000.0  # 1000 N -> 1.0 m arrow
    bodies = trial.subject.ground_contact_bodies
    r_idx = bodies.index("calcn_r") if "calcn_r" in bodies else 0
    l_idx = bodies.index("calcn_l") if "calcn_l" in bodies else min(1, len(bodies) - 1)

    valid_all = pts_plotly[indices][np.isfinite(pts_plotly[indices]).all(axis=2)]
    floor_z = float(np.nanpercentile(valid_all[:, 2], 1)) if valid_all.size > 0 else 0.0

    def _grf_segment(fidx: int, c_idx: int) -> tuple[list[float], list[float], list[float]]:
        if trial.ground_contact_force_n.shape[1] <= c_idx:
            return [], [], []
        fvec = force_plotly[fidx, c_idx]
        if not np.all(np.isfinite(fvec)) or float(np.linalg.norm(fvec)) < 15.0:
            return [], [], []
        base = cop_plotly[fidx, c_idx].copy()
        if not np.all(np.isfinite(base)):
            return [], [], []
        tip = base + fvec / body_scale
        return [float(base[0]), float(tip[0])], [float(base[1]), float(tip[1])], [float(base[2]), float(tip[2])]

    def _frame_traces(fidx: int) -> list[go.Scatter3d]:
        p = pts_plotly[fidx]
        sx, sy, sz = _edge_segments(p, name_to_idx, ADDB_P8_EDGES)
        rx, ry, rz = _grf_segment(fidx, r_idx)
        lx, ly, lz = _grf_segment(fidx, l_idx)
        return [
            go.Scatter3d(
                x=sx,
                y=sy,
                z=sz,
                mode="lines",
                name="Optical mocap skeleton (measured)",
                line={"color": "#1f77b4", "width": 5},
            ),
            go.Scatter3d(
                x=p[:, 0],
                y=p[:, 1],
                z=p[:, 2],
                mode="markers",
                name="Optical markers (measured)",
                text=list(trial.subject.marker_names),
                hovertemplate="%{text}<br>x=%{x:.3f}m y=%{y:.3f}m z=%{z:.3f}m<extra>measured</extra>",
                marker={"color": "#1f77b4", "size": 4.5},
            ),
            go.Scatter3d(
                x=rx,
                y=ry,
                z=rz,
                mode="lines+markers",
                name="Right GRF vector (1 kN = 1 m, measured)",
                line={"color": "#d62728", "width": 8},
                marker={"color": "#d62728", "size": 4},
            ),
            go.Scatter3d(
                x=lx,
                y=ly,
                z=lz,
                mode="lines+markers",
                name="Left GRF vector (1 kN = 1 m, measured)",
                line={"color": "#2ca02c", "width": 8},
                marker={"color": "#2ca02c", "size": 4},
            ),
        ]

    static_traces: list[go.Scatter3d] = []
    for c_idx, lbl, col in (
        (r_idx, "Right COP trace", "rgba(214,39,40,0.45)"),
        (l_idx, "Left COP trace", "rgba(44,160,44,0.45)"),
    ):
        if trial.ground_contact_force_n.shape[1] > c_idx:
            active = np.linalg.norm(force_plotly[indices, c_idx], axis=1) >= 15.0
            cpts = cop_plotly[indices][active, c_idx]
            if cpts.size > 0:
                static_traces.append(
                    go.Scatter3d(
                        x=cpts[:, 0],
                        y=cpts[:, 1],
                        z=cpts[:, 2],
                        mode="markers",
                        name=lbl,
                        marker={"color": col, "size": 2.5},
                    )
                )

    init_dynamic = _frame_traces(int(indices[0]))
    dynamic_indices = list(range(len(init_dynamic)))
    frame_names: list[str] = []
    frames: list[go.Frame] = []
    for fidx in indices:
        fname = f"{trial.time_s[fidx]:.2f}s"
        frame_names.append(fname)
        frames.append(go.Frame(data=_frame_traces(int(fidx)), name=fname, traces=dynamic_indices))

    updatemenus, sliders = _make_animation_controls(frame_names)
    if valid_all.size > 0:
        lo = np.nanmin(valid_all, axis=0)
        hi = np.nanmax(valid_all, axis=0)
        center = 0.5 * (lo + hi)
        half = max(float(np.max(hi - lo)) * 0.65, 1.0)
        xr = [float(center[0] - half), float(center[0] + half)]
        yr = [float(center[1] - half), float(center[1] + half)]
        zr = [float(floor_z - 0.1), float(floor_z + 2.0 * half - 0.1)]
    else:
        xr, yr, zr = [-1.5, 1.5], [-1.5, 1.5], [0.0, 2.2]

    fig_title = title or f"Track B 3D Skeleton + Measured Force Plates: {trial.trial.name} (AddB p8)"
    fig = go.Figure(data=init_dynamic + static_traces, frames=frames)
    fig.update_layout(
        title={"text": fig_title, "font": {"size": 15}},
        height=660,
        margin={"l": 10, "r": 10, "t": 55, "b": 60},
        legend={"orientation": "h", "y": 1.02, "x": 0.0, "font": {"size": 10}},
        scene={
            "aspectmode": "cube",
            "xaxis": {"title": "World X (m)", "range": xr},
            "yaxis": {"title": "World Z (m)", "range": yr},
            "zaxis": {"title": "World Y vertical (m)", "range": zr},
            "camera": {"eye": {"x": 1.5, "y": 1.35, "z": 0.7}},
        },
        updatemenus=updatemenus,
        sliders=sliders,
    )
    return fig


def save_interactive_3d_html(fig: go.Figure, out_path: Path) -> Path:
    """Write a self-contained offline-renderable interactive 3D HTML document."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path), include_plotlyjs=True, full_html=True)
    return out_path
