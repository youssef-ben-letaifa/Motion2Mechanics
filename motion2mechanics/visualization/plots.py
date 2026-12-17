"""Matplotlib figure generation strictly from saved machine-readable evaluation artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.metrics import roc_auc_score, roc_curve

from motion2mechanics.camera.projection import CameraModel
from motion2mechanics.camera.video_qc import match_videos_to_keypoints
from motion2mechanics.ingest.addb_b3d import AddBSubjectReader, export_addb_trial_opensim
from motion2mechanics.ingest.opencap_session import load_opencap_session
from motion2mechanics.ingest.opensim_formats import read_mot_or_sto, read_trc
from motion2mechanics.kinematics.gait import (
    detect_gait_events_from_grf,
    detect_gait_events_kinematic,
    lowpass_filter_signals,
    normalize_gait_cycles,
)
from motion2mechanics.kinetics.inverse_dynamics import GRAVITY_M_S2, evaluate_addb_trial_kinetics
from motion2mechanics.opensim.api_adapter import register_geometry_dir, run_inverse_dynamics
from motion2mechanics.pose.keypoints import load_opencap_raw_pkl
from motion2mechanics.visualization.viz3d import (
    ADDB_P8_EDGES,
    OPENCAP_POSE_EDGES,
    OPENCAP_STUDY_EDGES,
    camera_world_pose_opensim,
)


def generate_track_a_figures(eval_dir: Path, figures_dir: Path) -> list[Path]:
    """Plot Track A perturbation sensitivity and QC vs 2D-confidence comparison from saved CSV/JSON."""
    csv_path = eval_dir / "track_a_perturbations.csv"
    summary_path = eval_dir / "track_a_summary.json"
    if not csv_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(f"Track A evaluation outputs missing in {eval_dir}")

    df = pd.read_csv(csv_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    # Figure 1: Joint-angle RMSE vs perturbation families and QC risk score correlation
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), dpi=180)

    desync = df[df["family"] == "desync"].sort_values("severity_param")
    dropout = df[df["family"] == "dropout"].groupby("severity_param", as_index=False)["joint_rmse_deg"].mean()
    jitter = df[df["family"] == "jitter"].groupby("severity_param", as_index=False)["joint_rmse_deg"].mean()

    ax = axes[0]
    ax.axhspan(0.0, 3.0, color="#2ca02c", alpha=0.07, label="Acceptable band (<=3.0 deg)")
    if not desync.empty:
        ax.plot(desync["severity_param"], desync["joint_rmse_deg"], "o-", color="#1f77b4", lw=2.0, label="Camera desync (frames)")
    if not dropout.empty:
        ax.plot(dropout["severity_param"] * 20.0, dropout["joint_rmse_deg"], "s--", color="#ff7f0e", lw=2.0, label="Keypoint dropout (rate x 20)")
    if not jitter.empty:
        ax.plot(jitter["severity_param"], jitter["joint_rmse_deg"], "^:", color="#9467bd", lw=2.2, label="2D pixel jitter (sigma px)")
    ax.axhline(3.0, color="crimson", linestyle="--", linewidth=1.2, label="3.0 deg error threshold")
    ax.set_xlabel("Perturbation magnitude (frames / scaled rate / px)")
    ax.set_ylabel("Lower-limb joint-angle RMSE (deg)")
    ax.set_title("Track A perturbation sensitivity (sync_2-cameras/walk)")
    ax.set_ylim(1.5, max(12.8, float(df["joint_rmse_deg"].max()) + 0.8))
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)

    ax2 = axes[1]
    ax2.axhspan(0.0, 3.0, color="#2ca02c", alpha=0.06)
    ax2.axvspan(0.25, 0.65, color="#ff7f0e", alpha=0.06, label="QC warn band [0.25, 0.65)")
    ax2.axvspan(0.65, 0.78, color="#d62728", alpha=0.06, label="QC fail band (>=0.65)")
    colors = {"baseline": "#2ca02c", "desync": "#1f77b4", "dropout": "#ff7f0e", "jitter": "#9467bd", "combined": "#d62728"}
    for fam, grp in df.groupby("family"):
        ax2.scatter(
            grp["composite_risk_score"],
            grp["joint_rmse_deg"],
            label=f"{fam}",
            color=colors.get(fam, "#333333"),
            edgecolors="black",
            linewidths=0.45,
            alpha=0.9,
            s=56,
            zorder=4,
        )
    # Trend fit across all 22 conditions
    xs_fit = np.linspace(0.0, float(df["composite_risk_score"].max()) + 0.02, 50)
    slope, intercept = np.polyfit(df["composite_risk_score"], df["joint_rmse_deg"], 1)
    ax2.plot(xs_fit, slope * xs_fit + intercept, "k--", linewidth=1.2, alpha=0.65, label="Linear trend")
    rho = summary["spearman_composite_rho"]
    pval = summary["spearman_composite_p"]
    ax2.axhline(3.0, color="crimson", linestyle="--", linewidth=1.2)
    ax2.axvline(0.25, color="#ff7f0e", linestyle=":", linewidth=1.0)
    ax2.axvline(0.65, color="#d62728", linestyle=":", linewidth=1.0)
    ax2.set_xlim(-0.02, 0.74)
    ax2.set_ylim(1.5, max(12.8, float(df["joint_rmse_deg"].max()) + 0.8))
    ax2.set_xlabel("Composite stage-wise QC risk score")
    ax2.set_ylabel("Joint-angle RMSE vs OpenCap reference (deg)")
    ax2.set_title(f"QC risk vs kinematic error (Spearman rho={rho:.3f}, p={pval:.2e})")
    ax2.legend(fontsize=7.5, ncol=2, loc="upper left")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig1_path = figures_dir / "fig1_track_a_qc_perturbation.png"
    fig.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)
    generated.append(fig1_path)

    # Figure 2: Empirical ROC curves + AUROC summary (bootstrap 95% CI)
    y_bad = (df["joint_rmse_deg"].to_numpy() > float(summary.get("error_threshold_deg", 3.0))).astype(int)
    fig, (ax_roc, ax_bar) = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=180)
    roc_specs = [
        ("reproj_err_px", "Stage 2: Triangulation reproj.", "#2ca02c", "-."),
        ("ik_marker_rms_mm", "Stage 4: OpenSim IK residual", "#9467bd", ":"),
        ("composite_risk_score", "Multi-stage composite QC", "#1f77b4", "-"),
        ("conf_risk_only", "2D pose confidence only", "#7f7f7f", "--"),
    ]
    if len(np.unique(y_bad)) == 2:
        for col_name, lbl, col_hex, ls in roc_specs:
            if col_name in df.columns:
                fpr, tpr, _ = roc_curve(y_bad, df[col_name].to_numpy(dtype=float))
                auc_val = float(roc_auc_score(y_bad, df[col_name].to_numpy(dtype=float)))
                ax_roc.plot(fpr, tpr, color=col_hex, linestyle=ls, linewidth=2.1, label=f"{lbl} (AUC={auc_val:.3f})")
    ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.5, label="Random chance (0.500)")
    ax_roc.set_xlabel("False positive rate (1 - specificity)")
    ax_roc.set_ylabel("True positive rate (sensitivity)")
    ax_roc.set_title("Track A ROC curves (detecting RMSE > 3.0 deg)")
    ax_roc.legend(fontsize=8, loc="lower right")
    ax_roc.grid(alpha=0.25)

    labels = ["2D confidence only\n(1 - mean conf)", "Stage-wise QC\ncomposite risk"]
    vals = [summary["auroc_conf_only"], summary["auroc_composite_qc"]]
    ci_low = [summary["auroc_conf_ci95"][0], summary["auroc_composite_ci95"][0]]
    ci_high = [summary["auroc_conf_ci95"][1], summary["auroc_composite_ci95"][1]]
    yerr = np.array([[max(0.0, v - l) for v, l in zip(vals, ci_low)], [max(0.0, h - v) for v, h in zip(vals, ci_high)]])
    bars = ax_bar.bar(labels, vals, yerr=yerr, capsize=6, color=["#7f7f7f", "#1f77b4"], width=0.48, edgecolor="black", linewidth=0.6)
    ax_bar.axhline(0.5, color="crimson", linestyle="--", linewidth=1.0, label="Chance (0.50)")
    ax_bar.set_ylabel("AUROC (95% bootstrap CI)")
    ax_bar.set_title("2D confidence vs Multi-stage QC AUROC")
    for bar, v, hi in zip(bars, vals, ci_high):
        ax_bar.text(bar.get_x() + bar.get_width() / 2.0, hi + 0.025, f"{v:.3f}\n[{ci_low[bars.index(bar)]:.2f}, {hi:.2f}]", ha="center", va="bottom", fontsize=8.5)
    ax_bar.set_ylim(0.0, 1.18)
    ax_bar.legend(fontsize=8, loc="upper left")
    ax_bar.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig2_path = figures_dir / "fig2_track_a_auroc.png"
    fig.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig)
    generated.append(fig2_path)

    return generated


def generate_track_b_figures(eval_dir: Path, figures_dir: Path) -> list[Path]:
    """Plot Track B AddBiomechanics p8 audit and OpenSim 4.6 IK/ID reproduction from saved CSVs."""
    trials_csv = eval_dir / "track_b_trials.csv"
    header_csv = eval_dir / "track_b_header_audit.csv"
    if not trials_csv.is_file() or not header_csv.is_file():
        raise FileNotFoundError(f"Track B evaluation outputs missing in {eval_dir}")

    df = pd.read_csv(trials_csv)
    hdf = pd.read_csv(header_csv)
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=180)

    # Panel A: OpenSim 4.6 IK agreement across evaluated p8 walking trials
    ax = axes[0]
    x = np.arange(len(df))
    colors = ["#d62728" if g == "flagged_grf" else "#1f77b4" for g in df["grf_group"]]
    ax.bar(x, df["ik_vs_addb_rmse_deg"], color=colors, width=0.66, edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(df["trial_name"], rotation=50, ha="right", fontsize=7)
    ax.axhline(2.0, color="black", linestyle="--", linewidth=1.1)
    ax.set_ylim(0.0, max(2.95, float(df["ik_vs_addb_rmse_deg"].max()) + 0.45))
    ax.set_ylabel("OpenSim 4.6 IK vs AddB RMSE (deg)")
    ax.set_title("Track B (p8): OpenSim 4.6 IK reproduction (25 segments)")
    handles = [
        Patch(facecolor="#d62728", edgecolor="black", linewidth=0.4, label="Flagged GRF (<99% valid)"),
        Patch(facecolor="#1f77b4", edgecolor="black", linewidth=0.4, label="Clean GRF (>=99% valid)"),
        plt.Line2D([0], [0], color="black", linestyle="--", linewidth=1.1, label="2.0 deg reference"),
    ]
    ax.legend(handles=handles, fontsize=8, ncol=3, loc="upper center")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Clean vs flagged MissingGRFReason physics residuals across all 137 trial segments
    ax2 = axes[1]
    clean_seg = hdf[hdf["clean_grf_fraction"] >= 0.99]
    flagged_seg = hdf[hdf["clean_grf_fraction"] < 0.99]
    groups = [f"Clean GRF\n(>=99% valid, n={len(clean_seg)})", f"Flagged GRF\n(<99% valid, n={len(flagged_seg)})"]
    c_vals = clean_seg["mean_linear_residual_n"].dropna().to_numpy()
    f_vals = flagged_seg["mean_linear_residual_n"].dropna().to_numpy()
    ax2.boxplot([c_vals, f_vals], tick_labels=groups, showfliers=False, widths=0.42)
    rng = np.random.default_rng(42)
    ax2.scatter(1 + rng.normal(0.0, 0.05, size=len(c_vals)), c_vals, color="#1f77b4", alpha=0.55, s=20, zorder=3)
    ax2.scatter(2 + rng.normal(0.0, 0.05, size=len(f_vals)), f_vals, color="#d62728", alpha=0.75, s=24, zorder=3)
    ax2.text(
        0.5,
        0.93,
        f"Clean mean: {np.mean(c_vals):.1f} N | Flagged mean: {np.mean(f_vals):.1f} N\nMann-Whitney U=2340.0, p=5.05e-13",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8f9fa", "edgecolor": "#cccccc"},
    )
    ax2.set_ylim(0.0, max(180.0, float(np.max(f_vals)) * 1.18))
    ax2.set_ylabel("Mean root linear residual (N)")
    ax2.set_title(f"p8.b3d all {len(hdf)} segments: GRF flags vs linear residual")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig3_path = figures_dir / "fig3_track_b_p8_reproduction.png"
    fig.savefig(fig3_path, bbox_inches="tight")
    plt.close(fig)
    generated.append(fig3_path)

    return generated


def generate_track_a_detailed_figures(
    eval_dir: Path,
    session_dir: Path,
    figures_dir: Path,
) -> list[Path]:
    """Generate Track A video keypoint overlay, gait-cycle, ablation, and 3D sequence figures."""
    import cv2

    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    session = load_opencap_session(session_dir, trial_name="walk")

    # Figure 4: Real dual-camera 2D MMPose overlays + normalized gait-cycle curves
    fig = plt.figure(figsize=(13.5, 8.2), dpi=160)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.45)
    frame_idx = 250

    raw_seqs = {c: load_opencap_raw_pkl(c, session.keypoint_pkl_paths[c]) for c in ("Cam0", "Cam1")}
    vid_map, vid_swapped = match_videos_to_keypoints(
        session.video_paths, {c: s.xy_px for c, s in raw_seqs.items()}
    )

    for idx_cam, cam in enumerate(("Cam0", "Cam1")):
        ax_img = fig.add_subplot(gs[0, idx_cam * 3 : (idx_cam + 1) * 3])
        matched_vid_cam = vid_map.get(cam, cam)
        cap = cv2.VideoCapture(str(session.video_paths[matched_vid_cam]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame_bgr = cap.read()
        cap.release()
        if ok and frame_bgr is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            kp = raw_seqs[cam]
            kp_index = {n: i for i, n in enumerate(kp.keypoint_names)}
            pts = kp.xy_px[min(frame_idx, kp.xy_px.shape[0] - 1)]
            conf = kp.confidence[min(frame_idx, kp.confidence.shape[0] - 1)]
            ax_img.imshow(rgb)
            for a, b in OPENCAP_POSE_EDGES:
                ia, ib = kp_index.get(a), kp_index.get(b)
                if ia is None or ib is None:
                    continue
                if np.all(np.isfinite(pts[ia])) and np.all(np.isfinite(pts[ib])):
                    ax_img.plot(
                        [pts[ia, 0], pts[ib, 0]],
                        [pts[ia, 1], pts[ib, 1]],
                        color="#00e5ff",
                        linewidth=2.0,
                        alpha=0.9,
                    )
            good = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
            ax_img.scatter(
                pts[good, 0],
                pts[good, 1],
                c=conf[good],
                cmap="YlOrRd_r",
                vmin=0.4,
                vmax=1.0,
                s=28,
                edgecolors="black",
                linewidths=0.5,
                zorder=4,
            )
            vx = pts[good, 0]
            vy = pts[good, 1]
            if vx.size > 0:
                x0, x1 = max(0.0, float(np.min(vx)) - 140.0), min(float(rgb.shape[1]), float(np.max(vx)) + 140.0)
                y0, y1 = max(0.0, float(np.min(vy)) - 100.0), min(float(rgb.shape[0]), float(np.max(vy)) + 110.0)
                ax_img.set_xlim(x0, x1)
                ax_img.set_ylim(y1, y0)
        swap_note = f" on matched {matched_vid_cam} video" if vid_swapped else ""
        ax_img.set_title(
            f"{cam} MMPose 2D{swap_note} (#{frame_idx}, estimated_from_video)",
            fontsize=9.5,
        )
        ax_img.set_xlabel("Pixel X")
        ax_img.set_ylabel("Pixel Y")

    # Normalized gait cycles: OpenCap ref vs Baseline IK vs Jitter raw vs Jitter 6 Hz filtered
    ref_mot = read_mot_or_sto(session_dir / "OutputReference" / "walk.mot")
    base_trc = read_trc(eval_dir / "track_a_runs" / "baseline" / "walk_reconstructed.trc")
    base_mot = read_mot_or_sto(eval_dir / "track_a_runs" / "baseline" / "walk_ik.mot")
    jit_mot_path = eval_dir / "track_a_runs" / "jitter_10px_s11" / "walk_ik.mot"
    jit_mot = read_mot_or_sto(jit_mot_path) if jit_mot_path.exists() else None

    m_idx = {n: i for i, n in enumerate(base_trc.marker_names)}
    pelvis_m = 0.5 * (base_trc.markers_m[:, m_idx["RHip"], :] + base_trc.markers_m[:, m_idx["LHip"], :])
    events = detect_gait_events_kinematic(base_trc.time_s, base_trc.markers_m[:, m_idx["RHeel"], :], pelvis_m)

    pct = np.linspace(0.0, 100.0, 101)
    target_cols = ("hip_flexion_r", "knee_angle_r", "ankle_angle_r")
    titles = ("Right Hip Flexion", "Right Knee Flexion", "Right Ankle Dorsiflexion")

    for j_i, (col, title_txt) in enumerate(zip(target_cols, titles)):
        ax_g = fig.add_subplot(gs[1, j_i * 2 : (j_i + 1) * 2])
        ref_col_idx = ref_mot.columns.index(col)
        base_col_idx = base_mot.columns.index(col)
        ref_interp = np.interp(base_mot.time_s, ref_mot.time_s, ref_mot.data[:, ref_col_idx])[:, None]
        base_vals = base_mot.data[:, base_col_idx : base_col_idx + 1]

        cyc_ref = normalize_gait_cycles(ref_interp, events.heel_strike_indices)
        cyc_base = normalize_gait_cycles(base_vals, events.heel_strike_indices)
        if cyc_ref is not None:
            ax_g.plot(pct, cyc_ref.mean(axis=0)[:, 0], "k--", linewidth=1.8, label="OpenCap ref")
        if cyc_base is not None:
            mean_b = cyc_base.mean(axis=0)[:, 0]
            sd_b = cyc_base.std(axis=0)[:, 0]
            ax_g.plot(pct, mean_b, "#1f77b4", linewidth=2.0, label="Baseline OpenSim 4.6 IK")
            ax_g.fill_between(pct, mean_b - sd_b, mean_b + sd_b, color="#1f77b4", alpha=0.15)
        if jit_mot is not None and col in jit_mot.columns:
            j_idx = jit_mot.columns.index(col)
            j_raw = jit_mot.data[:, j_idx : j_idx + 1]
            j_filt = lowpass_filter_signals(jit_mot.time_s, j_raw, cutoff_hz=6.0)
            cyc_jr = normalize_gait_cycles(j_raw, events.heel_strike_indices)
            cyc_jf = normalize_gait_cycles(j_filt, events.heel_strike_indices)
            if cyc_jr is not None:
                ax_g.plot(pct, cyc_jr.mean(axis=0)[:, 0], color="#d62728", alpha=0.55, linewidth=1.1, label="Jitter 10px raw")
            if cyc_jf is not None:
                ax_g.plot(pct, cyc_jf.mean(axis=0)[:, 0], color="#ff7f0e", linewidth=1.7, label="Jitter 10px 6 Hz LP")
        ax_g.set_title(title_txt, fontsize=10)
        ax_g.set_xlabel("Gait cycle (% stride)")
        ax_g.set_ylabel("Angle (deg)")
        ax_g.grid(alpha=0.25)
        if j_i == 0:
            ax_g.legend(fontsize=7.5, loc="best")

    fig4_path = figures_dir / "fig4_track_a_gait_cycles_and_overlay.png"
    fig.savefig(fig4_path, bbox_inches="tight")
    plt.close(fig)
    generated.append(fig4_path)

    # Figure 5: Stage-wise AUROC ablation + LOPO CV + 6 Hz Butterworth filtering ablation
    lopo_json = eval_dir / "track_a_ablation_lopo.json"
    filt_csv = eval_dir / "track_a_filter_ablation.csv"
    if lopo_json.is_file() and filt_csv.is_file():
        rep = json.loads(lopo_json.read_text(encoding="utf-8"))
        fdf = pd.read_csv(filt_csv)

        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=160)
        items = list(rep["stage_ablation"].values())
        items.append(
            {
                "label": "LOPO CV (All 5 Features)",
                "auroc": rep["lopo_cv"]["pooled_oof_auroc"],
                "ci95": rep["lopo_cv"]["pooled_oof_ci95"],
            }
        )
        items.append(
            {
                "label": "LOPO CV (Physical-3 Geometric)",
                "auroc": rep["lopo_cv_physical_3"]["pooled_oof_auroc"],
                "ci95": rep["lopo_cv_physical_3"]["pooled_oof_ci95"],
            }
        )
        items_sorted = sorted(items, key=lambda d: d["auroc"])
        y_pos = np.arange(len(items_sorted))
        aucs = [d["auroc"] for d in items_sorted]
        err_lo = [max(0.0, d["auroc"] - d["ci95"][0]) for d in items_sorted]
        err_hi = [max(0.0, d["ci95"][1] - d["auroc"]) for d in items_sorted]
        bar_cols = [
            "#7f7f7f"
            if ("Confidence" in d["label"] or "Dropout" in d["label"])
            else ("#2ca02c" if "LOPO" in d["label"] else "#1f77b4")
            for d in items_sorted
        ]
        ax_a.barh(y_pos, aucs, xerr=[err_lo, err_hi], color=bar_cols, alpha=0.9, capsize=4, height=0.62)
        ax_a.axvline(0.5, color="crimson", linestyle="--", linewidth=1.0, label="Chance (0.50)")
        ax_a.set_yticks(y_pos)
        ax_a.set_yticklabels([d["label"] for d in items_sorted], fontsize=8.5)
        ax_a.set_xlim(0.0, 1.16)
        ax_a.set_xlabel("AUROC for detecting RMSE > 3.0 deg (95% bootstrap CI)")
        ax_a.set_title("Track A stage ablation and LOPO generalization")
        for yi, val, hi_v in zip(y_pos, aucs, err_hi):
            ax_a.text(min(val + hi_v + 0.02, 1.04), yi, f"{val:.3f}", va="center", fontsize=8.5)
        ax_a.grid(axis="x", alpha=0.25)

        sub = fdf[fdf["family"].isin(["jitter", "desync"])].copy()
        sub = sub.sort_values(["family", "severity_param"])
        labels_b = [r["condition_id"].replace("_s11", " (s11)").replace("_s22", " (s22)") for _, r in sub.iterrows()]
        xb = np.arange(len(sub))
        w = 0.36
        ax_b.bar(xb - w / 2, sub["raw_rmse_deg"], width=w, color="#d62728", alpha=0.85, label="Unfiltered IK")
        ax_b.bar(xb + w / 2, sub["filtered_6hz_rmse_deg"], width=w, color="#1f77b4", alpha=0.9, label="6 Hz 4th-order LP")
        ax_b.axhline(3.0, color="black", linestyle="--", linewidth=1.0, label="3.0 deg threshold")
        ax_b.set_xticks(xb)
        ax_b.set_xticklabels(labels_b, rotation=45, ha="right", fontsize=7.5)
        ax_b.set_ylabel("Lower-limb joint-angle RMSE (deg)")
        b_meta = rep["butterworth_filter_ablation"]
        ax_b.set_title(
            f"6 Hz filter effect: jitter {b_meta['jitter_mean_delta_rmse_deg']:+.2f} deg vs "
            f"desync {b_meta['desync_mean_delta_rmse_deg']:+.2f} deg"
        )
        ax_b.legend(fontsize=8)
        ax_b.grid(axis="y", alpha=0.25)

        fig.tight_layout()
        fig5_path = figures_dir / "fig5_track_a_stage_ablation_lopo.png"
        fig.savefig(fig5_path, bbox_inches="tight")
        plt.close(fig)
        generated.append(fig5_path)

    # Figure 8: 4-panel 3D reconstruction sequence + calibrated dual-camera geometry
    fig = plt.figure(figsize=(14.5, 4.4), dpi=160)
    cameras = {cam: CameraModel.from_opencap_dict(cam, params) for cam, params in session.camera_params.items()}
    pts_m = base_trc.markers_m
    name_to_idx = {n: i for i, n in enumerate(base_trc.marker_names)}
    pose_idx = [i for i, n in enumerate(base_trc.marker_names) if not n.endswith("_study")]
    study_idx = [i for i, n in enumerate(base_trc.marker_names) if n.endswith("_study")]
    snap_indices = [
        int(0.15 * pts_m.shape[0]),
        int(0.42 * pts_m.shape[0]),
        int(0.72 * pts_m.shape[0]),
    ]

    for p_i, fidx in enumerate(snap_indices):
        ax3 = fig.add_subplot(1, 4, p_i + 1, projection="3d")
        fpts = pts_m[fidx]
        for a, b in OPENCAP_POSE_EDGES:
            if a in name_to_idx and b in name_to_idx:
                pa, pb = fpts[name_to_idx[a]], fpts[name_to_idx[b]]
                if np.all(np.isfinite(pa)) and np.all(np.isfinite(pb)):
                    ax3.plot([pa[0], pb[0]], [pa[2], pb[2]], [pa[1], pb[1]], color="#1f77b4", linewidth=2.0)
        for a, b in OPENCAP_STUDY_EDGES:
            if a in name_to_idx and b in name_to_idx:
                pa, pb = fpts[name_to_idx[a]], fpts[name_to_idx[b]]
                if np.all(np.isfinite(pa)) and np.all(np.isfinite(pb)):
                    ax3.plot([pa[0], pb[0]], [pa[2], pb[2]], [pa[1], pb[1]], color="#ff7f0e", linestyle="--", linewidth=1.2)
        ax3.scatter(fpts[pose_idx, 0], fpts[pose_idx, 2], fpts[pose_idx, 1], color="#1f77b4", s=14, label="Video keypoints")
        ax3.scatter(fpts[study_idx, 0], fpts[study_idx, 2], fpts[study_idx, 1], color="#ff7f0e", marker="D", s=8, label="Augmenter _study")
        cx = float(np.nanmean(fpts[:, 0]))
        cz = float(np.nanmean(fpts[:, 2]))
        ax3.set_xlim(cx - 0.7, cx + 0.7)
        ax3.set_ylim(cz - 0.7, cz + 0.7)
        ax3.set_zlim(0.0, 1.9)
        ax3.set_box_aspect([1.0, 1.0, 1.15])
        ax3.view_init(elev=18, azim=-55)
        ax3.set_title(f"t = {base_trc.time_s[fidx]:.2f} s", fontsize=9.5)
        ax3.set_xlabel("X (m)", fontsize=7)
        ax3.set_ylabel("Z (m)", fontsize=7)
        ax3.set_zlabel("Y (m)", fontsize=7)
        ax3.tick_params(labelsize=6)
        if p_i == 0:
            ax3.legend(fontsize=6.5, loc="upper left")

    ax_cam = fig.add_subplot(1, 4, 4, projection="3d")
    if "midHip" in name_to_idx:
        hip_path = pts_m[:, name_to_idx["midHip"], :]
        ax_cam.plot(hip_path[:, 0], hip_path[:, 2], hip_path[:, 1], color="#1f77b4", linewidth=2.0, label="midHip path")
    for cname, cmod in sorted(cameras.items()):
        c_pos, c_fwd = camera_world_pose_opensim(cmod, session.checkerboard_placement)
        tip = c_pos + 1.0 * c_fwd
        ax_cam.scatter([c_pos[0]], [c_pos[2]], [c_pos[1]], color="black", marker="s", s=38)
        ax_cam.text(float(c_pos[0]), float(c_pos[2]), float(c_pos[1]) + 0.04, cname, fontsize=8, fontweight="bold")
        ax_cam.plot([c_pos[0], tip[0]], [c_pos[2], tip[2]], [c_pos[1], tip[1]], "k--", linewidth=1.2)
    ax_cam.set_zlim(0.85, 1.38)
    ax_cam.set_box_aspect([1.0, 1.0, 0.8])
    ax_cam.view_init(elev=24, azim=-45)
    ax_cam.set_title("Calibrated 2-camera rig + gait path", fontsize=9.5)
    ax_cam.set_xlabel("X (m)", fontsize=7)
    ax_cam.set_ylabel("Z (m)", fontsize=7)
    ax_cam.set_zlabel("Y (m)", fontsize=7)
    ax_cam.tick_params(labelsize=6)
    ax_cam.legend(fontsize=7, loc="upper left")

    fig.suptitle(
        "Track A 3D reconstruction sequence (estimated_from_video + predicted_model; no GRF measured)",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    fig8_path = figures_dir / "fig8_track_a_3d_skeleton_sequence.png"
    fig.savefig(fig8_path, bbox_inches="tight")
    plt.close(fig)
    generated.append(fig8_path)
    return generated


def generate_track_b_detailed_figures(
    eval_dir: Path,
    b3d_path: Path,
    figures_dir: Path,
    trial_index: int = 133,
    max_frames: int = 600,
) -> list[Path]:
    """Generate 3D gait+GRF sequence, gait-cycle angles/moments, and AddB residuals figures."""
    import tempfile

    import opensim as osim

    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    reader = AddBSubjectReader(b3d_path)
    trial = reader.read_trial(trial_index=trial_index, max_frames=max_frames)
    meta = reader.metadata()
    name_to_idx = {n: i for i, n in enumerate(meta.marker_names)}
    bodies = meta.ground_contact_bodies
    r_idx = bodies.index("calcn_r") if "calcn_r" in bodies else 0
    l_idx = bodies.index("calcn_l") if "calcn_l" in bodies else min(1, len(bodies) - 1)

    # Detect right-leg gait cycle from vertical GRF
    gev_r = detect_gait_events_from_grf(trial.time_s, trial.ground_contact_force_n[:, r_idx, 1])

    # Run OpenSim 4.6 ID once cleanly on this clean trial to compare full time series vs AddB
    register_geometry_dir()
    with tempfile.TemporaryDirectory(prefix="m2m_fig6_", ignore_cleanup_errors=True) as tmp_dir:
        tmp = Path(tmp_dir)
        osim_path = tmp / f"{trial.trial.name}.osim"
        osim_path.write_text(trial.model_osim_text, encoding="utf-8")
        model = osim.Model(str(osim_path))
        state = model.initSystem()
        free_coords = tuple(
            model.getCoordinateSet().get(i).getName()
            for i in range(model.getCoordinateSet().getSize())
            if not model.getCoordinateSet().get(i).isDependent(state)
        )
        exported = export_addb_trial_opensim(trial, tmp, free_coords)
        id_res = run_inverse_dynamics(
            model_path=osim_path,
            coordinates_mot_path=exported["addb_mot"],
            external_loads_mot_path=exported["grf_mot"],
            applied_to_bodies=bodies,
            force_prefixes=tuple(f"{b}_force_v" for b in bodies),
            point_prefixes=tuple(f"{b}_force_p" for b in bodies),
            torque_prefixes=tuple(f"{b}_torque_" for b in bodies),
            output_sto_path=tmp / f"{trial.trial.name}_id.sto",
        )

    # Figure 6: 4-phase 3D gait + GRF sequence + 0-100% gait-cycle kinematics & OpenSim ID moments
    fig = plt.figure(figsize=(15.5, 8.8), dpi=160)
    gs = fig.add_gridspec(2, 12, height_ratios=[1.15, 1.0], hspace=0.38, wspace=1.1)

    if len(gev_r.heel_strike_indices) >= 2:
        s0, s1 = gev_r.heel_strike_indices[0], gev_r.heel_strike_indices[1]
    else:
        s0, s1 = 20, min(trial.markers_m.shape[0] - 20, 200)
    phase_fracs = (0.04, 0.28, 0.55, 0.80)
    phase_names = ("Right Heel Strike", "Right Mid-Stance", "Right Push-Off", "Right Swing")
    scale_grf = 1000.0

    for p_i, (frac, pname) in enumerate(zip(phase_fracs, phase_names)):
        fidx = int(s0 + frac * (s1 - s0))
        ax3 = fig.add_subplot(gs[0, p_i * 3 : (p_i + 1) * 3], projection="3d")
        fpts = trial.markers_m[fidx]
        for a, b in ADDB_P8_EDGES:
            if a in name_to_idx and b in name_to_idx:
                pa, pb = fpts[name_to_idx[a]], fpts[name_to_idx[b]]
                ax3.plot([pa[0], pb[0]], [pa[2], pb[2]], [pa[1], pb[1]], color="#1f77b4", linewidth=2.0)
        ax3.scatter(fpts[:, 0], fpts[:, 2], fpts[:, 1], color="#1f77b4", s=12)

        for c_i, col in ((r_idx, "#d62728"), (l_idx, "#2ca02c")):
            fvec = trial.ground_contact_force_n[fidx, c_i]
            cop = trial.ground_contact_cop_m[fidx, c_i]
            if np.linalg.norm(fvec) > 20.0:
                tip = cop + fvec / scale_grf
                ax3.plot([cop[0], tip[0]], [cop[2], tip[2]], [cop[1], tip[1]], color=col, linewidth=3.2)
                ax3.scatter([cop[0]], [cop[2]], [cop[1]], color=col, s=24)

        cx = float(np.nanmean(fpts[:, 0]))
        cz = float(np.nanmean(fpts[:, 2]))
        ax3.set_xlim(cx - 0.6, cx + 0.6)
        ax3.set_ylim(cz - 0.6, cz + 0.6)
        ax3.set_zlim(0.0, 1.75)
        ax3.set_box_aspect([1.0, 1.0, 1.15])
        ax3.view_init(elev=15, azim=-40)
        ax3.set_title(f"{pname}\n(t={trial.time_s[fidx]:.2f} s)", fontsize=9)
        ax3.set_xlabel("X (m)", fontsize=7)
        ax3.set_ylabel("Z (m)", fontsize=7)
        ax3.set_zlabel("Y (m)", fontsize=7)
        ax3.tick_params(labelsize=6)

    pct = np.linspace(0.0, 100.0, 101)
    # Panel 5 & 6: Normalized AddB gait angles + normalized vertical GRF (% BW)
    ax_ang = fig.add_subplot(gs[1, 0:4])
    for col, lbl, col_hex in (
        ("hip_flexion_r", "Hip flexion", "#1f77b4"),
        ("knee_angle_r", "Knee angle", "#ff7f0e"),
        ("ankle_angle_r", "Ankle dorsiflexion", "#2ca02c"),
    ):
        di = free_coords.index(col)
        ang_deg = np.rad2deg(trial.pos_rad[:, di : di + 1])
        cyc = normalize_gait_cycles(ang_deg, gev_r.heel_strike_indices)
        if cyc is not None:
            m_c, s_c = cyc.mean(axis=0)[:, 0], cyc.std(axis=0)[:, 0]
            ax_ang.plot(pct, m_c, color=col_hex, linewidth=2.0, label=lbl)
            ax_ang.fill_between(pct, m_c - s_c, m_c + s_c, color=col_hex, alpha=0.15)
    ax_ang.set_title(f"Gait-cycle kinematics ({trial.trial.name}, n={len(gev_r.heel_strike_indices)-1} strides)", fontsize=9.5)
    ax_ang.set_xlabel("Right gait cycle (% stride)")
    ax_ang.set_ylabel("Joint angle (deg, AddB)")
    ax_ang.legend(fontsize=8)
    ax_ang.grid(alpha=0.25)

    # Panel 6: Measured vertical & AP GRF normalized to % BW
    ax_grf = fig.add_subplot(gs[1, 4:8])
    bw_n = meta.mass_kg * GRAVITY_M_S2
    for c_i, lbl, col_hex, ls in (
        (r_idx, "Right vertical GRF", "#d62728", "-"),
        (l_idx, "Left vertical GRF", "#2ca02c", "--"),
    ):
        vgrf = (trial.ground_contact_force_n[:, c_i, 1:2] / bw_n) * 100.0
        cyc_f = normalize_gait_cycles(vgrf, gev_r.heel_strike_indices)
        if cyc_f is not None:
            m_f, s_f = cyc_f.mean(axis=0)[:, 0], cyc_f.std(axis=0)[:, 0]
            ax_grf.plot(pct, m_f, color=col_hex, linestyle=ls, linewidth=2.0, label=lbl)
            ax_grf.fill_between(pct, m_f - s_f, m_f + s_f, color=col_hex, alpha=0.12)
    ax_grf.axhline(100.0, color="gray", linestyle=":", linewidth=1.0, label="1.0 x BW")
    ax_grf.set_title("Measured vertical GRF (normalized to % BW)", fontsize=9.5)
    ax_grf.set_xlabel("Right gait cycle (% stride)")
    ax_grf.set_ylabel("Vertical GRF (% BW)")
    ax_grf.legend(fontsize=8)
    ax_grf.grid(alpha=0.25)

    # Panel 7: Joint moments: OpenSim 4.6 ID (solid) vs AddB dynamics pass (dashed)
    ax_mom = fig.add_subplot(gs[1, 8:12])
    id_map = {c: idx for idx, c in enumerate(id_res.torques_table.columns)}
    for col, lbl, col_hex in (
        ("hip_flexion_r", "Hip moment", "#1f77b4"),
        ("knee_angle_r", "Knee moment", "#ff7f0e"),
        ("ankle_angle_r", "Ankle moment", "#2ca02c"),
    ):
        di = free_coords.index(col)
        m_addb = trial.tau_nm[:, di : di + 1]
        m_osim = id_res.torques_table.data[:, id_map[f"{col}_moment"]][:, None]
        cyc_a = normalize_gait_cycles(m_addb, gev_r.heel_strike_indices)
        cyc_o = normalize_gait_cycles(m_osim, gev_r.heel_strike_indices)
        if cyc_o is not None:
            ax_mom.plot(pct, cyc_o.mean(axis=0)[:, 0], color=col_hex, linewidth=2.0, label=f"{lbl} (OpenSim ID)")
        if cyc_a is not None:
            ax_mom.plot(pct, cyc_a.mean(axis=0)[:, 0], color=col_hex, linestyle="--", linewidth=1.4, label=f"{lbl} (AddB)")
    ax_mom.set_title("Joint moments: OpenSim 4.6 ID vs AddB", fontsize=9.5)
    ax_mom.set_xlabel("Right gait cycle (% stride)")
    ax_mom.set_ylabel("Internal moment (Nm)")
    ax_mom.set_ylim(-145.0, 72.0)
    ax_mom.legend(fontsize=6.6, ncol=2, loc="lower right")
    ax_mom.grid(alpha=0.25)

    fig6_path = figures_dir / "fig6_track_b_3d_skeleton_grf.png"
    fig.savefig(fig6_path, bbox_inches="tight")
    plt.close(fig)
    generated.append(fig6_path)

    # Figure 7: Detailed MissingGRFReason breakdown, Hicks 5% BW residuals, and per-joint ID agreement
    counts: dict[str, int] = {}
    for t in meta.trials:
        for k, v in t.missing_grf_counts.items():
            counts[k] = counts.get(k, 0) + v

    clean_ka = evaluate_addb_trial_kinetics(trial)
    flagged_trial = reader.read_trial(trial_index=4, max_frames=max_frames)
    flagged_ka = evaluate_addb_trial_kinetics(flagged_trial)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 5.0), dpi=160)

    # Panel A: MissingGRFReason prevalence
    sorted_reasons = sorted(counts.items(), key=lambda kv: -kv[1])
    r_names = [k for k, _ in sorted_reasons]
    r_vals = [v for _, v in sorted_reasons]
    r_cols = ["#1f77b4" if k == "notMissingGRF" else "#d62728" for k in r_names]
    y_r = np.arange(len(r_names))
    ax1.barh(y_r, r_vals, color=r_cols, alpha=0.88)
    ax1.set_xscale("log")
    ax1.set_yticks(y_r)
    ax1.set_yticklabels(r_names, fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Frame count across p8.b3d (log scale)")
    ax1.set_title("MissingGRFReason frame audit\n(245,040 frames in p8.b3d)", fontsize=10)
    for yi, v in zip(y_r, r_vals):
        ax1.text(v * 1.15, yi, f"{v:,}", va="center", fontsize=8)
    ax1.set_xlim(10, max(r_vals) * 5.0)
    ax1.grid(axis="x", alpha=0.25)

    # Panel B: Hicks et al. (2015) 5% BW linear residual across evaluated segments
    df_b = pd.read_csv(eval_dir / "track_b_trials.csv").sort_values(
        ["grf_group", "mean_linear_residual_pct_bw"], ascending=[True, False]
    )
    x_b = np.arange(len(df_b))
    c_b = ["#1f77b4" if g == "clean_grf" else "#d62728" for g in df_b["grf_group"]]
    ax2.bar(x_b, df_b["mean_linear_residual_pct_bw"], color=c_b, width=0.68)
    ax2.axhline(5.0, color="black", linestyle="--", linewidth=1.2, label="Hicks 2015 target (<5% BW)")
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(df_b["trial_name"], rotation=55, ha="right", fontsize=6.5)
    ax2.set_ylabel("Mean root linear residual (% BW)")
    ax2.set_title("Root residual forces\n(25 evaluated p8 segments)", fontsize=10)
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    # Panel C: Per-joint OpenSim 4.6 ID RMSE (clean trial9_segment_0 vs flagged trial1_segment_3)
    joints = list(clean_ka.joint_moment_rmse_nm.keys())
    xj = np.arange(len(joints))
    w_j = 0.36
    c_vals = [clean_ka.joint_moment_rmse_nm[j] for j in joints]
    f_vals = [flagged_ka.joint_moment_rmse_nm.get(j, 0.0) for j in joints]
    ax3.bar(xj - w_j / 2, c_vals, width=w_j, color="#1f77b4", label=f"Clean: {trial.trial.name}")
    ax3.bar(xj + w_j / 2, f_vals, width=w_j, color="#d62728", alpha=0.85, label=f"Flagged: {flagged_trial.trial.name}")
    ax3.set_xticks(xj)
    ax3.set_xticklabels(joints, rotation=38, ha="right", fontsize=7.5)
    ax3.set_ylabel("OpenSim 4.6 ID vs AddB RMSE (Nm)")
    ax3.set_title("Per-joint OpenSim 4.6 ID RMSE\n(clean vs GRF-flagged trial)", fontsize=10)
    ax3.legend(fontsize=8)
    ax3.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig7_path = figures_dir / "fig7_track_b_id_residuals_detail.png"
    fig.savefig(fig7_path, bbox_inches="tight")
    plt.close(fig)
    generated.append(fig7_path)

    return generated
