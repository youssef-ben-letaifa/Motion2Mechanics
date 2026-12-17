"""Matplotlib figure generation strictly from saved machine-readable evaluation artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=150)

    desync = df[df["family"] == "desync"].sort_values("severity_param")
    dropout = df[df["family"] == "dropout"].groupby("severity_param", as_index=False)["joint_rmse_deg"].mean()
    jitter = df[df["family"] == "jitter"].groupby("severity_param", as_index=False)["joint_rmse_deg"].mean()

    ax = axes[0]
    if not desync.empty:
        ax.plot(desync["severity_param"], desync["joint_rmse_deg"], "o-", label="Camera desync (frames)")
    if not dropout.empty:
        ax.plot(dropout["severity_param"] * 20.0, dropout["joint_rmse_deg"], "s--", label="Keypoint dropout (rate x 20)")
    if not jitter.empty:
        ax.plot(jitter["severity_param"], jitter["joint_rmse_deg"], "^:", label="2D pixel jitter (sigma px)")
    ax.axhline(3.0, color="crimson", linestyle="--", linewidth=1.0, label="3.0 deg threshold")
    ax.set_xlabel("Perturbation magnitude (frames / scaled rate / px)")
    ax.set_ylabel("Lower-limb joint-angle RMSE (deg)")
    ax.set_title("Track A perturbation sensitivity (walk)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax2 = axes[1]
    colors = {"baseline": "#2ca02c", "desync": "#1f77b4", "dropout": "#ff7f0e", "jitter": "#9467bd", "combined": "#d62728"}
    for fam, grp in df.groupby("family"):
        ax2.scatter(
            grp["composite_risk_score"],
            grp["joint_rmse_deg"],
            label=f"{fam}",
            color=colors.get(fam, "#333333"),
            alpha=0.85,
            s=48,
        )
    rho = summary["spearman_composite_rho"]
    pval = summary["spearman_composite_p"]
    ax2.axhline(3.0, color="crimson", linestyle="--", linewidth=1.0)
    ax2.set_xlabel("Composite stage-wise QC risk score")
    ax2.set_ylabel("Joint-angle RMSE vs OpenCap reference (deg)")
    ax2.set_title(f"QC risk vs kinematic error (rho={rho:.2f}, p={pval:.2e})")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig1_path = figures_dir / "fig1_track_a_qc_perturbation.png"
    fig.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)
    generated.append(fig1_path)

    # Figure 2: AUROC bar comparison (2D confidence only vs Stage-wise QC composite)
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=150)
    labels = ["2D confidence only\n(1 - mean conf)", "Stage-wise QC\ncomposite risk"]
    vals = [summary["auroc_conf_only"], summary["auroc_composite_qc"]]
    ci_low = [summary["auroc_conf_ci95"][0], summary["auroc_composite_ci95"][0]]
    ci_high = [summary["auroc_conf_ci95"][1], summary["auroc_composite_ci95"][1]]
    yerr = np.array([[max(0.0, v - l) for v, l in zip(vals, ci_low)], [max(0.0, h - v) for v, h in zip(vals, ci_high)]])
    bars = ax.bar(labels, vals, yerr=yerr, capsize=6, color=["#7f7f7f", "#1f77b4"], width=0.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("AUROC (detecting RMSE > 3.0 deg)")
    ax.set_title("Track A error detection (bootstrap 95% CI)")
    for bar, v, hi in zip(bars, vals, ci_high):
        ax.text(bar.get_x() + bar.get_width() / 2.0, hi + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0.0, 1.12)
    ax.grid(axis="y", alpha=0.25)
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

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=150)

    # Panel A: OpenSim 4.6 IK and ID agreement across evaluated p8 walking trials
    from matplotlib.patches import Patch

    ax = axes[0]
    x = np.arange(len(df))
    colors = ["#d62728" if g == "flagged_grf" else "#1f77b4" for g in df["grf_group"]]
    ax.bar(x, df["ik_vs_addb_rmse_deg"], color=colors, width=0.65)
    ax.set_xticks(x)
    ax.set_xticklabels(df["trial_name"], rotation=45, ha="right", fontsize=7)
    ax.axhline(2.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_ylabel("OpenSim 4.6 IK vs AddB RMSE (deg)")
    ax.set_title("Track B (p8): OpenSim 4.6 IK reproduction")
    handles = [
        Patch(facecolor="#d62728", label="Flagged GRF (<99% valid)"),
        Patch(facecolor="#1f77b4", label="Clean GRF (>=99% valid)"),
        plt.Line2D([0], [0], color="black", linestyle="--", linewidth=1.0, label="2.0 deg target"),
    ]
    ax.legend(handles=handles, fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Clean vs flagged MissingGRFReason physics residuals across all 137 trial segments
    ax2 = axes[1]
    clean_seg = hdf[hdf["clean_grf_fraction"] >= 0.99]
    flagged_seg = hdf[hdf["clean_grf_fraction"] < 0.99]
    groups = ["Clean GRF\n(>=99% valid)", "Flagged GRF\n(<99% valid)"]
    data_bp = [clean_seg["mean_linear_residual_n"].values, flagged_seg["mean_linear_residual_n"].values]
    ax2.boxplot(data_bp, tick_labels=groups, showfliers=True)
    ax2.set_ylabel("Mean root linear residual (N)")
    ax2.set_title(f"p8.b3d all {len(hdf)} segments: GRF flags vs linear residual")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig3_path = figures_dir / "fig3_track_b_p8_reproduction.png"
    fig.savefig(fig3_path, bbox_inches="tight")
    plt.close(fig)
    generated.append(fig3_path)

    return generated
