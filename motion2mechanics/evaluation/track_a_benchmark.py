"""Track A controlled perturbation benchmark and stage-wise QC evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from motion2mechanics.ingest.opensim_formats import read_mot_or_sto
from motion2mechanics.kinematics.gait import (
    LOWER_LIMB_JOINT_COLUMNS,
    compute_kinematic_errors,
    lowpass_filter_signals,
)
from motion2mechanics.pipelines import TrackARunConfig, run_track_a_pipeline


@dataclass(frozen=True)
class PerturbationSpec:
    """One deterministic perturbation condition for Track A evaluation."""

    condition_id: str
    family: str
    severity_param: float
    desync_frames: int = 0
    dropout_rate: float = 0.0
    pixel_jitter_px: float = 0.0
    seed: int = 42


def default_track_a_suite() -> list[PerturbationSpec]:
    """Build the controlled walking perturbation suite."""
    specs = [PerturbationSpec("baseline", "baseline", 0.0)]
    for s in (1, 2, 3, 4, 6):
        specs.append(PerturbationSpec(f"desync_{s}f", "desync", float(s), desync_frames=s))
    for d in (0.05, 0.10, 0.20, 0.30):
        for seed in (11, 22):
            specs.append(
                PerturbationSpec(f"dropout_{d:.2f}_s{seed}", "dropout", float(d), dropout_rate=d, seed=seed)
            )
    for sig in (2.0, 5.0, 10.0):
        for seed in (11, 22):
            specs.append(
                PerturbationSpec(f"jitter_{sig:.0f}px_s{seed}", "jitter", float(sig), pixel_jitter_px=sig, seed=seed)
            )
    specs.append(
        PerturbationSpec("combined_mild", "combined", 1.0, desync_frames=2, dropout_rate=0.10, pixel_jitter_px=2.0, seed=11)
    )
    specs.append(
        PerturbationSpec("combined_severe", "combined", 2.0, desync_frames=4, dropout_rate=0.20, pixel_jitter_px=5.0, seed=22)
    )
    return specs


def _bootstrap_auroc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, tuple[float, float]]:
    if len(np.unique(y_true)) < 2:
        return float("nan"), (float("nan"), float("nan"))
    auroc = float(roc_auc_score(y_true, y_score))
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        vals.append(float(roc_auc_score(yt, y_score[idx])))
    if not vals:
        return auroc, (auroc, auroc)
    return auroc, (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def run_track_a_evaluation(
    session_dir: Path,
    output_eval_dir: Path = Path("artifacts/eval"),
    trial_name: str = "walk",
    error_threshold_deg: float = 3.0,
) -> dict[str, Any]:
    """Run all Track A perturbation conditions and compute statistical QC metrics."""
    output_eval_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = output_eval_dir / "track_a_runs"

    rows: list[dict[str, Any]] = []
    for spec in default_track_a_suite():
        res = run_track_a_pipeline(
            TrackARunConfig(
                session_dir=session_dir,
                trial_name=trial_name,
                output_dir=runs_dir,
                run_qc=True,
                inspect_videos=False,
                desync_frames=spec.desync_frames,
                dropout_rate=spec.dropout_rate,
                pixel_jitter_px=spec.pixel_jitter_px,
                seed=spec.seed,
                run_id=spec.condition_id,
            )
        )
        stage_map = {s.stage: s for s in res.qa_report.stages}
        pose_s = stage_map["pose_2d"]
        tri_s = stage_map["triangulation"]
        kin_s = stage_map["kinematics"]
        summary_err = res.kinematic_errors_vs_ref["_summary"] if res.kinematic_errors_vs_ref else {}
        core_risk = float(res.qa_report.composite_risk_score)

        rows.append(
            {
                "condition_id": spec.condition_id,
                "family": spec.family,
                "severity_param": spec.severity_param,
                "desync_frames": spec.desync_frames,
                "dropout_rate": spec.dropout_rate,
                "pixel_jitter_px": spec.pixel_jitter_px,
                "mean_2d_conf": pose_s.metrics["mean_confidence"],
                "conf_risk_only": 1.0 - pose_s.metrics["mean_confidence"],
                "reproj_err_px": tri_s.metrics["mean_reproj_err_px"],
                "missing_marker_rate": tri_s.metrics["missing_marker_rate"],
                "bone_length_cv_pct": kin_s.metrics["mean_bone_length_cv_pct"],
                "ik_marker_rms_mm": kin_s.metrics["ik_mean_marker_rms_mm"],
                "composite_risk_score": core_risk,
                "overall_severity": res.qa_report.overall_severity.value,
                "marker_rmse_vs_ref_mm": res.marker_rmse_vs_ref_mm,
                "joint_mae_deg": summary_err.get("mean_mae_deg", float("nan")),
                "joint_rmse_deg": summary_err.get("mean_rmse_deg", float("nan")),
                "joint_max_rmse_deg": summary_err.get("max_rmse_deg", float("nan")),
                "rms_jerk_deg_s3": summary_err.get("mean_rms_jerk_deg_s3", float("nan")),
            }
        )

    df = pd.DataFrame(rows)
    csv_path = output_eval_dir / "track_a_perturbations.csv"
    df.to_csv(csv_path, index=False)

    rmse_vals = df["joint_rmse_deg"].to_numpy()
    comp_vals = df["composite_risk_score"].to_numpy()
    conf_vals = df["conf_risk_only"].to_numpy()

    rho_comp, p_comp = spearmanr(comp_vals, rmse_vals)
    rho_conf, p_conf = spearmanr(conf_vals, rmse_vals)

    y_bad = (rmse_vals > error_threshold_deg).astype(int)
    auroc_comp, ci_comp = _bootstrap_auroc(y_bad, comp_vals)
    auroc_conf, ci_conf = _bootstrap_auroc(y_bad, conf_vals)

    summary = {
        "n_conditions": len(df),
        "baseline_joint_rmse_deg": float(df.loc[df["condition_id"] == "baseline", "joint_rmse_deg"].iloc[0]),
        "baseline_marker_rmse_mm": float(df.loc[df["condition_id"] == "baseline", "marker_rmse_vs_ref_mm"].iloc[0]),
        "error_threshold_deg": float(error_threshold_deg),
        "n_exceeding_threshold": int(np.sum(y_bad)),
        "spearman_composite_rho": float(rho_comp),
        "spearman_composite_p": float(p_comp),
        "spearman_conf_only_rho": float(rho_conf),
        "spearman_conf_only_p": float(p_conf),
        "auroc_composite_qc": float(auroc_comp),
        "auroc_composite_ci95": [float(ci_comp[0]), float(ci_comp[1])],
        "auroc_conf_only": float(auroc_conf),
        "auroc_conf_ci95": [float(ci_conf[0]), float(ci_conf[1])],
        "csv_path": str(csv_path),
    }
    summary_path = output_eval_dir / "track_a_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_track_a_ablation_and_lopo(
    eval_dir: Path,
    opencap_session_dir: Path | None = None,
    error_threshold_deg: float = 3.0,
    cutoff_hz: float = 6.0,
) -> dict[str, Any]:
    """Run stage ablation, Leave-One-Perturbation-Family-Out CV, and 6 Hz filter ablation."""
    csv_path = eval_dir / "track_a_perturbations.csv"
    df = pd.read_csv(csv_path)
    y_bad = (df["joint_rmse_deg"].to_numpy() > error_threshold_deg).astype(int)

    stage_columns: dict[str, str] = {
        "conf_risk_only": "Stage 1: 2D Pose Confidence",
        "reproj_err_px": "Stage 2: Triangulation Reproj.",
        "missing_marker_rate": "Stage 2: Dropout Rate",
        "bone_length_cv_pct": "Stage 3: Bone-Length CV",
        "ik_marker_rms_mm": "Stage 4: OpenSim IK Residual",
        "rms_jerk_deg_s3": "Stage 4: Angular Jerk",
        "composite_risk_score": "Multi-Stage Composite QC",
    }

    stage_ablation: dict[str, Any] = {}
    for col, label in stage_columns.items():
        scores = df[col].to_numpy(dtype=float)
        auc, (lo, hi) = _bootstrap_auroc(y_bad, scores)
        rho, pval = spearmanr(scores, df["joint_rmse_deg"].to_numpy(dtype=float))
        stage_ablation[col] = {
            "label": label,
            "auroc": float(auc),
            "ci95": [float(lo), float(hi)],
            "spearman_rho": float(rho),
            "spearman_p": float(pval),
        }

    def _run_lopo(cols: list[str]) -> dict[str, Any]:
        x_mat = df[cols].to_numpy(dtype=float)
        families = [f for f in df["family"].unique().tolist() if f != "baseline"]
        oof_probs = np.full(len(df), np.nan, dtype=float)
        folds: dict[str, Any] = {}
        for held_out in families:
            test_mask = (df["family"] == held_out).to_numpy()
            train_mask = ~test_mask
            y_train = y_bad[train_mask]
            if len(np.unique(y_train)) < 2:
                continue
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=42))
            clf.fit(x_mat[train_mask], y_train)
            probs = clf.predict_proba(x_mat[test_mask])[:, 1]
            oof_probs[test_mask] = probs
            y_test = y_bad[test_mask]
            fold_acc = float(np.mean((probs >= 0.5).astype(int) == y_test))
            fold_auc = float(roc_auc_score(y_test, probs)) if len(np.unique(y_test)) == 2 else float("nan")
            folds[held_out] = {
                "n_test": int(np.sum(test_mask)),
                "n_positive": int(np.sum(y_test)),
                "mean_pred_prob": float(np.mean(probs)),
                "threshold_0_5_accuracy": fold_acc,
                "within_family_auroc": fold_auc if np.isfinite(fold_auc) else None,
            }
        valid = np.isfinite(oof_probs)
        auc_oof, (lo_oof, hi_oof) = _bootstrap_auroc(y_bad[valid], oof_probs[valid])
        rho_oof, p_oof = spearmanr(oof_probs[valid], df.loc[valid, "joint_rmse_deg"].to_numpy(dtype=float))
        return {
            "features": cols,
            "n_oof_samples": int(np.sum(valid)),
            "pooled_oof_auroc": float(auc_oof),
            "pooled_oof_ci95": [float(lo_oof), float(hi_oof)],
            "pooled_oof_spearman_rho": float(rho_oof),
            "pooled_oof_spearman_p": float(p_oof),
            "per_family": folds,
        }

    # Leave-One-Perturbation-Family-Out CV on 5 upstream indicators vs 3 physical/geometric indicators
    lopo_all_5 = _run_lopo(
        [
            "conf_risk_only",
            "reproj_err_px",
            "missing_marker_rate",
            "bone_length_cv_pct",
            "ik_marker_rms_mm",
        ]
    )
    lopo_physical_3 = _run_lopo(
        [
            "reproj_err_px",
            "bone_length_cv_pct",
            "ik_marker_rms_mm",
        ]
    )

    # Zero-phase 6 Hz Butterworth filter ablation against OpenCap OutputReference/walk.mot
    filter_rows: list[dict[str, Any]] = []
    ref_mot_path: Path | None = None
    if opencap_session_dir is not None:
        for cand in (
            opencap_session_dir / "OutputReference" / "walk.mot",
            opencap_session_dir / "OpenSimData" / "Kinematics" / "walk.mot",
        ):
            if cand.exists():
                ref_mot_path = cand
                break
    if ref_mot_path is not None and ref_mot_path.exists():
        ref_mot = read_mot_or_sto(ref_mot_path)
        runs_dir = eval_dir / "track_a_runs"
        for _, row in df.iterrows():
            cid = str(row["condition_id"])
            run_subdir = runs_dir / cid
            mot_path = run_subdir / "walk_ik.mot"
            if not mot_path.exists():
                mot_path = next(run_subdir.glob("*_ik.mot"), mot_path)
            if not mot_path.exists():
                continue
            pred_mot = read_mot_or_sto(mot_path)
            raw_err = compute_kinematic_errors(pred_mot, ref_mot, LOWER_LIMB_JOINT_COLUMNS)["_summary"]
            filt_data = lowpass_filter_signals(pred_mot.time_s, pred_mot.data, cutoff_hz=cutoff_hz)
            filt_mot = replace(pred_mot, data=filt_data)
            filt_err = compute_kinematic_errors(filt_mot, ref_mot, LOWER_LIMB_JOINT_COLUMNS)["_summary"]
            raw_jerk = float(raw_err["mean_rms_jerk_deg_s3"])
            filt_jerk = float(filt_err["mean_rms_jerk_deg_s3"])
            filter_rows.append(
                {
                    "condition_id": cid,
                    "family": str(row["family"]),
                    "severity_param": float(row["severity_param"]),
                    "raw_rmse_deg": float(raw_err["mean_rmse_deg"]),
                    "filtered_6hz_rmse_deg": float(filt_err["mean_rmse_deg"]),
                    "delta_rmse_deg": float(filt_err["mean_rmse_deg"] - raw_err["mean_rmse_deg"]),
                    "raw_jerk_deg_s3": raw_jerk,
                    "filtered_6hz_jerk_deg_s3": filt_jerk,
                    "jerk_reduction_pct": float(100.0 * (raw_jerk - filt_jerk) / raw_jerk)
                    if raw_jerk > 0
                    else 0.0,
                }
            )

    filter_summary: dict[str, Any] = {"available": False}
    if filter_rows:
        fdf = pd.DataFrame(filter_rows)
        filter_csv = eval_dir / "track_a_filter_ablation.csv"
        fdf.to_csv(filter_csv, index=False)
        jitter_df = fdf[fdf["family"] == "jitter"]
        desync_df = fdf[fdf["family"] == "desync"]
        filter_summary = {
            "available": True,
            "cutoff_hz": float(cutoff_hz),
            "n_conditions": len(fdf),
            "overall_mean_delta_rmse_deg": float(fdf["delta_rmse_deg"].mean()),
            "overall_mean_jerk_reduction_pct": float(fdf["jerk_reduction_pct"].mean()),
            "jitter_mean_delta_rmse_deg": float(jitter_df["delta_rmse_deg"].mean())
            if not jitter_df.empty
            else None,
            "desync_mean_delta_rmse_deg": float(desync_df["delta_rmse_deg"].mean())
            if not desync_df.empty
            else None,
            "csv_path": str(filter_csv),
        }

    report = {
        "n_conditions": len(df),
        "error_threshold_deg": float(error_threshold_deg),
        "stage_ablation": stage_ablation,
        "lopo_cv": lopo_all_5,
        "lopo_cv_physical_3": lopo_physical_3,
        "butterworth_filter_ablation": filter_summary,
    }
    out_path = eval_dir / "track_a_ablation_lopo.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
