"""Track A controlled perturbation benchmark and stage-wise QC evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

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
