"""Track B AddBiomechanics p8 audit and OpenSim 4.6 IK/ID reproduction benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from motion2mechanics.ingest.addb_b3d import AddBSubjectReader
from motion2mechanics.pipelines import TrackBRunConfig, run_track_b_pipeline


def audit_b3d_header_table(b3d_path: Path) -> pd.DataFrame:
    """Build a non-destructive per-trial audit table across all trials in a .b3d header."""
    reader = AddBSubjectReader(b3d_path)
    meta = reader.metadata()
    rows: list[dict[str, Any]] = []

    for idx, th in enumerate(reader._header.trial_header):
        ts = meta.trials[idx]
        kin_hdr = th.processing_pass_header[0]
        dyn_hdr = th.processing_pass_header[-1]
        rows.append(
            {
                "trial_index": idx,
                "name": ts.name,
                "original_name": ts.original_name,
                "length": ts.length,
                "sample_rate_hz": ts.sample_rate_hz,
                "num_force_plates": ts.num_force_plates,
                "trial_type": ts.trial_type,
                "clean_grf_frames": ts.clean_grf_frames,
                "clean_grf_fraction": ts.clean_grf_fraction,
                "mean_marker_rms_mm": float(np.mean(kin_hdr.marker_rms) * 1000.0) if kin_hdr.marker_rms else float("nan"),
                "mean_linear_residual_n": float(np.mean(dyn_hdr.linear_residual)) if dyn_hdr.linear_residual else float("nan"),
                "mean_angular_residual_nm": float(np.mean(dyn_hdr.angular_residual)) if dyn_hdr.angular_residual else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def select_p8_representative_trials(header_df: pd.DataFrame) -> list[tuple[int, str]]:
    """Select clean walking trials across conditions plus GRF-flagged walking segments in p8."""
    selected: list[tuple[int, str]] = []

    # Include all walking trials with flagged GRF frames (excluding standing static trial)
    flagged = header_df[
        (header_df["clean_grf_fraction"] < 0.99) & (~header_df["name"].str.startswith("standing"))
    ]
    for _, row in flagged.iterrows():
        selected.append((int(row["trial_index"]), "flagged_grf"))

    # Include evenly spaced clean walking trials across numbered trial conditions
    clean = header_df[
        (header_df["clean_grf_fraction"] >= 0.99) & (header_df["name"].str.endswith("_segment_0"))
    ].copy()
    clean["trial_num"] = clean["original_name"].str.extract(r"trial(\d+)").astype(float)
    clean = clean.sort_values("trial_num")
    if len(clean) >= 6:
        pick_idx = np.linspace(0, len(clean) - 1, 6, dtype=int)
        for i in pick_idx:
            selected.append((int(clean.iloc[i]["trial_index"]), "clean_grf"))
    else:
        for _, row in clean.iterrows():
            selected.append((int(row["trial_index"]), "clean_grf"))
    return selected


def run_track_b_evaluation(
    b3d_path: Path,
    output_eval_dir: Path = Path("artifacts/eval"),
    max_frames_per_trial: int = 600,
) -> dict[str, Any]:
    """Audit all p8.b3d trials and run OpenSim 4.6 IK/ID reproduction on representative trials."""
    output_eval_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = output_eval_dir / "track_b_runs"

    header_df = audit_b3d_header_table(b3d_path)
    header_csv = output_eval_dir / "track_b_header_audit.csv"
    header_df.to_csv(header_csv, index=False)

    selected = select_p8_representative_trials(header_df)
    trial_rows: list[dict[str, Any]] = []

    for trial_idx, group in selected:
        res = run_track_b_pipeline(
            TrackBRunConfig(
                b3d_path=b3d_path,
                trial_index=trial_idx,
                output_dir=runs_dir,
                start_frame=0,
                max_frames=max_frames_per_trial,
                run_opensim_ik=True,
                run_opensim_id=True,
            )
        )
        phys = next(s for s in res.qa_report.stages if s.stage == "physics")
        kin = next(s for s in res.qa_report.stages if s.stage == "kinematics")
        ka = res.kinetics_audit
        trial_rows.append(
            {
                "trial_index": trial_idx,
                "trial_name": res.trial_data.trial.name,
                "grf_group": group,
                "n_frames": int(res.trial_data.time_s.shape[0]),
                "clean_grf_fraction": res.trial_data.trial.clean_grf_fraction,
                "ik_marker_rms_mm": kin.metrics["ik_mean_marker_rms_mm"],
                "ik_vs_addb_rmse_deg": res.ik_vs_addb_rmse_deg,
                "id_vs_addb_rmse_nm": ka.mean_moment_rmse_nm if ka else float("nan"),
                "id_vs_addb_rmse_pct_bwh": ka.mean_moment_rmse_pct_bwh if ka else float("nan"),
                "clean_frame_id_rmse_nm": ka.clean_frame_moment_rmse_nm if ka else float("nan"),
                "flagged_frame_id_rmse_nm": ka.flagged_frame_moment_rmse_nm if ka else float("nan"),
                "mean_linear_residual_pct_bw": phys.metrics["mean_linear_residual_pct_bw"],
                "mean_angular_residual_pct_bwh": phys.metrics["mean_angular_residual_pct_bwh"],
                "gait_hs_right_count": len(res.gait_events_r.heel_strikes_s),
                "gait_hs_left_count": len(res.gait_events_l.heel_strikes_s),
                "composite_risk_score": res.qa_report.composite_risk_score,
            }
        )

    trials_df = pd.DataFrame(trial_rows)
    trials_csv = output_eval_dir / "track_b_trials.csv"
    trials_df.to_csv(trials_csv, index=False)

    clean_all = header_df[header_df["clean_grf_fraction"] >= 0.99]["mean_linear_residual_n"].dropna()
    flag_all = header_df[header_df["clean_grf_fraction"] < 0.99]["mean_linear_residual_n"].dropna()
    mw_stat, mw_p = mannwhitneyu(flag_all, clean_all, alternative="greater") if (len(clean_all) > 0 and len(flag_all) > 0) else (float("nan"), float("nan"))
    rho_flag, p_flag = spearmanr(1.0 - header_df["clean_grf_fraction"], header_df["mean_linear_residual_n"])

    clean_eval = trials_df[trials_df["grf_group"] == "clean_grf"]
    flag_eval = trials_df[trials_df["grf_group"] == "flagged_grf"]

    summary = {
        "subject_count_local": 1,
        "subject_id": "p8",
        "study": "vanderZee2022_Formatted_No_Arm",
        "total_trial_segments": len(header_df),
        "total_frames": int(header_df["length"].sum()),
        "total_clean_grf_frames": int(header_df["clean_grf_frames"].sum()),
        "clean_segments_count": len(clean_all),
        "flagged_segments_count": len(flag_all),
        "header_clean_mean_lin_res_n": float(clean_all.mean()) if len(clean_all) else float("nan"),
        "header_flagged_mean_lin_res_n": float(flag_all.mean()) if len(flag_all) else float("nan"),
        "mannwhitney_flagged_gt_clean_u": float(mw_stat),
        "mannwhitney_flagged_gt_clean_p": float(mw_p),
        "spearman_flagged_frac_vs_lin_res_rho": float(rho_flag),
        "spearman_flagged_frac_vs_lin_res_p": float(p_flag),
        "evaluated_trials_count": len(trials_df),
        "clean_trials_ik_mean_rmse_deg": float(clean_eval["ik_vs_addb_rmse_deg"].mean()) if not clean_eval.empty else float("nan"),
        "clean_trials_id_mean_rmse_nm": float(clean_eval["id_vs_addb_rmse_nm"].mean()) if not clean_eval.empty else float("nan"),
        "clean_trials_id_mean_rmse_pct_bwh": float(clean_eval["id_vs_addb_rmse_pct_bwh"].mean()) if not clean_eval.empty else float("nan"),
        "flagged_trials_id_mean_rmse_nm": float(flag_eval["id_vs_addb_rmse_nm"].mean()) if not flag_eval.empty else float("nan"),
        "header_audit_csv": str(header_csv),
        "trials_csv": str(trials_csv),
    }
    summary_path = output_eval_dir / "track_b_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
