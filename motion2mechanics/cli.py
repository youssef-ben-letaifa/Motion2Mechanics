"""Command-line interface for Motion2Mechanics."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import opensim as osim
import yaml

from motion2mechanics.camera.video_qc import inspect_video_file
from motion2mechanics.evaluation import run_track_a_evaluation, run_track_b_evaluation
from motion2mechanics.ingest.addb_b3d import AddBSubjectReader
from motion2mechanics.ingest.opencap_session import load_opencap_session
from motion2mechanics.opensim.cli_adapter import find_opensim_cmd, run_opensim_cmd
from motion2mechanics.pipelines import (
    TrackARunConfig,
    TrackBRunConfig,
    run_track_a_pipeline,
    run_track_b_pipeline,
)
from motion2mechanics.reporting import write_run_report_from_dir
from motion2mechanics.visualization import generate_track_a_figures, generate_track_b_figures


def _cmd_doctor(_args: argparse.Namespace) -> int:
    opensim_cmd = find_opensim_cmd()
    cli_ver = "not found"
    if opensim_cmd is not None:
        res = run_opensim_cmd(["--version"])
        cli_ver = res.stdout.strip().splitlines()[0] if res.stdout else f"exit={res.returncode}"

    payload = {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "conda_present": shutil.which("conda") is not None,
        "numpy": np.__version__,
        "opensim_python": osim.GetVersionAndDate(),
        "opensim_cmd_path": str(opensim_cmd) if opensim_cmd else None,
        "opensim_cmd_version": cli_ver,
        "git_present": shutil.which("git") is not None,
        "git_lfs_present": shutil.which("git-lfs") is not None,
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_inspect_dataset(args: argparse.Namespace) -> int:
    root = Path(args.path)
    if not root.exists():
        raise FileNotFoundError(f"Dataset path not found: {root}")
    b3d_files = sorted(root.rglob("*.b3d"))
    summaries: list[dict[str, Any]] = []
    for b3d in b3d_files:
        meta = AddBSubjectReader(b3d).metadata()
        total_frames = sum(t.length for t in meta.trials)
        clean_frames = sum(t.clean_grf_frames for t in meta.trials)
        summaries.append(
            {
                "path": str(b3d),
                "size_bytes": b3d.stat().st_size,
                "version": meta.version,
                "num_dofs": meta.num_dofs,
                "height_m": meta.height_m,
                "mass_kg": meta.mass_kg,
                "num_trials": meta.num_trials,
                "total_frames": total_frames,
                "clean_grf_frames": clean_frames,
                "passes": list(meta.passes),
                "ground_contact_bodies": list(meta.ground_contact_bodies),
            }
        )
    print(json.dumps({"dataset_root": str(root), "b3d_count": len(summaries), "subjects": summaries}, indent=2))
    return 0


def _cmd_validate_session(args: argparse.Namespace) -> int:
    session = load_opencap_session(Path(args.path), trial_name=args.trial_name)
    videos = [
        inspect_video_file(cam, session.video_paths[cam], sample_stride=20)
        for cam in session.camera_names
    ]
    payload = {
        "session_dir": str(session.session_dir),
        "trial_name": session.trial_name,
        "cameras": list(session.camera_names),
        "subject_height_m": session.subject_height_m,
        "subject_mass_kg": session.subject_mass_kg,
        "has_sync_pkl": session.sync_pkl_path is not None,
        "has_model_osim": session.model_osim_path is not None,
        "videos": [
            {
                "camera": v.camera,
                "readable": v.readable,
                "frame_count": v.frame_count,
                "fps": v.fps,
                "resolution": [v.width_px, v.height_px],
                "mean_laplacian_var": round(v.mean_laplacian_var, 2),
            }
            for v in videos
        ],
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_run_kinematics(args: argparse.Namespace) -> int:
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cfg = TrackARunConfig(
        session_dir=Path(raw["session_dir"]),
        trial_name=str(raw.get("trial_name", "walk")),
        output_dir=Path(raw.get("output_dir", "artifacts/runs")),
        augmenter_lstm_dir=Path(raw["augmenter_lstm_dir"]) if raw.get("augmenter_lstm_dir") else None,
        use_sync_keypoints=bool(raw.get("use_sync_keypoints", True)),
        run_qc=bool(raw.get("run_qc", True)),
        inspect_videos=bool(raw.get("inspect_videos", True)),
        video_sample_stride=int(raw.get("video_sample_stride", 10)),
        desync_camera=str(raw.get("desync_camera", "Cam1")),
        desync_frames=int(raw.get("desync_frames", 0)),
        dropout_rate=float(raw.get("dropout_rate", 0.0)),
        pixel_jitter_px=float(raw.get("pixel_jitter_px", 0.0)),
        blur_sigma=float(raw.get("blur_sigma", 0.0)),
        seed=int(raw.get("seed", 42)),
        run_id=raw.get("run_id"),
    )
    res = run_track_a_pipeline(cfg)
    print(
        json.dumps(
            {
                "run_id": res.run_id,
                "run_dir": str(res.run_dir),
                "overall_severity": res.qa_report.overall_severity.value,
                "composite_risk_score": res.qa_report.composite_risk_score,
                "ik_mean_marker_rms_mm": res.ik_result.mean_rms_m * 1000.0,
                "marker_rmse_vs_ref_mm": res.marker_rmse_vs_ref_mm,
                "joint_rmse_vs_ref_deg": res.kinematic_errors_vs_ref["_summary"]["mean_rmse_deg"]
                if res.kinematic_errors_vs_ref
                else None,
                "trc": str(res.trc_path),
                "mot": str(res.mot_path),
                "qa_report": str(res.qa_path),
            },
            indent=2,
        )
    )
    return 0


def _cmd_analyze_addb(args: argparse.Namespace) -> int:
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cfg = TrackBRunConfig(
        b3d_path=Path(raw["b3d_path"]),
        trial_index=int(raw.get("trial_index", 5)),
        output_dir=Path(raw.get("output_dir", "artifacts/runs")),
        start_frame=int(raw.get("start_frame", 0)),
        max_frames=int(raw["max_frames"]) if raw.get("max_frames") is not None else None,
        run_opensim_ik=bool(raw.get("run_opensim_ik", True)),
        run_opensim_id=bool(raw.get("run_opensim_id", True)),
        run_id=raw.get("run_id"),
    )
    res = run_track_b_pipeline(cfg)
    print(
        json.dumps(
            {
                "run_id": res.run_id,
                "run_dir": str(res.run_dir),
                "trial_name": res.trial_data.trial.name,
                "overall_severity": res.qa_report.overall_severity.value,
                "composite_risk_score": res.qa_report.composite_risk_score,
                "ik_vs_addb_rmse_deg": res.ik_vs_addb_rmse_deg,
                "id_vs_addb_rmse_nm": res.kinetics_audit.mean_moment_rmse_nm
                if res.kinetics_audit
                else None,
                "qa_report": str(res.qa_path),
            },
            indent=2,
        )
    )
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    eval_dir = Path(raw.get("output_eval_dir", "artifacts/eval"))
    fig_dir = Path(raw.get("figures_dir", "artifacts/figures"))
    a_sum = run_track_a_evaluation(
        session_dir=Path(raw["session_dir"]),
        output_eval_dir=eval_dir,
        trial_name=str(raw.get("trial_name", "walk")),
        error_threshold_deg=float(raw.get("track_a_error_threshold_deg", 3.0)),
    )
    b_sum = run_track_b_evaluation(
        b3d_path=Path(raw["b3d_path"]),
        output_eval_dir=eval_dir,
        max_frames_per_trial=int(raw.get("track_b_max_frames_per_trial", 600)),
    )
    figs = generate_track_a_figures(eval_dir, fig_dir) + generate_track_b_figures(eval_dir, fig_dir)
    print(json.dumps({"track_a": a_sum, "track_b": b_sum, "figures": [str(f) for f in figs]}, indent=2))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    run_dir = Path(args.runs_dir) / args.run_id
    out = write_run_report_from_dir(run_dir)
    print(json.dumps({"run_id": args.run_id, "report_md": str(out)}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="motion2mechanics",
        description="Motion2Mechanics research CLI (research software only, not a medical device).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check Python, OpenSim 4.6 API/CLI, and Git environment.")

    p_ds = sub.add_parser("inspect-dataset", help="Inspect AddBiomechanics .b3d dataset directory.")
    p_ds.add_argument("--path", required=True, help="Path to addb_dataset_publication directory or .b3d file.")

    p_vs = sub.add_parser("validate-session", help="Validate an OpenCap multi-camera video session.")
    p_vs.add_argument("--path", required=True, help="Path to OpenCap session directory.")
    p_vs.add_argument("--trial-name", default="walk", help="Trial name under InputMedia.")

    p_rk = sub.add_parser("run-kinematics", help="Run Track A video-to-kinematics pipeline.")
    p_rk.add_argument("--config", required=True, help="Path to Track A YAML config.")

    p_ab = sub.add_parser("analyze-addb", help="Run Track B AddBiomechanics .b3d analysis.")
    p_ab.add_argument("--config", required=True, help="Path to Track B YAML config.")

    p_ev = sub.add_parser("evaluate", help="Run Track A and Track B evaluation benchmarks and figures.")
    p_ev.add_argument("--config", required=True, help="Path to evaluation YAML config.")

    p_rp = sub.add_parser("report", help="Generate Markdown QA report for an existing run.")
    p_rp.add_argument("--run-id", required=True, help="Run ID directory under artifacts/runs.")
    p_rp.add_argument("--runs-dir", default="artifacts/runs", help="Base runs directory.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "doctor": _cmd_doctor,
        "inspect-dataset": _cmd_inspect_dataset,
        "validate-session": _cmd_validate_session,
        "run-kinematics": _cmd_run_kinematics,
        "analyze-addb": _cmd_analyze_addb,
        "evaluate": _cmd_evaluate,
        "report": _cmd_report,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
