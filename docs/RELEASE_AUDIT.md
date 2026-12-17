# Independent release-readiness audit

This document summarizes the Phase 9 independent verification of Motion2Mechanics, the blockers identified during audit, the fixes verified afterward, and the remaining scope and hardware limitations.

## Audit summary

An independent read-only verifier subagent (`research`, `Model: "pro"`, conversation `2b7e69f6-a1b4-43d1-9aae-892c6f7ddebb`) audited `decisions.tsv` against the session transcript, cross-checked every metric in `paper/MANUSCRIPT.md` and `README.md` against `artifacts/eval/*.json` and `*.csv`, and inspected `motion2mechanics/` and `tests/`.

All quantitative claims matched saved evaluation artifacts. The verifier flagged five release blockers that have now been resolved:

1. **Missing `MarkerAugmenter v0.3` download instructions and silent skip (`REPRODUCIBILITY.md`, `pipelines.py`):** Added the pinned `opencap-core` (`e5d29f12...`) download commands to `REPRODUCIBILITY.md` and updated `run_track_a_pipeline` to raise `FileNotFoundError` when a configured `augmenter_lstm_dir` is absent on disk.
2. **Track B provenance and Hypothesis H2 framing (`addb_b3d.py`, `pipelines.py`, `MANUSCRIPT.md`):** Separated `raw_force_plate` (`measured`) from `dynamics_pass_contact_wrenches` (`simulated_model_derived`) and explicitly documented in `MANUSCRIPT.md` that Hypothesis H2's ID-torque separation did not hold (`2.19 Nm` clean vs. `2.20 Nm` flagged) because OpenSim ID receives AddBiomechanics' own `dynamics`-pass coordinates and contact wrenches.
3. **Inverse dynamics metric aggregation and dead parameter (`kinetics/inverse_dynamics.py`):** Removed unused `use_addb_coordinates` and aligned `clean_frame_moment_rmse_nm` / `flagged_frame_moment_rmse_nm` to average per-joint RMSE consistently with `mean_moment_rmse_nm`.
4. **Metadata and script accuracy (`MODEL_CARD.md`, `docs/DATASET_AUDIT.md`, `requirements-lock.txt`, `examples/synthetic_gait_example.py`, `decisions.tsv`):** Corrected `81 muscles` to `80` (`model.getMuscles().getSize()`), excluded local editable path from `requirements-lock.txt`, used matching marker pairs in `synthetic_gait_example.py`, repaired malformed TSV tabs and UTC timestamps in `decisions.tsv`, and added explicit in-sample calibration caveats in `MANUSCRIPT.md`.
5. **End-to-end `evaluate` CLI and clean `main` commit:** Ran `motion2mechanics evaluate --config configs/evaluation.yaml` end-to-end after all code edits (`exit 0`, duration `23m12s`) and committed clean source and documentation to `main` with `.gitignore` excluding `.venv/`, `data/`, `addb_dataset_publication/`, `artifacts/`, and logs.

## Verified checks after final edits

- `ruff check motion2mechanics tests examples`: passed (`0` errors).
- `pytest`: `21 passed` (covers units/frames, `.trc`/`.mot` I/O, provenance kinetics guard, stereo triangulation and perturbations, stage QC, gait events, missing-augmenter boundary, OpenSim 4.6 API/CLI, `p8.b3d` reading, `MarkerAugmenterV03`, CLI commands, and Streamlit `AppTest`).
- `examples/synthetic_gait_example.py`: passed (`ik_mean_marker_rms_mm = 3.0843`, `mean_bone_length_cv_pct = 0.8178`, `pass`).
- `motion2mechanics evaluate --config configs/evaluation.yaml`: passed (`exit 0`), regenerating `artifacts/eval/*` and `artifacts/figures/*.png`.

## Remaining limitations and non-blocking caveats

- **No CUDA GPU / no Conda:** Live upstream `opencap-core/mmpose/loop_mmpose.py` requires CUDA (`torch.cuda.is_available()`) and Docker/Conda; Track A validates precomputed MMPose 2D `.pkl` keypoints and user-supplied 2D keypoints.
- **Partial local AddBiomechanics dataset (`N = 1`):** Only `p8.b3d` (`vanderZee2022_Formatted_No_Arm`) exists locally, so Track B cannot establish cross-subject generalization.
- **In-sample Track A QC calibration:** The calibrated thresholds (`2.2 px`, `3.5%` CV, `17.0 mm`) and stage weights (`0.15/0.45/0.40`) were tuned and evaluated on 22 perturbation conditions from one walking trial (`N = 1`).
- **Chrome DevTools MCP unavailable:** Browser DevTools attachment failed (`DevToolsActivePort` absent because Chrome remote debugging was not active). Live Streamlit server HTTP `200` and headless `AppTest` across all three UI views passed instead.

## Release recommendation

**Ready with documented caveats** for research repository release (`Apache-2.0` code only; excluding `data/` and `addb_dataset_publication/`). Not ready for peer-reviewed journal submission as a multi-subject generalization paper until additional AddBiomechanics subjects and multi-trial paired video-plus-mocap validation sessions are added.
