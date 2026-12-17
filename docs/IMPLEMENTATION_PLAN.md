# Implementation plan

This plan sequences Motion2Mechanics from environment setup through baseline reproduction, research validation, CLI/UI packaging, and release audit.

## Phase 4: No-Conda environment and verification scripts

- Verify `.venv` (Python 3.11.9) with `opensim==4.6`, `numpy`, `scipy`, `pandas`, `matplotlib`, `pyyaml`, `protobuf`, `grpcio-tools`, `h5py`, `opencv-python-headless`, `scikit-learn`, `streamlit`, `pytest`, and `ruff`.
- Create `pyproject.toml`, `scripts/setup_env.ps1`, `scripts/doctor.ps1`, and `scripts/run_smoke_test.ps1`.
- Acceptance gate: `doctor.ps1` and a minimal OpenSim 4.6 model load/IK smoke test pass without Conda or global `PATH` edits.

## Phase 5: Data adapters and baseline reproduction

- Compile Nimble `SubjectOnDisk.proto` via `grpcio-tools` and verify reading `addb_dataset_publication\train\No_Arm\vanderZee2022_Formatted_No_Arm\p8\p8.b3d` (trial count, frame counts, markers, force plates, `MissingGRFReason`, embedded `.osim`).
- Fetch required `stanfordnmbl/opencap-test-data` fixtures (`Data/sync_2-cameras` and `Data/calibration-fixtures/sync_2-cameras`) into gitignored `data/`.
- Reproduce Track A baseline (`walk` 2D MMPose keypoints -> weighted DLT triangulation -> OpenSim 4.6 IK -> comparison against `OutputReference/walk.mot`) and Track B baseline (extract `.osim`, `.trc`, `.mot` for selected `p8` trials and run OpenSim 4.6 IK).
- Acceptance gate: unit tests verify `.b3d`, `.trc`, `.mot`, coordinate transforms, and OpenSim 4.6 IK execution.

## Phase 6: Stage-wise quality control contribution

- Implement `motion2mechanics/quality/` covering video quality, 2D pose confidence/outliers, triangulation reprojection residual, bone-length CV, joint ROM/jerk, OpenSim IK marker RMS, and Track B `MissingGRFReason` plus root residual auditing.
- Implement configurable `baseline` vs. `qc_scored` pipelines and pure-NumPy/h5py `MarkerAugmenter` `v0.3` adapter (verified against OpenCap reference markers).
- Acceptance gate: deterministic QC metrics run on both Track A and Track B inputs with unit tests covering clean and degraded cases.

## Phase 7: Scientific evaluation

- Run Track A controlled perturbation benchmark on `sync_2-cameras/walk` (camera desync, keypoint occlusion/dropout, pixel jitter, blur) and compute Spearman `rho`, AUROC, and bootstrap 95% confidence intervals against unperturbed OpenCap walking kinematics.
- Run Track B within-subject trial evaluation on `p8.b3d` (OpenSim 4.6 IK and Inverse Dynamics on clean vs. flagged `MissingGRFReason` walking trials).
- Export machine-readable CSV/JSON results under `artifacts/eval/` and generate paper figures directly from saved files.

## Phase 8: CLI, local UI, and integration verification

- Expose `motion2mechanics` CLI commands (`doctor`, `inspect-dataset`, `validate-session`, `run-kinematics`, `analyze-addb`, `evaluate`, `report`).
- Build a local Streamlit workbench (`motion2mechanics/ui/app.py`) displaying sessions, trials, 2D/3D overlays, OpenSim model summary, joint-angle/GRF/moment plots (only when valid), QC warnings, provenance tags, and CSV/JSON/OpenSim bundle export.
- Verify the live Streamlit UI in a browser using Chrome DevTools (`console`, `network`, interactive widgets, screenshot).

## Phase 9: Manuscript, documentation, and release audit

- Update `README.md`, `REPRODUCIBILITY.md`, `CITATION.cff`, `LICENSE`, and `paper/MANUSCRIPT.md` with only measured results and verified references.
- Run `ruff`, `pytest`, smoke tests, and a clean-state check (`git status` / `.gitignore` verification) plus an independent cross-model audit of the code, results, and `decisions.tsv`.
