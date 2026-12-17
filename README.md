# Motion2Mechanics

Motion2Mechanics is reproducible, provenance-aware research software for human walking biomechanics. It connects multi-view video pose reconstruction (Track A) and optical motion-capture plus force-plate physics auditing (Track B) to OpenSim 4.6 without Conda.

> Research software only. Motion2Mechanics is not a certified medical device and must not be used for clinical diagnosis or patient treatment.

## Key capabilities

- **No-Conda Windows execution:** Runs on Python 3.11.9 (`venv` + `pip`) with OpenSim `4.6` Python bindings and `opensim-cmd.exe` CLI isolation.
- **Strict workflow and provenance separation:**
  - **Track A (Video-to-kinematics):** Ingests synchronized multi-view walking videos, camera calibration, and 2D MMPose keypoints; runs weighted DLT triangulation, pure-NumPy/h5py OpenCap `MarkerAugmenter` `v0.3` inference, OpenSim 4.6 Inverse Kinematics, kinematic gait-event detection, and stage-wise quality control. Refuses to compute or label joint moments from video alone.
  - **Track B (Motion-capture-to-biomechanics):** Decodes AddBiomechanics `.b3d` files directly in pure Python via compiled `SubjectOnDisk.proto` (without `nimblephysics` C++ binaries or WSL), exports OpenSim `.osim`, `.trc`, and `.mot` files, reproduces OpenSim 4.6 Inverse Kinematics and Inverse Dynamics where measured force-plate data exist, and audits `MissingGRFReason` and root residuals.
- **Stage-wise quality control (Option A):** Quantifies video blur/exposure/sync, 2D keypoint confidence and jumps, multi-view triangulation reprojection error, segment bone-length coefficient of variation, OpenSim IK marker RMS, and Track B physics residuals.

## Architecture

```mermaid
flowchart TD
    subgraph TrackA["Track A: Video-to-Kinematics (No GRF Inferred)"]
        VA["Synchronized .mov + Camera Calibration"] --> M2K["Motion-Centroid Video Matcher & Video QC"]
        KP["2D MMPose .pkl Keypoints (estimated_from_video)"] --> M2K
        M2K --> DLT["Weighted DLT Triangulation + Checkerboard R_y(90) R_x(90)"]
        DLT --> LSTM["Pure-NumPy MarkerAugmenter v0.3 LSTM (predicted_model)"]
        LSTM --> IK_A["OpenSim 4.6 InverseKinematicsTool (opensim_ik)"]
        IK_A --> GAIT_A["Zeni Kinematic Gait Events + 6 Hz Butterworth LP"]
        IK_A -. "ProvenanceViolationError (Video-only ID blocked)" .-> GUARD["Strict Measured-Force Guard"]
    end

    subgraph TrackB["Track B: Mocap-to-Biomechanics (AddBiomechanics)"]
        B3D["AddBiomechanics .b3d Archive"] --> PROTO["Pure-Python SubjectOnDisk Protobuf Decoder"]
        PROTO --> AUDIT["MissingGRFReason & Root Residual Physics Audit"]
        PROTO --> EXP["SI OpenSim Export (.osim, .trc, measured .mot)"]
        EXP --> IK_B["OpenSim 4.6 IK + InverseDynamicsTool (opensim_id)"]
    end

    GAIT_A --> QC["Stage-Wise QC Engine (2D, Reproj, Bone CV, IK RMS, Residuals)"]
    IK_B --> QC
    AUDIT --> QC
    QC --> OUT["Provenance-Tagged Exports: CLI, Streamlit 3D Workbench, Plots, CSV/JSON"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for module boundaries and [docs/PROVENANCE_AND_LICENSE_AUDIT.md](docs/PROVENANCE_AND_LICENSE_AUDIT.md) for pinned upstream commits.

## Visual results summary

| Track A perturbation sensitivity & QC correlation | Track A ROC & AUROC vs. 2D confidence |
| :---: | :---: |
| ![Track A perturbation sensitivity and QC correlation](docs/images/fig1_track_a_qc_perturbation.png) | ![Track A ROC curves and AUROC comparison](docs/images/fig2_track_a_auroc.png) |

| Track A stage ablation, LOPO CV & 6 Hz filter effect | Track A 3D reconstruction & calibrated 2-camera rig |
| :---: | :---: |
| ![Track A stage ablation and LOPO CV](docs/images/fig5_track_a_stage_ablation_lopo.png) | ![Track A 3D reconstruction sequence](docs/images/fig8_track_a_3d_skeleton_sequence.png) |

| Track B 4-phase 3D skeleton, GRF & OpenSim ID | Track B MissingGRFReason & Hicks <5% BW audit |
| :---: | :---: |
| ![Track B 3D skeleton and GRF sequences](docs/images/fig6_track_b_3d_skeleton_grf.png) | ![Track B residuals and per-joint ID RMSE](docs/images/fig7_track_b_id_residuals_detail.png) |

| Track B (`p8.b3d`) IK reproduction & 137-segment residual separation |
| :---: |
| ![Track B p8 IK reproduction and segment residuals](docs/images/fig3_track_b_p8_reproduction.png) |

> *Note:* Video-frame overlay `fig4_track_a_gait_cycles_and_overlay.png` and standalone interactive 3D HTML files (`track_a_3d_interactive.html`, `track_b_3d_interactive.html`) are generated locally into gitignored `artifacts/figures/` (and copied into `report/figures/`) by `scripts\generate_detailed_visuals.py`, keeping third-party raw video frames out of Git.

## Installation without Conda

Prerequisites on Windows:

- OpenSim `4.6` installed at `C:\OpenSim 4.6`
- 64-bit Python `3.11.9`
- Git and Git LFS

Create the project-local environment and verify OpenSim bindings:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
powershell -ExecutionPolicy Bypass -File scripts\doctor.ps1
powershell -ExecutionPolicy Bypass -File scripts\run_smoke_test.ps1
```

See [docs/ENVIRONMENT_NO_CONDA.md](docs/ENVIRONMENT_NO_CONDA.md) and [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for full details.

## Quick start

Run the synthetic gait example (requires only the local OpenSim 4.6 installation, no external datasets):

```powershell
.\.venv\Scripts\python.exe examples\synthetic_gait_example.py
```

Run the CLI commands:

```powershell
.\.venv\Scripts\python.exe -m motion2mechanics doctor
.\.venv\Scripts\python.exe -m motion2mechanics inspect-dataset --path addb_dataset_publication
.\.venv\Scripts\python.exe -m motion2mechanics validate-session --path data\opencap_test_data\Data\sync_2-cameras
.\.venv\Scripts\python.exe -m motion2mechanics run-kinematics --config configs\opencap_local.yaml
.\.venv\Scripts\python.exe -m motion2mechanics analyze-addb --config configs\addb_subset.yaml
.\.venv\Scripts\python.exe -m motion2mechanics evaluate --config configs\evaluation.yaml
```

Launch the local Streamlit research workbench (supports interactive 3D skeletons, camera overlays, gait-cycle curves, and all saved figures):

```powershell
.\.venv\Scripts\python.exe -m streamlit run motion2mechanics\ui\app.py
```

Open direct views in your browser:

- Track A (2D video overlays + interactive 3D reconstruction + 6 Hz filter toggle): `http://localhost:8501/?view=track_a`
- Track B (interactive 3D skeleton + measured GRF vectors + OpenSim IK/ID audit): `http://localhost:8501/?view=track_b`
- Saved Evaluation Results (KPI cards + `fig1` to `fig8` gallery): `http://localhost:8501/?view=eval`

Regenerate all detailed static figures (`fig4` to `fig8`) and standalone interactive 3D HTML files (`track_a_3d_interactive.html`, `track_b_3d_interactive.html`):

```powershell
.\.venv\Scripts\python.exe scripts\generate_detailed_visuals.py
```

To save high-resolution PNG screenshots yourself from the running workbench:

- Any interactive 3D Plotly chart has a camera icon ("Download plot as a png") in its top-right hover toolbar.
- Any open Edge or Chrome view can be captured cleanly via `Ctrl+Shift+S` ("Capture full page").

## Datasets and cards

- **Track A video fixtures:** `stanfordnmbl/opencap-test-data` (`Data/sync_2-cameras`), fetched into gitignored `data/`. See [DATA_CARD.md](DATA_CARD.md) and [MODEL_CARD.md](MODEL_CARD.md).
- **Track B mocap/force-plate dataset:** Local `addb_dataset_publication\train\No_Arm\vanderZee2022_Formatted_No_Arm\p8\p8.b3d` (`N = 1` participant, `137` trial segments, `245,040` frames at `120 Hz`). See [docs/DATASET_AUDIT.md](docs/DATASET_AUDIT.md).

## Current limitations

- Upstream `opencap-core` live MMPose inference requires CUDA and Docker; on this CPU-only AMD Radeon workstation, Track A uses precomputed OpenCap MMPose 2D `.pkl` keypoints or user-supplied 2D JSON/PKL keypoints.
- Only one AddBiomechanics participant (`p8`) exists locally, so Track B evaluations reflect within-subject trial splits (`N = 1`) rather than cross-subject generalization.
- `sync_2-cameras/walk` evaluates sensitivity against OpenCap reference outputs (`walk.trc`, `walk.mot`) rather than paired optical mocap plus force plates.

## License and citation

Motion2Mechanics code is licensed under Apache-2.0 ([LICENSE](LICENSE)). Third-party dependencies, pretrained weights, and datasets retain their respective licenses and attributions in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [CITATION.cff](CITATION.cff).
