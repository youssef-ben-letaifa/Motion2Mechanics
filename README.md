# Motion2Mechanics

Motion2Mechanics is research software for gait biomechanics. It connects video-based pose reconstruction and optical motion-capture data to OpenSim, with quality checks and provenance labels throughout the workflow.

> **Research use only.** This software is not a medical device and is not intended for diagnosis or treatment.

## What it does

Motion2Mechanics has two separate workflows:

- **Track A — video to kinematics:** checks synchronized camera videos and 2D keypoints, triangulates 3D motion, optionally predicts anatomical markers, and runs OpenSim inverse kinematics (IK). Video-derived motion is not used to claim measured ground-reaction forces or joint moments.
- **Track B — motion capture to biomechanics:** reads AddBiomechanics `.b3d` files, audits force-plate and residual metadata, exports OpenSim inputs, and runs IK and inverse dynamics (ID) when suitable force data are available.

Both tracks produce quality-control summaries and outputs tagged by their source, such as measured, video-estimated, or model-predicted.

## Workflow overview

```mermaid
flowchart LR
    subgraph A["Track A · video to kinematics"]
        A0["Synchronized videos<br/>Camera calibration"] --> A1["Video checks<br/>Quality · camera sync"]
        A2["2D pose keypoints<br/>Precomputed or supplied"] --> A3["Pose checks<br/>Confidence · outliers"]
        A1 --> A4["Weighted DLT<br/>3D triangulation"]
        A3 --> A4
        A4 --> A5["Marker augmentation<br/>Optional · predicted markers"]
        A5 --> A6["OpenSim inverse kinematics<br/>Joint coordinates · marker RMS"]
    end

    subgraph B["Track B · motion capture to biomechanics"]
        B0["AddBiomechanics .b3d"] --> B1["Protobuf decoding<br/>Trials · markers · force data"]
        B1 --> B2["Trial quality audit<br/>MissingGRFReason · residuals"]
        B1 --> B3["OpenSim inputs<br/>.osim · .trc · measured .mot"]
        B3 --> B4["OpenSim inverse kinematics"]
        B3 --> B5{"Suitable measured<br/>force data?"}
        B2 --> B5
        B5 -->|Yes| B6["OpenSim inverse dynamics"]
        B5 -->|No| B7["Skip joint-moment calculation"]
    end

    subgraph C["Shared checks and reporting"]
        C0["Stage-wise quality checks<br/>Keypoints · reprojection · bone lengths<br/>IK marker error · force/residual flags"]
        C1["Provenance labels<br/>measured · estimated_from_video<br/>predicted_model · opensim_ik · opensim_id"]
        C2["Reviewable outputs<br/>CSV · JSON · plots · OpenSim files"]
        C0 --> C1 --> C2
    end

    A6 --> C0
    B2 --> C0
    B4 --> C0
    B6 --> C0
    B7 --> C0

    classDef input fill:#eef4ff,stroke:#4775b8,color:#172b4d
    classDef process fill:#f5f7fa,stroke:#708090,color:#202b36
    classDef gate fill:#fff3cd,stroke:#b88700,color:#382b00
    classDef output fill:#e8f5e9,stroke:#388e3c,color:#17351a
    class A0,A2,B0 input
    class A1,A3,A4,A5,A6,B1,B2,B3,B4,B6,B7,C0,C1 process
    class B5 gate
    class C2 output
```

## Example results

The figures below summarize the included Track A perturbation and quality-control analyses and Track B reproduction checks. The plots are generated from saved evaluation outputs; no participant video is stored in this repository.

| Track A: perturbation sensitivity | Track A: ROC and AUROC |
| :---: | :---: |
| ![Track A perturbation sensitivity and QC correlation](docs/images/fig1_track_a_qc_perturbation.png) | ![Track A ROC curves and AUROC comparison](docs/images/fig2_track_a_auroc.png) |

| Track A: stage ablation | Track A: 3D reconstruction |
| :---: | :---: |
| ![Track A stage ablation and LOPO CV](docs/images/fig5_track_a_stage_ablation_lopo.png) | ![Track A 3D reconstruction sequence](docs/images/fig8_track_a_3d_skeleton_sequence.png) |

| Track B: skeleton and measured GRF | Track B: residual and moment audit |
| :---: | :---: |
| ![Track B 3D skeleton and GRF sequences](docs/images/fig6_track_b_3d_skeleton_grf.png) | ![Track B residuals and per-joint ID RMSE](docs/images/fig7_track_b_id_residuals_detail.png) |

| Track B: IK reproduction |
| :---: |
| ![Track B p8 IK reproduction and segment residuals](docs/images/fig3_track_b_p8_reproduction.png) |

Detailed overlay and interactive 3D outputs can be regenerated locally with `scripts/generate_detailed_visuals.py`. They are written under ignored output folders.

## Requirements

The documented setup targets 64-bit Windows, Python 3.11, and OpenSim 4.6. Conda is not required. The setup scripts use `C:\OpenSim 4.6` by default; the doctor and smoke-test scripts accept a different OpenSim installation path.

Create the project environment and check the OpenSim installation:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
powershell -ExecutionPolicy Bypass -File scripts\doctor.ps1
powershell -ExecutionPolicy Bypass -File scripts\run_smoke_test.ps1
```

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for pinned upstream revisions, data setup, and reproduction commands.

## Quick start

Run the synthetic gait example, which does not need the external research datasets:

```powershell
.\.venv\Scripts\python.exe examples\synthetic_gait_example.py
```

Useful CLI commands:

```powershell
.\.venv\Scripts\python.exe -m motion2mechanics doctor
.\.venv\Scripts\python.exe -m motion2mechanics validate-session --path data\opencap_test_data\Data\sync_2-cameras
.\.venv\Scripts\python.exe -m motion2mechanics run-kinematics --config configs\opencap_local.yaml
.\.venv\Scripts\python.exe -m motion2mechanics inspect-dataset --path addb_dataset_publication
.\.venv\Scripts\python.exe -m motion2mechanics analyze-addb --config configs\addb_subset.yaml
.\.venv\Scripts\python.exe -m motion2mechanics evaluate --config configs\evaluation.yaml
```

Start the local Streamlit workbench:

```powershell
.\.venv\Scripts\python.exe -m streamlit run motion2mechanics\ui\app.py
```

The app provides separate Track A, Track B, and evaluation views at `http://localhost:8501`.

## Data and model files

Raw research datasets, participant videos, pretrained model weights, and run-specific artifacts are not included. The selected summary figures above are committed under `docs/images/`. Place locally obtained data and model assets in the ignored `data/` or `addb_dataset_publication/` directories and follow their source licenses and attribution requirements.

- Track A accepts synchronized videos, camera calibration, and 2D pose keypoints. The reproducibility guide describes the pinned OpenCap test fixtures and MarkerAugmenter assets.
- Track B reads AddBiomechanics `.b3d` files, for example under `addb_dataset_publication/`. The current evaluation covers one participant, so its results do not establish cross-subject generalization.

See [DATA_CARD.md](DATA_CARD.md), [MODEL_CARD.md](MODEL_CARD.md), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dataset, model, and attribution details.

## Limitations

- The upstream MMPose runtime depends on CUDA and Docker. Track A can use precomputed keypoints or user-provided 2D JSON/PKL inputs when that runtime is unavailable.
- Track B inverse-dynamics results depend on valid measured force-plate inputs and the source data's quality flags.
- Evaluation uses limited walking data. The reported results should be treated as workflow checks and research findings within that scope.

## Project documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Reproducibility guide](REPRODUCIBILITY.md)
- [Data card](DATA_CARD.md)
- [Model card](MODEL_CARD.md)
- [Third-party notices](THIRD_PARTY_NOTICES.md)
- [Citation metadata](CITATION.cff)

## License and citation

Original Motion2Mechanics code is licensed under Apache-2.0; third-party software, datasets, and model assets retain their own terms. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Citation metadata is provided in [CITATION.cff](CITATION.cff).
