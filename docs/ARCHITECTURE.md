# Architecture

Motion2Mechanics separates Track A (video-to-kinematics) from Track B (motion-capture-to-biomechanics) behind explicit domain types, SI units, and provenance tags.

## System data flow

```text
Track A (Video-to-kinematics)
  Videos (.mov) + cameraIntrinsicsExtrinsics.pickle + sessionMetadata.yaml
    -> ingest + camera (frame checks, intrinsics/extrinsics, sync check)
    -> pose (MMPose 2D keypoints .pkl / JSON + confidence checks)
    -> reconstruction (weighted DLT triangulation + optional MarkerAugmenter v0.3)
    -> opensim (OpenSim 4.6 IK via Python API or opensim-cmd.exe)
    -> kinematics + quality (joint angles, gait events, stage-wise QC scores)
    -> reporting (CSV, JSON, .trc/.mot exports, QA warnings)

Track B (Motion-capture-to-biomechanics)
  AddBiomechanics .b3d (p8.b3d)
    -> ingest.addb_b3d (pure-Python SubjectOnDisk Protobuf reader)
    -> extracted .osim + measured markers (.trc) + measured GRF (.mot)
    -> opensim (OpenSim 4.6 IK + Inverse Dynamics where MissingGRFReason is clean)
    -> kinetics + quality (GRF/moment comparison, root residuals, MissingGRFReason audit)
    -> reporting (CSV, JSON, plots, provenance-tagged outputs)
```

## Module boundaries (`motion2mechanics/`)

| Module | Single responsibility | Boundary contract |
| --- | --- | --- |
| `provenance` | `ProvenanceTag`, `WorkflowTrack`, run manifests, SHA-256 hashing | Every exported signal and table carries one explicit provenance label |
| `ingest` | Load OpenCap sessions, `.b3d` files, `.trc`, `.mot`, and `.sto` | Converts boundary units (such as mm or degrees) explicitly into SI (`m`, `rad`, `s`, `N`, `Nm`) |
| `camera` | Video integrity, Laplacian sharpness, brightness, camera projection matrices | Validates camera sync and computes 2D reprojection residuals |
| `pose` | 2D keypoint loading, confidence stats, controlled perturbations | Normalizes 2D keypoint arrays `(T, K, 3)` as `(x_px, y_px, confidence)` |
| `reconstruction` | Multi-view weighted DLT triangulation and MarkerAugmenter LSTM inference | Tags triangulated points `estimated_from_video` and augmented markers `predicted_model` |
| `opensim` | OpenSim 4.6 Python API (`opensim`) and `opensim-cmd.exe` subprocess runner | Resolves OpenSim geometry from the configured installation and runs CLI tools inside run-specific temp dirs |
| `kinematics` | Coordinate transforms, SI/degree conversions, gait-event detection, angle metrics | Never assumes gait events exist; returns explicit status when heel-strike is absent |
| `kinetics` | External-loads validation, GRF/moment normalization, OpenSim 4.6 Inverse Dynamics | Refuses to compute or label joint moments without measured external forces |
| `quality` | Stage-wise QC checks and composite risk scoring | Produces per-stage `StageQCResult` and unified `SessionQAReport` |
| `evaluation` | Track A perturbation suite and Track B trial-split reproduction experiments | Saves machine-readable CSV/JSON results before figure generation |
| `visualization` | Matplotlib figure rendering from saved evaluation outputs | Reads saved CSV/JSON results rather than hard-coded values |
| `reporting` | Structured QA reports, CSV/JSON summaries, OpenSim output bundles | Marks all outputs as research software, not clinical diagnosis |
| `cli` & `ui` | Command-line interface (`motion2mechanics`) and Streamlit research UI | Thin shells calling pure library functions |

## Provenance taxonomy

Every signal produced or inspected by Motion2Mechanics is tagged with one of six provenance labels:

- `measured`: directly recorded optical markers, force-plate GRF/COP/torque, or raw video frames.
- `estimated_from_video`: 2D pose keypoints or 3D points triangulated from multi-view video.
- `opensim_ik`: joint coordinates and marker residuals computed by OpenSim Inverse Kinematics.
- `opensim_id`: joint moments computed by OpenSim Inverse Dynamics using measured external forces.
- `predicted_model`: dense anatomical markers predicted by OpenCap MarkerAugmenter LSTM `v0.3`.
- `simulated_model_derived`: kinematics or kinetics stored inside AddBiomechanics optimization passes.
