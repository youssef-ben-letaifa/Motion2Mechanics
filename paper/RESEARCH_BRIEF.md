# Research brief: Stage-wise quality control and provenance-aware uncertainty in gait biomechanics

## Research gap and problem statement

Markerless smartphone-based motion capture lowers the hardware barrier for human gait analysis, but multi-stage reconstruction pipelines accumulate errors silently across video acquisition, 2D keypoint detection, multi-view triangulation, marker augmentation, and OpenSim inverse kinematics. In `opencap-processing` (`ActivityAnalyses/gait_analysis.py`), the OpenCap authors explicitly note that 2D detectors such as HRNet can emit high-confidence keypoints even when a walking subject leaves the camera field of view or geometry degrades. Conversely, in optical motion-capture datasets such as AddBiomechanics (`vanderZee2022_Formatted_No_Arm`), frames can satisfy kinematic marker-tracking tolerances while still failing inverse-dynamics force-plate consistency checks (`MissingGRFReason`, linear/angular residuals). Existing pipelines either rely on single-stage heuristics (such as 2D bounding-box or keypoint confidence thresholds) or expose raw solver logs without unified stage-wise quality scores and strict provenance labels.

## Scope and target users

- **Target users:** Biomechanics and computer-vision researchers who run reproducible gait-kinematics workflows on consumer Windows hardware without Conda, and who need clear auditability separating measured, video-estimated, and model-derived signals.
- **Movement scope (v1):** Human walking (gait) only. Running, squatting, jumping, and clinical diagnosis are out of scope for v1.
- **Dual-workflow boundary:**
  - **Track A (Video-to-kinematics):** Synchronized multi-view walking videos, camera calibration, 2D keypoints, 3D marker triangulation, optional marker augmentation, OpenSim 4.6 inverse kinematics, and stage-wise quality checks.
  - **Track B (Motion-capture-to-biomechanics):** Local AddBiomechanics `.b3d` gait trials (`vanderZee2022_Formatted_No_Arm/p8/p8.b3d`), optical marker validation, OpenSim 4.6 inverse kinematics and inverse dynamics reproduction (where valid force-plate data exist), and physics-residual auditing.

## Primary contribution (Option A with Option D support)

Motion2Mechanics contributes a **stage-wise biomechanical quality-control (QC) and uncertainty scoring framework** (Option A) delivered inside a **reproducible, no-Conda Windows toolkit** (Option D):

1. **Stage-wise QC vector across the full pipeline:**
   - Stage 1 (Video): frame sharpness (Laplacian variance), brightness/clipping, and frame-count/FPS consistency across camera views.
   - Stage 2 (2D pose): per-keypoint confidence distribution, low-confidence dropout rate, and temporal jump outliers.
   - Stage 3 (Multi-view geometry): DLT triangulation reprojection residual (in pixels), inter-camera baseline/view coverage, and cross-view temporal desynchronization sensitivity.
   - Stage 4 (Kinematics and anatomy): rigid segment bone-length coefficient of variation across walking frames, anatomical joint-angle range-of-motion (ROM) and angular-velocity checks, and OpenSim IK marker RMS error (metres).
   - Stage 5 (Physics / Track B only, where measured force plates exist): AddBiomechanics `MissingGRFReason` audit, root linear/angular residuals normalized by body weight and body weight times height, and OpenSim 4.6 Inverse Dynamics comparison.
2. **Provenance-first data model:** Every exported signal carries one explicit provenance tag (`measured`, `estimated_from_video`, `opensim_ik`, `opensim_id`, `predicted_model`, or `simulated_model_derived`). Video-only runs never fabricate or label ground-reaction forces or joint moments as measured.

## Research questions and falsifiable hypotheses

### Track A hypothesis (H1: Stage-wise QC predicts gait kinematic degradation)

- **Question:** Do multi-stage geometric and anatomical QC metrics detect and rank kinematic degradation under realistic recording perturbations better than 2D pose confidence alone?
- **Hypothesis (H1):** Across controlled perturbations applied to synchronized 2-camera walking data (`opencap-test-data/Data/sync_2-cameras/walk`), a composite stage-wise QC risk score (combining triangulation reprojection error, bone-length variance, and OpenSim IK marker RMS) achieves positive rank correlation (Spearman rho >= 0.60, p < 0.01) with joint-angle RMSE against the unperturbed OpenCap walking kinematics reference, and achieves higher AUROC than 2D keypoint confidence alone when detecting trials whose joint-angle RMSE exceeds 3.0 degrees.
- **Baselines:**
  1. Single-stage 2D confidence score (mean HRNet keypoint confidence).
  2. Unconstrained DLT triangulation + OpenSim 4.6 IK baseline without stage-wise QC flagging.
- **Controlled perturbations (Track A):**
  1. Inter-camera desynchronization offset (`delta_t` in `{0, 1, 2, 3, 4, 6}` frames).
  2. Keypoint confidence dropout / synthetic lower-limb occlusion (`dropout_rate` in `{0.0, 0.1, 0.2, 0.3}` and `conf_noise`).
  3. 2D keypoint pixel jitter (`sigma_px` in `{0, 2, 5, 10}` pixels) and synthetic video Gaussian blur / brightness shift on video frame QC checks.
  4. Temporal window / gait speed sensitivity (sliding-window evaluation across the walking pass).

### Track B hypothesis (H2: OpenSim 4.6 reproduction and physics residual audit)

- **Question:** On `vanderZee2022_Formatted_No_Arm` participant `p8` (`p8.b3d`), how closely do standalone OpenSim 4.6 Inverse Kinematics and Inverse Dynamics reproduce AddBiomechanics trajectories, and do `MissingGRFReason` and root residuals separate physically consistent frames from inconsistent frames?
- **Hypothesis (H2):** On walking trials in `p8.b3d` where `MissingGRFReason == notMissingGRF` across the evaluated stride window, OpenSim 4.6 IK reproduces AddBiomechanics lower-limb joint angles within 2.0 degrees RMSE, and OpenSim 4.6 Inverse Dynamics using the trial's measured force-plate ground-reaction wrenches reproduces AddBiomechanics joint torques more closely on clean frames (`notMissingGRF`) than on frames flagged with force-plate discrepancies (`MissingGRFReason != notMissingGRF` or elevated root residuals).

## Data, splits, and explicit scope limitations

- **Track A dataset:** `stanfordnmbl/opencap-test-data` (`Data/sync_2-cameras/walk` and `neutral`, plus `Data/calibration-fixtures/sync_2-cameras`). Limitation: `sync_2-cameras/walk` provides OpenCap reference kinematics (`walk.mot`) and augmented 3D markers (`walk.trc`) rather than simultaneous optical mocap and force-plate ground truth, so Track A perturbations measure sensitivity and degradation relative to the unperturbed OpenCap walking reference.
- **Track B dataset:** `addb_dataset_publication/train/No_Arm/vanderZee2022_Formatted_No_Arm/p8/p8.b3d`. Limitation: only 1 participant (`p8`) exists locally. All Track B evaluations therefore use **trial-level splits within `p8`** (grouped by trial condition / speed) rather than cross-subject splits. Motion2Mechanics will explicitly report `N = 1` participant and will not claim cross-subject generalization.

## Evaluation metrics and statistical plan

- **Track A metrics:** 2D reprojection error (px), missing-keypoint rate (%), 3D marker position RMSE (mm), bone-length coefficient of variation (%), OpenSim IK marker RMS (m), lower-limb joint-angle MAE and RMSE (degrees for hip flexion/adduction/rotation, knee angle, ankle angle), temporal smoothness (mean squared jerk), Spearman correlation (`rho`, `p`-value), and AUROC with trial-level bootstrap 95% confidence intervals (where sample count permits).
- **Track B metrics:** OpenSim 4.6 IK vs. AddBiomechanics joint-angle RMSE (degrees), marker RMS (mm), GRF magnitude summary (N and % BW), Inverse Dynamics vs. AddBiomechanics joint-moment RMSE (Nm and % BW*height), root linear residual (N and % BW), root angular residual (Nm and % BW*height), and `MissingGRFReason` prevalence across trials.
- **Artifact traceability:** All metrics will be exported to CSV and JSON under `artifacts/eval/` and plotted directly from those saved files.
