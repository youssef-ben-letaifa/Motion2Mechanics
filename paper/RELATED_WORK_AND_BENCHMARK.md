# Related work and benchmark design

This note synthesizes the methodological foundation behind the Motion2Mechanics validation framework, kinematic gait-event extraction, signal conditioning, and multi-stage quality control.

## OpenSim verification and validation standards

Hicks et al. (2015) defined community verification and validation thresholds for musculoskeletal modeling and inverse-dynamics simulations in OpenSim (*Journal of Biomechanical Engineering* 137(2):020905). Two guidelines directly govern Motion2Mechanics quality gates:

1. **Inverse kinematics marker residuals.** Root-mean-square marker tracking error should stay below 2.0 cm (20 mm), and maximum marker error should stay below 4.0 cm (40 mm). Values above these thresholds flag scaling mismatch, marker mislabeling, or corrupted 3D trajectories.
2. **Inverse dynamics residual forces and moments.** When all external forces are accurately measured, residual forces applied to the pelvis should remain small, specifically RMS below 5 N or below 5% of body weight in high-acceleration tasks (peak under 15 to 20 N), and residual moments should remain below 1% of body weight multiplied by height (or under ~30 Nm peak). Segments exceeding 5% body weight linear residual indicate missing ground-reaction force plate contacts or inconsistent center-of-pressure assignment.

## Markerless video-to-kinematics and failure modes

Uhlrich et al. (2023) introduced OpenCap (*PLOS Computational Biology* 19(10):e1011462), combining synchronized multi-view 2D pose detection (OpenPose or MMPose), DLT triangulation, a long short-term memory (LSTM) anatomical marker augmenter, and OpenSim scaling plus inverse kinematics. Subsequent independent validation studies from 2023 through 2026 document four recurring failure modes in multi-camera smartphone markerless capture:

- **Clock drift and temporal desynchronization.** Even 1 to 3 frames of inter-camera offset degrades triangulation of fast swing-phase landmarks, inflating joint-angle error while leaving single-view 2D keypoint confidence virtually unchanged.
- **Occlusion and field-of-view exits.** Brief marker dropouts affect 10% to 30% of out-of-lab trials when limbs cross or exit one camera frustum.
- **Anatomical plane asymmetry.** Sagittal-plane hip, knee, and ankle angles consistently achieve lower error (typically under 4 to 6 deg RMSE) than frontal-plane hip adduction or transverse-plane rotations.
- **Single-stage confidence blindness.** High 2D keypoint detection confidence alone fails to warn against inter-camera desynchronization or systematic multi-view triangulation drift.

## AddBiomechanics physics audit and source benchmarks

Werling et al. (2023, 2024) released AddBiomechanics (`doi:10.1007/978-3-031-73223-2_27`), standardizing optical motion-capture and force-plate datasets into `.b3d` binary archives via NimblePhysics bilevel optimization. Within the `No_Arm` cohort, van der Zee et al. (2022) recorded instrumented treadmill walking across speeds (`p8.b3d`). Inspecting `.b3d` frame headers exposes explicit `MissingGRFReason` annotations (`notMissingGRF` vs `measuredGrfZeroWhenAccelerationNotZero` / uninstrumented swing or transitional segments), enabling automated separation of clean physics segments from flagged segments before inverse dynamics evaluation.

## Gait-cycle kinematics and signal conditioning

Zeni et al. (2008) established kinematic heel-strike and toe-off detection from the anteroposterior excursion of the heel and toe markers relative to the pelvis/sacrum (*Gait & Posture* 27(4):710–714, `doi:10.1016/j.gaitpost.2007.07.007`), matching force-plate event timing within 1 frame on 94% of healthy treadmill trials and within 2 frames on 98% of overground trials. Paired with zero-phase 4th-order Butterworth low-pass filtering (6 Hz cutoff, `scipy.signal.filtfilt`), kinematic event detection allows gait-cycle normalization (0 to 100% stride) and spatiotemporal extraction (stride time, cadence, stance fraction) on both video-only Track A outputs and instrumented Track B trials without inferring external forces on Track A.

## Research gap addressed by Motion2Mechanics

1. **Out-of-sample QC generalization.** Rather than fitting risk thresholds in-sample alone, Track A evaluates Leave-One-Perturbation-Family-Out (LOPO) cross-validated AUROC across held-out failure families (`desync`, `dropout`, `jitter`, `combined`) and decomposes AUROC stage by stage (`2D confidence` vs `triangulation reprojection` vs `kinematic bone CV / IK residual / jerk` vs `composite`).
2. **Pre-kinetics filtering ablation.** We quantify whether zero-phase 6 Hz Butterworth kinematic filtering mitigates high-frequency 2D jitter and temporal jerk without erasing systematic camera-desynchronization distortion.
3. **Provenance-strict visualization.** Interactive 3D animations and multi-panel diagnostics separate measured optical markers and force plates (`measured`) from video-estimated keypoints (`estimated_from_video`), learned augmenter markers (`predicted_model`), and OpenSim inverse calculations (`opensim_ik`, `opensim_id`).
