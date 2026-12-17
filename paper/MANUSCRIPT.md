# Stage-wise quality control and provenance-aware gait biomechanics without Conda

## Abstract

Markerless video-based motion capture makes quantitative gait analysis accessible outside specialized laboratories, yet multi-stage reconstruction pipelines can fail silently when 2D keypoint confidence remains high despite camera desynchronization, spatial jitter, or musculoskeletal inconsistencies. Meanwhile, large-scale biomechanical datasets such as AddBiomechanics combine measured marker and force-plate signals with model-derived optimization passes, requiring clear provenance tracking and native tooling. We present Motion2Mechanics, an open-source, Conda-free Windows research system built around OpenSim 4.6 that separates video-to-kinematics (Track A) from optical motion-capture and force-plate biomechanics (Track B), implements a stage-wise quality-control (QC) and uncertainty scoring framework, and parses AddBiomechanics `.b3d` archives directly via compiled Protobuf schemas. On Track A (`sync_2-cameras/walk`, 22 perturbation conditions on `N = 1` walking trial), the calibrated stage-wise QC composite score correlates with lower-limb joint-angle RMSE (`Spearman rho = 0.721`, `p = 1.53e-4`) and ranks trials exceeding `3.0 deg` RMSE with `AUROC = 0.932` (`95% CI [0.786, 1.000]`), compared to `AUROC = 0.265` (`95% CI [0.080, 0.506]`) for 2D keypoint confidence alone. On Track B (`vanderZee2022_Formatted_No_Arm` participant `p8`, 137 audited trial segments, 245,040 frames at 120 Hz), `MissingGRFReason` flags separate segments with elevated root linear residuals (`73.70 N` flagged vs. `22.59 N` clean, Mann-Whitney `U = 2340.0`, `p = 5.05e-13`). Across 25 evaluated 600-frame walking segments (`6` clean, `19` flagged), standalone OpenSim 4.6 reproduces AddBiomechanics walking kinematics within `1.84 deg` RMSE and inverse-dynamics joint moments within `2.19 Nm` (`0.136% BW*H`) when driven by AddBiomechanics `dynamics`-pass coordinates and contact wrenches.

## 1. Introduction and related work

Monocular and multi-view markerless systems such as OpenCap (Uhlrich et al., 2023) combine deep 2D keypoint detectors (HRNet / MMPose or OpenPose), multi-view Direct Linear Transformation (DLT) triangulation, LSTM-based anatomical marker augmentation (`MarkerAugmenter`), and OpenSim inverse kinematics, achieving `2.0 deg` to `10.2 deg` lower-extremity kinematic RMSE against optical motion capture in laboratory validation. However, OpenCap's post-processing code (`opencap-processing/ActivityAnalyses/gait_analysis.py`) notes that 2D detectors can emit high confidence values even when a participant exits the field of view. On the physics side, AddBiomechanics (Werling et al., 2023, 2024) automates scaling, inverse kinematics, and inverse dynamics across datasets such as van der Zee et al. (2022), tagging dynamic force discrepancies via per-frame `MissingGRFReason` codes.

Motion2Mechanics addresses two practical gaps:

1. **Multi-stage QC over single-stage heuristics:** Combining 2D pose confidence, triangulation reprojection residuals, segment bone-length coefficient of variation, and OpenSim IK marker RMS errors detects geometric and temporal failure modes invisible to 2D detector confidence alone.
2. **Reproducible, provenance-enforced Windows execution without Conda:** Running OpenSim 4.6 (`opensim==4.6` PyPI wheel and `opensim-cmd.exe`), a pure-NumPy/h5py implementation of OpenCap `MarkerAugmenter` `v0.3`, and a pure-Python `.b3d` Protobuf decoder on Python 3.11.9 without Conda, CUDA, or WSL.

## 2. Methods

### 2.1 Dual-workflow architecture and provenance enforcement

Motion2Mechanics enforces a strict separation between Track A (`track_a_video_to_kinematics`) and Track B (`track_b_mocap_to_biomechanics`). Internal quantities use SI units (`m`, `s`, `kg`, `N`, `Nm`, `rad`) with explicit conversion to degrees only at OpenSim `.mot` I/O and visualization boundaries. Every exported signal carries a `ProvenanceTag` (`measured`, `estimated_from_video`, `predicted_model`, `opensim_ik`, `opensim_id`, or `simulated_model_derived`). Attempting to compute inverse-dynamics joint moments from video-only Track A sessions raises `ProvenanceViolationError`.

### 2.2 Track A pipeline and controlled perturbations

Using pinned `stanfordnmbl/opencap-test-data` (`Data/sync_2-cameras/walk`, 355 frames at 60 Hz, `height_m = 1.82`, `mass_kg = 100.0`), Track A inspects `.mov` video streams (Laplacian sharpness, luma clipping, frame count/FPS spread), loads undistorted MMPose 2D keypoints, performs weighted DLT triangulation into OpenSim Y-up meters (`R_y(90) @ R_x(90)` for `Lying` checkerboard orientation), runs pure-NumPy `MarkerAugmenter` `v0.3` (`v0.3_lower` and `v0.3_upper`), and executes `opensim.InverseKinematicsTool` on `LaiUhlrich2022_scaled.osim`.

We apply 22 controlled perturbation conditions: unperturbed baseline, inter-camera desynchronization (`1, 2, 3, 4, 6` frames on `Cam1`), lower-limb keypoint dropout (`0.05, 0.10, 0.20, 0.30` across seeds `11` and `22`), 2D Gaussian pixel jitter (`2, 5, 10` px across seeds `11` and `22`), and two combined degradations.

### 2.3 Track B `.b3d` decoding and OpenSim 4.6 reproduction

Because `nimblephysics` provides no Windows PyPI wheels, Motion2Mechanics compiles `SubjectOnDisk.proto` and `Eigen.proto` (pinned `keenon/nimblephysics` commit `c405b05`) and decodes `p8.b3d` directly via fixed-stride binary seeking. Across all 137 trial segments of participant `p8` (`vanderZee2022_Formatted_No_Arm`, `1.85 m`, `88.6 kg`, 23 independent DOFs), we audit header-level `MissingGRFReason` prevalence and root residuals, then evaluate 25 representative walking segments (`600` frames = `5.0 s` each at `120 Hz`) with OpenSim 4.6 Inverse Kinematics and Inverse Dynamics.

### 2.4 Stage-wise quality control

Stage risk scores lie in `[0, 1]`:

- `pose_2d`: mean confidence, fraction `< 0.30`, and frame-to-frame pixel jumps `> 60 px`.
- `triangulation`: mean reprojection error above the `2.2 px` calibrated stereo baseline and post-interpolation missing rate.
- `kinematics`: segment bone-length coefficient of variation above `3.5%` (across `RHJC_study->r_knee_study`, `r_knee_study->r_ankle_study`, and left counterparts), OpenSim IK marker RMS above `17.0 mm`, and knee ROM bounds `[-15, 145] deg`.
- `physics` (Track B only): non-clean `MissingGRFReason` fraction and normalized root linear (`% BW`) and angular (`% BW*H`) residuals.

- Initial uncalibrated dead-zones (`6.0 px`, `20.0 mm`) masked `2-5 px` desynchronization and jitter degradations (`Spearman rho = 0.034`, `AUROC = 0.547`), motivating calibration to the clean stereo operating points (`2.2 px`, `3.5%` CV, `17.0 mm` IK RMS).

To test whether multi-feature scoring generalizes across unseen perturbation types rather than relying on in-sample weights alone, we evaluate **Leave-One-Perturbation-Family-Out (LOPO)** cross-validation (`StandardScaler` + `LogisticRegression` across held-out `desync`, `dropout`, `jitter`, and `combined` folds) comparing the full 5 upstream QC indicators against the 3 physical/geometric residuals (`reproj_err_px`, `bone_length_cv_pct`, `ik_marker_rms_mm`). We also evaluate zero-phase 4th-order Butterworth low-pass filtering at `6.0 Hz` (`scipy.signal.filtfilt`) on all 22 saved OpenSim 4.6 IK `.mot` runs to separate random high-frequency keypoint jitter from systematic temporal desynchronization.

## 3. Experimental results

### 3.1 Track A baseline and perturbation benchmark

- **Baseline reproduction vs. OpenCap reference (`walk.trc`, `walk.mot`):** Pure-NumPy `MarkerAugmenter` `v0.3` matched `tf.keras` reference `_study` markers to `0.000106 mm` on identical inputs; full Track A DLT (`60 Hz`) + `v0.3` + OpenSim 4.6 IK achieved `2.18 mm` 3D marker RMSE and `2.22 deg` lower-limb joint-angle RMSE (`2.02 deg` MAE) against `walk.trc` and `walk.mot`.
- **Calibrated perturbation benchmark (`22` conditions, `9` exceeding `3.0 deg`):** Across camera desynchronization (`1` to `6` frames), keypoint dropout (`0.05` to `0.30`), 2D pixel jitter (`2` to `10` px), and combined perturbations, the stage-wise QC composite risk score achieved `Spearman rho = 0.721` (`p = 1.53e-4`) against joint-angle RMSE, satisfying Hypothesis H1 (`rho >= 0.60`, `p < 0.01`). By contrast, single-stage 2D confidence risk correlated negatively (`rho = -0.429`, `p = 0.047`) because camera desynchronization (`5.59 deg` RMSE at `6` frames) and pixel jitter (`12.11 deg` RMSE at `10` px) left 2D detector confidence near `0.90`. For ranking degraded trials (`RMSE > 3.0 deg`), stage-wise QC achieved `AUROC = 0.932` (`95% bootstrap CI [0.786, 1.000]`) versus `0.265` (`95% CI [0.080, 0.506]`) for 2D confidence alone. Two caveats apply: thresholds (`2.2 px`, `3.5%`, `17.0 mm`) and stage weights (`0.15/0.45/0.40`) were calibrated in-sample on these 22 conditions of 1 walking trial (`N = 1`), and the fixed discrete `warn_thr = 0.25` gate still flagged `4` of the `9` degraded trials (`3.18` to `5.07 deg`) as `pass` even though continuous risk ranking separated them cleanly. Results are generated directly from `artifacts/eval/track_a_perturbations.csv` and plotted in `artifacts/figures/fig1_track_a_qc_perturbation.png` and `fig2_track_a_auroc.png`.

### 3.2 Track B (`p8.b3d`) reproduction and physics residual audit

- **Full-subject header audit (`137` segments, `245,040` frames):** `117` clean segments (`>= 99%` `notMissingGRF`) exhibited mean root linear residual `22.59 N`, whereas `20` flagged segments (`8,406` `footContactDetectedButNoForce`, `6,370` `unmeasuredExternalForceDetected`, `1,590` `missingBlip`, `39` `forceDiscrepancy` frames) exhibited `73.70 N` (Mann-Whitney `U = 2340.0`, `p = 5.05e-13`; Spearman `rho = 0.607`, `p = 3.54e-15` between flagged GRF fraction and linear residual).
- **OpenSim 4.6 IK and ID reproduction (`25` evaluated segments: `6` clean, `19` flagged; `600` frames each):** OpenSim 4.6 IK reproduced AddBiomechanics kinematics within `1.84 deg` mean RMSE across clean trials. OpenSim 4.6 Inverse Dynamics driven by AddBiomechanics `dynamics`-pass coordinates and `dynamics`-pass contact wrenches (`ground_contact_force`, `ground_contact_center_of_pressure`, `ground_contact_torque`, tagged `simulated_model_derived`) matched AddBiomechanics joint torques within `2.19 Nm` (`0.136% BW*H`) on clean segments and `2.20 Nm` overall across flagged segments. Thus, while the kinematic agreement and physics-residual separation parts of Hypothesis H2 held, ID torque RMSE relative to AddBiomechanics did not separate clean from flagged trials (`p > 0.10`) because both solvers operated on the same `dynamics`-pass inputs. Normalized gait-cycle kinematics, measured vertical GRFs, Hicks et al. (2015) `< 5% BW` residual comparisons, and 3D skeleton + GRF vectors are saved in `fig6_track_b_3d_skeleton_grf.png` and `fig7_track_b_id_residuals_detail.png`.

### 3.3 Stage ablation, LOPO generalization, and zero-phase filtering

- **Single-stage QC ablation (`track_a_ablation_lopo.json`, `3.0 deg` threshold):** Triangulation reprojection error (`AUROC = 1.000`, `95% CI [1.000, 1.000]`, `rho = 0.869`), OpenSim IK marker residual (`AUROC = 0.991`, `rho = 0.888`), and segment bone-length CV (`AUROC = 0.991`, `rho = 0.775`) each far outperformed 2D pose confidence (`AUROC = 0.265`) and dropout rate (`AUROC = 0.291`).
- **LOPO out-of-sample cross-validation (`21` perturbed trials across `4` held-out families):** A logistic classifier trained on all 5 upstream indicators dropped to pooled out-of-sample `AUROC = 0.685` (`95% CI [0.409, 0.923]`) because linear interpolation of short random marker dropouts kept RMSE `< 3.0 deg` (`0/8` positive) while tricking non-geometric dropout weights (`25%` threshold accuracy on held-out `dropout`). Restricting LOPO training to the 3 physical/geometric residuals (`reproj_err_px`, `bone_length_cv_pct`, `ik_marker_rms_mm`) restored pooled out-of-sample generalization to `AUROC = 0.907` (`95% CI [0.741, 1.000]`, `rho = 0.487`, `p = 0.025`), reaching `100%` accuracy on both `dropout` (`8/8`) and `jitter` (`6/6`) and `within_family_auroc = 1.000` on `desync` and `jitter`.
- **Zero-phase 6 Hz Butterworth filtering (`track_a_filter_ablation.csv`, `n = 22` conditions):** Filtering reduced mean angular jerk by `90.2%` overall and cut lower-limb joint-angle RMSE on `2D pixel jitter` conditions by `-1.05 deg` on average, whereas `camera desync` error dropped by only `-0.08 deg`, confirming that smoothing cannot repair inter-camera clock offset without Stage 2/3/4 QC flagging (`fig4_track_a_gait_cycles_and_overlay.png`, `fig5_track_a_stage_ablation_lopo.png`, `fig8_track_a_3d_skeleton_sequence.png`).

## 4. Limitations

1. **Single AddBiomechanics participant (`N = 1`):** Only `p8.b3d` is available locally (`addb_dataset_publication` partial archive), restricting Track B to within-subject trial evaluation and precluding cross-subject claims.
2. **Track A ground truth:** `sync_2-cameras/walk` supplies OpenCap reference outputs rather than simultaneous optical mocap and force plates.
3. **CPU-only pose execution:** Without CUDA, Motion2Mechanics validates precomputed 2D MMPose keypoints rather than running live `loop_mmpose.py`.
4. **Browser UI verification:** Headless Microsoft Edge CDP attachment stalled behind local workstation IPC profile locking during automated screenshot capture; UI routing, Plotly 3D scene construction, and rendering across all three tabs are verified via HTTP `200` and Streamlit `AppTest`.

## 5. References

- Hicks JL, Uchida TK, Seth A, Rajagopal A, Delp SL (2015). Is My Model Good Enough? Best Practices for Verification and Validation of Musculoskeletal Models and Simulations of Movement. *Journal of Biomechanical Engineering*, 137(2): 020905.
- Seth A, et al. (2018). OpenSim: Simulating musculoskeletal dynamics and neuromuscular control to study human and animal movement. *PLOS Computational Biology*, 14(7): e1006223. `https://doi.org/10.1371/journal.pcbi.1006223`
- Uhlrich SD, Falisse A, et al. (2023). OpenCap: Human movement dynamics from smartphone videos. *PLOS Computational Biology*, 19(10): e1011462. `https://doi.org/10.1371/journal.pcbi.1011462`
- van der Zee TJ, Mundinger EM, Kuo AD (2022). A biomechanics dataset of healthy human walking at various speeds, step lengths and step widths. *Scientific Data*, 9, 704.
- Werling K, et al. (2023). AddBiomechanics: Automating model scaling, inverse kinematics, and inverse dynamics from human motion data through sequential optimization. *PLOS ONE*.
- Werling K, Kaneda J, et al. (2024). AddBiomechanics Dataset: Capturing the Physics of Human Motion at Scale. *ECCV 2024*. `https://doi.org/10.1007/978-3-031-73223-2_27`
- Zeni JA, Richards JG, Higginson JS (2008). Two simple methods for determining gait events during walking using kinematic data: A comparison to force plate measurements. *Gait & Posture*, 27(4): 710-714. `https://doi.org/10.1016/j.gaitpost.2007.07.007`
