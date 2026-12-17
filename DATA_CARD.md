# Data card: Motion2Mechanics Track A and Track B datasets

Motion2Mechanics maintains strict separation between Track A (synchronized multi-view video fixtures) and Track B (optical motion-capture plus force-plate biomechanics data). Neither dataset is committed to Git.

## Track A dataset: `stanfordnmbl/opencap-test-data` (`sync_2-cameras` subset)

- **Source:** `https://github.com/stanfordnmbl/opencap-test-data` (pinned SHA `63546b73ab2a3c6dd6c95a05d66e0527bab873c7`, commit date `2026-09-25`).
- **Local storage path:** `data/opencap_test_data/` (downloaded on demand via Git sparse/partial fetch into gitignored `data/`).
- **Contents used in v1 (walking scope):**
  - `Data/sync_2-cameras/Videos/Cam0` and `Cam1`: synchronized walking videos (`walk/walk.mov`), neutral pose videos (`neutral/neutral.mov`), camera parameters (`cameraIntrinsicsExtrinsics.pickle`), camera-device mapping (`mappingCamDevice.pickle`), and precomputed MMPose 2D keypoints (`OutputPkl_mmpose_0.8/walk/walk_rotated_pp.pkl`).
  - `Data/sync_2-cameras/sessionMetadata.yaml`: subject mass, height, pose detector, and augmenter settings.
  - `Data/sync_2-cameras/OpenSimData/Model/LaiUhlrich2022_scaled.osim`: scaled musculoskeletal model.
  - `Data/sync_2-cameras/OutputReference/walk.trc` and `walk.mot`: OpenCap reference 3D markers and IK joint angles.
  - `Data/calibration-fixtures/sync_2-cameras/cam0_calibration.qt` and `cam1_calibration.qt`: checkerboard calibration videos.
- **License and terms:** GitHub metadata reports `license: None` and an empty `README.md`. Motion2Mechanics fetches these fixtures solely for local verification and does not redistribute them inside the repository.
- **Limitations:** `sync_2-cameras/walk` contains OpenCap reference outputs (`walk.trc`, `walk.mot`) rather than optical mocap plus force plates. It contains no ground-reaction force data.

## Track B dataset: Local `addb_dataset_publication` (`vanderZee2022_Formatted_No_Arm/p8/p8.b3d`)

- **Source:** Local user-supplied folder `addb_dataset_publication/`, corresponding to a partial snapshot of the AddBiomechanics 1.0 dataset (`addbiomechanics.org`).
- **Verified local inventory:** 1 file (`train/No_Arm/vanderZee2022_Formatted_No_Arm/p8/p8.b3d`, `1,976,496,949` bytes, SHA-256 `0A10DE8C8F57847074820CA2D352F0B51E81394AAED5036D894C6612724BC247`).
- **Underlying study:** van der Zee, T. J., Mundinger, E. M., & Kuo, A. D. (2022). *A biomechanics dataset of healthy human walking at various speeds, step lengths and step widths*. Scientific Data, 9, 704.
- **License and attribution:** Official AddBiomechanics documentation specifies `CC BY 4.0` with source-study attribution required. Local `LICENSE.txt` and `DATA_CITATIONS.txt` files are absent from the partial `-014` archive snapshot on disk.
- **Modalities and provenance:** Optical marker trajectories (`measured`), force-plate ground-reaction forces/COP/torques (`measured`, subject to per-frame `MissingGRFReason` quality flags), and AddBiomechanics kinematic/dynamic optimization passes (`predicted_model` / `simulated_model_derived`). Contains **no RGB video**.
- **Splits and exclusions:** Because only `N = 1` participant (`p8`) exists locally, Track B uses **within-subject trial splits** grouped by trial condition/index. Cross-subject generalization cannot be evaluated without additional participant `.b3d` files.
