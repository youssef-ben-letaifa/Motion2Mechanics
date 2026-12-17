# Model card: Pretrained pose and marker-augmentation models used by Motion2Mechanics

Motion2Mechanics does not train a pose-estimation foundation model from scratch. It documents and integrates pretrained upstream OpenCap components alongside deterministic OpenSim musculoskeletal solvers.

## 1. Upstream 2D Pose Estimator (MMPose / HRNet-W48 + Faster R-CNN)

- **Model family:** Two-stage top-down 2D human keypoint detector from OpenMMLab (`mmdet` + `mmpose`), configured by `opencap-core` (`e5d29f12e725a2e14e6e4e85617834685f738753`).
- **Configs and checkpoints referenced upstream:**
  - Person detector: `mmpose/faster_rcnn_r50_fpn_coco.py`, checkpoint `faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth` (`bbox_thr = 0.8` in `defaultOpenCapSettings.json`).
  - Pose model: `mmpose/hrnet_w48_coco_wholebody_384x288_dark_plus.py`, checkpoint `hrnet_w48_coco_wholebody_384x288_dark-f5726563_20200918.pth` (COCO-WholeBody, 133 keypoints, DARK coordinate decoding, input resolution `384x288`).
- **License:** OpenMMLab (`mmpose` / `mmdet`) Apache-2.0; OpenCap wrapper scripts Apache-2.0. Check upstream OpenMMLab model zoo terms before commercial weight redistribution.
- **Execution status on this workstation:** Blocked from live GPU inference because `opencap-core/mmpose/loop_mmpose.py` requires CUDA (`torch.cuda.is_available()`) and Docker image `stanfordnmbl/mmpose:0.1`, whereas this workstation has an integrated AMD Radeon 780M GPU and no Conda/CUDA. Track A consumes precomputed MMPose `.pkl` keypoints from `opencap-test-data` (`OutputPkl_mmpose_0.8`) and validates 2D keypoint quality and multi-view triangulation directly.

## 2. Upstream 3D Marker Augmenter (OpenCap LSTM `v0.3`)

- **Model:** Sequence-to-sequence LSTM predicting dense anatomical OpenSim markers from sparse triangulated 3D video keypoints plus subject height and mass (`opencap-core/MarkerAugmenter/LSTM/v0.3_lower` and `v0.3_upper`, `versions.txt`: models 77 and 93).
- **Inputs:** Triangulated 3D keypoint trajectories (root-centered and normalized by subject height and `mean.npy`/`std.npy`), `subject_height` (m), and `subject_mass` (kg).
- **Outputs:** Dense anatomical marker set compatible with `LaiUhlrich2022_markers_augmenter.xml`.
- **Provenance label:** Any marker coordinate emitted by the augmenter is tagged `predicted_model` (derived from `estimated_from_video` keypoints), never `measured`.
- **License:** OpenCap Core (`Apache-2.0`).

## 3. Deterministic Musculoskeletal Solver (OpenSim 4.6)

- **Software:** OpenSim `4.6` (`C:\OpenSim 4.6`, build date `2026-07-08`), Apache-2.0.
- **Models used:**
  - Track A: `LaiUhlrich2022_scaled.osim` (from `opencap-test-data`, `Data/sync_2-cameras/OpenSimData/Model/LaiUhlrich2022_scaled.osim`).
  - Track B: Embedded `optimized_scale_and_markers.osim` extracted per participant from `addb_dataset_publication` `.b3d` files (Rajagopal-derived `No_Arm` model, 14 bodies, 25 coordinates, 31 markers, 80 muscles per `model.getMuscles().getSize()`).
- **Provenance label:** Inverse Kinematics outputs are tagged `opensim_ik`; Inverse Dynamics outputs (computed only when valid external force-plate inputs exist) are tagged `opensim_id`.

## 4. Intended use and limitations

- **Intended use:** Research evaluation of human walking kinematics, biomechanics data quality control, and pipeline reproducibility.
- **Out-of-scope use:** Clinical diagnosis, patient triage, medical treatment planning, or non-walking activities in v1.
- **Known failure modes:** High 2D keypoint confidence when a subject exits the frame (`opencap-processing` `gait_analysis.py`), multi-camera clock desynchronization, and marker-augmenter extrapolation errors outside healthy adult proportions.
