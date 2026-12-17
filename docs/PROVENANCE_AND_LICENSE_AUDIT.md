# Provenance and license audit

This audit pins upstream repositories, commits, model artifacts, and dataset licenses verified during Phase 3 on 2026-12-17. Code licenses do not grant redistribution rights for third-party datasets or pretrained weights.

## Upstream repositories and pinned commits

| Component | Repository | Pinned commit SHA | Commit date | License | Role in Motion2Mechanics |
| --- | --- | --- | --- | --- | --- |
| OpenCap Core | `https://github.com/opencap-org/opencap-core` | `e5d29f12e725a2e14e6e4e85617834685f738753` | `2026-10-06T18:39:00Z` | `Apache-2.0` | Reference camera calibration, DLT triangulation, MMPose/MarkerAugmenter configs, OpenSim scaling/IK XMLs |
| OpenCap Processing | `https://github.com/opencap-org/opencap-processing` | `72b5416bf6172fe3d9b42b01e1a02252362b20fc` | `2026-04-24T16:45:54Z` | `Apache-2.0` | Gait analysis conventions (`ActivityAnalyses/gait_analysis.py`), kinematic filtering/reporting references |
| OpenCap Test Data | `https://github.com/stanfordnmbl/opencap-test-data` | `63546b73ab2a3c6dd6c95a05d66e0527bab873c7` | `2026-09-25T19:28:15Z` | Unspecified (`license: None` on GitHub; empty `README.md`) | Synchronized 2-camera walking and neutral fixtures (`Data/sync_2-cameras`), calibration videos |
| NimblePhysics | `https://github.com/keenon/nimblephysics` | `c405b056fc35068027e03e0c384e84e12870b475` | `2025-09-14T18:37:42Z` | `BSD-3-Clause` (`LICENSE` file; included Rajagopal model is MIT) | Authoritative `dart/proto/SubjectOnDisk.proto`, `Eigen.proto`, and binary `.b3d` format spec |
| OpenSim | `C:\OpenSim 4.6` (`opensim-org/opensim-core`) | Local build `4.6` (`2026-07-08`) | `2026-07-08` | `Apache-2.0` (`LICENSE.txt`); bundled GUI dependencies in `NOTICE.txt` | Musculoskeletal modeling, Inverse Kinematics, Inverse Dynamics via `opensim` PyPI/SDK and `opensim-cmd.exe` |

## Submodules, weights, and compatibility notes

1. **OpenCap MMPose runtime (`opencap-core/docker/mmpose/Dockerfile` & `mmpose/loop_mmpose.py`).**
   - Uses `stanfordnmbl/mmpose:0.1` Docker container with `faster_rcnn_r50_fpn_coco.py` (`faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth`) and `hrnet_w48_coco_wholebody_384x288_dark_plus.py` (`hrnet_w48_coco_wholebody_384x288_dark-f5726563_20200918.pth`).
   - `loop_mmpose.py` raises `Exception("No GPU detected. Exiting.")` when `torch.cuda.is_available()` is false. Because this Windows machine has no NVIDIA GPU/CUDA and Conda is forbidden, raw MMPose GPU Docker inference cannot run natively here.
   - Alternative implemented in Track A: ingest synchronized OpenCap `.mov` videos + precomputed `OutputPkl_mmpose_0.8` 2D keypoint `.pkl` files from `opencap-test-data` (and support standard 2D keypoint JSON/PKL inputs), then run DLT triangulation, quality control, marker augmentation/mapping, and OpenSim 4.6 IK end-to-end.
2. **OpenCap MarkerAugmenter LSTM (`opencap-core/MarkerAugmenter/LSTM`).**
   - Versions `v0.0`, `v0.1`, `v0.2`, `v0.3` (`v0.3_lower` and `v0.3_upper` stored as Keras `model.json`, `weights.h5`, `mean.npy`, `std.npy`, `metadata.json`).
   - Upstream `requirements.txt` pins `tensorflow-gpu==2.9.3`, `protobuf==3.19.5`, `pandas==1.1.5`, `opencv-python==4.5.1.48` on Python 3.9. Phase 4 will test whether CPU TensorFlow on Python 3.11 can load `v0.3` Keras weights or whether a clean isolated inference/NumPy adapter or reference TRC path is required.
3. **AddBiomechanics dataset (`addb_dataset_publication`).**
   - Official dataset page (`https://addbiomechanics.org/download_data.html`) documents AddBiomechanics 1.0 under Creative Commons Attribution 4.0 International (`CC BY 4.0`) with source-level attribution required.
   - Local snapshot contains only `train\No_Arm\vanderZee2022_Formatted_No_Arm\p8\p8.b3d` (van der Zee et al., 2022, *Scientific Data* 9:704, healthy human walking). Local `LICENSE.txt` and `DATA_CITATIONS.txt` files are missing from the partial download and are documented in `DATA_CARD.md` and `THIRD_PARTY_NOTICES.md`.
   - AddBiomechanics `.b3d` files contain no RGB video and are restricted strictly to Track B.
4. **OpenCap Test Data (`stanfordnmbl/opencap-test-data`).**
   - GitHub repository metadata shows `license: None` and an empty `README.md`. Motion2Mechanics fetches only the required test fixtures into the gitignored `data/` folder at runtime and never commits or redistributes `opencap-test-data` files in the repository.

## Motion2Mechanics repository license choice

Motion2Mechanics original source code will be released under the **Apache License 2.0**, matching `opencap-core`, `opencap-processing`, and `opensim-core`, while clearly excluding `data/`, `addb_dataset_publication/`, and third-party model weights from repository distribution.
