# Provenance and license audit

This audit records the upstream repositories, commits, model artifacts, and dataset license information used for this project. Code licenses do not grant redistribution rights for third-party datasets or pretrained weights.

## Upstream repositories and pinned commits

| Component | Repository | Pinned commit SHA | Commit date | License | Role in Motion2Mechanics |
| --- | --- | --- | --- | --- | --- |
| OpenCap Core | `https://github.com/opencap-org/opencap-core` | `e5d29f12e725a2e14e6e4e85617834685f738753` | `2026-10-06T18:39:00Z` | `Apache-2.0` | Reference camera calibration, DLT triangulation, MMPose/MarkerAugmenter configs, OpenSim scaling/IK XMLs |
| OpenCap Processing | `https://github.com/opencap-org/opencap-processing` | `72b5416bf6172fe3d9b42b01e1a02252362b20fc` | `2026-04-24T16:45:54Z` | `Apache-2.0` | Gait analysis conventions (`ActivityAnalyses/gait_analysis.py`), kinematic filtering/reporting references |
| OpenCap Test Data | `https://github.com/stanfordnmbl/opencap-test-data` | `63546b73ab2a3c6dd6c95a05d66e0527bab873c7` | `2026-09-25T19:28:15Z` | Unspecified (`license: None` on GitHub; empty `README.md`) | Synchronized 2-camera walking and neutral fixtures (`Data/sync_2-cameras`), calibration videos |
| NimblePhysics | `https://github.com/keenon/nimblephysics` | `c405b056fc35068027e03e0c384e84e12870b475` | `2025-09-14T18:37:42Z` | `BSD-3-Clause` (`LICENSE` file; included Rajagopal model is MIT) | Authoritative `dart/proto/SubjectOnDisk.proto`, `Eigen.proto`, and binary `.b3d` format spec |
| OpenSim | `opensim-org/opensim-core` | `4.6` | — | `Apache-2.0`; bundled GUI dependencies in `NOTICE.txt` | Musculoskeletal modeling, Inverse Kinematics, Inverse Dynamics via the `opensim` Python package/SDK and `opensim-cmd.exe` |

## Submodules, weights, and compatibility notes

1. **OpenCap MMPose runtime (`opencap-core/docker/mmpose/Dockerfile` & `mmpose/loop_mmpose.py`).**
   - Uses `stanfordnmbl/mmpose:0.1` Docker container with `faster_rcnn_r50_fpn_coco.py` (`faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth`) and `hrnet_w48_coco_wholebody_384x288_dark_plus.py` (`hrnet_w48_coco_wholebody_384x288_dark-f5726563_20200918.pth`).
   - `loop_mmpose.py` requires CUDA and the upstream Docker runtime for live pose inference.
   - Track A can use synchronized OpenCap `.mov` videos with precomputed `OutputPkl_mmpose_0.8` 2D keypoint `.pkl` files, or standard 2D keypoint JSON/PKL inputs, then run DLT triangulation, quality control, marker augmentation/mapping, and OpenSim 4.6 IK.
2. **OpenCap MarkerAugmenter LSTM (`opencap-core/MarkerAugmenter/LSTM`).**
   - Versions `v0.0`, `v0.1`, `v0.2`, `v0.3` (`v0.3_lower` and `v0.3_upper` stored as Keras `model.json`, `weights.h5`, `mean.npy`, `std.npy`, `metadata.json`).
   - Upstream `requirements.txt` pins `tensorflow-gpu==2.9.3`, `protobuf==3.19.5`, `pandas==1.1.5`, and `opencv-python==4.5.1.48` on Python 3.9. Motion2Mechanics uses a pure-NumPy/h5py adapter for `v0.3` inference in its Python 3.11 workflow.
3. **AddBiomechanics dataset (`addb_dataset_publication`).**
   - Official dataset page (`https://addbiomechanics.org/download_data.html`) documents AddBiomechanics 1.0 under Creative Commons Attribution 4.0 International (`CC BY 4.0`) with source-level attribution required.
   - The current Track B evaluation uses `train/No_Arm/vanderZee2022_Formatted_No_Arm/p8/p8.b3d` (van der Zee et al., 2022, *Scientific Data* 9:704, healthy human walking). Dataset files are not included in this repository; users should obtain the data and follow its license and source-study attribution requirements.
   - AddBiomechanics `.b3d` files contain no RGB video and are restricted strictly to Track B.
4. **OpenCap Test Data (`stanfordnmbl/opencap-test-data`).**
   - GitHub repository metadata shows `license: None` and an empty `README.md`. Motion2Mechanics fetches only the required test fixtures into the gitignored `data/` folder at runtime and never commits or redistributes `opencap-test-data` files in the repository.

## Motion2Mechanics repository license

Motion2Mechanics original source code is released under the **Apache License 2.0**. Dataset files and third-party model weights are excluded from repository distribution and retain their own terms.
