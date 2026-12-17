# Third-party notices

Motion2Mechanics builds on open-source biomechanics software, pretrained model specifications, and public research datasets. Each external component retains its own license and attribution requirements.

## 1. OpenSim 4.6

- **Project:** OpenSim (`https://opensim.stanford.edu/`, `https://github.com/opensim-org/opensim-core`)
- **Version used:** `4.6` (build date `2026-07-08`, installed at `C:\OpenSim 4.6`)
- **License:** Apache License 2.0 (`C:\OpenSim 4.6\LICENSE.txt`). Bundled third-party notices for JFreeChart/JCommon (LGPL), NetBeans/OpenSim GUI components (CDDL), and JxBrowser (proprietary GUI component) are listed in `C:\OpenSim 4.6\NOTICE.txt`.
- **Citation:** Seth A, Hicks JL, Uchida TK, Habib A, Dembia CL, Dunne JJ, et al. (2018). *OpenSim: Simulating musculoskeletal dynamics and neuromuscular control to study human and animal movement.* PLOS Computational Biology 14(7): e1006223.

## 2. OpenCap Core and OpenCap Processing

- **Projects:**
  - `opencap-org/opencap-core` (pinned SHA `e5d29f12e725a2e14e6e4e85617834685f738753`)
  - `opencap-org/opencap-processing` (pinned SHA `72b5416bf6172fe3d9b42b01e1a02252362b20fc`)
- **License:** Apache License 2.0 (`Copyright Stanford University and the Authors`).
- **Citation:** Uhlrich SD, Falisse A, Kidziński Ł, Muccini J, Ko M, Chaudhari AS, Hicks JL, Delp SL (2023). *OpenCap: Human movement dynamics from smartphone videos.* PLOS Computational Biology 19(10): e1011462. `https://doi.org/10.1371/journal.pcbi.1011462`

## 3. NimblePhysics (.b3d Schema)

- **Project:** `keenon/nimblephysics` (pinned SHA `c405b056fc35068027e03e0c384e84e12870b475`)
- **License:** BSD 3-Clause License (`LICENSE` in `keenon/nimblephysics`), with the included Rajagopal Body Model licensed under MIT (`Copyright 2015 Stanford University`).
- **Usage:** Motion2Mechanics references `dart/proto/SubjectOnDisk.proto` and `dart/proto/Eigen.proto` to read `.b3d` files in pure Python on Windows.

## 4. AddBiomechanics Dataset and Source Study

- **Dataset:** AddBiomechanics Dataset 1.0 (`https://addbiomechanics.org/`)
- **License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`) per official AddBiomechanics documentation.
- **Dataset citation:** Werling K, Kaneda J, et al. (2024). *AddBiomechanics Dataset: Capturing the Physics of Human Motion at Scale.* ECCV 2024; and Werling K, et al. (2023). *AddBiomechanics: Automating model scaling, inverse kinematics, and inverse dynamics from human motion data through sequential optimization.* PLOS ONE.
- **Local source study attribution:** van der Zee TJ, Mundinger EM, Kuo AD (2022). *A biomechanics dataset of healthy human walking at various speeds, step lengths and step widths.* Scientific Data 9, 704.

## 5. OpenCap Test Data

- **Repository:** `stanfordnmbl/opencap-test-data` (pinned SHA `63546b73ab2a3c6dd6c95a05d66e0527bab873c7`)
- **License status:** No explicit license file is present in the upstream repository at the pinned commit. Fetched locally into gitignored `data/` solely for non-redistributed verification.
