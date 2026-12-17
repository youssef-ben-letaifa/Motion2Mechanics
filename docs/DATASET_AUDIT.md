# Dataset audit (`addb_dataset_publication`)

This document records the read-only inspection of the local `addb_dataset_publication` folder conducted in Phase 1. No files in the dataset directory were moved, renamed, or modified.

## Located paths

Two related locations were found on the workstation:

| Path | Type | Size (bytes) | Notes |
| --- | --- | --- | --- |
| `C:\Users\Andrey\Desktop\Sousse Research\Motion2Mechanics\addb_dataset_publication` | Extracted directory | 1,976,496,949 | Active workspace copy containing 1 `.b3d` file |
| `C:\Users\Andrey\Downloads\addb_dataset_publication-20261216T204850Z-1-014.zip` | ZIP archive | 1,558,387,590 | Contains only the same single `p8.b3d` entry |
| `C:\Users\Andrey\Downloads\addb_dataset_publication-20261216T204850Z-1-014` | Empty directory | 0 | Empty folder from extraction |

No other `.b3d` files or `addb` directories were found in `Downloads`, `Documents`, `Desktop`, or `C:\Users\Andrey\Desktop\Sousse Research`.

## Exact local inventory and integrity manifest

The workspace folder `addb_dataset_publication` contains a single file:

- Relative path: `train\No_Arm\vanderZee2022_Formatted_No_Arm\p8\p8.b3d`
- Size: `1,976,496,949` bytes (1.84 GiB)
- Last modified: `2026-12-17 13:09:29`
- SHA-256 checksum: `0A10DE8C8F57847074820CA2D352F0B51E81394AAED5036D894C6612724BC247`

Inside `C:\Users\Andrey\Downloads\addb_dataset_publication-20261216T204850Z-1-014.zip`, the ZIP table of contents lists one entry: `addb_dataset_publication/train/No_Arm/vanderZee2022_Formatted_No_Arm/p8/p8.b3d` with uncompressed length `1,976,496,949` bytes. The local extracted file matches the archive uncompressed byte count.

## File format and embedded model verification

Read-only binary header inspection of `p8.b3d` confirmed a valid NimblePhysics / AddBiomechanics `.b3d` container:

- Byte offset 0..23: binary Nimble header (`adc0140100000000081718e107209d122a94a23f1290a23f`)
- Byte offset 24..1036583: embedded OpenSim 4.0 XML document (`<OpenSimDocument Version="40000">`) defining `<Model name="optimized_scale_and_markers">`, followed immediately by a second embedded `<OpenSimDocument Version="40000">` block.
- Extracted model structure from the first XML header:
  - 14 rigid bodies: `pelvis`, `femur_r`, `tibia_r`, `patella_r`, `talus_r`, `calcn_r`, `toes_r`, `femur_l`, `tibia_l`, `patella_l`, `talus_l`, `calcn_l`, `toes_l`, `torso` (lower-body plus torso model without arm segments, matching `No_Arm`).
  - 31 optical markers: `RAC`, `LAC`, `RASI`, `LASI`, `RGTR`, `LGTR`, `SACR`, `RTH1`, `RTH2`, `RTH3`, `RLEP`, `RMEP`, `RSH1`, `RSH2`, `RSH3`, `RLML`, `RMML`, `RCAL`, `R5TH`, `LTH1`, `LTH2`, `LTH3`, `LLEP`, `LMEP`, `LSH1`, `LSH2`, `LSH3`, `LLML`, `LMML`, `LCAL`, `L5TH`.
  - 25 generalized coordinates: 6 pelvis DOFs, bilateral hip (3 DOFs each), bilateral knee (`knee_angle`, `knee_angle_beta`), bilateral ankle, subtalar, and MTP, plus 3 lumbar DOFs.
  - 80 muscles reported by OpenSim `model.getMuscles().getSize()` (`81` XML tag hits due to muscle/default sub-elements).

In AddBiomechanics `.b3d` archives, trial marker trajectories, ground-reaction forces, joint kinematics, and inverse-dynamics joint torques are serialized inside the binary Protobuf payload rather than stored as separate `.trc`, `.mot`, or `.sto` files. Full per-trial counts, frame counts, sampling rates, and force-plate channel presence for `p8.b3d` will be extracted non-destructively once the `.b3d` reader is built in Phase 4 and Phase 5.

## Completeness, dataset identity, and missing elements

1. **Partial snapshot only.** The official AddBiomechanics 1.0 high-quality core dataset is documented online as containing 273 participants and over 24 million frames across multiple studies. The Downloads filename `addb_dataset_publication-20261216T204850Z-1-014.zip` indicates a multi-part Google Drive folder download where only archive part `-014` is present locally.
2. **Missing metadata and license files.** No `README`, `LICENSE.txt`, `DATA_CITATIONS.txt`, or study-level attribution files exist in the local `addb_dataset_publication` folder. While AddBiomechanics documentation states that published AddBiomechanics datasets are released under CC BY 4.0 with study-level attribution required, the local folder itself lacks those files.
3. **Missing subjects and splits.** Only participant `p8` from `train/No_Arm/vanderZee2022_Formatted_No_Arm` is present. Other participants from `vanderZee2022_Formatted_No_Arm`, other studies, `With_Arm` subsets, and `dev`/`test` splits are absent.
4. **No video data.** No RGB video files or camera calibration files exist in `addb_dataset_publication`. This folder supports Track B (motion-capture-to-biomechanics) only and must never be treated as paired video ground truth for Track A.

## Impact and open question for the user

Because `p8.b3d` is 1.84 GiB, it likely holds multiple walking trials for participant `p8`, which is sufficient to build, verify, and audit the Track B `.b3d`-to-OpenSim pipeline, unit/frame checks, and inverse-dynamics reproduction for one subject. However, participant-level train/test splits and multi-subject statistical evaluation (Section 9) require additional `.b3d` participant files beyond `p8`.

Per rule 6, Motion2Mechanics will not re-download AddBiomechanics automatically. If you have the remaining Google Drive archive parts (`-001` through `-013` or other `.b3d` subjects and `LICENSE.txt`/`DATA_CITATIONS.txt` files) in another location, provide their path before Phase 5 or Phase 7 evaluation; otherwise Phase 5 will proceed with `p8.b3d` and explicitly scope multi-subject claims accordingly.
