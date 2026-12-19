# Reproducibility guide

This guide records the supported software baseline, pinned upstream revisions, data setup, and commands for reproducing Motion2Mechanics without Conda.

## Software baseline

- **Operating system:** 64-bit Windows
- **Python:** 64-bit Python 3.11 in a project-local `.venv`
- **OpenSim:** `4.6`
- **Python dependencies:** pinned in [requirements-lock.txt](requirements-lock.txt)

The setup scripts default to `C:\OpenSim 4.6`. `doctor.ps1` and `run_smoke_test.ps1` accept an alternate OpenSim installation path.

## Pinned upstream commits and data hashes

- `opencap-org/opencap-core`: `e5d29f12e725a2e14e6e4e85617834685f738753` (`MarkerAugmenter/LSTM/v0.3_lower` and `v0.3_upper`)
- `opencap-org/opencap-processing`: `72b5416bf6172fe3d9b42b01e1a02252362b20fc`
- `stanfordnmbl/opencap-test-data`: `63546b73ab2a3c6dd6c95a05d66e0527bab873c7` (sparse checkout of `Data/sync_2-cameras` and `Data/calibration-fixtures/sync_2-cameras` into `data/opencap_test_data`)
- `keenon/nimblephysics`: `c405b056fc35068027e03e0c384e84e12870b475` (`SubjectOnDisk.proto` and `Eigen.proto`)
- AddBiomechanics file used for the current Track B evaluation: `addb_dataset_publication\train\No_Arm\vanderZee2022_Formatted_No_Arm\p8\p8.b3d`
  - Size: `1,976,496,949` bytes
  - SHA-256: `0A10DE8C8F57847074820CA2D352F0B51E81394AAED5036D894C6612724BC247`

## Reproduction commands (PowerShell)

Research datasets and model weights are not included in this repository. Obtain them from their respective sources, check their terms, and place them under the documented local `data/` or `addb_dataset_publication/` directories before running dataset workflows. This guide does not grant rights to use or redistribute third-party data or model assets.

1. **Create `.venv` and install pinned packages without Conda:**
```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
```

2. **Verify the environment and OpenSim 4.6 bindings:**
```powershell
powershell -ExecutionPolicy Bypass -File scripts\doctor.ps1
powershell -ExecutionPolicy Bypass -File scripts\run_smoke_test.ps1
```

3. **Fetch Track A OpenCap walking fixtures and MarkerAugmenter v0.3 weights into gitignored `data/`:**
```powershell
git clone --filter=blob:none --no-checkout https://github.com/stanfordnmbl/opencap-test-data.git data\opencap_test_data
Push-Location data\opencap_test_data
git sparse-checkout init --cone
git sparse-checkout set Data/sync_2-cameras Data/calibration-fixtures/sync_2-cameras
git checkout 63546b73ab2a3c6dd6c95a05d66e0527bab873c7
git lfs pull --include="Data/sync_2-cameras/**,Data/calibration-fixtures/sync_2-cameras/**"
Pop-Location

@'
import pathlib, urllib.request
sha = "e5d29f12e725a2e14e6e4e85617834685f738753"
base = f"https://raw.githubusercontent.com/opencap-org/opencap-core/{sha}"
assets = [
    "MarkerAugmenter/LSTM/v0.3_lower/mean.npy",
    "MarkerAugmenter/LSTM/v0.3_lower/std.npy",
    "MarkerAugmenter/LSTM/v0.3_lower/metadata.json",
    "MarkerAugmenter/LSTM/v0.3_lower/model.json",
    "MarkerAugmenter/LSTM/v0.3_lower/weights.h5",
    "MarkerAugmenter/LSTM/v0.3_upper/mean.npy",
    "MarkerAugmenter/LSTM/v0.3_upper/std.npy",
    "MarkerAugmenter/LSTM/v0.3_upper/metadata.json",
    "MarkerAugmenter/LSTM/v0.3_upper/model.json",
    "MarkerAugmenter/LSTM/v0.3_upper/weights.h5",
    "opensimPipeline/Models/LaiUhlrich2022_markers_augmenter.xml",
]
root = pathlib.Path("data/opencap_assets")
for rel in assets:
    dest = root / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{base}/{rel}", timeout=30) as r:
        dest.write_bytes(r.read())
'@ | .\.venv\Scripts\python.exe -
```

4. **Run unit tests, lint, and synthetic example (no external dataset required):**
```powershell
.\.venv\Scripts\python.exe -m ruff check motion2mechanics tests examples
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe examples\synthetic_gait_example.py
```

5. **Run single Track A and Track B analyses:**
```powershell
.\.venv\Scripts\python.exe -m motion2mechanics validate-session --path data\opencap_test_data\Data\sync_2-cameras
.\.venv\Scripts\python.exe -m motion2mechanics run-kinematics --config configs\opencap_local.yaml
.\.venv\Scripts\python.exe -m motion2mechanics inspect-dataset --path addb_dataset_publication
.\.venv\Scripts\python.exe -m motion2mechanics analyze-addb --config configs\addb_subset.yaml
```

6. **Run full Track A and Track B benchmarks, LOPO ablation, and regenerate all visuals:**
```powershell
.\.venv\Scripts\python.exe -m motion2mechanics evaluate --config configs\evaluation.yaml
.\.venv\Scripts\python.exe -c "from pathlib import Path; from motion2mechanics.evaluation import run_track_a_ablation_and_lopo; run_track_a_ablation_and_lopo(Path('artifacts/eval'), Path('data/opencap_test_data/Data/sync_2-cameras'))"
.\.venv\Scripts\python.exe scripts\generate_detailed_visuals.py
```

7. **Launch UI workbench and export interactive 3D scenes locally:**
```powershell
.\.venv\Scripts\python.exe -m streamlit run motion2mechanics\ui\app.py
```
Open `http://localhost:8501/?view=track_a`, `http://localhost:8501/?view=track_b`, or `http://localhost:8501/?view=eval`, or open `artifacts\figures\track_a_3d_interactive.html` and `artifacts\figures\track_b_3d_interactive.html` directly in Edge/Chrome.

## Random seeds and expected outputs

- Track A perturbation seeds: `42` (baseline/desync), `11` and `22` (dropout and pixel jitter replicates), `42` (`1000`-sample bootstrap CI).
- Expected saved artifacts:
  - `artifacts/eval/track_a_perturbations.csv`, `track_a_summary.json`, `track_a_ablation_lopo.json`, `track_a_filter_ablation.csv`
  - `artifacts/eval/track_b_header_audit.csv`, `track_b_trials.csv`, and `track_b_summary.json`
  - `artifacts/figures/fig1_track_a_qc_perturbation.png` through `fig8_track_a_3d_skeleton_sequence.png`
  - `artifacts/figures/track_a_3d_interactive.html` and `artifacts/figures/track_b_3d_interactive.html`
