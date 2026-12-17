# No-Conda environment strategy

This document defines how Motion2Mechanics will run on Windows using Python 3.11.9, project-local virtual environments (`venv`), and the existing OpenSim 4.6 installation without Conda, Anaconda, Miniconda, or Mamba.

## Constraints and verified baseline

- Conda, Anaconda, Miniconda, and Mamba are prohibited.
- Global `PATH` and permanent system environment variables will remain untouched. Process-local environment configuration in project scripts will inject tool paths when needed.
- Only one Python interpreter is installed (`Python 3.11.9` 64-bit at `C:\Users\Andrey\AppData\Local\Programs\Python\Python311\python.exe`).
- `uv` is not installed. The standard-library `venv` module and `python -m pip` will manage project environments.
- OpenSim 4.6 is installed at `C:\OpenSim 4.6` (`opensim-cmd.exe` and `sdk\Python\opensim` targeting `python311.dll`).

## OpenSim 4.6 Python and CLI integration plan

Because OpenSim 4.6 matches the installed 64-bit Python 3.11.9 ABI (`python311.dll`), two compatible, Conda-free interfaces are available without mixing DLL versions:

1. **Primary Python API inside project-local `.venv`.** Create `.venv` with Python 3.11.9 and install either `opensim==4.6` from PyPI (`opensim-4.6-2-cp311-cp311-win_amd64.whl`) or install the local SDK directly via `python -m pip install "C:\OpenSim 4.6\sdk\Python"`. Phase 4 will verify clean import of `opensim` (`osim.GetVersionAndDate()`) and confirm whether the local SDK install or PyPI wheel avoids duplicate native DLL conflicts while binding cleanly to `C:\OpenSim 4.6\Geometry`.
2. **Subprocess CLI adapter around `C:\OpenSim 4.6\bin\opensim-cmd.exe`.** Wrap `opensim-cmd.exe` in a Python adapter (`motion2mechanics/opensim/`) that locates `C:\OpenSim 4.6\bin\opensim-cmd.exe` via explicit configuration or `OPENSIM_HOME` inside the subprocess environment. This allows OpenSim `run-tool`, `update-file`, `print-xml`, and `info` to execute even from isolated helper environments that do not import `opensim` directly.

## Upstream compatibility matrix (audited before Phase 4)

| Component | Upstream requirement (checked online / PyPI) | Windows no-Conda feasibility | Planned strategy |
| --- | --- | --- | --- |
| Motion2Mechanics core + Track B analysis | Python 3.11.9, OpenSim 4.6, NumPy `>=2.1`, SciPy, Pandas, Streamlit/UI | High | Primary `.venv` on Python 3.11.9 with `opensim==4.6` (or local SDK) and pure-Python libraries |
| `nimblephysics` (`.b3d` loader) | PyPI `0.10.52.2` provides macOS/Linux wheels only; official docs recommend WSL on Windows | Blocked via PyPI on native Windows | Do not install WSL or Conda silently; implement a pure-Python Protobuf `.b3d` reader against Nimble `SubjectOnDisk` schema in Track B |
| `opencap-processing` | Upstream README specifies Python 3.11 and `opensim=4.5` via Conda | Medium | Audit exact imports in Phase 3; run compatible modules in `.venv` with OpenSim 4.6 or isolate conflicting pins behind a second `.venv-opencap` if needed |
| `opencap-core` (pose / MMPose / MarkerAugmenter) | Upstream README specifies Python 3.9, `opensim=4.4`, `requirements.txt`, optional CUDA 11.2 | Medium to Low on Python 3.11 + CPU-only Windows | Audit exact `opencap-core` pins in Phase 3; test isolated `.venv-pose` on Python 3.11 or document exact legacy Python 3.9 / MMPose blockers if wheels do not exist without Conda |

## Rules for Phase 4 implementation

1. Build and test `.venv` incrementally: first base Python + `numpy` + `opensim`, then data/scientific stack, then optional upstream OpenCap components.
2. Never force `opencap-core`, `opencap-processing`, and the main application into one environment if dependency versions conflict (for example, `numpy>=2.1` required by OpenSim 4.6 versus legacy `numpy<2` pins in older pose packages). Isolate conflicting dependencies in a dedicated `.venv-*` folder and bridge across a CLI or JSON/TRC/MOT file contract.
3. Keep all `.venv*` directories in `.gitignore`.
4. Provide reproducible PowerShell scripts (`scripts/setup_env.ps1`, `scripts/doctor.ps1`, `scripts/run_smoke_test.ps1`) that set process-local paths (`C:\OpenSim 4.6\bin`, Visual Studio `cl.exe` / `cmake.exe` if needed) without altering Windows registry or user `PATH` variables.
