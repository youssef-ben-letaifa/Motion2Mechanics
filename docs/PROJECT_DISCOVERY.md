# Project discovery and workstation audit

This document records the Phase 1 hardware, software, toolchain, and workspace audit for Motion2Mechanics on Windows. Every version, path, and command result comes directly from local inspection on 2026-12-17.

## Workspace state

The active workspace is `c:\Users\Andrey\Desktop\Sousse Research\Motion2Mechanics`. At audit time, the directory contains only two entries:

- `addb_dataset_publication` (directory containing local AddBiomechanics data)
- `desktop.ini` (Windows folder metadata, 137 bytes)

The workspace is not yet initialized as a Git repository (`git status` returns `fatal: not a git repository`). No source code, virtual environments, or other projects exist inside this folder.

## Hardware and operating system

| Component | Observed specification |
| --- | --- |
| Operating system | Windows (64-bit) |
| CPU | AMD Ryzen 9 270 w/ Radeon 780M Graphics (8 cores, 16 logical processors) |
| System memory | 31.26 GB RAM |
| GPU | AMD Radeon 780M Graphics (integrated, 0.5 GB WMI AdapterRAM, driver `32.0.22024.3004`) |
| NVIDIA GPU and CUDA | Not present (`nvidia-smi` not found) |
| Drive `C:\` storage | 656.32 GB free (296.39 GB used) |
| WSL | `C:\WINDOWS\system32\wsl.exe` installed (WSL 2 default), zero distributions installed |

Because no NVIDIA GPU or CUDA driver is present, all PyTorch and MMPose inference in Track A will run on the CPU unless an explicit CPU-compatible or ONNX alternative is evaluated later.

## OpenSim installation

OpenSim 4.6 is already installed locally and must not be reinstalled.

| Property | Observed value |
| --- | --- |
| Version and build | `OpenSim version 4.6, build date 21:02:28 Jul  8 2026` |
| Install root | `C:\OpenSim 4.6` |
| Build metadata (`sdk\OpenSim_buildinfo.txt`) | `Product Version=4.6`, `Compiler=Visual Studio 17 2022-MSVC`, `Platform=Windows-x64` |
| Unified CLI | `C:\OpenSim 4.6\bin\opensim-cmd.exe` (not on global `PATH`) |
| GUI binaries | `C:\OpenSim 4.6\bin\OpenSim64.exe` and `C:\OpenSim 4.6\bin\opensim.exe` |
| Start Menu shortcut | `C:\Users\Andrey\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\OpenSim\OpenSim 4.6.lnk` targeting `C:\OpenSim 4.6\bin\OpenSim64.exe` |
| Legacy CLI tools in `bin\` | `scale.exe`, `ik.exe`, `id.exe`, `analyze.exe`, `rra.exe`, `cmc.exe`, `forward.exe`, `opensense.exe`, `versionUpdate.exe` |
| Bundled resources | `C:\OpenSim 4.6\Resources.zip` (2,151 entries, 52,757,476 bytes), `C:\OpenSim 4.6\doc` tutorials, `C:\OpenSim 4.6\Geometry` |
| License and notice | Apache License 2.0 (`C:\OpenSim 4.6\LICENSE.txt`), third-party notices in `C:\OpenSim 4.6\NOTICE.txt` |

CLI checks completed on `opensim-cmd.exe` and `ik.exe`:

1. `opensim-cmd.exe --version` exited with code 0 and reported `OpenSim version 4.6, build date 21:02:28 Jul  8 2026`.
2. `opensim-cmd.exe info PathActuator` exited with code 0 and listed 6 properties.
3. `opensim-cmd.exe print-xml ik` exited with code 0 and wrote `default_Setup_InverseKinematicsTool.xml` (cleaned up after inspection).
4. `opensim-cmd.exe update-file` updated `C:\OpenSim 4.6\sdk\Python\opensim\tests\gait10dof18musc_subject01.osim` from format `30000` to the latest format in a temporary directory with exit code 0.
5. `ik.exe -h` ran and printed a deprecation warning advising users to use `opensim-cmd`.

The GUI executable `OpenSim64.exe` was verified on disk and via its Start Menu shortcut, and `C:\OpenSim 4.6\etc\OpenSim.conf` was inspected. The GUI window was not launched interactively during this automated audit.

## OpenSim Python API bindings

`C:\OpenSim 4.6\sdk\Python\opensim` contains prebuilt SWIG bindings (`_common.pyd`, `_simulation.pyd`, `_simbody.pyd`, `_actuators.pyd`, `_analyses.pyd`, `_tools.pyd`, `_moco.pyd`, `_examplecomponents.pyd`), `setup.py` (`__version__ = "4.6"`, `install_requires=["numpy>=2.1"]`), and test fixtures. Inspecting `_common.pyd` confirmed it links against `python311.dll` (`[b'python311.dll']`), which matches the installed Python 3.11.9 64-bit interpreter.

Official PyPI also hosts `opensim` version `4.6` with Windows x64 wheels (`opensim-4.6-2-cp311-cp311-win_amd64.whl`, plus `cp312` and `cp313`). Importing `opensim` from `C:\OpenSim 4.6\sdk\Python` with the global Python interpreter currently fails with `ModuleNotFoundError: No module named 'numpy'` because `numpy` is not installed globally. Phase 4 will install `opensim` and `numpy>=2.1` inside a project-local `.venv` rather than modifying the global Python environment.

## Python, C++ toolchain, and Git

| Tool | Status and observed path or version |
| --- | --- |
| Python | `Python 3.11.9` (64-bit) at `C:\Users\Andrey\AppData\Local\Programs\Python\Python311\python.exe` |
| `pip` | `pip 24.0` in Python 3.11.9 |
| `py` launcher | Not installed |
| `uv` | Not installed |
| Conda / Mamba | Not installed (`conda`, `mamba`, `micromamba` absent; prohibited by project rules) |
| Visual Studio | Visual Studio Community 2026 (`18.12.1+12412.261`) at `C:\Program Files\Microsoft Visual Studio\18\Community` |
| MSVC compiler | Toolset `14.52.37025` (`cl.exe` present under `VC\Tools\MSVC\14.52.37025\bin\Hostx64\x64\cl.exe`, not on global `PATH`) |
| CMake | `cmake version 4.3.1-msvc1` inside VS CMake extension (not on global `PATH`) |
| Ninja | `1.13.2` inside VS CMake extension (not on global `PATH`) |
| Windows SDK | `10.0.26100.0` (`C:\Program Files (x86)\Windows Kits\10\Include\10.0.26100.0`) |
| Git | `git version 2.56.1.windows.1` |
| Git LFS | `git-lfs/3.8.1 (GitHub; windows amd64; go 1.27.3; git a662a6db)` |

The user prompt expected Visual Studio Community 2022; the installed IDE is Visual Studio Community 2026 (`18.12.1`) with MSVC toolset `14.52.37025`, CMake `4.3.1-msvc1`, Ninja `1.13.2`, and Windows SDK `10.0.26100.0`. No additional C++ compiler or Git installation is required.

## Key blockers and constraints identified early

1. **Incomplete local AddBiomechanics snapshot.** `addb_dataset_publication` currently holds only 1 file (`p8.b3d`, 1.98 GB) from one participant in `vanderZee2022_Formatted_No_Arm`. See [DATASET_AUDIT.md](DATASET_AUDIT.md) for details.
2. **No Windows PyPI wheels for `nimblephysics`.** PyPI queries confirm `nimblephysics` (`0.10.52.2` and recent releases) ships only Linux and macOS wheels (`No matching distribution found for nimblephysics` on Windows Python 3.11), and WSL has no installed Linux distribution. Track B must parse `.b3d` via a pure-Python Protobuf reader using the Nimble schema or another no-Conda native route.
3. **Upstream OpenCap Conda assumptions and CPU-only inference.** Upstream `opencap-core` specifies Python 3.9, `opensim=4.4`, and optional CUDA 11.2 / cuDNN 8.1 via Conda, while `opencap-processing` specifies Python 3.11 and `opensim=4.5` via Conda. With Conda forbidden and no NVIDIA GPU present, Phase 3 and Phase 4 must audit exact dependencies and isolate incompatible components behind project-local virtual environments and CLI boundaries.
