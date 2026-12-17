"""Subprocess adapter for the locally installed OpenSim 4.6 CLI."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

DEFAULT_OPENSIM_HOME = Path(r"C:\OpenSim 4.6")


@dataclass(frozen=True)
class OpenSimCLIRun:
    """Result from invoking opensim-cmd.exe inside an isolated working directory."""

    executable: Path
    args: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str


def find_opensim_cmd(opensim_home: Path | None = None) -> Path | None:
    """Locate opensim-cmd.exe without requiring global PATH changes."""
    env_home = os.environ.get("OPENSIM_HOME")
    candidates: list[Path] = []
    if opensim_home is not None:
        candidates.append(opensim_home / "bin" / "opensim-cmd.exe")
    if env_home:
        candidates.append(Path(env_home) / "bin" / "opensim-cmd.exe")
    candidates.append(DEFAULT_OPENSIM_HOME / "bin" / "opensim-cmd.exe")
    which = shutil.which("opensim-cmd")
    if which:
        candidates.append(Path(which))

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def run_opensim_cmd(
    args: list[str],
    opensim_home: Path | None = None,
    work_dir: Path | None = None,
) -> OpenSimCLIRun:
    """Run opensim-cmd.exe in an isolated directory so opensim.log never pollutes repo root."""
    exe = find_opensim_cmd(opensim_home)
    if exe is None:
        raise FileNotFoundError("opensim-cmd.exe not found under OPENSIM_HOME or C:\\OpenSim 4.6\\bin")

    env = os.environ.copy()
    bin_dir = str(exe.parent)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"

    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [str(exe), *args],
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        return OpenSimCLIRun(exe, tuple(args), proc.returncode, proc.stdout, proc.stderr)

    with tempfile.TemporaryDirectory(prefix="m2m_osim_") as tmp:
        proc = subprocess.run(
            [str(exe), *args],
            cwd=tmp,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        return OpenSimCLIRun(exe, tuple(args), proc.returncode, proc.stdout, proc.stderr)
