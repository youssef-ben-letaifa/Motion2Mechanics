"""Strict parsers and writers for OpenSim .trc, .mot, and .sto files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from motion2mechanics.kinematics.frames import deg_to_rad, length_to_meters, rad_to_deg


@dataclass(frozen=True)
class TRCData:
    """Marker trajectory data converted explicitly into SI meters."""

    time_s: np.ndarray
    markers_m: np.ndarray  # shape (T, M, 3)
    marker_names: tuple[str, ...]
    data_rate_hz: float
    original_units: str


@dataclass(frozen=True)
class MotionTable:
    """OpenSim .mot or .sto table with explicit degree/radian metadata."""

    name: str
    time_s: np.ndarray
    data: np.ndarray  # shape (T, C)
    columns: tuple[str, ...]
    in_degrees: bool

    def to_dataframe(self) -> pd.DataFrame:
        df = pd.DataFrame(self.data, columns=list(self.columns))
        df.insert(0, "time", self.time_s)
        return df


def read_trc(path: Path) -> TRCData:
    """Read an OpenSim .trc file and convert marker coordinates into SI meters."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 7:
        raise ValueError(f"TRC file too short: {path}")

    meta_keys = lines[1].strip().split("\t")
    meta_vals = lines[2].strip().split("\t")
    meta = dict(zip(meta_keys, meta_vals))
    units = meta.get("Units", "").strip()
    if not units:
        raise ValueError(f"TRC file missing Units metadata: {path}")
    data_rate = float(meta.get("DataRate", "0") or 0.0)

    header_tokens = [tok.strip() for tok in lines[3].rstrip("\t").split("\t")]
    marker_names = tuple(tok for tok in header_tokens[2:] if tok)

    rows: list[list[float]] = []
    expected_cols = 2 + 3 * len(marker_names)
    for raw in lines[6:]:
        stripped = raw.strip()
        if not stripped:
            continue
        parts = stripped.split("\t")
        vals = [float(x) if x != "" else np.nan for x in parts[:expected_cols]]
        while len(vals) < expected_cols:
            vals.append(np.nan)
        rows.append(vals)

    arr = np.asarray(rows, dtype=np.float64)
    time_s = arr[:, 1]
    coords_raw = arr[:, 2:].reshape(arr.shape[0], len(marker_names), 3)
    markers_m = length_to_meters(coords_raw, units)
    return TRCData(
        time_s=time_s,
        markers_m=markers_m,
        marker_names=marker_names,
        data_rate_hz=data_rate,
        original_units=units,
    )


def write_trc(
    path: Path,
    time_s: np.ndarray,
    markers_m: np.ndarray,
    marker_names: tuple[str, ...],
    data_rate_hz: float,
    output_units: str = "m",
) -> Path:
    """Write SI-meter marker trajectories to an OpenSim .trc file."""
    if markers_m.ndim != 3 or markers_m.shape[1] != len(marker_names) or markers_m.shape[2] != 3:
        raise ValueError(f"Invalid markers shape {markers_m.shape} for {len(marker_names)} markers")
    if time_s.shape[0] != markers_m.shape[0]:
        raise ValueError("time_s length must match marker frame count")

    scale = 1.0 if output_units == "m" else (1000.0 if output_units == "mm" else None)
    if scale is None:
        raise ValueError(f"Unsupported output_units for TRC: {output_units!r}")
    coords = markers_m * scale
    n_frames = markers_m.shape[0]
    n_markers = len(marker_names)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"PathFileType\t4\t(X/Y/Z)\t{path.name}\n")
        handle.write(
            "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames\n"
        )
        handle.write(
            f"{data_rate_hz:.6f}\t{data_rate_hz:.6f}\t{n_frames}\t{n_markers}\t{output_units}\t{data_rate_hz:.6f}\t1\t{n_frames}\n"
        )
        marker_hdr = "\t\t\t".join(marker_names)
        handle.write(f"Frame#\tTime\t{marker_hdr}\n")
        xyz_hdr = "\t".join([f"X{i+1}\tY{i+1}\tZ{i+1}" for i in range(n_markers)])
        handle.write(f"\t\t{xyz_hdr}\n\n")
        for idx in range(n_frames):
            vals = [f"{idx + 1}", f"{time_s[idx]:.6f}"]
            flat = coords[idx].reshape(-1)
            vals.extend("" if np.isnan(v) else f"{v:.6f}" for v in flat)
            handle.write("\t".join(vals) + "\n")
    return path


def read_mot_or_sto(path: Path) -> MotionTable:
    """Read an OpenSim .mot or .sto file while respecting its inDegrees header."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    name = path.stem
    in_degrees = False
    endheader_idx = None

    for idx, line in enumerate(lines):
        low = line.strip().lower()
        if idx == 0 and line.strip():
            name = line.strip()
        if low.startswith("indegrees="):
            in_degrees = low.split("=", 1)[1].strip() in ("yes", "true", "1")
        if low == "endheader":
            endheader_idx = idx
            break

    if endheader_idx is None or endheader_idx + 2 >= len(lines):
        raise ValueError(f"Malformed OpenSim table (missing endheader): {path}")

    col_names = [c.strip() for c in lines[endheader_idx + 1].split("\t") if c.strip()]
    if not col_names or col_names[0].lower() != "time":
        raise ValueError(f"Expected first column 'time' in {path}, got {col_names[:1]}")

    rows: list[list[float]] = []
    for raw in lines[endheader_idx + 2 :]:
        stripped = raw.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < len(col_names):
            continue
        rows.append([float(x) for x in parts[: len(col_names)]])

    arr = np.asarray(rows, dtype=np.float64)
    return MotionTable(
        name=name,
        time_s=arr[:, 0],
        data=arr[:, 1:],
        columns=tuple(col_names[1:]),
        in_degrees=in_degrees,
    )


def write_mot(
    path: Path,
    name: str,
    time_s: np.ndarray,
    data: np.ndarray,
    columns: tuple[str, ...],
    in_degrees: bool = True,
) -> Path:
    """Write an OpenSim .mot or .sto tabular file."""
    if data.ndim != 2 or data.shape[0] != time_s.shape[0] or data.shape[1] != len(columns):
        raise ValueError("Shape mismatch writing OpenSim motion table")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{name}\n")
        handle.write("version=1\n")
        handle.write(f"nRows={data.shape[0]}\n")
        handle.write(f"nColumns={1 + data.shape[1]}\n")
        handle.write(f"inDegrees={'yes' if in_degrees else 'no'}\n")
        handle.write("endheader\n")
        handle.write("time\t" + "\t".join(columns) + "\n")
        for idx in range(data.shape[0]):
            row_str = [f"{time_s[idx]:.6f}"] + [f"{v:.6f}" for v in data[idx]]
            handle.write("\t".join(row_str) + "\n")
    return path


def coordinate_angles_to_radians(table: MotionTable, rotational_mask: np.ndarray | None = None) -> np.ndarray:
    """Convert angular columns in a MotionTable to SI radians only if in_degrees is True."""
    arr = np.array(table.data, dtype=np.float64, copy=True)
    if not table.in_degrees:
        return arr
    if rotational_mask is None:
        rotational_mask = np.array(
            [not (c.endswith(("_tx", "_ty", "_tz"))) for c in table.columns],
            dtype=bool,
        )
    arr[:, rotational_mask] = deg_to_rad(arr[:, rotational_mask])
    return arr


def coordinate_angles_to_degrees(values_rad: np.ndarray, columns: tuple[str, ...]) -> np.ndarray:
    """Convert rotational coordinate columns from SI radians to degrees for presentation."""
    arr = np.array(values_rad, dtype=np.float64, copy=True)
    rot_mask = np.array(
        [not (c.endswith(("_tx", "_ty", "_tz"))) for c in columns],
        dtype=bool,
    )
    arr[:, rot_mask] = rad_to_deg(arr[:, rot_mask])
    return arr
