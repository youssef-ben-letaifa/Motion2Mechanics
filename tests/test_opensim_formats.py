"""Tests for OpenSim .trc and .mot/.sto parsing and unit fidelity."""

from pathlib import Path

import numpy as np
import pytest

from motion2mechanics.ingest.opensim_formats import (
    coordinate_angles_to_radians,
    read_mot_or_sto,
    read_trc,
    write_mot,
    write_trc,
)


def test_trc_roundtrip_converts_mm_to_si_meters(tmp_path: Path) -> None:
    trc_path = tmp_path / "sample.trc"
    time_s = np.array([0.0, 0.01, 0.02])
    markers_m = np.array(
        [
            [[1.0, 0.5, -0.2], [0.2, 0.9, 0.1]],
            [[1.1, 0.5, -0.2], [0.3, 0.9, 0.1]],
            [[1.2, 0.5, -0.2], [0.4, 0.9, 0.1]],
        ]
    )
    write_trc(trc_path, time_s, markers_m, ("RHeel", "midHip"), data_rate_hz=100.0, output_units="mm")
    loaded = read_trc(trc_path)
    assert loaded.original_units == "mm"
    assert loaded.marker_names == ("RHeel", "midHip")
    np.testing.assert_allclose(loaded.markers_m, markers_m, atol=1e-6)


def test_mot_respects_indegrees_header(tmp_path: Path) -> None:
    mot_deg = tmp_path / "deg.mot"
    mot_rad = tmp_path / "rad.mot"
    time_s = np.array([0.0, 0.1])
    cols = ("pelvis_tx", "knee_angle_r")
    write_mot(mot_deg, "deg_tbl", time_s, np.array([[1.2, 90.0], [1.3, 45.0]]), cols, in_degrees=True)
    write_mot(mot_rad, "rad_tbl", time_s, np.array([[1.2, np.pi / 2], [1.3, np.pi / 4]]), cols, in_degrees=False)

    t_deg = read_mot_or_sto(mot_deg)
    t_rad = read_mot_or_sto(mot_rad)
    assert t_deg.in_degrees is True
    assert t_rad.in_degrees is False

    np.testing.assert_allclose(coordinate_angles_to_radians(t_deg), t_rad.data, atol=1e-6)


def test_read_mot_rejects_missing_endheader(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mot"
    bad.write_text("bad\nversion=1\n0.0\t1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="endheader"):
        read_mot_or_sto(bad)
