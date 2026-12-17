"""Integration tests for OpenSim 4.6 API/CLI, local AddB .b3d reader, and MarkerAugmenter."""

from pathlib import Path

import numpy as np
import pytest

from motion2mechanics.ingest.addb_b3d import AddBSubjectReader
from motion2mechanics.ingest.opensim_formats import write_trc
from motion2mechanics.opensim import (
    find_opensim_cmd,
    inspect_model,
    run_inverse_kinematics,
    run_opensim_cmd,
)
from motion2mechanics.reconstruction import MarkerAugmenterV03


def test_opensim_cli_and_ik_on_bundled_model(tmp_path: Path) -> None:
    cmd = find_opensim_cmd()
    if cmd is not None:
        res = run_opensim_cmd(["--version"])
        assert res.returncode == 0
        assert "4.6" in res.stdout

    osim_model = Path(r"C:\OpenSim 4.6\sdk\Python\opensim\tests\gait10dof18musc_subject01.osim")
    if not osim_model.is_file():
        pytest.skip("Bundled OpenSim test model not found")

    summary = inspect_model(osim_model)
    assert summary.num_bodies == 12
    markers = summary.marker_names[:6]
    time_s = np.linspace(0.0, 0.2, 12)
    pts = np.zeros((12, len(markers), 3))
    for i in range(len(markers)):
        pts[:, i, 1] = 0.8 - 0.1 * i
        pts[:, i, 0] = 0.1 * time_s
    trc_path = write_trc(tmp_path / "test.trc", time_s, pts, markers, 60.0)
    ik_res = run_inverse_kinematics(osim_model, trc_path, tmp_path / "test_ik.mot")
    assert ik_res.output_mot_path.is_file()
    assert ik_res.motion_table.data.shape[0] == 12


def test_local_addb_p8_header_and_trial_read() -> None:
    p8 = Path(r"addb_dataset_publication\train\No_Arm\vanderZee2022_Formatted_No_Arm\p8\p8.b3d")
    if not p8.is_file():
        pytest.skip("Local p8.b3d not present")
    reader = AddBSubjectReader(p8)
    meta = reader.metadata()
    assert meta.num_trials == 137
    assert meta.num_dofs == 23
    trial = reader.read_trial(5, max_frames=30)
    assert trial.markers_m.shape == (30, len(meta.marker_names), 3)
    assert trial.raw_fp_force_n.shape[0] == 30


def test_marker_augmenter_v03_outputs_finite_study_markers() -> None:
    lstm_dir = Path("data/opencap_assets/MarkerAugmenter/LSTM")
    if not (lstm_dir / "v0.3_lower").is_dir():
        pytest.skip("OpenCap MarkerAugmenter assets not downloaded")
    aug = MarkerAugmenterV03(lstm_dir)
    names = (
        "Neck", "RShoulder", "RElbow", "RWrist", "LShoulder", "LElbow", "LWrist",
        "midHip", "RHip", "RKnee", "RAnkle", "LHip", "LKnee", "LAnkle",
        "LBigToe", "LSmallToe", "LHeel", "RBigToe", "RSmallToe", "RHeel",
    )
    pts = np.zeros((15, len(names), 3))
    pts[:, :, 1] = 1.0
    res = aug.augment(pts, names, subject_height_m=1.80, subject_mass_kg=75.0)
    assert res.markers_m.shape == (15, 63, 3)
    assert np.all(np.isfinite(res.markers_m))
