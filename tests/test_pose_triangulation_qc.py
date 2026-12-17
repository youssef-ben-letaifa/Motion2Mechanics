"""Tests for synthetic multi-view triangulation, perturbations, and stage QC."""

import numpy as np

from motion2mechanics.camera.projection import CameraModel
from motion2mechanics.pose.keypoints import KeypointSequence2D
from motion2mechanics.pose.perturbations import (
    apply_camera_desync,
    apply_keypoint_dropout,
    apply_pixel_jitter,
)
from motion2mechanics.quality import assess_pose2d_stage, assess_triangulation_stage
from motion2mechanics.reconstruction import triangulate_multiview_dlt


def _make_stereo_rig() -> tuple[dict[str, CameraModel], dict[str, KeypointSequence2D], np.ndarray]:
    k = np.array([[1000.0, 0.0, 540.0], [0.0, 1000.0, 960.0], [0.0, 0.0, 1.0]])
    cam0 = CameraModel("Cam0", k, np.eye(3), np.array([[0.0], [0.0], [3000.0]]), np.zeros(5), (1080, 1920))
    theta = np.deg2rad(35.0)
    r1 = np.array([[np.cos(theta), 0.0, np.sin(theta)], [0.0, 1.0, 0.0], [-np.sin(theta), 0.0, np.cos(theta)]])
    cam1 = CameraModel("Cam1", k, r1, np.array([[800.0], [0.0], [3000.0]]), np.zeros(5), (1080, 1920))

    n_frames = 40
    t = np.linspace(0.0, 1.0, n_frames)
    kp_names = ("midHip", "RHip", "RKnee", "RAnkle", "LHip", "LKnee", "LAnkle")
    # 3D trajectory in camera-world mm
    pts3d_mm = np.zeros((n_frames, len(kp_names), 3))
    for i in range(len(kp_names)):
        pts3d_mm[:, i, 0] = 150.0 * np.sin(2 * np.pi * t) + i * 25.0
        pts3d_mm[:, i, 1] = -200.0 + i * 120.0 + 180.0 * np.cos(2 * np.pi * t)
        pts3d_mm[:, i, 2] = 50.0 * np.cos(2 * np.pi * t)

    views = {}
    for cname, cam in (("Cam0", cam0), ("Cam1", cam1)):
        uv = cam.project_points_mm(pts3d_mm.reshape(-1, 3)).reshape(n_frames, len(kp_names), 2)
        views[cname] = KeypointSequence2D(
            camera=cname,
            xy_px=uv,
            confidence=np.full((n_frames, len(kp_names)), 0.95),
            keypoint_names=kp_names,
            is_undistorted=True,
        )
    return {"Cam0": cam0, "Cam1": cam1}, views, pts3d_mm


def test_stereo_triangulation_recovers_exact_3d_points() -> None:
    cams, views, pts3d_mm = _make_stereo_rig()
    tri = triangulate_multiview_dlt(cams, views, fps_hz=60.0, checkerboard_placement="none")
    assert tri.points_m.shape == pts3d_mm.shape
    np.testing.assert_allclose(tri.points_m * 1000.0, pts3d_mm, atol=1e-4)
    tri_qc = assess_triangulation_stage(tri)
    assert tri_qc.risk_score < 0.05


def test_perturbations_increase_qc_risk_and_residuals() -> None:
    cams, views, _ = _make_stereo_rig()
    clean_tri = triangulate_multiview_dlt(cams, views, fps_hz=60.0, checkerboard_placement="none")
    clean_qc = assess_triangulation_stage(clean_tri)

    desync_views = apply_camera_desync(views, "Cam1", shift_frames=3)
    desync_tri = triangulate_multiview_dlt(cams, desync_views, fps_hz=60.0, checkerboard_placement="none")
    desync_qc = assess_triangulation_stage(desync_tri)
    assert desync_qc.metrics["mean_reproj_err_px"] > clean_qc.metrics["mean_reproj_err_px"] + 1.0

    drop_views = apply_keypoint_dropout(views, dropout_rate=0.25, seed=11)
    pose_qc = assess_pose2d_stage(drop_views)
    assert pose_qc.metrics["max_low_conf_rate"] > 0.15

    jitter_views = apply_pixel_jitter(views, sigma_px=8.0, seed=11)
    jitter_tri = triangulate_multiview_dlt(cams, jitter_views, fps_hz=60.0, checkerboard_placement="none")
    assert assess_triangulation_stage(jitter_tri).metrics["mean_reproj_err_px"] > 1.0
