"""Tests for coordinate frames, rigid transforms, and explicit SI unit conversions."""

import numpy as np
import pytest

from motion2mechanics.kinematics.frames import (
    RigidTransform,
    deg_to_rad,
    length_to_meters,
    rad_to_deg,
)


def test_rigid_transform_is_reversible() -> None:
    theta = np.deg2rad(35.0)
    rot = np.array(
        [
            [np.cos(theta), 0.0, np.sin(theta)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta), 0.0, np.cos(theta)],
        ]
    )
    trans = np.array([0.4, -1.2, 0.8])
    tf = RigidTransform(rot, trans, source_frame="cam", target_frame="world")

    pts = np.array([[1.0, 2.0, 3.0], [-0.5, 0.25, 1.5]])
    transformed = tf.apply(pts)
    recovered = tf.inverse().apply(transformed)
    np.testing.assert_allclose(recovered, pts, atol=1e-12)


def test_rigid_transform_rejects_non_so3() -> None:
    bad_rot = np.diag([1.0, 1.0, -1.0])  # det = -1 reflection
    with pytest.raises(ValueError, match="SO\\(3\\)"):
        RigidTransform(bad_rot, np.zeros(3), "a", "b")


def test_length_and_angle_conversions() -> None:
    np.testing.assert_allclose(length_to_meters(np.array([1000.0, 250.0]), "mm"), [1.0, 0.25])
    np.testing.assert_allclose(length_to_meters(np.array([180.0]), "cm"), [1.80])
    with pytest.raises(ValueError, match="Unsupported length unit"):
        length_to_meters(np.array([1.0]), "inches")

    rad = deg_to_rad(np.array([90.0, -45.0]))
    np.testing.assert_allclose(rad, [np.pi / 2.0, -np.pi / 4.0])
    np.testing.assert_allclose(rad_to_deg(rad), [90.0, -45.0])
