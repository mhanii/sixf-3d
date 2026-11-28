"""Shape and algebraic checks for the Plücker ray embedding."""

import numpy as np

from sixface.models.pluecker import PLUECKER_DIM, pluecker_coordinates


def _intrinsics(width, height, focal=8.0):
    return np.array(
        [
            [focal, 0.0, width / 2.0],
            [0.0, focal, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def test_pluecker_shape_and_ray_invariants():
    height, width = 8, 6
    extrinsics = np.eye(4)
    extrinsics[:3, 3] = (0.2, -0.4, 1.5)
    rays = pluecker_coordinates(_intrinsics(width, height), extrinsics, (height, width))

    assert rays.shape == (height, width, PLUECKER_DIM)
    moment = rays[..., :3]
    direction = rays[..., 3:]
    assert np.allclose(np.linalg.norm(direction, axis=-1), 1.0)
    # o × d is orthogonal to d.
    assert np.allclose(np.sum(moment * direction, axis=-1), 0.0, atol=1e-8)


def test_pluecker_batch_shape():
    height, width = 4, 5
    intrinsics = np.stack([_intrinsics(width, height), _intrinsics(width, height)])
    extrinsics = np.stack([np.eye(4), np.eye(4)])
    extrinsics[1, :3, 3] = (1.0, 0.0, 0.0)
    rays = pluecker_coordinates(intrinsics, extrinsics, (height, width))
    assert rays.shape == (2, height, width, PLUECKER_DIM)


def test_origin_at_camera_center_has_zero_moment():
    height, width = 4, 4
    rays = pluecker_coordinates(_intrinsics(width, height), np.eye(4), (height, width))
    assert np.allclose(rays[..., :3], 0.0)


def test_optical_axis_points_along_camera_forward():
    # Pixel centers are half-integers, so a 2×2 image has a center sample
    # at (1.5, 1.5) when the principal point is placed there: row 1, col 1.
    intrinsics = np.array(
        [[4.0, 0.0, 1.5], [0.0, 4.0, 1.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    rays = pluecker_coordinates(intrinsics, np.eye(4), (2, 2))
    assert np.allclose(rays[1, 1, 3:], (0.0, 0.0, 1.0))
