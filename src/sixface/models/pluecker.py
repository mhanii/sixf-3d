"""Plücker-ray camera embedding.

A camera ray with origin ``o`` and unit direction ``d`` has Plücker
coordinates ``(o × d, d)``, a 6-vector. The moment ``o × d`` is orthogonal
to ``d``. This is the layout used to condition multi-view diffusion models
on known cameras (moment, then direction).

Rays are built for a pinhole camera:

* ``intrinsics`` is a 3×3 matrix ``K`` in pixel units.
* ``extrinsics`` is a 4×4 camera-to-world matrix. The camera origin in
  world coordinates is the translation column, and camera-frame directions
  are rotated into world by the upper-left 3×3.
* Pixel samples are pixel centers, ``(u + 0.5, v + 0.5)``, with ``u`` to the
  right and ``v`` down (OpenCV image axes). Camera axes are x right, y down,
  z forward.

The implementation is NumPy so the geometry can be checked without a
training install. Callers that need a tensor can wrap the result.
"""

from __future__ import annotations

import numpy as np

PLUECKER_DIM = 6


def pluecker_coordinates(intrinsics, extrinsics, image_size):
    """Per-pixel Plücker coordinates for one camera or a batch of cameras.

    Parameters
    ----------
    intrinsics:
        Array of shape ``(3, 3)`` or ``(B, 3, 3)``.
    extrinsics:
        Camera-to-world matrices of shape ``(4, 4)`` or ``(B, 4, 4)``.
    image_size:
        ``(height, width)`` in pixels.

    Returns
    -------
    numpy.ndarray
        Shape ``(height, width, 6)`` or ``(B, height, width, 6)``.
        The last axis is ``(moment, direction)`` with a unit direction.
    """
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    extrinsics = np.asarray(extrinsics, dtype=np.float64)
    height, width = _image_size(image_size)

    squeeze = intrinsics.ndim == 2
    if squeeze:
        intrinsics = intrinsics[None, ...]
        extrinsics = extrinsics[None, ...]
    _check_cameras(intrinsics, extrinsics)

    pixels = _pixel_centers(height, width)
    batch = intrinsics.shape[0]
    rays = np.empty((batch, height, width, PLUECKER_DIM), dtype=np.float64)
    for index in range(batch):
        directions_camera = pixels @ np.linalg.inv(intrinsics[index]).T
        rotation = extrinsics[index, :3, :3]
        origin = extrinsics[index, :3, 3]
        directions_world = directions_camera @ rotation.T
        norm = np.linalg.norm(directions_world, axis=-1, keepdims=True)
        if np.any(norm == 0.0):
            raise ValueError("camera produced a zero-length ray direction")
        direction = directions_world / norm
        moment = np.cross(origin, direction)
        rays[index, ..., :3] = moment
        rays[index, ..., 3:] = direction

    if squeeze:
        return rays[0]
    return rays


def _image_size(image_size):
    if image_size is None or len(image_size) != 2:
        raise ValueError("image_size must be (height, width)")
    height = int(image_size[0])
    width = int(image_size[1])
    if height <= 0 or width <= 0 or height != image_size[0] or width != image_size[1]:
        raise ValueError("image_size must be positive integers")
    return height, width


def _check_cameras(intrinsics, extrinsics):
    if intrinsics.ndim != 3 or intrinsics.shape[1:] != (3, 3):
        raise ValueError("intrinsics must have shape (3, 3) or (B, 3, 3)")
    if extrinsics.ndim != 3 or extrinsics.shape[1:] != (4, 4):
        raise ValueError(
            "extrinsics must have shape (4, 4) or (B, 4, 4) camera-to-world"
        )
    if intrinsics.shape[0] != extrinsics.shape[0]:
        raise ValueError(
            "intrinsics batch "
            f"({intrinsics.shape[0]}) and extrinsics batch "
            f"({extrinsics.shape[0]}) differ"
        )


def _pixel_centers(height, width):
    u = np.arange(width, dtype=np.float64) + 0.5
    v = np.arange(height, dtype=np.float64) + 0.5
    uu, vv = np.meshgrid(u, v)
    return np.stack((uu, vv, np.ones_like(uu)), axis=-1)
