#!/usr/bin/env python3
"""Render the six canonical cube-face views of a 3D asset.

Placeholder for the data pipeline. The intended steps are:

1. Load a mesh or scene (``.obj``, ``.glb``, and similar).
2. Place an object-centric camera on each cube face, in the order
   front, back, left, right, top, bottom.
3. Render RGB (and, later, depth and mask) at a fixed resolution.
4. Write one image per view plus intrinsics and camera-to-world extrinsics
   for Stage 1.

Nothing is rendered yet. ``render_cube_faces`` raises ``NotImplementedError``.
"""

from __future__ import annotations

import argparse


def render_cube_faces(asset_path, output_dir, resolution=256):
    """Render six cube-face views of ``asset_path`` into ``output_dir``.

    Parameters
    ----------
    asset_path:
        Path to a 3D asset.
    output_dir:
        Directory that will receive the six views and camera metadata.
    resolution:
        Square render resolution in pixels.
    """
    raise NotImplementedError(
        "Cube-face rendering is not implemented. "
        f"Would render {asset_path!r} at {resolution}px into {output_dir!r}."
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to a 3D asset.")
    parser.add_argument(
        "--output",
        required=True,
        help="Directory for the six rendered views.",
    )
    parser.add_argument("--resolution", type=int, default=256)
    args = parser.parse_args(argv)
    render_cube_faces(args.input, args.output, resolution=args.resolution)


if __name__ == "__main__":
    main()
