"""Stage 1 six-face diffusion model.

The fine-tune (Stable Diffusion 1.5 / 2.1 or Stable Zero123, with causal
and epipolar cross-view attention and Plücker-ray conditioning) is not
implemented. This class records the config and refuses to generate.
"""

from __future__ import annotations

from sixface import CANONICAL_VIEWS


class SixFaceDiffusion:
    """Generate the six canonical cube-face views from one image."""

    views = CANONICAL_VIEWS

    def __init__(self, config=None):
        self.config = config

    def generate(self, image, cameras=None):
        """Return the six cube-face views for ``image``.

        ``cameras`` will hold per-view intrinsics, extrinsics, or Plücker
        rays. Generation is not implemented.
        """
        del image, cameras
        raise NotImplementedError("Stage 1 six-face generation is not implemented.")
