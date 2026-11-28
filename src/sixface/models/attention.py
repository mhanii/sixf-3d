"""Cross-view attention for the Stage 1 six-face diffusion UNet.

Two mechanisms are planned and both are still stubs:

* Causal cross-view attention over the canonical view order
  (front, back, left, right, top, bottom), so a view can condition on
  the views before it.
* Epipolar cross-view attention, which biases attention between a pair of
  views toward epipolar correspondences.

These will become ``torch.nn.Module`` blocks when the UNet fine-tune lands.
They are plain classes for now so the package can be imported without
building a graph.
"""

from __future__ import annotations

from sixface import CANONICAL_VIEWS


class CausalCrossViewAttention:
    """Causal attention across the six canonical cube-face views."""

    def __init__(self, dim, num_heads=8, num_views=6):
        if num_views != len(CANONICAL_VIEWS):
            raise ValueError(
                f"sixface Stage 1 expects {len(CANONICAL_VIEWS)} cube-face views, "
                f"got {num_views}"
            )
        if dim <= 0 or num_heads <= 0:
            raise ValueError("dim and num_heads must be positive")
        self.dim = dim
        self.num_heads = num_heads
        self.num_views = num_views
        self.view_order = CANONICAL_VIEWS

    def forward(self, tokens, view_order=None):
        """Attend across views in causal order.

        ``tokens`` will be per-view UNet tokens. ``view_order`` defaults to
        the canonical cube-face order. The block is not implemented.
        """
        del tokens, view_order
        raise NotImplementedError("Causal cross-view attention is not implemented.")


class EpipolarCrossViewAttention:
    """Epipolar-biased attention between pairs of cube-face views."""

    def __init__(self, dim, num_heads=8, num_views=6):
        if num_views != len(CANONICAL_VIEWS):
            raise ValueError(
                f"sixface Stage 1 expects {len(CANONICAL_VIEWS)} cube-face views, "
                f"got {num_views}"
            )
        if dim <= 0 or num_heads <= 0:
            raise ValueError("dim and num_heads must be positive")
        self.dim = dim
        self.num_heads = num_heads
        self.num_views = num_views

    def forward(self, tokens, plucker_rays=None):
        """Attend between views along epipolar correspondences.

        ``plucker_rays`` will carry per-pixel Plücker coordinates for each
        view (see ``sixface.models.pluecker``). The block is not implemented.
        """
        del tokens, plucker_rays
        raise NotImplementedError("Epipolar cross-view attention is not implemented.")
