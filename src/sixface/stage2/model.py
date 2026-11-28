"""Stage 2 reconstruction head.

The head will be trained on intermediate UNet features from Stage 1.
It is a stub.
"""

from __future__ import annotations


class ReconstructionHead:
    """Map Stage 1 UNet features to a 3D reconstruction."""

    def __init__(self, config=None):
        self.config = config

    def forward(self, unet_features):
        """Reconstruct 3D from ``unet_features``. Not implemented."""
        del unet_features
        raise NotImplementedError("Stage 2 reconstruction head is not implemented.")
