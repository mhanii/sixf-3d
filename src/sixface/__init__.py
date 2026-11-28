"""sixface: six-face multi-view diffusion and 3D reconstruction."""

__version__ = "0.1.0"

# Canonical cube-face order used by Stage 1 attention and the renderer.
CANONICAL_VIEWS = ("front", "back", "left", "right", "top", "bottom")

__all__ = ["CANONICAL_VIEWS", "__version__"]
