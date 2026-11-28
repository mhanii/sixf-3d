"""The package and its stubs import."""

import pytest

import sixface
from sixface.models.attention import (
    CausalCrossViewAttention,
    EpipolarCrossViewAttention,
)
from sixface.stage1 import SixFaceDiffusion
from sixface.stage2 import ReconstructionHead


def test_import_sixface():
    assert sixface.__version__ == "0.1.0"
    assert sixface.CANONICAL_VIEWS == (
        "front",
        "back",
        "left",
        "right",
        "top",
        "bottom",
    )


def test_stage_stubs_raise():
    with pytest.raises(NotImplementedError):
        SixFaceDiffusion().generate(image=None)
    with pytest.raises(NotImplementedError):
        ReconstructionHead().forward(unet_features=None)
    with pytest.raises(NotImplementedError):
        CausalCrossViewAttention(dim=16).forward(tokens=None)
    with pytest.raises(NotImplementedError):
        EpipolarCrossViewAttention(dim=16).forward(tokens=None)
