# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bias-free SwiGLU projections for DPA4-family descriptors."""

from deepmd.dpmodel.descriptor.dpa4_nn.mlp import SwiGLUMLP as SwiGLUMLPDP
from deepmd.model.module import (
    Module,
)

from .activation import (
    SwiGLU,
)


class SwiGLUMLP(Module, SwiGLUMLPDP):
    """Bind the gated activation between the affine maps."""

    _activation_cls = SwiGLU
