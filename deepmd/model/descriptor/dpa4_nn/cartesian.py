# SPDX-License-Identifier: LGPL-3.0-or-later
"""Cartesian tensor products on edges and nodes."""

from deepmd.dpmodel.descriptor.dpa4_nn.cartesian import (
    EdgeCartesianTensorProduct as EdgeCartesianTensorProductDP,
)
from deepmd.dpmodel.descriptor.dpa4_nn.cartesian import (
    NodeCartesianTensorProduct as NodeCartesianTensorProductDP,
)
from deepmd.model.module import (
    Module,
)

from .activation import (
    GatedActivation,
)
from .so3 import (
    SO3Linear,
)


class EdgeCartesianTensorProduct(Module, EdgeCartesianTensorProductDP):
    """Refine edge features with the projected tensor product."""

    _linear_cls = SO3Linear
    _activation_cls = GatedActivation


class NodeCartesianTensorProduct(Module, NodeCartesianTensorProductDP):
    """Refine aggregated messages with the destination tensor."""

    _linear_cls = SO3Linear
    _activation_cls = GatedActivation
