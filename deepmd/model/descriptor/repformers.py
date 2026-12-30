# SPDX-License-Identifier: LGPL-3.0-or-later
"""Repformer attention, residual updates and halo exchange."""

from deepmd.dpmodel.descriptor import (
    repformers,
)
from deepmd.execution.communication import (
    exchange_graph_rows,
)
from deepmd.execution.neighbor.exclude_mask import (
    PairExcludeMask,
)
from deepmd.model.descriptor.base_descriptor import (
    DescriptorModule,
)
from deepmd.model.module import (
    Module,
)


class Atten2Map(Module, repformers.Atten2Map):
    """Map pair features to attention weights."""


class Atten2MultiHeadApply(Module, repformers.Atten2MultiHeadApply):
    """Apply multi-head attention to invariant pair features."""


class Atten2EquiVarApply(Module, repformers.Atten2EquiVarApply):
    """Apply attention to equivariant pair features."""


class LocalAtten(Module, repformers.LocalAtten):
    """Aggregate neighboring node features with local attention."""


class RepformerLayer(Module, repformers.RepformerLayer):
    """Update node and pair features with learned projections and attention."""

    _attn2g_map_cls = Atten2Map
    _attn2_mh_apply_cls = Atten2MultiHeadApply
    _attn2_ev_apply_cls = Atten2EquiVarApply
    _loc_attn_cls = LocalAtten


class DescrptBlockRepformers(DescriptorModule, repformers.DescrptBlockRepformers):
    """Exchange node features between owners and halo sites before each layer."""

    _layer_cls = RepformerLayer
    _pair_exclude_mask_cls = PairExcludeMask
    _exchange_ghosts_graph = staticmethod(exchange_graph_rows)
