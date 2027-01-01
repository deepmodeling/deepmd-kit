# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA2 RepInit, attention and halo exchange."""

from deepmd.dpmodel.descriptor import (
    repformers,
)
from deepmd.dpmodel.descriptor.dpa2 import DescrptDPA2 as DescrptDPA2DP
from deepmd.dpmodel.fitting.base_fitting import (
    BaseFitting,
)
from deepmd.execution.descriptors.base_descriptor import (
    DescriptorModule,
    has_trainable_parameters,
)
from deepmd.execution.descriptors.dpa1 import (
    AttentionDescriptor,
    DescrptBlockSeAtten,
)
from deepmd.execution.descriptors.se_t_tebd import (
    DescrptBlockSeTTebd,
)
from deepmd.execution.layers.module import (
    Module,
)
from deepmd.execution.neighbor.exclusions import (
    PairExclusions,
)
from deepmd.execution.runtime.communication import (
    exchange_graph_rows,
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
    _pair_exclusions_cls = PairExclusions
    _exchange_ghosts_graph = staticmethod(exchange_graph_rows)


class DescrptDPA2(AttentionDescriptor, DescrptDPA2DP):
    """RepInit embeddings and Repformer layers with trainable state."""

    _check_compression_exclusions = True
    _repinit_cls = DescrptBlockSeAtten
    _repinit_three_body_cls = DescrptBlockSeTTebd
    _repformers_cls = DescrptBlockRepformers

    def may_have_unused_parameters(self, fitting: BaseFitting) -> bool:
        """Trace pair and vector inputs back from the node and rotation outputs."""
        pairs = vectors = fitting.requires_rotation
        for layer in reversed(self.repformers.layers):
            if not pairs and has_trainable_parameters(
                layer.linear2,
                layer.proj_g1g1g2,
                layer.attn2_mh_apply,
                layer.attn2_lm,
                layer.g2_residual,
            ):
                return True
            if not vectors and has_trainable_parameters(
                layer.attn2_ev_apply, layer.h2_residual
            ):
                return True
            # Pair and vector attention share a map of both input channels.
            attention = (pairs and layer.update_g2_has_attn) or (
                vectors and layer.update_h2
            )
            if not attention and has_trainable_parameters(layer.attn2g_map):
                return True
            grrg = layer.update_g1_has_grrg and layer.linear1 is not None
            drrd = layer.update_g1_has_drrd and layer.linear1 is not None
            pairs = pairs or attention or grrg or layer.update_g1_has_conv
            vectors = vectors or attention or grrg or drrd
        return not pairs and has_trainable_parameters(self.repformers.g2_embd)

    def _compression_block(self) -> DescrptBlockSeAtten:
        return self.repinit

    @property
    def auxiliary_tables(self) -> bool:
        """RepInit tables accompany the deployment network for portable conversion."""
        return self.compress
