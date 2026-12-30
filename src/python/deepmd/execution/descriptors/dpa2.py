# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA2 RepInit, attention and halo exchange."""

from deepmd.dpmodel.descriptor import (
    repformers,
)
from deepmd.dpmodel.descriptor.dpa2 import DescrptDPA2 as DescrptDPA2DP
from deepmd.execution.bindings.module import (
    Module,
)
from deepmd.execution.descriptors.base_descriptor import (
    DescriptorModule,
)
from deepmd.execution.descriptors.dpa1 import (
    AttentionDescriptor,
    DescrptBlockSeAtten,
)
from deepmd.execution.descriptors.se_t_tebd import (
    DescrptBlockSeTTebd,
)
from deepmd.execution.geometry.communication import (
    exchange_graph_rows,
)
from deepmd.execution.neighbor.exclude_mask import (
    PairExcludeMask,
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


class DescrptDPA2(AttentionDescriptor, DescrptDPA2DP):
    """RepInit embeddings and Repformer layers with trainable state."""

    _repinit_cls = DescrptBlockSeAtten
    _repinit_three_body_cls = DescrptBlockSeTTebd
    _repformers_cls = DescrptBlockRepformers

    def _environment_blocks(self) -> tuple[DescriptorModule, ...]:
        if self.use_three_body:
            return self.repinit, self.repinit_three_body, self.repformers
        return self.repinit, self.repformers

    def _compression_block(self) -> DescrptBlockSeAtten:
        self.repinit.validate_compression_exclusions()
        return self.repinit

    @property
    def auxiliary_tables(self) -> bool:
        """RepInit tables accompany the deployment network for portable conversion."""
        return self.compress
