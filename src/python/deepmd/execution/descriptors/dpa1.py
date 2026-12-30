# SPDX-License-Identifier: LGPL-3.0-or-later
"""Trainable attention blocks and tabulation for DPA1, DPA2 and SE-Attention V2."""

from collections.abc import (
    Iterator,
)
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.binding import (
    set_buffer,
)
from deepmd.dpmodel.descriptor import (
    attention,
)
from deepmd.dpmodel.descriptor.dpa1 import DescrptDPA1 as DescrptDPA1DP
from deepmd.dpmodel.descriptor.se_atten_v2 import DescrptSeAttenV2 as DescrptSeAttenV2DP
from deepmd.execution.bindings.module import (
    Module,
)
from deepmd.execution.descriptors.base_descriptor import (
    DescriptorModule,
    GraphLowerState,
)
from deepmd.execution.descriptors.se import (
    TabulatedSE,
)
from deepmd.execution.layers.network import (
    TypeEmbedNet,
)
from deepmd.execution.neighbor.exclude_mask import (
    PairExcludeMask,
)


class GatedAttentionLayer(Module, attention.GatedAttentionLayer):
    """Projected gated attention with trainable input and output projections."""


class NeighborGatedAttentionLayer(Module, attention.NeighborGatedAttentionLayer):
    """Residual attention and layer normalization for one neighbor update."""

    _attention_cls = GatedAttentionLayer


class NeighborGatedAttention(Module, attention.NeighborGatedAttention):
    """Ordered stack of neighbor updates."""

    network_type = NeighborGatedAttentionLayer


class DescrptBlockSeAtten(DescriptorModule, attention.DescrptBlockSeAtten):
    """Embedding and attention state shared by DPA1 and DPA2 RepInit."""

    _pair_exclude_mask_cls = PairExcludeMask
    _table_context = staticmethod(torch.no_grad)
    _attention_cls = NeighborGatedAttention

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        """Optimize the scale of each higher angular degree with Adam."""
        if self.adam_degree_gain_raw is not None:
            yield self.adam_degree_gain_raw, "adam"


class AttentionDescriptor(GraphLowerState, TabulatedSE):
    """Bind the type table and optional radial splines of a stripped embedding."""

    _type_embedding_cls = TypeEmbedNet
    _check_compression_exclusions = False

    def validate_compression(self) -> None:
        """Check the tabulation prerequisites without binding weights."""
        super().validate_compression()
        block = self._compression_block()
        block.validate_compression(check_exclusions=self._check_compression_exclusions)

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Precompute type gates and tabulate radial embeddings without attention."""
        self.validate_compression()
        block = self._compression_block()
        radial = block.tabulates_radial_embedding()
        with torch.no_grad():
            gates = block.strip_type_table(self.type_embedding())
        if radial:
            self._tabulate(
                block,
                min_nbor_dist,
                table_extrapolate,
                table_stride_1,
                table_stride_2,
                check_frequency,
            )

        set_buffer(self, "type_embd_data", gates)
        self.geo_compress = radial
        self.compress = True


class DPA1Common(AttentionDescriptor):
    """State shared by DPA1 and the stripped attention descriptor."""

    _block_cls = DescrptBlockSeAtten

    def _compression_block(self) -> DescrptBlockSeAtten:
        return self.se_atten

    @property
    def auxiliary_tables(self) -> bool:
        """A type-only table accompanies the network for portable conversion."""
        return self.compress and not self.geo_compress

    def graph_output_dtype(self, xp: Any, edge_dtype: torch.dtype) -> torch.dtype:
        """The full-neighborhood path returns features in the statistics precision."""
        return self.se_atten.mean.dtype

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        # Some portable-model round trips register the same table on both the
        # descriptor and its attention block. Both names refer to one parameter.
        if self.geo_compress:
            for name in ("compress_data.0", "compress_info.0"):
                alias = prefix + "se_atten." + name
                if alias in state_dict:
                    state_dict.setdefault(prefix + name, state_dict.pop(alias))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class DescrptDPA1(DPA1Common, DescrptDPA1DP):
    """DPA1 with trainable type embeddings and neighbor attention."""


class DescrptSeAttenV2(DPA1Common, DescrptSeAttenV2DP):
    """Stripped DPA1 descriptor with smooth type embedding."""
