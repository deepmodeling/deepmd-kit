# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)

import torch

from deepmd.dpmodel.descriptor import (
    se_t_tebd,
)
from deepmd.dpmodel.descriptor.base_descriptor import (
    CompressionSettings,
)
from deepmd.dpmodel.descriptor.se import (
    prepare_embedding_tables,
)
from deepmd.execution.descriptors.base_descriptor import (
    DescriptorModule,
)
from deepmd.execution.descriptors.se import (
    TabulatedSE,
    angular_matrix,
)
from deepmd.execution.layers.network import (
    TypeEmbedNet,
)
from deepmd.execution.neighbor.exclusions import (
    PairExclusions,
)


class DescrptBlockSeTTebd(DescriptorModule, se_t_tebd.DescrptBlockSeTTebd):
    """Three-body embedding block shared by SE-T-TEBD and DPA2."""

    _pair_exclusions_cls = PairExclusions
    _table_context = staticmethod(torch.no_grad)
    _angular_matrix = staticmethod(angular_matrix)


class DescrptSeTTebd(TabulatedSE, se_t_tebd.DescrptSeTTebd):
    """Three-body features with a trainable embedding of ordered type pairs."""

    _block_cls = DescrptBlockSeTTebd
    _type_embedding_cls = TypeEmbedNet

    def validate_compression(self) -> None:
        """Check the tabulation prerequisites without binding weights."""
        super().validate_compression()
        if self.se_ttebd.tebd_input_mode != "strip":
            raise RuntimeError(
                "SE-T-TEBD compression requires tebd_input_mode='strip'."
            )

    @torch.no_grad()
    def _prepare_compression(self, settings: CompressionSettings) -> Callable[[], None]:
        """Tabulate angular features and the ordered type-pair gates."""
        return prepare_embedding_tables(self, self.se_ttebd, settings, angular=True)
