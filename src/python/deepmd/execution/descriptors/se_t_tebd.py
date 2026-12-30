# SPDX-License-Identifier: LGPL-3.0-or-later
import torch

from deepmd.dpmodel.descriptor import (
    se_t_tebd,
)
from deepmd.execution.descriptors.base_descriptor import (
    DescriptorModule,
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


class DescrptBlockSeTTebd(DescriptorModule, se_t_tebd.DescrptBlockSeTTebd):
    """Three-body embedding block shared by SE-T-TEBD and DPA2."""

    _pair_exclude_mask_cls = PairExcludeMask
    _table_context = staticmethod(torch.no_grad)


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

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Tabulate the angular embedding against the angular dot product.

        Strip mode separates the angular network from the type-pair network
        so each ordered type pair can be embedded once.
        """
        self.validate_compression()

        self._tabulate(
            self.se_ttebd,
            min_nbor_dist,
            table_extrapolate,
            table_stride_1,
            table_stride_2,
            check_frequency,
            angular=True,
        )
        with torch.no_grad():
            self.type_embd_data = self.se_ttebd.strip_type_table(self.type_embedding())
        self.compress = True
