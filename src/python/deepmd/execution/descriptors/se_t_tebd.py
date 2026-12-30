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
    table_parameters,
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


class DescrptSeTTebd(TabulatedSE, se_t_tebd.DescrptSeTTebd):
    """Three-body features with a trainable embedding of ordered type pairs."""

    _block_cls = DescrptBlockSeTTebd
    _type_embedding_cls = TypeEmbedNet

    def _environment_blocks(self) -> tuple[DescriptorModule, ...]:
        return (self.se_ttebd,)

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Enable compression for the SE_T_TEBD descriptor.

        Parameters
        ----------
        min_nbor_dist
            The nearest distance between atoms
        table_extrapolate
            The scale of model extrapolation
        table_stride_1
            The uniform stride of the first table
        table_stride_2
            The uniform stride of the second table
        check_frequency
            The overflow check frequency
        """
        if self.compress:
            raise ValueError("Compression is already enabled.")
        if self.se_ttebd.tebd_input_mode != "strip":
            raise RuntimeError("Cannot compress model when tebd_input_mode != 'strip'")

        self.compress_data, self.compress_info = table_parameters(
            self.se_ttebd,
            min_nbor_dist,
            table_extrapolate,
            table_stride_1,
            table_stride_2,
            check_frequency,
            angular=True,
            training=self.training,
        )
        with torch.no_grad():
            self.type_embd_data = self.se_ttebd.type_pair_embedding(
                self.type_embedding()
            )
        self.compress = True
