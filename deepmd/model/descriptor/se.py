# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch state and compression for smooth edition descriptors."""

from deepmd.dpmodel.stats.env_mat import (
    merge_env_stat,
)
from deepmd.execution.neighbor.exclude_mask import (
    PairExcludeMask,
)
from deepmd.execution.neighbor.selection import (
    UpdateSel,
)
from deepmd.kernels.tabulate_ops import (
    tabulate_points,
)
from deepmd.model.descriptor.base_descriptor import (
    DescriptorModule,
)


class TabulatedSE(DescriptorModule):
    """Evaluate SE embeddings using frozen tables on graph edges or edge pairs."""

    _update_sel_cls = UpdateSel
    _tabulate_points = staticmethod(tabulate_points)


class SECommon(TabulatedSE):
    """Type-indexed embeddings and statistics shared by SE-A, SE-R and SE-T."""

    _pair_exclude_mask_cls = PairExcludeMask

    def share_params(
        self,
        base_class: "SECommon",
        shared_level: int,
        model_prob: float = 1.0,
        resume: bool = False,
    ) -> None:
        """Share the embedding networks and statistics for multi-task training."""
        assert type(self) is type(base_class), (
            "Only descriptors of the same type can share params!"
        )
        if shared_level != 0:
            raise NotImplementedError
        if not resume:
            merge_env_stat(base_class, self, model_prob)
        self.emask = base_class.emask
        self.embeddings = base_class.embeddings
        self.davg = base_class.davg
        self.dstd = base_class.dstd
        if self.compress:
            self.compress_data = base_class.compress_data
            self.compress_info = base_class.compress_info

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Replace geometric embedding evaluation with frozen spline tables."""
        from deepmd.export.tabulate import (
            DPTabulate,
        )

        if self.compress:
            raise ValueError("Compression is already enabled.")
        table = DPTabulate(
            self,
            self.neuron,
            type_one_side=self.embeddings.ndim == 1,
            activation_fn=self.activation_function,
        )
        self.compress_data, self.compress_info = table.build_parameters(
            min_nbor_dist,
            table_extrapolate,
            table_stride_1,
            table_stride_2,
            check_frequency,
            dtype=self.davg.dtype,
            training=self.training,
        )
        self.compress = True
