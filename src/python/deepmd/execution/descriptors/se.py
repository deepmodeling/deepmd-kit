# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch state and compression for smooth edition descriptors."""

import torch

from deepmd.dpmodel import descriptor as dp
from deepmd.dpmodel.binding import (
    parameter_list,
)
from deepmd.dpmodel.compression.tables import (
    build_tables,
)
from deepmd.execution.descriptors.base_descriptor import (
    EnvironmentDescriptor,
)
from deepmd.execution.kernels.tabulation import (
    tabulate_points,
)
from deepmd.execution.neighbor.exclude_mask import (
    PairExcludeMask,
)


class TabulatedSE(EnvironmentDescriptor):
    """Evaluate SE embeddings using frozen tables on graph edges or edge pairs."""

    _tabulate_points = staticmethod(tabulate_points)

    def validate_compression(self) -> None:
        """Check that the model still holds uncompressed embeddings."""
        if self.compress:
            raise ValueError("Compression is already enabled.")

    def _bind_splines(self, data: list, info: list) -> None:
        """Keep coefficients with the model and grid metadata on the host."""
        self.compress_data = parameter_list(self, data, trainable=False).train(
            self.training
        )
        bounds = (torch.as_tensor(row, device="cpu") for row in info)
        self.compress_info = parameter_list(self, bounds, trainable=False).train(
            self.training
        )

    @torch.no_grad()
    def _tabulate(
        self,
        block: torch.nn.Module,
        min_nbor_dist: float,
        extrapolate: float,
        stride_1: float,
        stride_2: float,
        check_frequency: int,
        *,
        angular: bool = False,
    ) -> None:
        """Build and bind geometric splines in embedding network order."""
        self._bind_splines(
            *build_tables(
                block,
                min_nbor_dist,
                extrapolate,
                stride_1,
                stride_2,
                check_frequency,
                angular=angular,
            )
        )


class SECommon(TabulatedSE):
    """Type-indexed embeddings and statistics shared by SE-A, SE-R and SE-T."""

    _pair_exclude_mask_cls = PairExcludeMask
    _angular = False

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Replace geometric embedding evaluation with frozen spline tables."""
        self.validate_compression()
        self._tabulate(
            self,
            min_nbor_dist,
            table_extrapolate,
            table_stride_1,
            table_stride_2,
            check_frequency,
            angular=self._angular,
        )
        self.compress = True


class DescrptSeA(SECommon, dp.DescrptSeA):
    """SE-A projection with species-resolved tabulated embeddings."""


class DescrptSeR(SECommon, dp.DescrptSeR):
    """Smooth radial descriptor with type-indexed embeddings."""


class DescrptSeT(SECommon, dp.DescrptSeT):
    """Tabulate three-body embeddings over angular dot products."""

    _angular = True
