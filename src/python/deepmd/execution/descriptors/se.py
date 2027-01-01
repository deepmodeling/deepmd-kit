# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch state and compression for smooth edition descriptors."""

from collections.abc import (
    Callable,
    Iterator,
)

import torch

from deepmd.dpmodel import descriptor as dp
from deepmd.dpmodel.binding import (
    parameter_list,
)
from deepmd.dpmodel.descriptor.base_descriptor import (
    CompressionSettings,
)
from deepmd.dpmodel.descriptor.se import (
    prepare_embedding_tables,
)
from deepmd.dpmodel.descriptor.se_angular import (
    angular_matrix,
)
from deepmd.execution.descriptors.base_descriptor import (
    EnvironmentDescriptor,
)
from deepmd.execution.kernels.tabulation import (
    tabulate_points,
)
from deepmd.execution.neighbor.exclusions import (
    PairExclusions,
)

# Slot dot products can overflow FP16 before the pair sum is normalized.
angular_matrix = torch.autocast("cuda", enabled=False)(
    torch.autocast("cpu", enabled=False)(angular_matrix)
)


class TabulatedSE(EnvironmentDescriptor):
    """Evaluate SE embeddings using frozen tables on graph edges or edge pairs."""

    _tabulate_points = staticmethod(tabulate_points)
    _angular = False

    def validate_compression(self) -> None:
        """Check that the model still holds uncompressed embeddings."""
        if self.compress:
            raise ValueError("Compression is already enabled.")

    def tabulated_functions(self) -> Iterator[dict]:
        """Identify stripped type gates and nonempty scalar spline networks."""
        if getattr(self, "type_embd_data", None) is not None:
            yield {"buffer": "type_embd_data", "function": "type_embedding"}
        for index, bounds in enumerate(getattr(self, "compress_info", ())):
            if not self.compress_data[index].numel():
                continue
            lower, upper, end, fine, coarse = bounds[:5].tolist()
            yield {
                "buffer": f"compress_data.{index}",
                "function": "angular_embedding"
                if self._angular
                else "radial_embedding",
                "grid": {
                    "start": -end if self._angular else lower,
                    "end": end,
                    "fine_bounds": [lower, upper],
                    "fine_stride": fine,
                    "coarse_stride": coarse,
                },
            }

    def _bind_splines(self, data: list, info: list) -> None:
        """Keep coefficients with the model and grid metadata on the host."""
        self.compress_data = parameter_list(self, data, trainable=False).train(
            self.training
        )
        bounds = (torch.as_tensor(row, device="cpu") for row in info)
        self.compress_info = parameter_list(self, bounds, trainable=False).train(
            self.training
        )


class SECommon(TabulatedSE):
    """Type-indexed embeddings and statistics shared by SE-A, SE-R and SE-T."""

    _pair_exclusions_cls = PairExclusions

    @torch.no_grad()
    def _prepare_compression(self, settings: CompressionSettings) -> Callable[[], None]:
        """Tabulate the species networks in checkpoint order."""
        return prepare_embedding_tables(self, self, settings, angular=self._angular)


class DescrptSeA(SECommon, dp.DescrptSeA):
    """SE-A projection with species-resolved tabulated embeddings."""


class DescrptSeR(SECommon, dp.DescrptSeR):
    """Smooth radial descriptor with type-indexed embeddings."""


class DescrptSeT(SECommon, dp.DescrptSeT):
    """Tabulate three-body embeddings over angular dot products."""

    _angular = True
    _angular_matrix = staticmethod(angular_matrix)
