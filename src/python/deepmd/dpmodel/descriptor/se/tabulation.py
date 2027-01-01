# SPDX-License-Identifier: LGPL-3.0-or-later
"""Spline tables and stripped type gates for SE and attention descriptors."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.dpmodel.compression.records import (
    load_splines,
)
from deepmd.dpmodel.compression.tables import (
    build_tables,
)
from deepmd.dpmodel.descriptor.representation.backbone import (
    BaseDescriptor,
    CompressionSettings,
    SelectableDescriptor,
)
from deepmd.dpmodel.nn.state.module import (
    parameter_list,
    set_buffer,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from deepmd.dpmodel.descriptor.se.embedding import (
        SpeciesSE,
        TypeEmbeddingBlock,
    )


class TabulatedSE:
    """Evaluate SE embeddings using frozen tables on graph edges or edge pairs."""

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


class AttentionDescriptor(TabulatedSE, SelectableDescriptor):
    """Bind the type table and optional radial splines of a stripped embedding."""

    _check_compression_exclusions = False

    def validate_compression(self) -> None:
        """Check the tabulation prerequisites without binding weights."""
        super().validate_compression()
        block = self._compression_block()
        block.validate_compression(check_exclusions=self._check_compression_exclusions)

    @torch.no_grad()
    def _prepare_compression(self, settings: CompressionSettings) -> Callable[[], None]:
        """Precompute type gates and tabulate radial embeddings without attention."""
        block = self._compression_block()
        return prepare_embedding_tables(
            self, block, settings, tabulate=block.tabulates_radial_embedding()
        )


def prepare_embedding_tables(
    descriptor: BaseDescriptor,
    block: SpeciesSE | TypeEmbeddingBlock,
    settings: CompressionSettings,
    *,
    angular: bool = False,
    tabulate: bool = True,
) -> Callable[[], None]:
    """Prepare splines and optional stripped type gates on the weight device."""
    from deepmd.dpmodel.descriptor.se.embedding import (
        TypeEmbeddingBlock,
    )

    tables = build_tables(block, *settings, angular=angular) if tabulate else None
    gates = None
    if isinstance(block, TypeEmbeddingBlock):
        gates = block.strip_type_table(descriptor.type_embedding())

    def bind() -> None:
        if tables is not None:
            data, info = tables
            load_splines(descriptor, {"compress_data": data, "compress_info": info})
        if gates is not None:
            set_buffer(descriptor, "type_embd_data", gates)
            if not angular:
                descriptor.geo_compress = tabulate
        descriptor.compress = True

    return bind
