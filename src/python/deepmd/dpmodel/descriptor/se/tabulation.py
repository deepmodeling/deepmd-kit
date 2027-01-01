# SPDX-License-Identifier: LGPL-3.0-or-later
"""Spline tables and stripped type gates for SE and attention descriptors."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.dpmodel.compression.tables import (
    build_tables,
)
from deepmd.dpmodel.descriptor.representation.backbone import (
    CompressionSettings,
    SelectableDescriptor,
)
from deepmd.dpmodel.nn.state.module import (
    BufferList,
    buffer_list,
    set_buffer,
)
from deepmd.tensors.array_api import (
    Array,
    to_numpy_array,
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

    def _bind_tables(
        self, tables: tuple[list[Array], list[Array]] | None, gates: Array | None
    ) -> None:
        """Bind ordered coefficients with the weights and initialize grids on CPU."""
        if tables is not None:
            data, info = tables
            self.compress_data = buffer_list(self, data).train(self.training)
            # A portable record can borrow the original module's host arrays.
            bounds = (torch.asarray(row, device="cpu", copy=True) for row in info)
            self.compress_info = BufferList(bounds).train(self.training)
        if gates is not None:
            set_buffer(self, "type_embd_data", gates)
        self.compress = True

    def _serialize_compression(self) -> dict:
        """Write the portable tables, including vacant network slots."""
        variables = {}
        if hasattr(self, "compress_data"):
            variables["compress_data"] = [to_numpy_array(t) for t in self.compress_data]
            variables["compress_info"] = [to_numpy_array(t) for t in self.compress_info]
        if getattr(self, "type_embd_data", None) is not None:
            variables["type_embd_data"] = to_numpy_array(self.type_embd_data)
        return {"@variables": variables}

    def _restore_compression(self, record: dict) -> None:
        """Restore the SE splines and optional angular type gates."""
        variables = record["@variables"]
        tables = variables["compress_data"], variables["compress_info"]
        self._bind_tables(tables, variables.get("type_embd_data"))


class AttentionDescriptor(TabulatedSE, SelectableDescriptor):
    """Bind the type table and optional radial splines of a stripped embedding."""

    _check_compression_exclusions = False

    @property
    def geo_compress(self) -> bool:
        """Return whether the stripped embedding also has radial tables."""
        return hasattr(self, "compress_data")

    def _serialize_compression(self) -> dict:
        record = super()._serialize_compression()
        record["geo_compress"] = self.geo_compress
        return record

    def _restore_compression(self, record: dict) -> None:
        """Restore the required type gates and optional radial splines."""
        variables = record["@variables"]
        tables = None
        if record.get("geo_compress", False):
            tables = variables["compress_data"], variables["compress_info"]
        self._bind_tables(tables, variables["type_embd_data"])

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
    descriptor: TabulatedSE,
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
        descriptor._bind_tables(tables, gates)

    return bind
