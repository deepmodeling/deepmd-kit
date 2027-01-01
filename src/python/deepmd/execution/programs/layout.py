# SPDX-License-Identifier: LGPL-3.0-or-later
"""Positional tensor contracts for graph programs."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    NamedTuple,
    Self,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    import torch

    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )
    from deepmd.execution.neighbor.canonical_graph import (
        CanonicalGraph,
    )


_PREFIX = ("atype", "n_node", "n_local")
_CSR = ("destination_order", "destination_row_ptr", "source_order", "source_row_ptr")
_GEOMETRY = (*_PREFIX, "edge_index", "edge_vec", "edge_mask", *_CSR)
_CONDITIONS = ("fparam", "aparam", "charge_spin")
SELECTION_FIELDS = ("centers", "displacements", "sources")


class CanonicalInputs(NamedTuple):
    """Compact graph inputs in program order.

    Source indices retain their integer dtype until deployment. Optional
    inputs occupy no slot when absent. Long-range evaluation and
    halo exchange share one communicator even when both are active.
    """

    atype: torch.Tensor
    n_node: torch.Tensor
    n_local: torch.Tensor
    source: torch.Tensor
    edge_vec: torch.Tensor
    destination_row_ptr: torch.Tensor
    source_row_ptr: torch.Tensor
    source_order: torch.Tensor
    spin: torch.Tensor | None = None
    charge_spin: torch.Tensor | None = None
    coord: torch.Tensor | None = None
    communicator: torch.Tensor | None = None
    box: torch.Tensor | None = None
    halo_send: torch.Tensor | None = None
    halo_swaps: torch.Tensor | None = None
    n_global: torch.Tensor | None = None

    @classmethod
    def from_graph(
        cls,
        graph: CanonicalGraph | NeighborGraph,
        *,
        atype: torch.Tensor,
        **conditions: torch.Tensor | None,
    ) -> Self:
        """Bind a compact graph or a destination-major trace sample."""
        from deepmd.execution.neighbor.canonical_graph import (
            CanonicalGraph,
            canonical_index_dtype,
        )

        conditions.setdefault("n_global", graph.n_global)
        if isinstance(graph, CanonicalGraph):
            source = graph.source
        else:
            if (
                graph.n_local is None
                or graph.destination_row_ptr is None
                or graph.source_row_ptr is None
                or graph.source_order is None
            ):
                raise ValueError(
                    "A compact graph sample requires n_local and both CSR views."
                )
            if not graph.destination_sorted:
                raise ValueError(
                    "A compact graph sample requires destination-major edges."
                )
            source = graph.edge_index[0].to(canonical_index_dtype(atype.numel()))
        return cls(
            atype=atype,
            n_node=graph.n_node,
            n_local=graph.n_local,
            source=source,
            edge_vec=graph.edge_vec,
            destination_row_ptr=graph.destination_row_ptr,
            source_row_ptr=graph.source_row_ptr,
            source_order=graph.source_order,
            **conditions,
        )

    def graph(self) -> CanonicalGraph:
        """View the physical graph without packing or decoding its indices."""
        from deepmd.execution.neighbor.canonical_graph import (
            CanonicalGraph,
        )

        return CanonicalGraph(
            self.n_node,
            self.n_local,
            self.source,
            self.edge_vec,
            self.destination_row_ptr,
            self.source_row_ptr,
            self.source_order,
            self.n_global,
        )

    def deployment_slots(self) -> Self:
        """Expose a dynamic word width only at the exported program boundary."""
        import torch

        from deepmd.execution.neighbor.canonical_graph import (
            canonical_index_bytes,
        )

        if self.source.dtype == torch.uint8:
            return self
        return self._replace(source=canonical_index_bytes(self.source.contiguous()))

    def named_tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield the active inputs and their names for export."""
        for name, value in zip(self._fields, self.deployment_slots(), strict=True):
            if value is not None:
                yield name, value

    def tensor_args(self) -> tuple[torch.Tensor, ...]:
        """Bind the positional arguments of a deployed program."""
        return tuple(value for value in self.deployment_slots() if value is not None)


def graph_fields(
    *, magnetic: bool, ranked: bool = False, molecular: bool = False
) -> tuple[str, ...]:
    """Name the slots of an ordinary graph, including absent optional tensors."""
    names = _GEOMETRY
    if magnetic:
        names += ("spin",)
    names += _CONDITIONS
    if ranked:
        names += SELECTION_FIELDS
    if molecular:
        names += ("coord", "token_mask")
    return names
