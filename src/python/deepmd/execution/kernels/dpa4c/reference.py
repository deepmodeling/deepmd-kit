# SPDX-License-Identifier: LGPL-3.0-or-later
"""Decode compressed operator arguments and adapt derivatives to native layouts."""

from __future__ import (
    annotations,
)

from dataclasses import (
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.descriptor.dpa4c.compression.features import (
    CompressedGrams,
    CompressedInputs,
)
from deepmd.dpmodel.descriptor.dpa4c.compression.tables import (
    CompressionLayout,
)
from deepmd.execution.kernels.dpa4c.tables import (
    SCALAR_COUNT,
    TABLE_COUNT,
    OperatorTables,
    check_split_tensors,
    state_width,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )


def pullback_operand(tensor: torch.Tensor) -> torch.Tensor:
    """Detach a reference input, copying inference tensors so autograd can save them."""
    return tensor.clone() if tensor.is_inference() else tensor.detach()


def from_graph(
    edge_vec: torch.Tensor,
    edge_index: torch.Tensor,
    edge_mask: torch.Tensor,
    destination_order: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    *tail: Any,
    blocks_record: torch.Tensor | None = None,
) -> ReferenceInputs:
    """Decode the generic operator arguments for reference evaluation."""
    first_scalar = TABLE_COUNT + 1
    end = first_scalar + SCALAR_COUNT
    check_split_tensors(*tail[end:])
    return ReferenceInputs.from_tables(
        edge_vec,
        edge_index,
        edge_mask,
        atype,
        *tail[:TABLE_COUNT],
        *tail[first_scalar:end],
        blocks_record=blocks_record,
    )


class ReferenceInputs(CompressedInputs):
    """Physical inputs decoded from a generic or compact operator call."""

    tables: OperatorTables

    @classmethod
    def from_tables(
        cls,
        edge_vec: torch.Tensor,
        edge_index: torch.Tensor,
        edge_mask: torch.Tensor,
        atype: torch.Tensor,
        *tail: Any,
        blocks_record: torch.Tensor | None = None,
        exchange: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> ReferenceInputs:
        """Extract the reference tables and scalars in native descriptor order."""
        tables = OperatorTables(*tail[:TABLE_COUNT])
        lmax, *geometry = tail[TABLE_COUNT:]
        profile = tables.profile(lmax)

        return cls(
            edge_vec,
            edge_index,
            edge_mask,
            atype,
            tables,
            tables.spin,
            CompressionLayout.from_profile(profile),
            CompressedGrams(profile, edge_vec.device),
            *geometry,
            blocks_record,
            exchange,
        )

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the descriptor and a zero state matching the native saved-state shape.

        The reference backward recomputes the descriptor from its inputs.
        """
        value = self.descriptor()
        return value, value.new_zeros(
            (value.shape[0], state_width(self.layout.profile))
        )

    @torch.inference_mode(False)
    def cotangents(
        self,
        descriptor_gradient: torch.Tensor,
        pair_table: torch.Tensor | None = None,
        pair_seed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiate the descriptor and optional seeded analytical pair energy.

        A destination scan emits the on-site spin gradient per node and the
        neighbor part per edge. Treating the source moments of individual
        edges as independent leaves reproduces this split. The caller reduces
        the edge gradients onto their source nodes.
        """
        has_spin = self.layout.profile.has_spin
        value = pullback_operand(self.edge_vec).requires_grad_(True)
        tables = OperatorTables(*map(pullback_operand, self.tables))
        moment = tables.spin.requires_grad_(has_spin)
        edge_moment = (
            moment.detach()[self.edge_index[0].to(torch.long)].requires_grad_(True)
            if has_spin
            else None
        )
        pair_energy = value.new_empty((0,), dtype=torch.float64)
        with torch.enable_grad():
            inputs = replace(
                self,
                edge_vec=value,
                edge_index=pullback_operand(self.edge_index),
                edge_mask=pullback_operand(self.edge_mask),
                atype=pullback_operand(self.atype),
                tables=tables,
                spin=moment,
                blocks_record=pullback_operand(self.blocks_record)
                if self.blocks_record is not None
                else None,
            )
            descriptor = inputs.descriptor(edge_moment)
            seed = pullback_operand(descriptor_gradient).to(descriptor.dtype)
            objective = (descriptor * seed).sum()
            if pair_table is not None and pair_table.numel():
                assert pair_seed is not None
                from deepmd.dpmodel.composition.terms.inner_potential import (
                    atomic_pair_energies,
                )

                pair_energy = atomic_pair_energies(
                    value,
                    inputs.edge_index,
                    inputs.atype,
                    inputs.edge_mask,
                    pullback_operand(pair_table),
                    inputs.atype.shape[0],
                )
                objective = (
                    objective
                    + (
                        pair_energy[:, 0] * pullback_operand(pair_seed).reshape(-1)
                    ).sum()
                )
            gradients = torch.autograd.grad(
                objective,
                (value, moment, edge_moment) if has_spin else (value,),
                materialize_grads=True,
            )
        return (
            gradients[0],
            gradients[1] if has_spin else value.new_empty((0,), dtype=torch.float32),
            gradients[2] if has_spin else value.new_empty((0,), dtype=torch.float32),
            pair_energy.detach(),
        )
