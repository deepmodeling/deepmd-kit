# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tensor slots and output shapes shared by compressed DPA4C operators."""

import torch

from .tables import (
    OperatorTables,
)

# Both schemas carry the same sixteen table arguments and seven scalars
# (lmax followed by the geometry scalars). Only the generic graph inserts
# a destination-order flag between the two groups.
TABLE_COUNT = len(OperatorTables._fields)
SCALAR_COUNT = 7
SPIN_ARGUMENT_SLOT = OperatorTables._fields.index("spin")


def check_split_tensors(split_tensors: list[torch.Tensor] | None = None) -> None:
    """Validate the optional trailing tensors shared by compressed DPA4C operators."""
    if split_tensors:
        raise RuntimeError("DPA4C operators do not support non-empty split_tensors")


def descriptor_shapes(
    edge_vec: torch.Tensor,
    atype: torch.Tensor,
    tables: tuple[torch.Tensor, ...],
    lmax: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Infer the descriptor and saved state for both graph layouts."""
    profile = OperatorTables(*tables).profile(lmax)
    nodes = atype.shape[0]
    return (
        edge_vec.new_empty(nodes, profile.output_width, dtype=torch.float32),
        edge_vec.new_empty(nodes, profile.state_width, dtype=torch.float32),
    )


def backward_shapes(
    edge_vec: torch.Tensor,
    spin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the three backward outputs of a descriptor call, unpopulated.

    Each absent output is allocated separately, because the schema declares
    three unannotated results and two of them may not share storage.
    """
    if spin.ndim != 2:
        return (
            edge_vec.new_empty(edge_vec.shape),
            edge_vec.new_empty((0,), dtype=torch.float32),
            edge_vec.new_empty((0,), dtype=torch.float32),
        )
    return (
        edge_vec.new_empty(edge_vec.shape),
        spin.new_empty((spin.shape[0], 3)),
        spin.new_empty(edge_vec.shape),
    )
