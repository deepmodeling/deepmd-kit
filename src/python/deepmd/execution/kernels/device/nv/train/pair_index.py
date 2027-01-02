# SPDX-License-Identifier: LGPL-3.0-or-later
"""Directed pair tables indexed by per-frame electronic conditions."""

import torch
from torch import (
    Tensor,
)


def conditioned_pairs(
    frame: Tensor,
    dst: Tensor,
    pair: Tensor,
    charge_spin: Tensor,
    pair_count: int,
    *,
    capture: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Index directed pairs jointly with their destination frame's state.

    Parameters
    ----------
    frame : Tensor
        Frame index of each node.
    dst : Tensor
        Destination node of each edge.
    pair : Tensor
        Directed type-pair index of each edge.
    charge_spin : Tensor
        Integer-valued charge and multiplicity with shape (nframes, 2),
        validated by :mod:`deepmd.atomistic.charge_state` against the half-open
        ranges ``CHARGE_RANGE`` and ``MULTIPLICITY_RANGE``, respectively.
    pair_count : int
        Number of possible directed type pairs, including padding types.
    capture : bool
        Whether CUDA graph capture requires fixed table sizes.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor, Tensor, Tensor]
        Pair and state indices for each table row, row index of each edge,
        state values and state index of each node.
    """
    if not capture:
        return torch.ops.deepmd_train.dedup_keys(frame, dst, pair, charge_spin)

    # The compact table requires a device-to-host count. During capture the
    # smaller of the edge list and the full frame product has a fixed extent.
    nframes = charge_spin.shape[0]
    if pair.numel() <= pair_count * nframes:
        rows = torch.arange(pair.numel(), device=pair.device, dtype=torch.int64)
        return pair, frame[dst], rows, charge_spin, frame

    keys = torch.arange(pair_count, device=pair.device, dtype=torch.int64)
    states = torch.arange(nframes, device=pair.device, dtype=torch.int64)
    rows = frame[dst] * pair_count + pair
    return (
        keys.repeat(nframes),
        states.repeat_interleave(pair_count),
        rows,
        charge_spin,
        frame,
    )
