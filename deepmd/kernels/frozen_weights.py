# SPDX-License-Identifier: LGPL-3.0-or-later
"""Coefficient tables for frozen inference kernels."""

from __future__ import (
    annotations,
)

import torch

from deepmd.dpmodel.atomic_model.inner_potential import (
    InnerPotential,
)

__all__ = ["coefficient_planes", "pack_pair_table"]


def coefficient_planes(exact: torch.Tensor) -> torch.Tensor:
    """Stack FP32 values and their FP32 rounding residuals along a leading axis.

    Parameters
    ----------
    exact : torch.Tensor
        FP64 coefficients of arbitrary shape.
    """
    values = exact.float()
    return torch.stack((values, (exact - values).float()))


def pack_pair_table(potential: InnerPotential | None) -> torch.Tensor:
    """Pack analytical pair coefficients into two FP32 planes on the CPU.

    The model table can already be rounded to the compute precision. Rebuilding
    it from the potential parameters in FP64 preserves the rounding residuals.

    Returns
    -------
    torch.Tensor
        Values and residuals with shape (2, (T + 1) ** 2, 16) for T atom types,
        including the padding type in each index. A missing potential yields
        an empty vector.
    """
    if potential is None:
        return torch.empty(0, dtype=torch.float32, device="cpu")
    table = InnerPotential(
        potential.type_map,
        mode=potential.mode,
        truncation=potential.truncation,
        precision="float64",
    ).pair_table
    return coefficient_planes(torch.from_numpy(table))
