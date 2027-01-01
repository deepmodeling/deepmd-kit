# SPDX-License-Identifier: LGPL-3.0-or-later
"""Ordered operands and shape decoding for the compressed DPA4C operators."""

from typing import (
    Any,
    NamedTuple,
)

import torch

from deepmd.dpmodel.descriptor.dpa4c.compression.profile import (
    DescriptorProfile,
    descriptor_profile,
)


def operator_profile(
    channels: int, lmax: int, has_spin: bool, *, output_width: int
) -> DescriptorProfile:
    """Decode the spin symmetry encoded by the native calibration width."""
    profile = descriptor_profile(channels, lmax, has_spin)
    if has_spin and output_width != profile.output_width:
        return descriptor_profile(channels, lmax, True, "exchange")
    return profile


def state_width(profile: DescriptorProfile) -> int:
    """Return the 32-byte aligned stride of the moments and both normalizers."""
    return (profile.moment_width + 2 + 7) // 8 * 8


class OperatorTables(NamedTuple):
    """Tensor fields in the order shared by all compressed operator schemas.

    The magnetic moment is supplied at evaluation time. All other fields
    belong to the immutable snapshot, including empty optional tables.
    """

    compress_data: torch.Tensor
    compress_basis_table: torch.Tensor
    compress_basis_matrix: torch.Tensor
    compress_pair_film: torch.Tensor
    compress_pair_mixing: torch.Tensor
    compress_type_embedding: torch.Tensor
    compress_readout_matrices: torch.Tensor
    compress_coupling_meta: torch.Tensor
    compress_coupling_entry: torch.Tensor
    compress_coupling_value: torch.Tensor
    compress_output_mean: torch.Tensor
    compress_output_inv_std: torch.Tensor
    spin: torch.Tensor
    compress_spin_pair: torch.Tensor
    compress_spin_type: torch.Tensor
    compress_contact_edges: torch.Tensor

    def profile(self, lmax: int) -> DescriptorProfile:
        """Recover the compiled profile from table dimensions without device reads."""
        return operator_profile(
            int(self.compress_type_embedding.shape[1]),
            int(lmax),
            self.spin.ndim == 2,
            output_width=self.compress_output_inv_std.numel(),
        )


def compressed_operator_arguments(
    descriptor: Any,
    spin: torch.Tensor | None = None,
) -> OperatorTables:
    """Pack the frozen tables and optional per-node magnetic moments of shape (N, 3)."""
    return OperatorTables(
        compress_data=descriptor.compress_data,
        compress_basis_table=descriptor.compress_basis_table,
        compress_basis_matrix=descriptor.compress_basis_matrix,
        compress_pair_film=descriptor.compress_pair_film,
        compress_pair_mixing=descriptor.compress_pair_mixing,
        compress_type_embedding=descriptor.compress_type_embedding,
        compress_readout_matrices=descriptor.compress_readout_matrices,
        compress_coupling_meta=descriptor.compress_coupling_meta,
        compress_coupling_entry=descriptor.compress_coupling_entry,
        compress_coupling_value=descriptor.compress_coupling_value,
        compress_output_mean=descriptor.compress_output_mean,
        compress_output_inv_std=descriptor.compress_output_inv_std,
        spin=(
            descriptor.compress_spin_type.new_empty(0)
            if spin is None
            else spin.to(torch.float32).contiguous()
        ),
        compress_spin_pair=descriptor.compress_spin_pair,
        compress_spin_type=descriptor.compress_spin_type,
        compress_contact_edges=descriptor.compress_contact_edges,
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
