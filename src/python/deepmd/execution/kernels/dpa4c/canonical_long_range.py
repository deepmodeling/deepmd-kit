# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compact canonical deployment of compressed DPA4C with a long-range module."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from .canonical import (
    attention_arguments,
    fused_arguments,
    operator_routes,
)
from .tables import (
    compressed_operator_arguments,
)

if TYPE_CHECKING:
    from deepmd.execution.geometry.communication import (
        BorderPlan,
    )
    from deepmd.execution.neighbor.canonical_graph import (
        CanonicalGraph,
    )


def dpa4c_canonical_compress_long_range_energy_force(
    descriptor: Any,
    fitting: Any,
    long_range: Any,
    graph: CanonicalGraph,
    atype: torch.Tensor,
    coord: torch.Tensor,
    communicator: torch.Tensor | None,
    box: torch.Tensor | None,
    atom_bias: torch.Tensor,
    fitting_routes: list[int] | None = None,
    charge_fitting_routes: list[int] | None = None,
    border: BorderPlan | None = None,
    pair_table: torch.Tensor | None = None,
    charge_spin: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Evaluate compressed DPA4C and its long-range module in one operator.

    The operator evaluates the descriptor of every node, the charges of the
    module from it, the energy fitting, the long range of the charges and one
    descriptor backward from the cotangents of both networks, and assembles
    the forces in fixed point like
    :func:`~deepmd.execution.kernels.dpa4c.canonical.dpa4c_canonical_compress_energy_force`,
    so the force assembly reads the source CSR only for the per-atom virial.
    It derives the ownership mask from the frame counts, and the charged
    nodes of the module are the owned real nodes.

    The charge head reads the final descriptor block. In each domain,
    halo nodes follow owned nodes. The operator refreshes halo features
    through ``border`` and evaluates only the owned nodes.

    Parameters
    ----------
    descriptor
        Compressed DPA4C descriptor without a spin condition.
    fitting
        Eligible energy fitting network.
    long_range
        Long-range module selected for the fused projection.
    graph
        Canonical graph as for
        :func:`~deepmd.execution.kernels.dpa4c.canonical.dpa4c_canonical_compress_energy_force`;
        its source CSR is either complete or a two-entry placeholder, which
        declines the per-atom virial.
    atype
        Flat node atom types with shape ``(N,)``; a negative type marks a
        virtual node, which contributes no energy and carries no charge.
    coord
        Node positions with shape ``(N, 3)`` in Å.
    communicator
        The address of the MPI_Comm handle of a frame decomposed into
        domains, as an int64 CPU tensor of one element, or zero or ``None``
        for a single domain.
    box
        The cells of the frames with shape ``(nf, 9)``, float64 on the CPU, a
        zero row marking a complete non-periodic frame, or ``None`` when no
        frame is periodic.
    atom_bias
        Combined atomic energy bias with shape ``(ntypes,)`` in eV.
    fitting_routes
        Fitting-route table of the energy fitting, as for the fused operator
        without a long-range module.
    charge_fitting_routes
        Fitting-route table of the charge network. ``None`` or an empty table
        leaves the routes of its network to the rules of the operator, for
        either table.
    border
        Border plan of the node set for a descriptor of several blocks, whose
        communicator is ``communicator``, or ``None`` for a node set without
        halo nodes.
    pair_table
        Series constants of the analytical pair potential of a bridged
        model with shape ``((T + 1) ** 2, 16)``, or ``None``. The operator
        adds its energy to the node energies and its slope to the edge
        gradient in the same edge scan as the descriptor backward.
    charge_spin
        Optional charge and multiplicity for each frame, with shape (F, 2).
        An unfolded charge constraint reads the first column. The descriptor
        uses the state stored in its tables.

    Returns
    -------
    energy
        Per-frame energy with shape ``(F, 1)`` in eV, fp64.
    atom_energy
        Per-node energy with shape ``(N, 1)`` in eV, fp64.
    force
        Per-node force with shape ``(N, 3)`` in eV/Å, fp64.
    virial
        Per-frame virial with shape ``(F, 3, 3)`` in eV, fp64.
    atom_virial
        Per-node virial with shape ``(N, 3, 3)`` in eV, fp32; zero when the
        graph carries no source CSR.
    mask
        Ownership mask with shape ``(N,)``, int32.
    """
    from deepmd.execution.kernels.long_range import (
        interaction_arguments,
    )

    blocks, cutoffs = attention_arguments(descriptor, border)
    field = interaction_arguments(
        long_range, coord, box, charge_spin, graph.n_node.shape[0]
    )
    if communicator is None:
        communicator = torch.zeros(1, dtype=torch.int64, device="cpu")
    return torch.ops.deepmd.dpa4c_canonical_compress_long_range_energy_force(
        *fused_arguments(descriptor, fitting, graph, atype, atom_bias),
        *long_range.canonical_head(),
        field.coord,
        field.total_charge,
        field.box,
        field.coefficient,
        communicator,
        field.kernel,
        field.channel,
        field.prefactor,
        field.order,
        field.spacing,
        operator_routes(fitting_routes),
        operator_routes(charge_fitting_routes),
        blocks,
        *((None, None) if border is None else (border.send_nodes, border.swaps)),
        cutoffs,
        pair_table,
    )


def dpa4c_canonical_long_range_energy_force(
    descriptor: Any,
    fitting: Any,
    long_range: Any,
    graph: CanonicalGraph,
    atype: torch.Tensor,
    coord: torch.Tensor,
    communicator: torch.Tensor | None,
    box: torch.Tensor | None,
    ownership: torch.Tensor,
    atom_bias: torch.Tensor,
    do_atomic_virial: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate compressed DPA4C and its long-range module from a compact graph.

    The descriptor operator runs once, and its output feeds both the fused
    energy fitting and the charge network of the long-range module. The
    derivative of the energy with respect to the descriptor collects the
    fitting term and the response of the charges, so a single descriptor
    backward yields the edge gradient of both; the long-range force at fixed
    charges is added to the assembled force.

    Parameters
    ----------
    descriptor
        Compressed DPA4C descriptor without a spin condition.
    fitting
        Eligible energy fitting network.
    long_range
        Long-range module selected for the explicit projection whose
        charge state, if it reads one, is folded.
    graph
        Canonical graph whose ``source`` has shape ``(E,)`` in ``uint32`` or
        ``int64``, or shape ``(E, W)`` in ``uint8`` for the exported bytes of
        those words, and whose ``destination_row_ptr`` has shape ``(N + 1,)``
        in ``int64``. Its source CSR is complete.
    atype
        Flat node atom types with shape ``(N,)``.
    coord
        Node positions with shape ``(N, 3)`` in Å.
    communicator
        The address of the MPI_Comm handle of a frame decomposed into
        domains, one per rank, as an int64 CPU tensor of one element, or zero
        or ``None`` for a single domain. Across domains the owned nodes of
        every rank make up the frame.
    box
        The cells of the frames with shape ``(nf, 9)``, float64 on the CPU,
        a zero row marking a complete non-periodic frame, or ``None`` when no
        frame is periodic.
    ownership
        Boolean mask selecting energy-contributing nodes with shape ``(N,)``.
    atom_bias
        Combined atomic energy bias with shape ``(ntypes,)`` in eV.
    do_atomic_virial
        Whether to return per-node virials.

    Returns
    -------
    energy
        Per-frame energy with shape ``(F, 1)`` in eV, fp64.
    atom_energy
        Per-node energy with shape ``(N, 1)`` in eV, fp64.
    force
        Per-node force with shape ``(N, 3)`` in eV/Å, fp32.
    virial
        Per-frame virial with shape ``(F, 3, 3)`` in eV, fp32.
    atom_virial
        Per-node virial with shape ``(N, 3, 3)`` in eV, or an empty tensor.
    """
    from deepmd.execution.kernels.fitting.graph import (
        fitting_energy_and_gradient,
        fitting_operator_arguments,
    )
    from deepmd.execution.kernels.graph.edge_force_virial import (
        canonical_edge_force_virial,
        frame_scalar_sum,
    )

    operator_args = (
        graph.source,
        graph.destination_row_ptr,
        atype,
        *compressed_operator_arguments(descriptor),
        int(descriptor.lmax),
        *descriptor._compression_scalars,
    )
    node_descriptor, state = torch.ops.deepmd.dpa4c_canonical_compress(
        graph.edge_vec, *operator_args
    )
    # The charge network reads the descriptor before the fused fitting
    # overwrites it with its own cotangent.
    (
        long_range_energy,
        long_range_gradient,
        long_range_force,
        long_range_atom_virial,
        long_range_virial,
    ) = long_range.energy_force_from_coord(
        node_descriptor, atype, ownership, graph.n_node, coord, communicator, box
    )
    atom_energy, descriptor_gradient = fitting_energy_and_gradient(
        fitting_operator_arguments(fitting),
        node_descriptor,
        atype,
        ownership,
        atom_bias,
    )
    edge_gradient, _, _ = torch.ops.deepmd.dpa4c_canonical_compress_backward_inplace(
        descriptor_gradient + long_range_gradient,
        state,
        graph.edge_vec,
        *operator_args,
    )
    force, atom_virial, virial, _ = canonical_edge_force_virial(
        edge_gradient,
        graph.edge_vec,
        graph.destination_row_ptr,
        graph.source_row_ptr,
        graph.source_order,
        graph.n_node,
        graph.edge_vec.new_empty(0),
        atype.shape[0],
        do_atomic_virial,
    )
    # Nodes outside the ownership carry no charge and hence no long-range
    # energy; the halo nodes of a periodic frame are images, which the
    # reciprocal-space sum holds itself.
    atom_energy = atom_energy + long_range_energy
    energy = frame_scalar_sum(atom_energy, graph.n_node)
    virial = virial + long_range_virial.reshape(-1, 3, 3)
    if do_atomic_virial:
        atom_virial = atom_virial + long_range_atom_virial.reshape(-1, 3, 3)
    return energy, atom_energy, force + long_range_force, virial, atom_virial
