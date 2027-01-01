# SPDX-License-Identifier: LGPL-3.0-or-later
"""Short-range, long-range and composed readouts on compressed DPA4C features."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.descriptor.dpa4c.compression.profile import (
    supports_compression_profile,
)
from deepmd.execution.kernels.dpa4c import compact_ops  # noqa: F401
from deepmd.execution.kernels.dpa4c.reference import (
    pullback_operand,
)
from deepmd.execution.kernels.dpa4c.tables import (
    compressed_operator_arguments,
)
from deepmd.execution.kernels.matching.registration import (
    native_atom_types,
)

if TYPE_CHECKING:
    from deepmd.execution.exchange.local import (
        BorderPlan,
    )
    from deepmd.execution.geometry.compact import (
        CanonicalGraph,
    )
    from deepmd.execution.kernels.readout.fitting import (
        FittingArguments,
    )


def _projection(fitting: Any) -> FittingArguments:
    """Use the frozen projection or read the current module parameters."""
    from deepmd.execution.kernels.readout.fitting import (
        FittingArguments,
        fitting_operator_arguments,
    )

    if isinstance(fitting, FittingArguments):
        return fitting
    return fitting_operator_arguments(fitting, gated=False)


def _fused_arguments(
    descriptor: Any,
    fitting: Any,
    graph: CanonicalGraph,
    atype: torch.Tensor,
    atom_bias: torch.Tensor,
    spin: torch.Tensor | None = None,
) -> tuple:
    """Pack the common graph, descriptor and energy head of both fused operators."""
    from deepmd.execution.kernels.readout.fitting import (
        node_tile,
    )

    network = _projection(fitting)
    return (
        graph.edge_vec,
        graph.source,
        graph.destination_row_ptr,
        graph.source_row_ptr,
        graph.source_order,
        graph.n_node,
        graph.n_local,
        native_atom_types(atype),
        *compressed_operator_arguments(descriptor, spin),
        int(descriptor.lmax),
        *descriptor._compression_scalars,
        *network.canonical_head(atom_bias),
        node_tile(),
    )


def _attention_arguments(
    descriptor: Any, border: BorderPlan | None
) -> tuple[torch.Tensor | None, list[float] | None]:
    """Supply the packed attention blocks and their cutoffs for a compact graph."""
    if descriptor.attentions:
        return descriptor.compress_blocks, [float(r) for r in descriptor.block_rcut[1:]]
    if border is not None:
        raise ValueError("A border plan requires n_blocks > 1.")
    return None, None


def _operator_routes(routes: list[int] | None) -> list[int] | None:
    """Use None for the default route.

    AOTInductor can deserialize an empty integer list as None, so both
    representations select the same operator defaults.
    """
    return list(routes) if routes else None


def dpa4c_canonical_compress_energy_force(
    descriptor: Any,
    fitting: Any,
    graph: CanonicalGraph,
    atype: torch.Tensor,
    atom_bias: torch.Tensor,
    spin: torch.Tensor | None = None,
    pair_table: torch.Tensor | None = None,
    fitting_routes: list[int] | None = None,
    border: BorderPlan | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Evaluate compressed DPA4C from a compact canonical edge stream.

    The compact ABI carries only source indices and CSR row pointers, so the
    descriptor operator addresses edges by position and omits every mask,
    padding-type, and table-tail check that the cutoff-compacted graph already
    guarantees. The backward reuses the forward state in place and assembles
    the force and the virial itself, so the source CSR is read only for the
    per-atom virial: a graph that carries placeholders in its place yields a
    zero per-atom virial. The operator also derives the ownership mask, masks
    the node energies and forms the frame totals, so that nothing around it
    runs on the node axis.

    A periodic image with identical endpoint indices contributes to energy,
    virial and magnetic forces. Its two position derivatives cancel before
    fixed-point accumulation.

    A contribution with magnitude at least 2^30 or a fixed-point total
    outside [-2^31, 2^31) marks the node energy as NaN. These bounds apply
    in eV/Å to spatial forces and in eV/μB to edge magnetic forces before
    adding the on-site term. A nonfinite frame energy or virial sets all
    forces in that frame to NaN, including magnetic forces.

    Local images follow their owned nodes. Before each subsequent
    message-passing block, the operator refreshes halo features through
    ``border``. It evaluates the owned nodes and accumulates forces on both
    endpoints of their edges. The caller returns halo forces to their owners.

    Parameters
    ----------
    descriptor
        Compressed DPA4C descriptor.
    fitting
        Eligible energy fitting network.
    graph
        Canonical graph whose ``source`` has shape ``(E,)`` in ``uint32`` or
        ``int64``, or shape ``(E, W)`` in ``uint8`` for the exported bytes of
        those words, and whose ``destination_row_ptr`` has shape ``(N + 1,)``
        in ``int64``. Its source CSR is either complete or a two-entry
        placeholder.
    atype
        Flat node atom types with shape ``(N,)``; a negative type marks a
        virtual node, which contributes no energy.
    atom_bias
        Combined atomic energy bias with shape ``(ntypes,)`` in eV.
    spin
        Per-node magnetic moments with shape ``(N, 3)`` for a spin-conditioned
        descriptor, or ``None``.
    pair_table
        Series constants of an analytical pair potential with shape
        ``((T + 1) ** 2, 16)``, or ``None``. The fused operator adds its energy
        to the node energies and its slope to the edge gradient.
    fitting_routes
        Fitting-route table of the CUDA operator, which sets only its speed
        (``tools.kernels.fitting_routes``). An empty
        table or ``None`` selects the default routes.
    border
        Border plan of the node set for a descriptor of several blocks, whose
        owned nodes are the leading ``n_local`` nodes of its single frame, or
        ``None`` for a node set without halo nodes. A descriptor of one block
        takes none.

    Returns
    -------
    energy
        Per-frame energy with shape ``(F, 1)`` in eV, fp64.
    atom_energy
        Per-node energy with shape ``(N, 1)`` in eV, fp64, zero for every node
        outside the ownership mask whose forces lie in range.
    force
        Per-node force with shape ``(N, 3)`` in eV/Å, fp64.
    virial
        Per-frame virial with shape ``(F, 3, 3)`` in eV, fp64.
    atom_virial
        Per-node virial with shape ``(N, 3, 3)`` in eV, fp32, attributed to
        source nodes; zero when the graph carries no source CSR.
    force_mag
        Per-node magnetic force with shape ``(N, 3)`` in fp64 for a
        spin-conditioned descriptor, or an empty tensor. Both the on-site part
        and the neighbour part close inside the fused operator.
    mask
        Ownership mask with shape ``(N,)``, int32: one for a real node among
        the leading ``n_local`` nodes of its frame.

    Raises
    ------
    ValueError
        If the descriptor lies outside the configurations the compiled
        operator specializes on, or the fused fitting operator cannot
        reproduce the fitting network.
    """
    if not supports_compression_profile(descriptor):
        raise ValueError("model is not eligible for compact canonical DPA4C inference")
    blocks, cutoffs = _attention_arguments(descriptor, border)
    return torch.ops.deepmd.dpa4c_canonical_compress_energy_force(
        *_fused_arguments(descriptor, fitting, graph, atype, atom_bias, spin),
        graph.edge_vec.new_empty(0) if pair_table is None else pair_table,
        _operator_routes(fitting_routes),
        blocks,
        *(
            (None, None, None)
            if border is None
            else (border.send_nodes, border.swaps, border.communicator)
        ),
        cutoffs,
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
    charge_fitting: Any = None,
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
    :func:`dpa4c_canonical_compress_energy_force`,
    so the force assembly reads the source CSR only for the per-atom virial.
    It derives the ownership mask from the frame counts, and the charged
    nodes of the module are the owned real nodes.

    The charge head reads the final descriptor block. Local
    images follow owned nodes. The operator refreshes halo features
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
        :func:`dpa4c_canonical_compress_energy_force`;
        its source CSR is either complete or a two-entry placeholder, which
        declines the per-atom virial.
    atype
        Flat node atom types with shape ``(N,)``; a negative type marks a
        virtual node, which contributes no energy and carries no charge.
    coord
        Node positions with shape ``(N, 3)`` in Å.
    communicator
        A single int64 CPU slot containing zero, or ``None``. Compact
        evaluation requires a complete frame on one domain.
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
    charge_fitting
        Live or frozen projection of the charge network.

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
    from deepmd.execution.kernels.readout.long_range import (
        interaction_arguments,
    )

    blocks, cutoffs = _attention_arguments(descriptor, border)
    charge = _projection(
        long_range.charge_net if charge_fitting is None else charge_fitting
    )
    field = interaction_arguments(
        long_range, coord, box, charge_spin, graph.n_node.shape[0]
    )
    if communicator is None:
        communicator = torch.zeros(1, dtype=torch.int64, device="cpu")
    return torch.ops.deepmd.dpa4c_canonical_compress_long_range_energy_force(
        *_fused_arguments(descriptor, fitting, graph, atype, atom_bias),
        *charge.canonical_head(long_range.charge_net.bias_atom_e[:, 0]),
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
        _operator_routes(fitting_routes),
        _operator_routes(charge_fitting_routes),
        blocks,
        *((None, None) if border is None else (border.send_nodes, border.swaps)),
        cutoffs,
        pair_table,
    )


@torch.inference_mode(False)
@torch.no_grad()
def composed_energy_force(
    atomic: Any,
    learned: Any,
    graph: CanonicalGraph,
    atype: torch.Tensor,
    ownership: torch.Tensor,
    atom_bias: torch.Tensor | None,
    do_atomic_virial: bool,
    coord: torch.Tensor | None,
    communicator: torch.Tensor | None,
    box: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Contract the local and optional interaction responses through one backbone.

    The fitting network and charge projection read the same invariant features.
    Their cotangents seed one descriptor pullback. The interaction also supplies
    a direct force and cell response at fixed charges. A fused fitting consumes
    its combined bias and overwrites the descriptor with the local cotangent.
    The tensor fitting applies the model's own calibration and ownership mask.
    """
    from deepmd.execution.kernels.graph.force_virial import (
        canonical_edge_force_virial,
    )
    from deepmd.execution.kernels.graph.frame_sum import (
        frame_scalar_sum,
    )
    from deepmd.execution.kernels.readout.fitting import (
        fitting_energy_and_gradient,
        fitting_operator_arguments,
    )
    from deepmd.execution.kernels.readout.long_range import (
        latent_charge_response,
    )

    # Both readouts differentiate the features locally. Autograd may need
    # to save the node indices and mask even inside a caller's inference scope.
    atype = pullback_operand(native_atom_types(atype))
    ownership = pullback_operand(ownership)
    descriptor, fitting = learned.descriptor, learned.fitting_net
    operator_args = (
        graph.source,
        graph.destination_row_ptr,
        atype,
        *compressed_operator_arguments(descriptor),
        int(descriptor.lmax),
        *descriptor._compression_scalars,
    )
    features, state = torch.ops.deepmd.dpa4c_canonical_compress(
        graph.edge_vec, *operator_args
    )
    interaction = None
    if learned.has_long_range():
        assert coord is not None
        interaction = latent_charge_response(
            learned.long_range,
            features,
            atype,
            ownership,
            graph.n_node,
            coord,
            communicator,
            box,
        )

    if atom_bias is None:
        leaf = features.detach().requires_grad_(True)
        with torch.enable_grad():
            value = fitting.call_graph(leaf, atype)
            if learned is not atomic:
                value = learned.apply_out_stat(value, atype)
            energy = atomic._finalize_atomic_ret(value, ownership, atype)["energy"]
            (gradient,) = torch.autograd.grad(energy.sum(), leaf)
        atom_energy = energy.detach().double()
    else:
        atom_energy, gradient = fitting_energy_and_gradient(
            fitting_operator_arguments(fitting), features, atype, ownership, atom_bias
        )
    if interaction is not None:
        energy_lr, gradient_lr, direct, atom_stress, stress = interaction
        atom_energy = atom_energy + energy_lr
        gradient = gradient + gradient_lr
    edge_gradient, _, _ = torch.ops.deepmd.dpa4c_canonical_compress_backward_inplace(
        gradient.contiguous(),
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
        source=graph.source,
    )
    if interaction is not None:
        force = force + direct
        virial = virial + stress.reshape(-1, 3, 3)
        if do_atomic_virial:
            atom_virial = atom_virial + atom_stress.reshape(-1, 3, 3)
    return (
        frame_scalar_sum(atom_energy, graph.n_node),
        atom_energy,
        force,
        virial,
        atom_virial,
    )
