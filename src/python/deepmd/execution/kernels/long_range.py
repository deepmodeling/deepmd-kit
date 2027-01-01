# SPDX-License-Identifier: LGPL-3.0-or-later
"""Direct and periodic latent-charge sums for inference.

The CUDA kernel sums nonperiodic pairs without storing the pair list. The
CPU reference enumerates pairs explicitly. Periodic frames use smooth
particle-mesh Ewald summation. The operator applies the charge constraint
and returns atomic energies, charge derivatives, and forces and virials at
fixed charges. The caller differentiates the charge network to add its
response to atomic displacements.

A CUDA call may couple domains through an MPI communicator. The CPU
reference evaluates a single domain and requires a zero handle.
"""

import math
from typing import (
    Any,
    NamedTuple,
)

import torch

from deepmd.dpmodel.long_range import (
    COULOMB_CONSTANT,
    LatentChargeLongRange,
    LESKernel,
    SOGKernel,
)
from deepmd.dpmodel.neighbor.graph import (
    PME_MESH,
    frame_id_from_n_node,
    node_validity_mask,
    unordered_pair_index,
)
from deepmd.execution.kernels.dispatch import (
    bind_operator,
    operator_available,
)

__all__ = [
    "MAX_CHANNELS",
    "MAX_GAUSSIANS",
    "MAX_ORDER",
    "InteractionArguments",
    "charge_constraint_arguments",
    "interaction_arguments",
    "interaction_parameters",
    "kernel_eligible",
    "kernel_operator_arguments",
    "latent_charge_response",
    "latent_charge_sum",
    "latent_charge_sum_prepared",
    "op_available",
]

#: Charge channels and Gaussians the CUDA kernels are instantiated for.
MAX_CHANNELS = 8
MAX_GAUSSIANS = 32
#: The largest order of the B-splines of the mesh.
MAX_ORDER = 12

_LES = 0
_SOG = 1


def op_available() -> bool:
    """Whether the execution target implements the latent-charge sum."""
    return operator_available("latent_charge_sum")


def kernel_eligible(kernel: Any) -> bool:
    """Whether the operator evaluates this interaction kernel."""
    if isinstance(kernel, LESKernel):
        return True
    return isinstance(kernel, SOGKernel) and kernel.amplitude.numel() <= MAX_GAUSSIANS


class InteractionArguments(NamedTuple):
    """Physical inputs shared by operators coupled to a node readout."""

    coord: torch.Tensor
    box: torch.Tensor | None
    total_charge: torch.Tensor
    coefficient: torch.Tensor
    kernel: int
    channel: int
    order: int
    spacing: float
    prefactor: float


def charge_constraint_arguments(
    module: LatentChargeLongRange,
    frames: int,
    like: torch.Tensor,
    charge_spin: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Pack frame totals in e and the constrained channel for the operator."""
    if like.dtype != torch.float64:
        like = like.new_empty(0, dtype=torch.float64)
    constraint = module.charge_target(frames, like, charge_spin=charge_spin)
    if constraint is None:
        return like.new_zeros(frames), -1
    total, channel = constraint
    return total.contiguous(), channel


def interaction_arguments(
    module: LatentChargeLongRange,
    coord: torch.Tensor,
    box: torch.Tensor | None,
    charge_spin: torch.Tensor | None,
    frames: int,
) -> InteractionArguments:
    """Bind a radial interaction to the live frame and electronic state.

    Supply ``charge_spin`` for an explicit frame constraint. A module with
    a folded constraint reads its own total charge when this input is absent.
    """
    coord = coord.to(torch.float64).contiguous()
    total, channel = charge_constraint_arguments(module, frames, coord, charge_spin)
    kernel, coefficient, spacing, prefactor = interaction_parameters(module)
    return InteractionArguments(
        coord,
        box if module.periodic else None,
        total,
        coefficient.to(coord.device),
        kernel,
        channel,
        module.pme_order,
        spacing,
        prefactor,
    )


def interaction_parameters(
    module: LatentChargeLongRange,
) -> tuple[int, torch.Tensor, float, float]:
    """Bind the radial coefficients and mesh spacing independently of the frames."""
    kernel, coefficient = kernel_operator_arguments(module.kernel)
    spacing = module.topology_params()[PME_MESH]["spacing"] if module.periodic else 1.0
    return kernel, coefficient, spacing, COULOMB_CONSTANT


def kernel_operator_arguments(kernel: Any) -> tuple[int, torch.Tensor]:
    """Convert an interaction kernel into the code and coefficients of the operator.

    Parameters
    ----------
    kernel
        An interaction kernel accepted by :func:`kernel_eligible`.

    Returns
    -------
    tuple[int, torch.Tensor]
        The kernel code and its float64 coefficients: ``alpha`` for the erf
        kernel; the amplitudes ``a_k`` and then the rates ``c_k = log2(e) /
        (2 sigma_k^2)`` of ``a_k 2^(-c_k r^2)`` for the sum of Gaussians.

    Raises
    ------
    ValueError
        If the operator does not evaluate the kernel.
    """
    if not kernel_eligible(kernel):
        raise ValueError(
            f"the long-range operator does not evaluate {type(kernel).__name__}"
        )
    parameter = kernel.log_alpha if isinstance(kernel, LESKernel) else kernel.amplitude
    coefficients = kernel.coefficients(parameter.new_empty(0, dtype=torch.float64))
    if isinstance(kernel, LESKernel):
        return _LES, coefficients["alpha"].reshape(1).detach()
    rate = coefficients["inv_two_width_sq"] * math.log2(math.e)
    return _SOG, torch.cat((coefficients["amplitude"], rate)).detach()


def _kernel_and_slope(
    r_sq: torch.Tensor, coefficient: torch.Tensor, kernel: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate K(r) and K'(r) / r for the direct operator's FP64 reference.

    LES uses the model's contact expansion. SOG consumes the operator's
    base-two rates, including the ln(2) factor in the slope.
    """
    coefficient = coefficient.to(dtype=r_sq.dtype, device=r_sq.device)
    if kernel == _LES:
        value, slope = LESKernel._radial(r_sq, coefficient[0], derivatives=1)
        return value, slope
    amplitude, rate = coefficient.reshape(2, -1)
    weight = torch.exp2(-r_sq[:, None] * rate)
    return weight @ amplitude, weight @ (-2.0 * math.log(2.0) * rate * amplitude)


def _charges_of_frames(
    charge: torch.Tensor,
    node_mask: torch.Tensor,
    n_node_per_frame: torch.Tensor,
    total_charge: torch.Tensor,
    channel: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The charges of the interactions in float64, shifted in the constrained channel.

    Returns the charges with shape ``(N, C)``, the validity of the charged
    nodes and the frame of every node with shape ``(N,)``, and the number of
    charged nodes of every frame, at least one, with shape ``(F,)``.
    """
    n = charge.shape[0]
    frame_count = n_node_per_frame.shape[0]
    # Padding nodes belong to no frame and carry no charge.
    frame = frame_id_from_n_node(n_node_per_frame, n_total=n)
    valid = node_mask & node_validity_mask(n_node_per_frame, n)
    q = torch.where(valid[:, None], charge.to(torch.float64), 0.0)
    count = q.new_zeros(frame_count).index_add(0, frame, valid.double())
    count = torch.clamp(count, min=1.0)
    if channel >= 0:
        total = q.new_zeros(frame_count).index_add(0, frame, q[:, channel])
        shift = (total - total_charge.to(torch.float64)) / count
        q = q.clone()
        q[:, channel] = q[:, channel] - shift[frame] * valid
    return q, valid, frame, count


def _direct_reference(
    coord: torch.Tensor,
    q: torch.Tensor,
    valid: torch.Tensor,
    n_node_per_frame: torch.Tensor,
    coefficient: torch.Tensor,
    kernel: int,
    prefactor: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Potential, force and atomic virial over the explicit pairs of every frame."""
    n = coord.shape[0]
    pairs = unordered_pair_index(n_node_per_frame, valid)
    src, dst = pairs[0], pairs[1]
    d = coord[src] - coord[dst]
    value, slope = _kernel_and_slope(torch.sum(d * d, dim=-1), coefficient, kernel)
    potential = coord.new_zeros(q.shape)
    potential = potential.index_add(0, src, q[dst] * value[:, None])
    potential = prefactor * potential.index_add(0, dst, q[src] * value[:, None])
    strength = torch.sum(q[src] * q[dst], dim=-1) * slope
    pair_force = -strength[:, None] * d
    force = torch.zeros_like(coord).index_add(0, src, pair_force)
    force = prefactor * force.index_add(0, dst, -pair_force)
    half = (-0.5 * strength)[:, None, None] * d[:, :, None] * d[:, None, :]
    atom_virial = coord.new_zeros(n, 3, 3).index_add(0, src, half)
    atom_virial = prefactor * atom_virial.index_add(0, dst, half).reshape(n, 9)
    return potential, force, atom_virial


def _interaction_kernel(
    coefficient: torch.Tensor, kernel: int
) -> LESKernel | SOGKernel:
    """The dpmodel interaction kernel of the coefficients of the operator."""
    values = coefficient.detach().to("cpu", torch.float64).numpy()
    if kernel == _LES:
        return LESKernel(alpha=float(values[0]), precision="float64")
    amplitude, rate = values.reshape(2, -1)
    width = (0.5 / (math.log(2.0) * rate)) ** 0.5
    return SOGKernel(
        amplitude=amplitude.tolist(), width=width.tolist(), precision="float64"
    )


def _mesh_reference(
    coord: torch.Tensor,
    q: torch.Tensor,
    valid: torch.Tensor,
    n_node_per_frame: torch.Tensor,
    frame: torch.Tensor,
    count: torch.Tensor,
    box: torch.Tensor,
    coefficient: torch.Tensor,
    kernel: int,
    prefactor: float,
    order: int,
    spacing: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Potential, force and atomic virial on the mesh of every periodic frame.

    Every frame is evaluated on its own mesh by the evaluation of the training
    path, and differentiated with respect to its charges, its positions and
    its strain. The atomic virial takes ``F (x) r`` at every node and shares
    the rest of the virial of the frame evenly over its charged nodes.
    """
    from deepmd.dpmodel.long_range.reciprocal import (
        mesh_energy,
    )
    from deepmd.dpmodel.neighbor.graph import (
        build_mesh_grid,
    )

    def leaf(value: torch.Tensor) -> torch.Tensor:
        # An inference tensor needs ordinary storage before it can track gradients.
        value = value.clone() if value.is_inference() else value.detach()
        return value.requires_grad_(True)

    interaction = _interaction_kernel(coefficient, kernel)
    with torch.inference_mode(False), torch.enable_grad():
        charges = leaf(q)
        positions = leaf(coord)
        mesh = build_mesh_grid(box, spacing, positions, n_node_per_frame)
        mesh.strain.requires_grad_(True)
        frame_id = frame.clone() if frame.is_inference() else frame
        energy = mesh_energy(
            charges, mesh, frame_id, interaction, order, prefactor=prefactor
        ).sum()
        # The self term depends on the charges alone when no modes remain.
        geometry = (positions, mesh.strain) if mesh.needs_geometry_gradients() else ()
        potential, *derivatives = torch.autograd.grad(energy, (charges, *geometry))
    if not derivatives:
        return potential, torch.zeros_like(coord), coord.new_zeros(coord.shape[0], 9)
    d_coord, d_strain = derivatives
    force = -d_coord
    moment = (force[:, :, None] * coord[:, None, :]).reshape(-1, 9)
    virial = -d_strain.reshape(-1, 9)
    rest = virial.index_add(0, frame, -moment) / count[:, None]
    return potential, force, moment + rest[frame] * valid[:, None]


def _zero_outputs(
    coord: torch.Tensor, charge: torch.Tensor, frame_count: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate the operator outputs for empty systems and fake dispatch."""
    n = coord.shape[0]
    return (
        coord.new_zeros(n, 1),
        torch.zeros_like(charge),
        charge.new_zeros(n, 3),
        charge.new_zeros(n, 9),
        charge.new_zeros(frame_count, 9),
    )


def _reference(
    coord: torch.Tensor,
    charge: torch.Tensor,
    node_mask: torch.Tensor,
    n_node_per_frame: torch.Tensor,
    total_charge: torch.Tensor,
    box: torch.Tensor | None,
    coefficient: torch.Tensor,
    communicator: torch.Tensor,
    kernel: int,
    channel: int,
    prefactor: float,
    order: int,
    spacing: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate the operator in float64, over the explicit pairs or the meshes."""
    if int(communicator.reshape(-1)[0]) != 0:
        raise NotImplementedError(
            "The CPU reference of latent_charge_sum requires a zero communicator "
            "for a single domain. Use the CUDA kernel for multiple ranks."
        )
    frame_count = n_node_per_frame.shape[0]
    periodic = (
        0 if box is None else int(torch.count_nonzero(torch.any(box != 0.0, dim=-1)))
    )
    if periodic not in (0, frame_count):
        raise ValueError(
            "Call latent_charge_sum separately for periodic and nonperiodic frames."
        )
    if frame_count == 0 or coord.shape[0] == 0:
        return _zero_outputs(coord, charge, frame_count)
    q, valid, frame, count = _charges_of_frames(
        charge, node_mask, n_node_per_frame, total_charge, channel
    )
    if periodic:
        coord = torch.where(valid[:, None], coord, 0.0)
        potential, force, atom_virial = _mesh_reference(
            coord,
            q,
            valid,
            n_node_per_frame,
            frame,
            count,
            box.to(coord.device),
            coefficient,
            kernel,
            prefactor,
            order,
            spacing,
        )
    else:
        potential, force, atom_virial = _direct_reference(
            coord, q, valid, n_node_per_frame, coefficient, kernel, prefactor
        )
    virial = coord.new_zeros(frame_count, 9).index_add(0, frame, atom_virial)
    atom_energy = 0.5 * torch.sum(q * potential, dim=-1, keepdim=True)
    gradient = potential * valid[:, None]
    if channel >= 0:
        mean = coord.new_zeros(frame_count).index_add(0, frame, gradient[:, channel])
        gradient = gradient.clone()
        gradient[:, channel] = gradient[:, channel] - (mean / count)[frame] * valid
    return (
        atom_energy,
        gradient.to(charge.dtype),
        force.to(charge.dtype),
        atom_virial.to(charge.dtype),
        virial.to(charge.dtype),
    )


def _fake(
    coord: torch.Tensor,
    charge: torch.Tensor,
    node_mask: torch.Tensor,
    n_node_per_frame: torch.Tensor,
    total_charge: torch.Tensor,
    box: torch.Tensor | None,
    coefficient: torch.Tensor,
    communicator: torch.Tensor,
    kernel: int,
    channel: int,
    prefactor: float,
    order: int,
    spacing: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _zero_outputs(coord, charge, n_node_per_frame.shape[0])


bind_operator("latent_charge_sum", _fake, _reference)


def latent_charge_sum(
    coord: torch.Tensor,
    charge: torch.Tensor,
    node_mask: torch.Tensor,
    n_node_per_frame: torch.Tensor,
    total_charge: torch.Tensor,
    kernel: Any,
    channel: int,
    prefactor: float,
    communicator: torch.Tensor | None = None,
    box: torch.Tensor | None = None,
    order: int = 8,
    spacing: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Energy, charge gradient, force and virial of the charges of complete frames.

    Parameters
    ----------
    coord
        Node positions with shape ``(N, 3)`` in Å, float64. The frames occupy
        contiguous spans of the node axis; nodes past ``sum(n_node_per_frame)``
        are padding and join no frame.
    charge
        Raw node charges of the charge network with shape ``(N, C)``,
        float32, with ``C`` at most :data:`MAX_CHANNELS`. For periodic CUDA
        sums, each contribution to the mesh is rounded to the nearest
        multiple of 2⁻⁴⁰ e. Each contribution and the sum at each mesh
        point per channel must lie in [-2²³, 2²³) e.
    node_mask
        Nodes that carry charges with shape ``(N,)``, bool; the others carry
        none.
    n_node_per_frame
        Node count of every frame with shape ``(F,)``.
    total_charge
        Total charge of every frame with shape ``(F,)``, float64, which the
        constrained channel sums to.
    kernel
        The interaction kernel, accepted by :func:`kernel_eligible`.
    channel
        The constrained channel, which is shifted uniformly over the charged
        nodes of every frame to sum to its total charge, or -1 for none.
    prefactor
        Factor of every pair term, in eV Å.
    communicator
        The address of the MPI_Comm handle of a system decomposed into
        domains, one per rank, as an int64 CPU tensor of one element, or zero,
        the default, for a single domain. Across domains the call takes one
        frame, whose charged nodes are those of every rank; the outputs are
        those of the charged nodes of this rank, the other nodes carry no
        charge, and ``virial`` is the share of this rank. The CPU reference
        requires a zero handle.
    box
        The cells of periodic frames with shape ``(F, 9)``, float64 on the
        CPU, the rows of every row-major 3x3 cell being its lattice vectors,
        or ``None`` for non-periodic frames; a zero row marks a non-periodic
        frame. Call ``latent_charge_sum`` separately for periodic and
        nonperiodic frames. A periodic frame uses a mesh of spacing at most
        ``spacing``, with B-splines of order ``order``. The device reads cells
        in pinned memory in place while the stream runs the call, so the
        caller keeps them alive and unchanged until then. A CUDA graph that
        captures the call needs them pinned and reads them at every replay,
        and it needs an eager call to have evaluated meshes of the same sizes
        with the same channel count and ``order``.
    order
        The order of the B-splines of the mesh, at most :data:`MAX_ORDER`.
    spacing
        The largest mesh spacing, in Å.

    Returns
    -------
    atom_energy
        Per-node energy with shape ``(N, 1)`` in eV, float64, half of the
        interaction of the charges of the node with all others.
    charge_gradient
        Derivative of the energy with respect to ``charge`` with shape
        ``(N, C)``, in eV per unit charge, through the constraint.
    force
        Force at fixed charges with shape ``(N, 3)``, in eV/Å.
    atom_virial
        Per-node virial at fixed charges with shape ``(N, 9)`` in eV: half of
        every pair term to each of its nodes in a non-periodic frame; in a
        periodic frame ``F (x) r`` with the rest of the virial of the cell
        shared evenly over the charged nodes.
    virial
        Per-frame virial at fixed charges with shape ``(F, 9)`` in eV.
    """
    code, coefficient = kernel_operator_arguments(kernel)
    arguments = InteractionArguments(
        coord,
        box,
        total_charge,
        coefficient.to(coord.device),
        code,
        channel,
        order,
        float(spacing),
        float(prefactor),
    )
    return latent_charge_sum_prepared(
        arguments, charge, node_mask, n_node_per_frame, communicator
    )


def latent_charge_sum_prepared(
    arguments: InteractionArguments,
    charge: torch.Tensor,
    node_mask: torch.Tensor,
    n_node_per_frame: torch.Tensor,
    communicator: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate a bound interaction with the node inputs of ``latent_charge_sum``."""
    if communicator is None:
        communicator = torch.zeros(1, dtype=torch.int64, device="cpu")
    return torch.ops.deepmd.latent_charge_sum(
        arguments.coord,
        charge,
        node_mask,
        n_node_per_frame,
        arguments.total_charge,
        arguments.box,
        arguments.coefficient,
        communicator,
        arguments.kernel,
        arguments.channel,
        arguments.prefactor,
        arguments.order,
        arguments.spacing,
    )


def latent_charge_response(
    module: LatentChargeLongRange,
    descriptor: torch.Tensor,
    atype: torch.Tensor,
    node_mask: torch.Tensor,
    n_node: torch.Tensor,
    coord: torch.Tensor,
    communicator: torch.Tensor | None = None,
    box: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate the module for inference from the positions of the nodes.

    The CUDA kernel sums nonperiodic pairs without storing the pair list.
    The CPU reference enumerates pairs explicitly. Periodic frames use a
    mesh sized by the cell. The operator applies the charge constraint and
    returns the force at fixed charges and the gradient with respect to the
    predicted charges. The charge network propagates that gradient back to
    the descriptor so the caller can add the charge response to the force.

    Parameters
    ----------
    module
        Interaction with its charge network and radial kernel.
    descriptor
        Invariant node features with shape ``(N, dim_descrpt)``.
    atype
        Node types with shape ``(N,)``.
    node_mask
        Nodes carrying charges with shape ``(N,)``.
    n_node
        Per-frame node counts with shape ``(nf,)``; the frames occupy
        contiguous spans of the node axis.
    coord
        Node positions with shape ``(N, 3)`` in Å.
    communicator
        The MPI communicator of a frame decomposed into domains, one per
        rank, whose charged nodes are those of every rank, in the form of
        :func:`~deepmd.execution.kernels.long_range.latent_charge_sum`;
        ``None`` for a single domain. The CPU reference accepts only
        ``None`` or a zero handle.
    box
        The cells of the frames with shape ``(nf, 9)``, float64 on the
        CPU, a zero row marking a non-periodic frame, or ``None`` when no
        frame is periodic. Pass periodic and nonperiodic frames in
        separate calls. A nonperiodic module ignores the cells.

    Returns
    -------
    atom_energy
        Per-node energy with shape ``(N, 1)`` in eV, float64.
    descriptor_gradient
        Derivative of the energy with respect to the descriptor through
        the charges, with the shape and precision of ``descriptor``.
    force
        Force at fixed charges with shape ``(N, 3)`` in eV/Å, float32.
    atom_virial
        Per-node virial at fixed charges with shape ``(N, 9)`` in eV,
        float32. Nonperiodic pairs split their virial equally between
        endpoints. Periodic frames use Fᵢ ⊗ rᵢ and share the remaining
        cell virial equally among charged nodes.
    virial
        Per-frame virial at fixed charges with shape ``(nf, 9)`` in eV,
        float32; across domains, the share of the nodes of this rank.
    """
    leaf = descriptor.detach().requires_grad_(True)
    with torch.enable_grad():
        charge = module.charge_net.call_graph(leaf, atype)["latent_charge"]
    # The composed readout folds any charge state into the module.
    field = interaction_arguments(module, coord, box, None, n_node.shape[0])
    result = latent_charge_sum_prepared(
        field,
        charge.detach().to(torch.float32).contiguous(),
        node_mask.contiguous(),
        n_node,
        communicator,
    )
    atom_energy, charge_gradient, force, atom_virial, virial = result
    (descriptor_gradient,) = torch.autograd.grad(
        charge, leaf, charge_gradient.to(charge.dtype)
    )
    return (
        atom_energy,
        descriptor_gradient,
        force,
        atom_virial,
        virial,
    )
