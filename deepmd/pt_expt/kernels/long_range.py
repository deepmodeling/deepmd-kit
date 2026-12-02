# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bindings for the operator of the latent-charge long range.

The operator ``deepmd::latent_charge_sum`` evaluates, for the nodes of
complete frames, the potential that the charges of every other node of the
frame create at each node and the force between the charges. A non-periodic
frame is summed directly over its pairs without listing them, so that the
memory is linear in the node count; a periodic frame is summed over the images
of its cell by the smooth particle-mesh Ewald method, on a mesh sized by the
cell. The CUDA kernels are in ``source/op/pt/long_range``; the CPU kernel
registered here is the reference they are tested against.

The operator serves inference. It applies the total-charge constraint of the
module, and returns the atomic energy, its derivative with respect to the
charges the charge network predicts, and the force and virial at fixed
charges; the caller adds the response of the charges by back-propagating the
charge gradient through the charge network.

Given the MPI communicator of a system decomposed into domains, one per rank,
the CUDA kernel evaluates the charged nodes of its rank against those of
every rank; the CPU reference evaluates a single domain.
"""

import math
from functools import (
    cache,
)
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.utils.neighbor_graph import (
    frame_id_from_n_node,
    unordered_pair_index,
)
from deepmd.pt_expt.kernels.utils import (
    operator_available,
)
from deepmd.pt_expt.long_range.kernel import (
    LESKernel,
    SOGKernel,
)

__all__ = [
    "MAX_CHANNELS",
    "MAX_GAUSSIANS",
    "MAX_ORDER",
    "kernel_eligible",
    "kernel_operator_arguments",
    "latent_charge_sum",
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
    """Whether the backend device carries the operator.

    The CPU kernel is the reference of this module, which is registered here
    so that the answer does not depend on earlier calls.
    """
    # Importing the module loads the operator library.
    import deepmd.pt.cxx_op  # noqa: F401

    ensure_registered()
    return operator_available("latent_charge_sum")


def kernel_eligible(kernel: Any) -> bool:
    """Whether the operator evaluates this interaction kernel."""
    if isinstance(kernel, LESKernel):
        return True
    return isinstance(kernel, SOGKernel) and kernel.amplitude.numel() <= MAX_GAUSSIANS


def kernel_operator_arguments(kernel: Any) -> tuple[int, torch.Tensor]:
    """Convert an interaction kernel into the code and coefficients of the operator.

    Parameters
    ----------
    kernel
        A pt_expt interaction kernel accepted by :func:`kernel_eligible`.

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
    if isinstance(kernel, LESKernel):
        coefficient = torch.exp(kernel.log_alpha.to(torch.float64)).reshape(1)
        return _LES, coefficient.detach().contiguous()
    rate = (0.5 / math.log(2.0)) * torch.exp(-2.0 * kernel.log_width.to(torch.float64))
    coefficient = torch.cat((kernel.amplitude.to(torch.float64), rate))
    return _SOG, coefficient.detach().contiguous()


def _kernel_and_slope(
    r_sq: torch.Tensor, coefficient: torch.Tensor, kernel: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """K(r) and K'(r) / r at the squared distances ``r_sq``."""
    coefficient = coefficient.to(dtype=r_sq.dtype, device=r_sq.device)
    if kernel == _LES:
        alpha = coefficient[0]
        # Coincident nodes, which carry no weight, are evaluated at a short
        # distance, where the closed form stays finite.
        r_sq = torch.clamp(r_sq, min=1e-12 / alpha**2)
        r = torch.sqrt(r_sq)
        value = torch.erf(alpha * r) / r
        contact = (2.0 / math.sqrt(math.pi)) * alpha
        slope = (contact * torch.exp(-(alpha**2) * r_sq) - value) / r_sq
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

    Returns the charges with shape ``(N, C)``, the weights of the charged
    nodes and the frame of every node with shape ``(N,)``, and the number of
    charged nodes of every frame, at least one, with shape ``(F,)``.
    """
    n = charge.shape[0]
    frame_count = n_node_per_frame.shape[0]
    # Padding nodes belong to no frame and carry no charge.
    frame = frame_id_from_n_node(n_node_per_frame, n_total=n)
    real = torch.arange(n, dtype=torch.int64, device=charge.device) < torch.sum(
        n_node_per_frame
    )
    weight = (node_mask & real).to(torch.float64)
    q = charge.to(torch.float64) * weight[:, None]
    count = weight.new_zeros(frame_count).index_add(0, frame, weight)
    count = torch.clamp(count, min=1.0)
    if channel >= 0:
        total = weight.new_zeros(frame_count).index_add(0, frame, q[:, channel])
        shift = (total - total_charge.to(torch.float64)) / count
        q = q.clone()
        q[:, channel] = q[:, channel] - shift[frame] * weight
    return q, weight, frame, count


def _direct_reference(
    coord: torch.Tensor,
    q: torch.Tensor,
    n_node_per_frame: torch.Tensor,
    coefficient: torch.Tensor,
    kernel: int,
    prefactor: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Potential, force and atomic virial over the explicit pairs of every frame."""
    n = coord.shape[0]
    pairs = unordered_pair_index(n_node_per_frame)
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


def _interaction_kernel(coefficient: torch.Tensor, kernel: int) -> Any:
    """The dpmodel interaction kernel of the coefficients of the operator."""
    from deepmd.dpmodel.long_range.kernel import LESKernel as LESKernelDP
    from deepmd.dpmodel.long_range.kernel import SOGKernel as SOGKernelDP

    values = coefficient.detach().to("cpu", torch.float64).numpy()
    if kernel == _LES:
        return LESKernelDP(alpha=float(values[0]), precision="float64")
    amplitude, rate = values.reshape(2, -1)
    width = (0.5 / (math.log(2.0) * rate)) ** 0.5
    return SOGKernelDP(
        amplitude=amplitude.tolist(), width=width.tolist(), precision="float64"
    )


def _mesh_reference(
    coord: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    n_node_per_frame: torch.Tensor,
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
    from deepmd.dpmodel.long_range.kernel import (
        COULOMB_CONSTANT,
    )
    from deepmd.dpmodel.long_range.reciprocal import (
        mesh_energy,
    )
    from deepmd.dpmodel.utils.neighbor_graph import (
        build_mesh_grid,
    )

    interaction = _interaction_kernel(coefficient, kernel)
    potential = torch.zeros_like(q)
    force = torch.zeros_like(coord)
    atom_virial = coord.new_zeros(coord.shape[0], 3, 3)
    begin = 0
    for f, length in enumerate(n_node_per_frame.tolist()):
        end = begin + length
        frame_q = q[begin:end].detach().requires_grad_(True)
        frame_coord = coord[begin:end].detach().requires_grad_(True)
        with torch.enable_grad():
            mesh = build_mesh_grid(box[f].reshape(1, 3, 3), spacing, frame_coord)
            mesh.strain.requires_grad_(True)
            frame_id = torch.zeros(length, dtype=torch.int64, device=coord.device)
            energy = mesh_energy(frame_q, mesh, frame_id, interaction, order).sum()
            energy = energy * (prefactor / COULOMB_CONSTANT)
            d_q, d_coord, d_strain = torch.autograd.grad(
                energy, (frame_q, frame_coord, mesh.strain)
            )
        frame_force = -d_coord
        moment = frame_force[:, :, None] * coord[begin:end, None, :]
        frame_weight = weight[begin:end]
        count = torch.clamp(torch.sum(frame_weight), min=1.0)
        rest = (-d_strain[0] - torch.sum(moment, dim=0)) / count
        potential[begin:end] = d_q
        force[begin:end] = frame_force
        atom_virial[begin:end] = moment + rest * frame_weight[:, None, None]
        begin = end
    return potential, force, atom_virial.reshape(-1, 9)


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
    mesh_backend: int = 0,
    force_mode: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate the operator in float64, over the explicit pairs or the meshes."""
    if mesh_backend != 0:
        raise NotImplementedError(
            "the CPU reference evaluates the B-spline mesh; the midtown and "
            "quads mesh backends are CUDA only"
        )
    if force_mode != 0:
        raise NotImplementedError(
            "the CPU reference differentiates by the assignment weights "
            "(`force_mode='ad'`); the Fourier (`ik`) force is CUDA only"
        )
    if int(communicator.reshape(-1)[0]) != 0:
        raise NotImplementedError(
            "the CPU reference of latent_charge_sum evaluates a single domain; "
            "a communicator of several ranks requires the CUDA kernel"
        )
    frame_count = n_node_per_frame.shape[0]
    q, weight, frame, count = _charges_of_frames(
        charge, node_mask, n_node_per_frame, total_charge, channel
    )
    has_cell = (
        torch.zeros(frame_count, dtype=torch.bool, device="cpu")
        if box is None
        else torch.any(box != 0.0, dim=-1)
    )
    if bool(torch.any(has_cell)) != bool(torch.all(has_cell)):
        raise ValueError(
            "latent_charge_sum: every frame of a call is periodic, or none is"
        )
    if bool(torch.any(has_cell)):
        potential, force, atom_virial = _mesh_reference(
            coord,
            q,
            weight,
            n_node_per_frame,
            box.to(coord.device),
            coefficient,
            kernel,
            prefactor,
            order,
            spacing,
        )
    else:
        potential, force, atom_virial = _direct_reference(
            coord, q, n_node_per_frame, coefficient, kernel, prefactor
        )
    virial = coord.new_zeros(frame_count, 9).index_add(0, frame, atom_virial)
    atom_energy = 0.5 * torch.sum(q * potential, dim=-1, keepdim=True)
    gradient = potential * weight[:, None]
    if channel >= 0:
        mean = coord.new_zeros(frame_count).index_add(0, frame, gradient[:, channel])
        gradient = gradient.clone()
        gradient[:, channel] = gradient[:, channel] - (mean / count)[frame] * weight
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
    mesh_backend: int = 0,
    force_mode: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = coord.shape[0]
    return (
        coord.new_empty(n, 1),
        torch.empty_like(charge),
        charge.new_empty(n, 3),
        charge.new_empty(n, 9),
        charge.new_empty(n_node_per_frame.shape[0], 9),
    )


@cache
def _register() -> None:
    torch.library.register_fake("deepmd::latent_charge_sum")(_fake)
    library = torch.library.Library("deepmd", "IMPL")
    library.impl("latent_charge_sum", _reference, "CPU")
    # The registration lives as long as the library object.
    _register.library = library


def ensure_registered() -> None:
    """Register the fake and CPU implementations when the schema is loaded."""
    if isinstance(
        getattr(torch.ops.deepmd, "latent_charge_sum", None),
        torch._ops.OpOverloadPacket,
    ):
        _register()


_MESH_BACKEND_CODES = {"bspline": 0, "midtown": 1, "quads": 2}
"""The mesh backend of a periodic call, as the operator's integer code."""

_FORCE_MODE_CODES = {"ad": 0, "ik": 1}
"""How the periodic force is differentiated, as the operator's integer code:
``ad`` gathers the weight derivatives, ``ik`` differentiates in Fourier space."""


def _kernel_version(kernel: Any) -> tuple:
    """A cheap version stamp of the trainable parameters of a kernel.

    The in-place version counter catches every optimiser step; the storage
    address catches a parameter that was replaced outright, whose counter
    would restart at zero and could otherwise collide with a cached stamp.
    """
    try:
        stamp: list[int] = []
        for name in ("log_alpha", "log_width", "amplitude"):
            value = getattr(kernel, name, None)
            if value is None:
                stamp.append(-1)
                stamp.append(0)
            else:
                stamp.append(int(getattr(value, "_version", -1)))
                stamp.append(int(value.data_ptr()))
        return tuple(stamp)
    except Exception:
        return ()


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
    mesh_backend: str = "bspline",
    force_mode: str = "ad",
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
        float32, with ``C`` at most :data:`MAX_CHANNELS`.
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
        charge, and ``virial`` is the share of this rank.
    box
        The cells of periodic frames with shape ``(F, 9)``, float64 on the
        CPU, the rows of every row-major 3x3 cell being its lattice vectors,
        or ``None`` for non-periodic frames; a zero row marks a non-periodic
        frame. A periodic frame is evaluated on a mesh of spacing at most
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
    mesh_backend
        ``"bspline"`` (default) for the smooth particle-mesh Ewald sum, or
        ``"midtown"`` for the CubeS2 splines and cuFFT of the SOG library,
        which serves the SOG kernel, one channel, orthogonal cells and a
        single rank; ``"quads"`` selects the separable QuadS stencil of the
        same solver.
    force_mode
        ``"ad"`` (default) gathers the weight derivatives on the mesh, whose
        force equals ``-dE_mesh/dr`` exactly; ``"ik"`` differentiates in
        Fourier space instead (three inverse transforms of ``i·k·φ̂``), one
        order more accurate in the mesh spacing but not the exact mesh
        gradient.  ``"ik"`` requires ``mesh_backend="midtown"`` or
        ``"quads"``.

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
    ensure_registered()
    # The kernel coefficients are rebuilt only when the kernel parameters
    # change: the conversion allocates and copies on every call otherwise.
    cached = getattr(kernel, "_operator_arguments_cache", None)
    if cached is not None:
        version, code, coefficient = cached
        if version == _kernel_version(kernel):
            pass
        else:
            code, coefficient = kernel_operator_arguments(kernel)
            kernel._operator_arguments_cache = (
                _kernel_version(kernel),
                code,
                coefficient,
            )
            # The device copy belongs to the old coefficients.
            kernel._operator_coefficient_device = None
    else:
        code, coefficient = kernel_operator_arguments(kernel)
        kernel._operator_arguments_cache = (
            _kernel_version(kernel),
            code,
            coefficient,
        )
    try:
        backend_code = _MESH_BACKEND_CODES[mesh_backend]
    except KeyError as exc:
        raise ValueError(
            f"unknown mesh backend {mesh_backend!r}; expected 'bspline', "
            "'midtown' or 'quads'"
        ) from exc
    try:
        force_code = _FORCE_MODE_CODES[force_mode]
    except KeyError as exc:
        raise ValueError(
            f"unknown force mode {force_mode!r}; expected 'ad' or 'ik'"
        ) from exc
    if force_code != 0 and backend_code == 0:
        raise ValueError(
            "force_mode='ik' (Fourier differentiation) needs a midtown or "
            "quads mesh backend"
        )
    if communicator is None:
        communicator = torch.zeros(1, dtype=torch.int64, device="cpu")
    if backend_code != 0:
        # The midtown backend reads the coefficients on the host, so they stay
        # on the CPU: moving them to the device would add a copy per call and
        # force the operator to synchronize to read them back.
        coefficient_arg = coefficient
    else:
        # The B-spline backend evaluates them inside its device kernels.  Cache
        # the device copy keyed by content so kernel updates never serve stale
        # coefficients.
        device = coord.device
        if coefficient.device == device:
            coefficient_arg = coefficient
        else:
            content_key = (device, tuple(coefficient.detach().flatten().tolist()))
            cached = getattr(kernel, "_operator_coefficient_cache", None)
            if cached is None or cached[0] != content_key:
                cached_device = coefficient.to(device)
                kernel._operator_coefficient_cache = (content_key, cached_device)
            else:
                cached_device = cached[1]
            coefficient_arg = cached_device
    args = [
        coord,
        charge,
        node_mask,
        n_node_per_frame,
        total_charge,
        box,
        coefficient_arg,
        communicator,
        code,
        int(channel),
        float(prefactor),
        int(order),
        float(spacing),
    ]
    if backend_code != 0:
        # The operator takes a code rather than a string: a string argument to
        # a custom op does not survive the AOTInductor freeze.  The default
        # backend stays implicit so a frozen graph keeps its argument count.
        args.append(backend_code)
    if force_code != 0:
        # The default force mode stays implicit too; it is only ever non-zero
        # together with backend_code, so the argument lands in the force_mode
        # slot.
        assert backend_code != 0, (
            "force_mode != 0 requires non-default mesh_backend slot"
        )
        args.append(force_code)
    return torch.ops.deepmd.latent_charge_sum(*args)
