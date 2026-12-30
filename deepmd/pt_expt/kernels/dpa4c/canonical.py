# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compact canonical deployment path for compressed DPA4C."""

from __future__ import (
    annotations,
)

import dataclasses
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.pt_expt.kernels.utils import (
    backend_device,
    backend_device_type,
    kernel_target,
    operator_available,
)
from deepmd.pt_expt.neighbor.canonical_graph import (
    canonical_cpu_topology,
)

from .graph_compress import (
    _descriptor_shapes,
    check_split_tensors,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.pt_expt.model.graph_lower import (
        CanonicalRoute,
    )
    from deepmd.pt_expt.neighbor.canonical_graph import (
        BorderPlan,
        CanonicalGraph,
    )

NAME = "dpa4c"
RUNTIME_CONSTANT_FOLDING = True

_cpu_library: torch.library.Library | None = None


def _canonical_layout(
    atomic_model: Any,
    parts: tuple[Any, Any] | None,
    *,
    device: torch.device,
    as_compressed: bool = False,
) -> CanonicalRoute | str:
    """Choose the compact operator layout or return the failing condition.

    The compact ABI exists so that a device-resident neighbor list can reach
    the descriptor without a host round trip, which is a property of the
    CUDA / Kokkos deployment. Only that backend implements its operators, so
    a CPU target keeps the generic graph lower, whose operators it does
    implement and whose extra cost is one index tensor.

    Parameters
    ----------
    atomic_model
        Complete atomic model, including exclusions.
    parts
        Learned model and optional pair potential of a fusible composition.
    device
        Deployment target.
    as_compressed
        Judge the model in the state that its compression leaves: the
        descriptor compressed and the charge state of a long-range module
        that reads one folded (see ``DPAtomicModel.enable_compression``).

    Returns
    -------
    CanonicalRoute or str
        The source ordering and fitting networks consumed by the operator,
        or the first condition that prevents the model from using it.
    """
    from deepmd.pt_expt.model.graph_lower import (
        CanonicalRoute,
        CanonicalStatus,
        ReadoutMode,
    )

    if device.type != "cuda":
        return "the compact canonical operators run on CUDA devices"
    if parts is None or parts[0] is None:
        return (
            "the composition cannot be fused into one DPA4C energy model "
            "and an optional pair potential"
        )
    descriptor = parts[0].descriptor
    fitting = parts[0].fitting_net
    from deepmd.pt_expt.descriptor.dpa4c import (
        DescrptDPA4C,
    )

    if not isinstance(descriptor, DescrptDPA4C):
        return "the descriptor is not DPA4C"
    if not (as_compressed or descriptor.compress):
        return "the descriptor is not compressed"
    if getattr(descriptor, "exclude_types", None):
        return "the descriptor excludes type pairs"
    if getattr(atomic_model, "pair_excl", None) is not None:
        return "the model excludes type pairs (pair_exclude_types)"
    if getattr(atomic_model, "atom_excl", None) is not None:
        return "the model excludes atom types (atom_exclude_types)"
    readout = None
    networks = (fitting,)
    if parts[0].has_long_range():
        from deepmd.pt_expt.model.graph_lower import (
            resolve_readout,
        )

        # The composed readout consumes only a single descriptor block.
        # Pair and electronic energies require the fused force assembly.
        coupling = resolve_readout(
            parts[0].long_range,
            as_compressed=as_compressed,
            fused=long_range_op_available(),
            composed=parts[1] is None
            and not parts[0].requires_l1()
            and not requires_canonical_compression(descriptor, device=device),
            vectors=descriptor.supports_compressed_l1(),
            charge_input=False,
        )
        if isinstance(coupling, str):
            return coupling
        readout, heads = coupling
        networks = (fitting, *heads) if readout is ReadoutMode.FUSED else ()

    from deepmd.pt_expt.kernels.dpa4c.graph_compress import (
        cuda_shape_available,
        mega_eligible,
    )
    from deepmd.pt_expt.kernels.graph_fitting import (
        fitting_eligible,
    )

    if not mega_eligible(descriptor):
        return "the fused kernels are not compiled for the descriptor profile"
    if not cuda_shape_available(descriptor):
        spin = getattr(descriptor, "spin", None)
        spin_desc = (
            "none" if spin is None else str(getattr(descriptor, "spin_mode", "orbit"))
        )
        return (
            "the loaded CUDA library was built with "
            "DEEPMD_ENABLE_DPA4_ALL_SHAPES=OFF (official presets only) and "
            f"omits channels={descriptor.channels}, lmax={descriptor.lmax}, "
            f"n_blocks={descriptor.n_blocks}, spin={spin_desc}; "
            "rebuild with -DDEEPMD_ENABLE_DPA4_ALL_SHAPES=ON for custom shapes"
        )
    if not fitting_eligible(
        fitting, gated=False if readout else None, inference=readout is None
    ):
        return (
            "the fused energy fitting requires one mixed-type float32 network "
            "with a linear scalar head and tanh or SiLU layers of any positive "
            "width. Short-range inference also supports GELU, layer timesteps "
            "and constant-width SwiGLU without timesteps. Width-doubling "
            "residuals, frame or atomic parameters, case embeddings, experts "
            "and excluded types are unsupported"
        )
    return CanonicalRoute(
        status=CanonicalStatus.SELECTED,
        requires_source_csr=readout is ReadoutMode.COMPOSED,
        requires_reciprocal=bool(atomic_model.has_message_passing()),
        readout=readout,
        fitting_networks=networks,
    )


def requires_canonical_compression(
    descriptor: Any, *, device: torch.device | None = None
) -> bool:
    """Identify a compressed descriptor that requires a fused graph.

    The generic operators evaluate one block without additive site energy.
    A CPU graph can execute the original equations for other layouts only
    when the snapshot has no folded charge tables to update.
    """
    target_type = backend_device_type() if device is None else torch.device(device).type
    return (descriptor.has_message_passing() or descriptor.has_additive_energy()) and (
        target_type == "cuda" or descriptor.has_chg_spin_ebd()
    )


def check_canonical(
    model: Any,
    *,
    parts: tuple[Any, Any] | None,
    descriptor: Any,
    device: torch.device,
    as_compressed: bool,
) -> CanonicalRoute:
    """Resolve compact canonical selection, fallback, or rejection for DPA4C.

    Additional message-passing blocks and additive site energies require
    compact operators for CUDA compression. A CPU export of these layouts
    must also retain the original model when charge conditioning is enabled.
    Only the compact evaluator exposes compressed Cartesian vector features.

    Parameters
    ----------
    model
        Model to deploy.
    parts
        Learned model and optional pair potential of a fusible composition.
    descriptor
        Candidate DPA4C term, including a child of a non-fusible composition.
    device
        Deployment target.
    as_compressed
        Judge the model in its post-compression state.

    Returns
    -------
    CanonicalRoute
        ``SELECTED`` when the compact canonical operators serve the model,
        ``REJECTED`` with a diagnostic when compressed deployment cannot
        safely fall back, or ``FALLBACK`` otherwise.
    """
    from deepmd.pt_expt.model.graph_lower import (
        CanonicalRoute,
        CanonicalStatus,
    )

    if not (as_compressed or descriptor.compress):
        return CanonicalRoute(status=CanonicalStatus.FALLBACK)

    # A non-fusible composition can contain a term that reads the vectors
    # of this descriptor even when the whole model has no compact layout.
    atomic = model.atomic_model
    if parts is not None and parts[0] is not None:
        vectors = parts[0].requires_l1()
    else:
        vectors = atomic.has_long_range() and any(
            getattr(term, "descriptor", None) is descriptor and term.requires_l1()
            for term in atomic.modules()
        )
    required = vectors or requires_canonical_compression(descriptor, device=device)
    layout = _canonical_layout(
        atomic, parts, device=device, as_compressed=as_compressed
    )
    if isinstance(layout, str):
        condition = layout
    elif op_available():
        return dataclasses.replace(layout, required=required)
    else:
        condition = "the loaded library lacks the compact canonical operators"
    if required:
        if vectors:
            feature = "a Cartesian vector readout"
        elif descriptor.has_message_passing():
            feature = "further message-passing blocks (`n_blocks` > 1)"
        else:
            feature = "an additive site energy"
        return CanonicalRoute(
            status=CanonicalStatus.REJECTED,
            reason=(
                f"A compressed DPA4C model with {feature} "
                "requires the compact canonical operators "
                f"for this deployment: {condition}. "
                "Deploy the uncompressed archive."
            ),
        )
    return CanonicalRoute(status=CanonicalStatus.FALLBACK)


def canonical_model_eligible(
    model: Any,
    *,
    device: torch.device | None = None,
) -> bool:
    """Return whether the model layout is eligible independently of the core operators."""
    target = backend_device(device)
    atomic = model.atomic_model
    with kernel_target(target):
        layout = _canonical_layout(atomic, atomic.fused_decomposition(), device=target)
    return not isinstance(layout, str)


@dataclasses.dataclass(frozen=True)
class _SplitFitting:
    products: int = 0
    weights: torch.Tensor | None = None
    readout: torch.Tensor | None = None


@torch.no_grad()
def prepare_split_fitting(route: CanonicalRoute, products: int) -> CanonicalRoute:
    """Pack immutable weights once on the target and trace the result on CPU."""
    from deepmd.pt_expt.kernels.graph_fitting import (
        SWIGLU,
        fitting_operator_arguments,
    )

    if route.readout is not None:
        return route
    assert route.parts is not None and route.device is not None
    learned, _ = route.parts
    descriptor = learned.descriptor
    network = fitting_operator_arguments(learned.fitting_net, inference=True)
    weights = network.weights
    inputs, width = weights[0].shape
    hidden = width // network.columns_per_channel
    folded = None
    # A charge-state update replaces the type embedding after export.
    if (
        descriptor.charge_spin_embedding is None
        and not descriptor.compress_spin_type.numel()
        and descriptor.compress_output_mean.numel() == inputs
        and not (network.residuals[0] and inputs == width)
        and width % 16 == 0
        and all(w.shape == (hidden, width) for w in weights[1:])
    ):
        projection = torch.ops.deepmd.dpa4c_fold_readout(
            descriptor.compress_readout_matrices,
            descriptor.compress_output_mean,
            descriptor.compress_output_inv_std,
            descriptor.compress_type_embedding,
            weights[0],
            network.biases[0],
        )
        if projection.numel():
            folded = projection
            rows = inputs - descriptor.compress_type_embedding.shape[1]
            weights[0] = folded[: rows * width].reshape(rows, width)
    packed = torch.ops.deepmd.graph_fitting_prepare(
        [w.to(route.device) for w in weights], products, network.activation == SWIGLU
    )
    if not packed.numel():
        return route
    # Split fitting owns its transposes and uses no FP32 route table.
    return dataclasses.replace(
        route,
        packed_weights=_SplitFitting(products, packed.cpu(), folded),
        fitting_networks=(),
    )


def fitting_workload(
    descriptor: Any, tile: int, limit: int
) -> tuple[int, Callable[[Any], Callable[..., Any]]]:
    """Measure both energy and charge heads in the first compact block.

    Both operators run at most one node tile per fitting call. An untiled
    operator measures up to the sampling limit.
    """
    return (tile if tile > 0 else limit), _prepare_fitting_block


def _prepare_fitting_block(descriptor: Any) -> Callable[..., Any]:
    """Restrict the benchmark copy to the block that consumes the fitting table."""
    descriptor.n_blocks = 1
    descriptor.attentions = torch.nn.ModuleList()
    return dpa4c_canonical_compress_energy_force


def op_available() -> bool:
    """Return whether the backend device carries the compact DPA4C suite."""
    return all(
        operator_available(name)
        for name in (
            "dpa4c_canonical_compress",
            "dpa4c_canonical_compress_backward",
            "dpa4c_canonical_compress_backward_inplace",
            "dpa4c_canonical_compress_energy_force",
        )
    )


def long_range_op_available() -> bool:
    """Return whether the backend device carries the fused long-range operator."""
    return op_available() and operator_available(
        "dpa4c_canonical_compress_long_range_energy_force"
    )


#: Position of the per-node magnetic moment among the compression arguments,
#: which open with the radial table (see ``compressed_operator_arguments``),
#: and among the inputs that follow ``edge_vec`` in the compact descriptor
#: operators, where the source indices, the destination row pointers and the
#: node types precede those arguments.
_SPIN_ARGUMENT_SLOT = 12
_SPIN_SLOT = 3 + _SPIN_ARGUMENT_SLOT


def _forward_fake(
    edge_vec: torch.Tensor,
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    table: torch.Tensor,
    basis_table: torch.Tensor,
    basis_matrix: torch.Tensor,
    pair_film: torch.Tensor,
    pair_mixing: torch.Tensor,
    type_embedding: torch.Tensor,
    readout_matrices: torch.Tensor,
    coupling_meta: torch.Tensor,
    coupling_entry: torch.Tensor,
    coupling_value: torch.Tensor,
    output_mean: torch.Tensor,
    output_inv_std: torch.Tensor,
    spin: torch.Tensor,
    spin_pair: torch.Tensor,
    spin_type: torch.Tensor,
    contact_edges: torch.Tensor,
    lmax: int,
    table_stride: float,
    table_max: float,
    rcut: float,
    eps: float,
    degree_floor: float,
    contact_inner: float,
    split_tensors: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    check_split_tensors(split_tensors)
    del (
        source,
        destination_row_ptr,
        table,
        basis_table,
        basis_matrix,
        pair_film,
        pair_mixing,
        readout_matrices,
        coupling_meta,
        coupling_entry,
        coupling_value,
        output_mean,
        spin_pair,
        spin_type,
        contact_edges,
        table_stride,
        table_max,
        rcut,
        eps,
        degree_floor,
        contact_inner,
    )
    return _descriptor_shapes(
        edge_vec, atype, type_embedding, output_inv_std, spin, lmax
    )


def _backward_fake(
    descriptor_gradient: torch.Tensor,
    state: torch.Tensor,
    edge_vec: torch.Tensor,
    *args: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del descriptor_gradient, state
    check_split_tensors(*args[_DESCRIPTOR_ARGUMENT_COUNT - 1 :])
    return _backward_shapes(edge_vec, args[_SPIN_SLOT])


def _backward_shapes(
    edge_vec: torch.Tensor,
    spin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the three backward outputs of one compact call, unpopulated.

    Each absent output is allocated separately, because the schema declares
    three unannotated results and two of them may not share storage.
    """
    if spin.ndim != 2:
        return (
            torch.empty_like(edge_vec),
            edge_vec.new_empty((0,), dtype=torch.float32),
            edge_vec.new_empty((0,), dtype=torch.float32),
        )
    return (
        torch.empty_like(edge_vec),
        spin.new_empty((spin.shape[0], 3)),
        torch.empty_like(edge_vec),
    )


def _check_fitting_tail(
    split_tensors: list[torch.Tensor] | None = None,
    products: int = 0,
    packed_weights: torch.Tensor | None = None,
    folded_readout: torch.Tensor | None = None,
    packed_images: torch.Tensor | None = None,
    image_scale: float = 1.0,
    force_only: bool = False,
    *,
    cpu: bool = False,
) -> None:
    if force_only and packed_images is None:
        raise RuntimeError("force_only requires reciprocal packed images")
    if cpu and packed_images is not None:
        raise RuntimeError("reciprocal packed images require CUDA")
    check_split_tensors(split_tensors)
    if products not in (0, 3, 6):
        raise RuntimeError("fitting products must be 0, 3 or 6")
    if cpu and products:
        raise RuntimeError("split fitting requires CUDA")


def _energy_force_fake(
    edge_vec: torch.Tensor,
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    source_row_ptr: torch.Tensor,
    source_order: torch.Tensor,
    n_node: torch.Tensor,
    n_local: torch.Tensor,
    atype: torch.Tensor,
    *args: Any,
) -> tuple[torch.Tensor, ...]:
    _check_fitting_tail(*args[_ENERGY_FORCE_TAIL_COUNT:])
    del source, destination_row_ptr, source_row_ptr, source_order, n_local
    spin = args[_SPIN_ARGUMENT_SLOT]
    nodes = atype.shape[0]
    frames = n_node.shape[0]
    has_spin = spin.ndim == 2
    # Each output is allocated separately, because the schema declares seven
    # unannotated results and no two of them may share storage.
    return (
        edge_vec.new_empty(frames, 1, dtype=torch.float64),
        edge_vec.new_empty(nodes, 1, dtype=torch.float64),
        edge_vec.new_empty(nodes, 3, dtype=torch.float64),
        edge_vec.new_empty(frames, 3, 3, dtype=torch.float64),
        edge_vec.new_empty(nodes, 3, 3, dtype=torch.float32),
        edge_vec.new_empty(nodes, 3, dtype=torch.float64)
        if has_spin
        else edge_vec.new_empty((0,), dtype=torch.float32),
        edge_vec.new_empty(nodes, dtype=torch.int32),
    )


def _long_range_energy_force_fake(
    edge_vec: torch.Tensor,
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    source_row_ptr: torch.Tensor,
    source_order: torch.Tensor,
    n_node: torch.Tensor,
    n_local: torch.Tensor,
    atype: torch.Tensor,
    *args: Any,
) -> tuple[torch.Tensor, ...]:
    check_split_tensors(*args[_LONG_RANGE_TAIL_COUNT:])
    del source, destination_row_ptr, source_row_ptr, source_order, n_local, args
    nodes = atype.shape[0]
    frames = n_node.shape[0]
    # Each output is allocated separately, because the schema declares six
    # unannotated results and no two of them may share storage.
    return (
        edge_vec.new_empty(frames, 1, dtype=torch.float64),
        edge_vec.new_empty(nodes, 1, dtype=torch.float64),
        edge_vec.new_empty(nodes, 3, dtype=torch.float64),
        edge_vec.new_empty(frames, 3, 3, dtype=torch.float64),
        edge_vec.new_empty(nodes, 3, 3, dtype=torch.float32),
        edge_vec.new_empty(nodes, dtype=torch.int32),
    )


def _cpu_energy_force(
    edge_vec: torch.Tensor,
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    source_row_ptr: torch.Tensor,
    source_order: torch.Tensor,
    n_node: torch.Tensor,
    n_local: torch.Tensor,
    atype: torch.Tensor,
    *args: Any,
) -> tuple[torch.Tensor, ...]:
    """Reference sequence of the fused operator, evaluated in one run.

    The force and the virial are assembled by index reduction in fp64. The
    per-atom virial is attributed to the source nodes that the source CSR
    lists, and is zero when two-entry placeholders take the place of the CSR.
    A frame whose energy or virial
    is not finite reports every force of its nodes, and every magnetic force,
    as not a number, as the CUDA operator does.
    """
    from deepmd.dpmodel.neighbor.graph import (
        frame_id_from_n_node,
        node_ownership_mask,
    )

    _check_fitting_tail(*args[_ENERGY_FORCE_TAIL_COUNT:], cpu=True)
    node_count = atype.shape[0]
    edge_storage = edge_vec.shape[0]
    device = edge_vec.device
    complete = (
        source_row_ptr.numel() == node_count + 1
        and source_order.numel() == edge_storage
    )
    if not complete and not (source_row_ptr.numel() == 2 and source_order.numel() == 2):
        raise RuntimeError(
            "dpa4c_canonical_compress_energy_force: the source CSR must hold "
            f"{node_count + 1} row pointers and {edge_storage} positions, or two "
            "entries each to decline the per-atom virial; got "
            f"{source_row_ptr.numel()} and {source_order.numel()}"
        )
    if node_count == 0:
        # An empty node axis holds no energy, force or virial: the outputs
        # take the layout of the operator with zero frame totals, as in the
        # CUDA operator.
        outputs = _energy_force_fake(
            edge_vec,
            source,
            destination_row_ptr,
            source_row_ptr,
            source_order,
            n_node,
            n_local,
            atype,
            *args,
        )
        outputs[0].zero_()
        outputs[3].zero_()
        return outputs
    real = atype >= 0
    frame_id = frame_id_from_n_node(n_node, n_total=node_count)
    mask = real & node_ownership_mask(n_node, n_local, node_count, frame_id=frame_id)
    atype = torch.where(real, atype, torch.zeros_like(atype))
    seed = mask.to(torch.float64)
    descriptor_args = (
        edge_vec,
        source,
        destination_row_ptr,
        atype,
        *args[:_DESCRIPTOR_TAIL_COUNT],
    )
    # The trailing fitting-route table, which a caller may leave to its default,
    # sets only the speed of the CUDA operator, and so do the trailing cutoffs
    # of the further blocks: the reference reads them from the records and
    # evaluates every block on the whole graph.
    ws, bs, resnets, w_head, b_head, bias_atom_e, act, _tile, pair_table = args[
        _DESCRIPTOR_TAIL_COUNT : _DESCRIPTOR_TAIL_COUNT + 9
    ]
    # The CPU reference consumes only the forward matrices.
    if len(ws) == len(bs) + 1:
        ws = ws[:-1]
    (
        _routes,
        blocks,
        halo_send,
        halo_swaps,
        communicator,
        _block_rcut,
    ) = (*args[_DESCRIPTOR_TAIL_COUNT + 9 :], *(None,) * 6)[:6]
    further = {
        "blocks_record": blocks,
        "exchange": _self_swap_exchange(
            halo_send, halo_swaps, communicator, node_count
        ),
    }
    descriptor, state = _cpu_forward(*descriptor_args, **further)
    energy, saved = torch.ops.deepmd.graph_fitting(
        descriptor, atype, ws, bs, resnets, w_head, b_head, bias_atom_e, act
    )
    gradient = torch.ops.deepmd.graph_fitting_backward(
        seed.reshape(-1, 1), saved, ws, bs, resnets, w_head, act
    )
    edge_gradient, spin_gradient, edge_spin_gradient, pair_energy = _generic_backward(
        gradient, state, *descriptor_args, pair=(pair_table, seed), **further
    )
    if pair_table.numel():
        energy = energy + pair_energy
    atom_energy = energy * seed[:, None]

    edge_index, edge_mask, _ = canonical_cpu_topology(source, destination_row_ptr)
    keep = edge_mask[:, None].to(torch.float64)
    g = edge_gradient.to(torch.float64) * keep
    vector = edge_vec.to(torch.float64)[:, None, :]
    outer = -(g[:, :, None] * vector)
    source_index, destination_index = edge_index[0], edge_index[1]
    destination_force = torch.zeros(
        node_count, 3, dtype=torch.float64, device=device
    ).index_add_(0, destination_index, g)
    force = destination_force.clone().index_add_(0, source_index, -g)
    # A force contribution that lies outside the range of the fixed-point totals
    # of the CUDA operator -- an edge onto its source, the row of a destination,
    # or the magnetic contribution of an edge onto its source -- makes its node
    # report its energy as not a number, as the CUDA operator does.
    out_of_range = (destination_force.abs() >= _FORCE_FIXED_LIMIT).any(1)
    out_of_range[source_index[(g.abs() >= _FORCE_FIXED_LIMIT).any(1)]] = True
    if spin_gradient.ndim == 2:
        spin_edges = (edge_spin_gradient.abs() * keep >= _FORCE_FIXED_LIMIT).any(1)
        out_of_range[source_index[spin_edges]] = True
    atom_energy[out_of_range] = torch.nan
    node_virial = torch.zeros(
        node_count, 3, 3, dtype=torch.float64, device=device
    ).index_add_(0, destination_index, outer)
    # Padding nodes past the last frame belong to none: they enter no frame
    # total, as in the CUDA operator.
    in_frame = torch.arange(node_count, dtype=torch.int64, device=device) < n_node.sum()
    virial = torch.zeros(
        n_node.shape[0], 3, 3, dtype=torch.float64, device=device
    ).index_add_(0, frame_id[in_frame], node_virial[in_frame])
    frame_energy = torch.zeros(
        n_node.shape[0], 1, dtype=torch.float64, device=device
    ).index_add_(0, frame_id[in_frame], atom_energy[in_frame])
    atom_virial = torch.zeros(node_count, 3, 3, dtype=torch.float64, device=device)
    if complete:
        listed = source_row_ptr[1:] - source_row_ptr[:-1]
        rows = torch.repeat_interleave(
            torch.arange(node_count, dtype=torch.int64, device=device), listed
        )
        positions = source_order[: int(source_row_ptr[-1])].to(torch.int64)
        atom_virial.index_add_(0, rows, outer[positions])
    if spin_gradient.ndim == 2:
        spin_force = torch.zeros(
            node_count, 3, dtype=torch.float64, device=device
        ).index_add_(0, source_index, edge_spin_gradient.to(torch.float64) * keep)
        force_mag = -(spin_gradient.to(torch.float64) + spin_force)
    else:
        force_mag = spin_gradient.new_empty((0,), dtype=torch.float32)
    # A fixed-point force cannot carry a non-finite value through the CUDA
    # operator, which marks the forces of a broken frame instead; padding
    # nodes past the last frame belong to none.
    broken = ~(
        torch.isfinite(frame_energy).all(1) & torch.isfinite(virial).flatten(1).all(1)
    )
    node_broken = broken[frame_id] & in_frame
    force[node_broken] = torch.nan
    if force_mag.ndim == 2:
        force_mag[node_broken] = torch.nan
    return (
        frame_energy,
        atom_energy,
        force,
        virial,
        atom_virial.to(torch.float32),
        force_mag,
        mask.to(torch.int32),
    )


# The compact ABI drops the three topology tensors of the generic ABI and its
# leading ``canonical`` flag; the remaining trailing scalars are identical.
_CANONICAL_SCALAR_COUNT = 7

#: Arguments of the compact descriptor operator: ``edge_vec``, the source
#: indices, the destination row pointers and the node types, then the
#: compression artifacts and the trailing geometry scalars.
_DESCRIPTOR_ARGUMENT_COUNT = 27

#: Magnitude in eV/Å from which a force contribution lies outside the range of
#: the fixed-point force totals of the CUDA operator (``kForceFixedLimit``).
_FORCE_FIXED_LIMIT = 2.0**30

#: Descriptor arguments that follow the node types. The fused energy-force
#: operator passes them after its own graph inputs, which insert the source
#: CSR and the frame counts before the node types.
_DESCRIPTOR_TAIL_COUNT = _DESCRIPTOR_ARGUMENT_COUNT - 4

# Fitting, route, and halo arguments between the descriptor and split tensors.
_ENERGY_FORCE_TAIL_COUNT = _DESCRIPTOR_TAIL_COUNT + 15
_LONG_RANGE_TAIL_COUNT = _DESCRIPTOR_TAIL_COUNT + 32


def _self_swap_exchange(
    send_nodes: torch.Tensor | None,
    swaps: torch.Tensor | None,
    communicator: torch.Tensor | None,
    node_count: int,
) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """Return the halo exchange of a border plan for the reference evaluation.

    The reference runs in one process, so it serves the plans of a single
    domain, whose swaps all copy rows of this process: swap by swap, the halo
    rows from the first receive take the rows of the send list, so that a
    swap may send the rows an earlier swap received. ``None`` without a plan,
    or for a plan without swaps.

    Raises
    ------
    RuntimeError
        If the plan names another rank or does not fill the halo rows.
    """
    if swaps is None or swaps.shape[0] == 0:
        return None
    if int(communicator.reshape(-1)[0]) != 0:
        raise RuntimeError(
            "dpa4c_canonical_compress_energy_force: the reference evaluation "
            "serves the border plan of a single process, but a communicator "
            "was given"
        )
    table = swaps.to(device="cpu", dtype=torch.int64).tolist()
    send = send_nodes.to(torch.int64)
    copies = []
    offset = 0
    expected = table[0][4]
    for send_rank, receive_rank, sent, received, first in table:
        if send_rank != receive_rank or sent != received or first != expected:
            raise RuntimeError(
                "dpa4c_canonical_compress_energy_force: the reference "
                "evaluation copies the halo rows of self swaps that fill the "
                f"halo in order, got the swap {(send_rank, receive_rank, sent, received, first)}"
            )
        receive = torch.arange(
            first, first + received, dtype=torch.int64, device=send.device
        )
        copies.append((receive, send[offset : offset + sent]))
        offset += sent
        expected = first + received
    if expected != node_count:
        raise RuntimeError(
            "dpa4c_canonical_compress_energy_force: the swaps of the border "
            f"plan fill the rows up to {expected} of {node_count}"
        )

    def exchange(rows: torch.Tensor) -> torch.Tensor:
        for receive, sent in copies:
            rows = rows.index_copy(
                0, receive.to(rows.device), rows[sent.to(rows.device)]
            )
        return rows

    return exchange


def _cpu_forward(
    *args: Any,
    blocks_record: torch.Tensor | None = None,
    exchange: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    from deepmd.pt_expt.kernels.dpa4c.graph_compress import (
        _reference_forward as generic_forward,
    )

    check_split_tensors(*args[_DESCRIPTOR_ARGUMENT_COUNT:])
    edge_vec, source, destination_row_ptr, atype, *tail = args[
        :_DESCRIPTOR_ARGUMENT_COUNT
    ]
    edge_index, edge_mask, destination_order = canonical_cpu_topology(
        source,
        destination_row_ptr,
    )
    return generic_forward(
        edge_vec,
        edge_index,
        edge_mask,
        destination_order,
        destination_row_ptr,
        atype,
        *tail[:-_CANONICAL_SCALAR_COUNT],
        True,
        *tail[-_CANONICAL_SCALAR_COUNT:],
        blocks_record=blocks_record,
        exchange=exchange,
    )


def _generic_backward(
    *args: Any,
    pair: tuple[torch.Tensor, torch.Tensor] | None = None,
    blocks_record: torch.Tensor | None = None,
    exchange: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the generic reference cotangents on a compact payload.

    ``pair`` is the table and the energy cotangent of an analytical pair
    potential; the compact descriptor operators carry none.
    ``blocks_record`` and ``exchange`` are those of the reference descriptor.
    The results are those of ``_reference_cotangents``.
    """
    from deepmd.pt_expt.kernels.dpa4c.graph_compress import (
        _reference_cotangents as generic_cotangents,
    )

    check_split_tensors(*args[_DESCRIPTOR_ARGUMENT_COUNT + 2 :])
    descriptor_gradient, state, edge_vec, source, destination_row_ptr, atype, *tail = (
        args[: _DESCRIPTOR_ARGUMENT_COUNT + 2]
    )
    edge_index, edge_mask, destination_order = canonical_cpu_topology(
        source,
        destination_row_ptr,
    )
    no_pair = edge_vec.new_empty(0)
    return generic_cotangents(
        descriptor_gradient,
        state,
        edge_vec,
        edge_index,
        edge_mask,
        destination_order,
        destination_row_ptr,
        atype,
        *tail[:-_CANONICAL_SCALAR_COUNT],
        True,
        *tail[-_CANONICAL_SCALAR_COUNT:],
        *((no_pair, no_pair) if pair is None else pair),
        blocks_record=blocks_record,
        exchange=exchange,
    )


def _cpu_backward(*args: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    edge_gradient, spin_gradient, edge_spin_gradient, _ = _generic_backward(*args)
    return edge_gradient, spin_gradient, edge_spin_gradient


def _cpu_backward_inplace(
    *args: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gradients = _cpu_backward(*args)
    args[1].zero_()
    return gradients


def ensure_registered() -> None:
    """Register fake and CPU implementations for compact DPA4C operators."""
    global _cpu_library
    if _cpu_library is not None or not op_available():
        return
    torch.library.register_fake("deepmd::dpa4c_canonical_compress")(_forward_fake)
    torch.library.register_fake("deepmd::dpa4c_canonical_compress_backward")(
        _backward_fake
    )
    torch.library.register_fake("deepmd::dpa4c_canonical_compress_energy_force")(
        _energy_force_fake
    )
    if long_range_op_available():
        torch.library.register_fake(
            "deepmd::dpa4c_canonical_compress_long_range_energy_force"
        )(_long_range_energy_force_fake)
    torch.library.register_fake("deepmd::dpa4c_canonical_compress_backward_inplace")(
        _backward_fake
    )
    _cpu_library = torch.library.Library("deepmd", "IMPL")
    _cpu_library.impl("dpa4c_canonical_compress", _cpu_forward, "CPU")
    _cpu_library.impl(
        "dpa4c_canonical_compress_backward",
        _cpu_backward,
        "CPU",
    )
    _cpu_library.impl(
        "dpa4c_canonical_compress_energy_force",
        _cpu_energy_force,
        "CPU",
    )
    _cpu_library.impl(
        "dpa4c_canonical_compress_backward_inplace",
        _cpu_backward_inplace,
        "CPU",
    )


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
    charge_spin: torch.Tensor | None = None,
    products: int = 0,
    packed_weights: torch.Tensor | None = None,
    folded_readout: torch.Tensor | None = None,
    packed_images: torch.Tensor | None = None,
    image_scale: float = 1.0,
    force_only: bool = False,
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

    The forces are summed in fixed point. A frame whose energy or virial is
    not finite reports every force of its nodes, and every magnetic force, as
    not a number, and so does a frame with a force contribution of 2^30 eV/Å
    or more, which lies outside the range of the sums; its node then reports
    its energy as not a number. The check covers each contribution, so a sum
    of three or more smaller ones beyond the range of 2^31 eV/Å, which no
    configuration short of three atoms within about 0.01 Å of one atom
    reaches, is not detected.

    A descriptor of several message-passing blocks evaluates every further
    block from the records of its compression. On the node set of one domain
    of a decomposed frame, whose halo nodes follow its owned nodes, the
    operator then refreshes the features of the halo nodes that the further
    blocks read through ``border`` and evaluates the owned nodes alone: their
    energies, the per-node virials of the edges they own, and the force of
    every edge they own on both of its nodes, so that the forces on the halo
    nodes are the contributions of this domain, which the caller folds onto
    their owners.

    Parameters
    ----------
    descriptor
        Compressed pt_expt DPA4C descriptor.
    fitting
        Eligible pt_expt energy fitting network.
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
        (``deepmd.pt_expt.kernels.fitting_routes``). ``None`` or an empty
        table leaves the routes to the rules of the operator.
    border
        Border plan of the node set for a descriptor of several blocks, whose
        owned nodes are the leading ``n_local`` nodes of its single frame, or
        ``None`` for a node set without halo nodes. A descriptor of one block
        takes none.
    charge_spin
        Optional per-frame electronic state from the canonical interface.
        Compressed DPA4C reads the state folded into its tables instead.
    products
        Zero for FP32 fitting, three or six for split CUDA products.
    packed_weights
        Precomputed split weights of an immutable fitting.
    folded_readout
        Terminal projection folded into the first split layer at export.
    packed_images
        Optional contiguous CUDA int32 rows of shape ``(images, 4)`` for
        reciprocal single-block graphs without spin, contact clamps,
        pair potentials or a source CSR. Each row stores three integer
        coordinates and the model index of the owner. The first N rows
        represent the model nodes in order. Additional images may share
        owners. The 32-bit sources address these rows in reciprocal lists.
        Their displacements replace the values of ``graph.edge_vec``.
    image_scale
        Length per integer coordinate in angstroms. Differences wrap as
        signed 32-bit integers and must represent the desired physical bond.
    force_only
        Return forces from the packed scan, with zero energies and virials.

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
    from deepmd.pt_expt.kernels.dpa4c.graph_compress import (
        compressed_operator_arguments,
        mega_eligible,
    )
    from deepmd.pt_expt.kernels.graph_fitting import (
        ensure_registered as ensure_fitting_registered,
    )
    from deepmd.pt_expt.kernels.graph_fitting import (
        fitting_operator_arguments,
        node_tile,
    )

    ensure_registered()
    ensure_fitting_registered()
    if not mega_eligible(descriptor):
        raise ValueError("model is not eligible for compact canonical DPA4C inference")
    if border is not None and not descriptor.attentions:
        raise ValueError(
            "a border plan serves the further message-passing blocks, but the "
            "descriptor has one block"
        )

    network = fitting_operator_arguments(fitting, inference=True)
    return torch.ops.deepmd.dpa4c_canonical_compress_energy_force(
        graph.edge_vec,
        graph.source,
        graph.destination_row_ptr,
        graph.source_row_ptr,
        graph.source_order,
        graph.n_node,
        graph.n_local,
        atype,
        *compressed_operator_arguments(descriptor, spin),
        int(descriptor.lmax),
        *descriptor._compression_scalars,
        network.canonical_weights(),
        network.biases,
        network.residuals,
        network.head_weight,
        network.head_bias,
        atom_bias.to(torch.float64).contiguous(),
        network.activation,
        node_tile(),
        graph.edge_vec.new_empty(0) if pair_table is None else pair_table,
        # No table is passed as None rather than as an empty list: the
        # AOTInductor proxy executor of torch 2.13 and earlier hands a
        # serialized empty int list to the operator as None.
        list(fitting_routes) if fitting_routes else None,
        descriptor.compress_blocks if descriptor.attentions else None,
        *(
            (None, None, None)
            if border is None
            else (border.send_nodes, border.swaps, border.communicator)
        ),
        [float(cutoff) for cutoff in descriptor.block_rcut[1:]]
        if descriptor.attentions
        else None,
        None,
        products,
        packed_weights if products else None,
        folded_readout if products else None,
        packed_images,
        image_scale,
        force_only,
    )


def evaluate(
    model: Any,
    route: CanonicalRoute,
    graph: CanonicalGraph,
    atype: torch.Tensor,
    atom_bias: torch.Tensor,
    *,
    do_atomic_virial: bool,
    spin: torch.Tensor | None = None,
    charge_spin: torch.Tensor | None = None,
    coord: torch.Tensor | None = None,
    communicator: torch.Tensor | None = None,
    box: torch.Tensor | None = None,
    border: BorderPlan | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
]:
    """Evaluate compressed DPA4C through the canonical engine interface."""
    from deepmd.pt_expt.kernels.fitting_routes import (
        fitting_routes,
    )
    from deepmd.pt_expt.model.graph_lower import (
        ReadoutMode,
    )

    assert route.parts is not None
    learned, pair_potential = route.parts
    descriptor = learned.descriptor
    fitting = learned.fitting_net
    tables = fitting_routes(route)
    pair_table = None if pair_potential is None else pair_potential.pair_table

    def fused_graph() -> CanonicalGraph:
        # The two-entry source-CSR placeholder suppresses the source virial pass.
        if do_atomic_virial:
            return graph
        return dataclasses.replace(
            graph,
            source_row_ptr=graph.source_row_ptr.new_zeros(2),
            source_order=graph.source_order.new_zeros(2),
        )

    if route.readout is not None:
        from deepmd.pt_expt.kernels.dpa4c.canonical_long_range import (
            dpa4c_canonical_compress_long_range_energy_force,
            dpa4c_canonical_long_range_energy_force,
        )

        assert coord is not None
        if route.readout is ReadoutMode.FUSED:
            # Each fitted scalar network contributes one route table to the
            # traced program. The operator derives ownership from frame counts.
            energy, atom_energy, force, virial, atom_virial, mask = (
                dpa4c_canonical_compress_long_range_energy_force(
                    descriptor,
                    fitting,
                    learned.long_range,
                    fused_graph(),
                    atype,
                    coord,
                    communicator,
                    box,
                    atom_bias,
                    *tables,
                    border=border,
                    pair_table=pair_table,
                    charge_spin=charge_spin,
                )
            )
        else:
            if border is not None:
                raise ValueError(
                    "a border plan serves further message-passing blocks, "
                    "which the composition of long-range operators does "
                    "not evaluate"
                )
            atype, output_mask = model.atomic_model._prepare_graph_nodes(
                graph.n_node,
                graph.n_local,
                atype,
                graph.edge_vec,
            )
            mask = output_mask.to(torch.int32)
            energy, atom_energy, force, virial, atom_virial = (
                dpa4c_canonical_long_range_energy_force(
                    descriptor,
                    fitting,
                    learned.long_range,
                    graph,
                    atype,
                    coord,
                    communicator,
                    box,
                    output_mask,
                    atom_bias,
                    do_atomic_virial,
                    charge_spin=charge_spin,
                )
            )
        return energy, atom_energy, force, virial, atom_virial, None, mask

    # The fused operator derives the ownership mask from the frame counts
    # itself, so nothing runs on the node axis around it.
    packed = route.packed_weights or _SplitFitting()
    energy, atom_energy, force, virial, atom_virial, force_mag, mask = (
        dpa4c_canonical_compress_energy_force(
            descriptor,
            fitting,
            fused_graph(),
            atype,
            atom_bias,
            spin,
            pair_table,
            *tables,
            border=border,
            charge_spin=charge_spin,
            products=packed.products,
            packed_weights=packed.weights,
            folded_readout=packed.readout,
        )
    )
    return energy, atom_energy, force, virial, atom_virial, force_mag, mask
