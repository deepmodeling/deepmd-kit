# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compact canonical deployment path for compressed DPA4C."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.neighbor.graph import (
    K_GRID,
)
from deepmd.execution.kernels.dispatch import (
    backend_device_type,
    bind_operator,
    fused_energy_force_enabled,
    operator_available,
)
from deepmd.execution.neighbor.canonical_graph import (
    canonical_cpu_topology,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)

from . import (
    profile,
)
from .reference import (
    ReferenceInputs,
)
from .shapes import (
    SCALAR_COUNT,
    SPIN_ARGUMENT_SLOT,
    TABLE_COUNT,
    backward_shapes,
    check_split_tensors,
    descriptor_shapes,
)
from .tables import (
    compressed_operator_arguments,
    mega_eligible,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.execution.geometry.communication import (
        BorderPlan,
    )
    from deepmd.execution.neighbor.canonical_graph import (
        CanonicalGraph,
    )
    from deepmd.execution.programs.contract import (
        CanonicalRoute,
        ModelParts,
    )

NAME = "dpa4c"
RUNTIME_CONSTANT_FOLDING = True
live_enabled = fused_energy_force_enabled


def _canonical_layout(
    atomic_model: Any,
    parts: ModelParts | None,
    *,
    device: torch.device,
    as_compressed: bool,
    required: bool,
) -> CanonicalRoute | str:
    """Choose the compact operator layout or return the failing condition.

    The compact ABI keeps the neighbor list on the device in a CUDA/Kokkos
    deployment. A CPU deployment uses the generic graph operators. The CPU
    reference for the compact ABI supports tracing and numerical comparisons.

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
    required
        Whether the descriptor or its readout requires fused force assembly.

    Returns
    -------
    CanonicalRoute or str
        The source ordering and fitting networks consumed by the operator,
        or the first condition that prevents the model from using it.
    """
    from deepmd.execution.kernels.fitting.graph import (
        fitting_rejection,
    )
    from deepmd.execution.programs.contract import (
        CanonicalRoute,
        CanonicalStatus,
        ReadoutMode,
        resolve_readout,
    )

    if not is_nvidia(device):
        return (
            "the compact canonical operators run on CUDA devices with an NVIDIA "
            "build of PyTorch"
        )
    if parts is None:
        return (
            "the composition cannot be fused into one DPA4C energy model "
            "and an optional pair potential"
        )
    descriptor = parts.learned.descriptor
    fitting = parts.learned.fitting_net
    if getattr(descriptor, "exclude_types", None):
        return "the descriptor excludes type pairs"
    if getattr(atomic_model, "pair_excl", None) is not None:
        return "the model excludes type pairs (pair_exclude_types)"
    if getattr(atomic_model, "atom_excl", None) is not None:
        return "the model excludes atom types (atom_exclude_types)"
    if not mega_eligible(descriptor):
        return "the fused kernels are not compiled for the descriptor profile"
    if not profile.cuda_shape_available(descriptor):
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
    # The split descriptor operator produces a single invariant block. Its
    # pullback supplies edge derivatives without pair or magnetic responses.
    split = parts.pair is None and not required and descriptor.spin is None
    reason = fitting_rejection(fitting, gated=False)
    if reason is not None and not split:
        return f"the operator cannot fuse the energy fitting because {reason}"
    mode = ReadoutMode.FUSED if reason is None else ReadoutMode.COMPOSED
    readout = None
    heads = ()
    if parts.learned.has_long_range():
        coupling = resolve_readout(
            parts,
            as_compressed=as_compressed,
            fused=mode is ReadoutMode.FUSED and long_range_op_available(),
            composed=split,
            vectors=descriptor.supports_compressed_l1(),
            charge_input=False,
        )
        if isinstance(coupling, str):
            return coupling
        readout, heads = coupling
        if readout is ReadoutMode.COMPOSED and not operator_available(
            "graph_fitting_energy_gradient"
        ):
            mode = ReadoutMode.COMPOSED
    elif not op_available():
        if not split:
            return (
                "the loaded library lacks the compact canonical operators "
                "for deepmd::dpa4c_canonical_compress_energy_force"
            )
        mode = ReadoutMode.COMPOSED

    if mode is ReadoutMode.COMPOSED and (
        fitting.numb_fparam
        or fitting.numb_aparam
        or fitting.needs_vacuum_descriptor()
        or fitting.has_experts()
    ):
        return "the energy fitting requires inputs absent from the compact graph"
    composed = ReadoutMode.COMPOSED in (mode, readout)
    if composed:
        for name in (
            "dpa4c_canonical_compress",
            "dpa4c_canonical_compress_backward_inplace",
            "canonical_edge_force_virial",
            "frame_scalar_sum",
        ):
            if not operator_available(name):
                return f"the composed readout requires deepmd::{name}"
    return CanonicalRoute(
        status=CanonicalStatus.SELECTED,
        required=required,
        requires_source_csr=composed,
        requires_reciprocal=bool(atomic_model.has_message_passing()),
        fitting=mode,
        readout=readout,
        fitting_networks=() if composed else (fitting, *heads),
    )


def requires_canonical_compression(
    descriptor: Any, *, device: torch.device | None = None
) -> bool:
    """Identify a compressed descriptor that requires a fused graph.

    The generic operators evaluate one block without additive site energy.
    A portable graph can execute the original equations for other layouts only
    when the snapshot has no folded charge tables to update.
    """
    target_type = backend_device_type() if device is None else torch.device(device).type
    return (descriptor.has_message_passing() or descriptor.has_additive_energy()) and (
        is_nvidia(target_type) or descriptor.has_chg_spin_ebd()
    )


def check_canonical(
    model: Any,
    *,
    parts: ModelParts | None,
    descriptor: Any,
    device: torch.device,
    as_compressed: bool,
    live: bool = False,
) -> CanonicalRoute:
    """Resolve compact canonical selection, fallback, or rejection for DPA4C.

    Multi-block compression on CUDA requires the compact operators. A
    portable multiblock graph cannot use folded charge tables. Compression
    must also preserve the features required by each model term.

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
    live
        Respect the inference kernel policy and the original reciprocal grid.

    Returns
    -------
    CanonicalRoute
        ``SELECTED`` when the compact canonical operators serve the model,
        ``REJECTED`` with a diagnostic when compressed deployment cannot
        safely fall back, or ``FALLBACK`` otherwise.
    """
    from deepmd.execution.programs.contract import (
        CanonicalRoute,
        CanonicalStatus,
    )

    if not (as_compressed or descriptor.compress):
        return CanonicalRoute(status=CanonicalStatus.FALLBACK)

    atomic = model.atomic_model
    # The compact periodic readout uses PME. An explicit reciprocal sum
    # switches to a mesh only when the model is frozen.
    if live and K_GRID in atomic.required_topologies():
        return CanonicalRoute(
            status=CanonicalStatus.FALLBACK,
            reason="Explicit reciprocal sums require the ordinary graph. "
            "Use a PME model for compact evaluation.",
        )
    if (reason := atomic.compression_feature_error()) is not None:
        return CanonicalRoute(
            status=CanonicalStatus.REJECTED,
            reason=f"{reason} Deploy the uncompressed model.",
        )
    required = requires_canonical_compression(descriptor, device=device)
    layout = _canonical_layout(
        atomic, parts, device=device, as_compressed=as_compressed, required=required
    )
    if isinstance(layout, CanonicalRoute):
        return layout
    # Live evaluation can use the original network at its bound charge
    # state. A deployment must be able to rebuild and consume the tables.
    if required and not live:
        if descriptor.has_message_passing():
            feature = "multiple message-passing blocks (`n_blocks` > 1)"
        else:
            feature = "an additive site energy"
        return CanonicalRoute(
            status=CanonicalStatus.REJECTED,
            reason=(
                f"A compressed DPA4C model with {feature} "
                "requires the compact canonical operators "
                f"for this deployment: {layout}. "
                "Deploy the uncompressed archive."
            ),
        )
    return CanonicalRoute(status=CanonicalStatus.FALLBACK, reason=layout)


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
    """Whether the target implements the short-range energy-force operator."""
    return operator_available("dpa4c_canonical_compress_energy_force")


def long_range_op_available() -> bool:
    """Whether the target implements the fused long-range operator."""
    return operator_available("dpa4c_canonical_compress_long_range_energy_force")


# The compact descriptor takes the edge vectors, source indices, destination
# pointers and node types before its tables. The fused operators insert the
# source CSR and frame counts before the node types.
_DESCRIPTOR_TAIL_COUNT = TABLE_COUNT + SCALAR_COUNT
_DESCRIPTOR_ARGUMENT_COUNT = 4 + _DESCRIPTOR_TAIL_COUNT
_ENERGY_FORCE_TAIL_COUNT = _DESCRIPTOR_TAIL_COUNT + 15
_LONG_RANGE_TAIL_COUNT = _DESCRIPTOR_TAIL_COUNT + 32

# Single-contribution limit in eV/Å for the CUDA fixed-point force sums.
_FORCE_FIXED_LIMIT = 2.0**30
_FORCE_FIXED_TOTAL_LIMIT = 2.0**31


def _force_out_of_range(values: torch.Tensor, limit: float) -> torch.Tensor:
    return (~(values.abs() < limit)).any(1)


def _total_out_of_range(total: torch.Tensor) -> torch.Tensor:
    limit = _FORCE_FIXED_TOTAL_LIMIT
    return ((total < -limit) | (total >= limit)).any(1)


def _forward_fake(
    edge_vec: torch.Tensor,
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    *tail: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    check_split_tensors(*tail[_DESCRIPTOR_TAIL_COUNT:])
    return descriptor_shapes(edge_vec, atype, tail[:TABLE_COUNT], tail[TABLE_COUNT])


def _backward_fake(
    descriptor_gradient: torch.Tensor,
    state: torch.Tensor,
    edge_vec: torch.Tensor,
    *args: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    check_split_tensors(*args[_DESCRIPTOR_ARGUMENT_COUNT - 1 :])
    return backward_shapes(edge_vec, args[3 + SPIN_ARGUMENT_SLOT])


def _energy_force_shapes(
    edge_vec: torch.Tensor,
    n_node: torch.Tensor,
    atype: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Allocate independent energy, force, virial and mask outputs."""
    nodes = atype.shape[0]
    frames = n_node.shape[0]
    return (
        edge_vec.new_empty(frames, 1, dtype=torch.float64),
        edge_vec.new_empty(nodes, 1, dtype=torch.float64),
        edge_vec.new_empty(nodes, 3, dtype=torch.float64),
        edge_vec.new_empty(frames, 3, 3, dtype=torch.float64),
        edge_vec.new_empty(nodes, 3, 3, dtype=torch.float32),
        edge_vec.new_empty(nodes, dtype=torch.int32),
    )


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
    check_split_tensors(*args[_ENERGY_FORCE_TAIL_COUNT:])
    return _short_range_shapes(edge_vec, n_node, atype, args[SPIN_ARGUMENT_SLOT])


def _short_range_shapes(
    edge_vec: torch.Tensor,
    n_node: torch.Tensor,
    atype: torch.Tensor,
    spin: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Insert the magnetic force before the ownership mask for short-range models."""
    *values, mask = _energy_force_shapes(edge_vec, n_node, atype)
    magnetic = (
        edge_vec.new_empty(atype.shape[0], 3, dtype=torch.float64)
        if spin.ndim == 2
        else edge_vec.new_empty((0,), dtype=torch.float32)
    )
    return (*values, magnetic, mask)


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
    return _energy_force_shapes(edge_vec, n_node, atype)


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
    A nonfinite frame energy or virial sets all forces of that frame to NaN,
    including magnetic forces.
    """
    from deepmd.dpmodel.neighbor.graph import (
        frame_id_from_n_node,
        node_ownership_mask,
    )

    check_split_tensors(*args[_ENERGY_FORCE_TAIL_COUNT:])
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
        # An empty node axis still requires zero frame totals.
        outputs = _short_range_shapes(edge_vec, n_node, atype, args[SPIN_ARGUMENT_SLOT])
        outputs[0].zero_()
        outputs[3].zero_()
        return outputs
    real = atype >= 0
    frame_id = frame_id_from_n_node(n_node, n_total=node_count)
    mask = real & node_ownership_mask(n_node, n_local, node_count, frame_id=frame_id)
    atype = torch.where(real, atype, torch.zeros_like(atype))
    seed = mask.to(torch.float64)
    # The reference reads cutoffs from the block records and uses only
    # forward fitting matrices. The tile and routes apply to CUDA kernels.
    ws, bs, resnets, w_head, b_head, bias_atom_e, act, _tile, pair_table = args[
        _DESCRIPTOR_TAIL_COUNT : _DESCRIPTOR_TAIL_COUNT + 9
    ]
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
    inputs = _cpu_inputs(
        edge_vec,
        source,
        destination_row_ptr,
        atype,
        *args[:_DESCRIPTOR_TAIL_COUNT],
        blocks_record=blocks,
        exchange=_self_swap_exchange(halo_send, halo_swaps, communicator, n_local),
    )
    descriptor = inputs.descriptor()
    energy, saved = torch.ops.deepmd.graph_fitting(
        descriptor, atype, ws, bs, resnets, w_head, b_head, bias_atom_e, act
    )
    gradient = torch.ops.deepmd.graph_fitting_backward(
        seed.reshape(-1, 1), saved, ws, bs, resnets, w_head, act
    )
    edge_gradient, spin_gradient, edge_spin_gradient, pair_energy = inputs.cotangents(
        gradient, pair_table, seed
    )
    if pair_table.numel():
        energy = energy + pair_energy
    atom_energy = energy * seed[:, None]

    keep = inputs.edge_mask[:, None].to(torch.float64)
    g = edge_gradient.to(torch.float64) * keep
    vector = edge_vec.to(torch.float64)[:, None, :]
    outer = -(g[:, :, None] * vector)
    source_index, destination_index = inputs.edge_index
    destination_force = torch.zeros(
        node_count, 3, dtype=torch.float64, device=device
    ).index_add_(0, destination_index, g)
    force = destination_force.clone().index_add_(0, source_index, -g)
    # The fixed-point sums include edge contributions and destination
    # row totals. The on-site spin gradient enters after conversion to fp64.
    out_of_range = _force_out_of_range(destination_force, _FORCE_FIXED_LIMIT)
    out_of_range |= _total_out_of_range(force)
    out_of_range[source_index[_force_out_of_range(g, _FORCE_FIXED_LIMIT)]] = True
    if spin_gradient.ndim == 2:
        spin_edges = edge_spin_gradient.to(torch.float64) * keep
        spin_force = torch.zeros_like(force).index_add_(0, source_index, spin_edges)
        out_of_range |= _total_out_of_range(spin_force)
        outside = _force_out_of_range(spin_edges, _FORCE_FIXED_LIMIT)
        out_of_range[source_index[outside]] = True
        force_mag = -(spin_gradient.to(torch.float64) + spin_force)
    else:
        force_mag = spin_gradient.new_empty((0,), dtype=torch.float32)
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


def _self_swap_exchange(
    send_nodes: torch.Tensor | None,
    swaps: torch.Tensor | None,
    communicator: torch.Tensor | None,
    n_local: torch.Tensor,
) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """Use the common border exchange and its adjoint for a single CPU domain."""
    from deepmd.execution.geometry.communication import (
        BorderPlan,
    )

    if swaps is None and send_nodes is None and communicator is None:
        return None
    if swaps is None or send_nodes is None or communicator is None:
        raise RuntimeError(
            "A border plan requires send nodes, swaps and a communicator."
        )
    if communicator.numel() != 1 or int(communicator.item()) != 0:
        raise RuntimeError(
            "The CPU reference requires a single domain and a zero communicator."
        )
    if swaps.numel() == 0:
        return None
    if n_local.numel() != 1 or swaps.ndim != 2 or swaps.shape[1] != 5:
        raise RuntimeError("A halo requires one frame and a five-column swap table.")
    if int(swaps[0, 4]) != int(n_local[0]):
        raise RuntimeError("The first halo row must follow the owned nodes.")
    return BorderPlan(send_nodes, swaps, communicator).exchange


def _cpu_inputs(
    edge_vec: torch.Tensor,
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    *tail: Any,
    blocks_record: torch.Tensor | None = None,
    exchange: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> ReferenceInputs:
    """Decode the compact topology and table arguments for the CPU reference."""
    edge_index, edge_mask, _ = canonical_cpu_topology(source, destination_row_ptr)
    return ReferenceInputs.from_tables(
        edge_vec,
        edge_index,
        edge_mask,
        atype,
        *tail,
        blocks_record=blocks_record,
        exchange=exchange,
    )


def _cpu_forward(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
    check_split_tensors(*args[_DESCRIPTOR_ARGUMENT_COUNT:])
    return _cpu_inputs(*args[:_DESCRIPTOR_ARGUMENT_COUNT]).forward()


def _cpu_backward(
    descriptor_gradient: torch.Tensor,
    state: torch.Tensor,
    *args: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    check_split_tensors(*args[_DESCRIPTOR_ARGUMENT_COUNT:])
    inputs = _cpu_inputs(*args[:_DESCRIPTOR_ARGUMENT_COUNT])
    return inputs.cotangents(descriptor_gradient)[:3]


def _cpu_backward_inplace(
    *args: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gradients = _cpu_backward(*args)
    args[1].zero_()
    return gradients


bind_operator("dpa4c_canonical_compress", _forward_fake, _cpu_forward)
bind_operator("dpa4c_canonical_compress_backward", _backward_fake, _cpu_backward)
bind_operator(
    "dpa4c_canonical_compress_backward_inplace",
    _backward_fake,
    _cpu_backward_inplace,
)
bind_operator(
    "dpa4c_canonical_compress_energy_force", _energy_force_fake, _cpu_energy_force
)
bind_operator(
    "dpa4c_canonical_compress_long_range_energy_force",
    _long_range_energy_force_fake,
)


def fused_arguments(
    descriptor: Any,
    fitting: Any,
    graph: CanonicalGraph,
    atype: torch.Tensor,
    atom_bias: torch.Tensor,
    spin: torch.Tensor | None = None,
) -> tuple:
    """Pack the common graph, descriptor and energy head of both fused operators."""
    from deepmd.execution.kernels.fitting.graph import (
        fitting_operator_arguments,
        node_tile,
    )

    network = fitting_operator_arguments(fitting, gated=False)
    return (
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
        *network.canonical_head(atom_bias),
        node_tile(),
    )


def attention_arguments(
    descriptor: Any, border: BorderPlan | None
) -> tuple[torch.Tensor | None, list[float] | None]:
    """Supply the packed attention blocks and their cutoffs for a compact graph."""
    if descriptor.attentions:
        return descriptor.compress_blocks, [float(r) for r in descriptor.block_rcut[1:]]
    if border is not None:
        raise ValueError("A border plan requires n_blocks > 1.")
    return None, None


def operator_routes(routes: list[int] | None) -> list[int] | None:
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

    A contribution with magnitude at least 2^30 or a fixed-point total
    outside [-2^31, 2^31) marks the node energy as NaN. These bounds apply
    in eV/Å to spatial forces and in eV/μB to edge magnetic forces before
    adding the on-site term. A nonfinite frame energy or virial sets all
    forces in that frame to NaN, including magnetic forces.

    In each domain, halo nodes follow owned nodes. Before each subsequent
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
        (``deepmd.execution.kernels.fitting.gpu.nv.fitting_routes``). An empty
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
    if not mega_eligible(descriptor):
        raise ValueError("model is not eligible for compact canonical DPA4C inference")
    blocks, cutoffs = attention_arguments(descriptor, border)
    return torch.ops.deepmd.dpa4c_canonical_compress_energy_force(
        *fused_arguments(descriptor, fitting, graph, atype, atom_bias, spin),
        graph.edge_vec.new_empty(0) if pair_table is None else pair_table,
        operator_routes(fitting_routes),
        blocks,
        *(
            (None, None, None)
            if border is None
            else (border.send_nodes, border.swaps, border.communicator)
        ),
        cutoffs,
    )


def evaluate(
    model: Any,
    route: CanonicalRoute,
    graph: CanonicalGraph,
    atype: torch.Tensor,
    atom_bias: torch.Tensor | None,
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
    from deepmd.execution.kernels.fitting.gpu.nv.fitting_routes import (
        fitting_routes,
    )
    from deepmd.execution.programs.contract import (
        ReadoutMode,
    )

    from .readout import (
        composed_energy_force,
        dpa4c_canonical_compress_long_range_energy_force,
    )

    assert route.parts is not None
    learned, pair_potential = route.parts
    if ReadoutMode.COMPOSED in (route.fitting, route.readout):
        if border is not None:
            raise ValueError("The composed readout does not support border exchange.")
        atype, ownership = model.atomic_model._prepare_graph_nodes(
            graph.n_node, graph.n_local, atype, graph.edge_vec
        )
        energy, atom_energy, force, virial, atom_virial = composed_energy_force(
            model.atomic_model,
            learned,
            graph,
            atype,
            ownership,
            atom_bias,
            do_atomic_virial,
            coord,
            communicator,
            box,
        )
        return energy, atom_energy, force, virial, atom_virial, None, ownership.int()

    assert atom_bias is not None
    descriptor = learned.descriptor
    fitting = learned.fitting_net
    tables = fitting_routes(route)
    pair_table = None if pair_potential is None else pair_potential.pair_table
    if not do_atomic_virial:
        graph = graph.without_source_csr()
    if route.readout is ReadoutMode.FUSED:
        assert coord is not None
        energy, atom_energy, force, virial, atom_virial, mask = (
            dpa4c_canonical_compress_long_range_energy_force(
                descriptor,
                fitting,
                learned.long_range,
                graph,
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
        return energy, atom_energy, force, virial, atom_virial, None, mask

    energy, atom_energy, force, virial, atom_virial, force_mag, mask = (
        dpa4c_canonical_compress_energy_force(
            descriptor,
            fitting,
            graph,
            atype,
            atom_bias,
            spin,
            pair_table,
            *tables,
            border,
        )
    )
    return energy, atom_energy, force, virial, atom_virial, force_mag, mask
