# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compact canonical deployment path for compressed DPA4C."""

from __future__ import (
    annotations,
)

from copy import (
    deepcopy,
)
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.descriptor.dpa4c.compression.profile import (
    supports_compression_profile,
)
from deepmd.execution.kernels.matching.composition import (
    fused_energy_force_enabled,
)
from deepmd.execution.kernels.matching.registration import (
    operator_available,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
    is_nvidia,
)

from . import (
    availability,
)
from .readout import (
    composed_energy_force,
    dpa4c_canonical_compress_energy_force,
    dpa4c_canonical_compress_long_range_energy_force,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.execution.exchange.local import (
        BorderPlan,
    )
    from deepmd.execution.geometry.compact import (
        CanonicalGraph,
    )
    from deepmd.execution.kernels.matching.compact import (
        CanonicalRoute,
        ModelParts,
    )
    from deepmd.execution.kernels.readout.fitting import (
        FittingArguments,
    )

NAME = "dpa4c"
RUNTIME_CONSTANT_FOLDING = True
live_enabled = fused_energy_force_enabled


def _canonical_layout(
    model: Any,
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
    model
        Enclosing model, checked for built-in dispatch and module hooks.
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
    from deepmd.dpmodel.composition.evaluation.selection import (
        BUILTIN_ATOMIC_MODELS,
        BUILTIN_MODELS,
    )
    from deepmd.execution.compile.capture import (
        has_module_hooks,
    )
    from deepmd.execution.kernels.matching.compact import (
        CanonicalRoute,
        CanonicalStatus,
        ReadoutMode,
        resolve_readout,
    )
    from deepmd.execution.kernels.readout.fitting import (
        fitting_rejection,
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
    if (
        type(model) not in BUILTIN_MODELS
        or type(atomic_model) not in BUILTIN_ATOMIC_MODELS
        or type(parts.learned) not in BUILTIN_ATOMIC_MODELS
        or has_module_hooks(*model.modules())
    ):
        return "the model uses custom components or module hooks"
    descriptor = parts.learned.descriptor
    fitting = parts.learned.fitting_net
    if getattr(descriptor, "exclude_types", None):
        return "the descriptor excludes type pairs"
    if getattr(atomic_model, "pair_excl", None) is not None:
        return "the model excludes type pairs (pair_exclude_types)"
    if getattr(atomic_model, "atom_excl", None) is not None:
        return "the model excludes atom types (atom_exclude_types)"
    if not supports_compression_profile(descriptor):
        return "the descriptor does not match a supported DPA4C compression profile"
    if parts.pair is not None and (
        parts.pair.precision != "float32"
        or parts.pair.pair_table.dtype != torch.float32
    ):
        precision = (
            parts.pair.precision
            if parts.pair.precision != "float32"
            else str(parts.pair.pair_table.dtype).removeprefix("torch.")
        )
        return (
            f"the analytical pair potential uses {precision} precision "
            "rather than float32"
        )
    if not availability.cuda_shape_available(descriptor):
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
        Use the source model at its bound charge state.

    Returns
    -------
    CanonicalRoute
        ``SELECTED`` when the compact canonical operators serve the model,
        ``REJECTED`` with a diagnostic when compressed deployment cannot
        safely fall back, or ``FALLBACK`` otherwise.
    """
    from deepmd.execution.kernels.matching.compact import (
        CanonicalRoute,
        CanonicalStatus,
    )

    if not (as_compressed or descriptor.compress):
        return CanonicalRoute(status=CanonicalStatus.FALLBACK)

    atomic = model.atomic_model
    if (reason := atomic.compression_feature_error()) is not None:
        return CanonicalRoute(
            status=CanonicalStatus.REJECTED,
            reason=f"{reason} Deploy the uncompressed model.",
        )
    required = requires_canonical_compression(descriptor, device=device)
    layout = _canonical_layout(
        model,
        atomic,
        parts,
        device=device,
        as_compressed=as_compressed,
        required=required,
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


def prepare_weights(
    route: CanonicalRoute, *, snapshot: bool
) -> tuple[FittingArguments, ...] | None:
    """Keep forward and backward matrices together on an isolated route."""
    if not snapshot:
        return None
    from deepmd.execution.kernels.readout.fitting import (
        fitting_operator_arguments,
    )

    return tuple(
        fitting_operator_arguments(deepcopy(network), gated=False, prepack=True)
        for network in route.fitting_networks
    )


def fitting_workload(
    descriptor: Any, tile: int, limit: int
) -> tuple[int, Callable[[Any], Callable[..., Any]]]:
    """Measure both energy and charge heads in the first compact block.

    Both operators run at most one node tile per fitting call. An untiled
    operator measures up to the sampling limit.
    """
    block = _FittingBlock(
        descriptor.radial_modes, descriptor.compress_basis_table.numel() > 0
    )
    return (tile if tile > 0 else limit), block


@dataclass(frozen=True)
class _FittingBlock:
    """Include the radial scan of the measured block in the fitting cache key."""

    radial_modes: int
    low_rank: bool

    def __call__(self, descriptor: Any) -> Callable[..., Any]:
        """Restrict the benchmark copy to the first compact block."""
        descriptor.n_blocks = 1
        descriptor.attentions = torch.nn.ModuleList()
        return dpa4c_canonical_compress_energy_force


def op_available() -> bool:
    """Whether the target implements the short-range energy-force operator."""
    return operator_available("dpa4c_canonical_compress_energy_force")


def long_range_op_available() -> bool:
    """Whether the target implements the fused long-range operator."""
    return operator_available("dpa4c_canonical_compress_long_range_energy_force")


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
    from deepmd.execution.kernels.device.nv.readout.routes import (
        fitting_routes,
    )
    from deepmd.execution.kernels.matching.compact import (
        ReadoutMode,
    )

    assert route.parts is not None
    learned, pair_potential = route.parts
    if ReadoutMode.COMPOSED in (route.fitting, route.readout):
        if border is not None:
            raise ValueError("The composed readout does not support border exchange.")
        atype, _, ownership = model.atomic_model._prepare_graph_nodes(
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
    heads = route.packed_weights or route.fitting_networks
    fitting = heads[0]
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
                charge_fitting=heads[1],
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
