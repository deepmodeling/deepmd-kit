# SPDX-License-Identifier: LGPL-3.0-or-later
"""CUDA bindings for compact canonical compressed DPA1 deployment."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.pt_expt.kernels.utils import (
    backend_device_type,
)

if TYPE_CHECKING:
    from deepmd.pt_expt.model.graph_lower import (
        CanonicalCheck,
    )
    from deepmd.pt_expt.utils.canonical_graph import (
        BorderPlan,
        CanonicalGraph,
    )

NAME = "dpa1"
USES_FITTING_ROUTES = False
RUNTIME_CONSTANT_FOLDING = True

__all__ = [
    "NAME",
    "RUNTIME_CONSTANT_FOLDING",
    "USES_FITTING_ROUTES",
    "canonical_model_eligible",
    "check_canonical",
    "dpa1_canonical_compress_energy_force",
    "ensure_registered",
    "evaluate",
    "op_available",
    "requires_reciprocal",
    "requires_source_csr",
]

_cpu_library: torch.library.Library | None = None


def canonical_model_eligible(
    model: Any,
    *,
    device: torch.device | None = None,
) -> bool:
    """Return whether a model can use the no-mask compact deployment ABI."""
    target_type = backend_device_type() if device is None else torch.device(device).type
    if target_type != "cuda":
        return False
    atomic_model = getattr(model, "atomic_model", None)
    descriptor = getattr(atomic_model, "descriptor", None)
    fitting = getattr(atomic_model, "fitting_net", None)
    if descriptor is None or fitting is None:
        return False
    if not descriptor.get_geo_compress():
        return False
    eligible = getattr(descriptor, "_fused_eligible", None)
    if not callable(eligible) or not bool(eligible("cuda")):
        return False
    if atomic_model.pair_excl is not None:
        return False
    if getattr(atomic_model, "atom_excl", None) is not None:
        return False
    from deepmd.pt_expt.kernels.cuda.dpa1.graph_compress import (
        mega_eligible,
    )
    from deepmd.pt_expt.kernels.graph_fitting import (
        fitting_eligible,
    )

    return mega_eligible(descriptor) and fitting_eligible(fitting, gated=False)


def op_available() -> bool:
    """Return whether both compact canonical descriptor operators are loaded."""
    forward = getattr(torch.ops.deepmd, "dpa1_canonical_compress", None)
    backward = getattr(torch.ops.deepmd, "dpa1_canonical_compress_backward", None)
    return isinstance(forward, torch._ops.OpOverloadPacket) and isinstance(
        backward, torch._ops.OpOverloadPacket
    )


def check_canonical(
    model: Any,
    *,
    descriptor: Any,
    device: torch.device | None = None,
    as_compressed: bool = False,
) -> CanonicalCheck:
    """Return whether compressed DPA1 uses the compact canonical operators."""
    del descriptor, as_compressed
    from deepmd.pt_expt.model.graph_lower import (
        CanonicalCheck,
        CanonicalStatus,
    )

    if canonical_model_eligible(model, device=device) and op_available():
        return CanonicalCheck(CanonicalStatus.SELECTED)
    return CanonicalCheck(CanonicalStatus.FALLBACK)


def requires_source_csr(model: Any) -> bool:
    """Return whether compact canonical DPA1 reads the source CSR on every call."""
    del model
    return True


def requires_reciprocal(model: Any) -> bool:
    """Return whether compact canonical DPA1 requires reverse edges."""
    del model
    return False


def _forward_fake(
    edge_vec: torch.Tensor,
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    type_embedding: torch.Tensor,
    average: torch.Tensor,
    inverse_stddev: torch.Tensor,
    degree_gain: torch.Tensor,
    table: torch.Tensor,
    gate_table: torch.Tensor,
    type_one_side: int,
    concatenate_type_embedding: int,
    write_rotation: int,
    smooth: int,
    axis: int,
    lower: float,
    upper: float,
    table_max: float,
    stride0: float,
    stride1: float,
    rcut: float,
    rcut_smooth: float,
    protection: float,
    neighbors: float,
    basis_dim: int,
) -> tuple[torch.Tensor, ...]:
    del (
        source,
        destination_row_ptr,
        average,
        inverse_stddev,
        degree_gain,
        gate_table,
        type_one_side,
        smooth,
        lower,
        upper,
        table_max,
        stride0,
        stride1,
        rcut,
        rcut_smooth,
        protection,
        neighbors,
    )
    node_count = atype.shape[0]
    width = table.shape[1] // 6
    output_width = width * axis + (
        type_embedding.shape[1] if concatenate_type_embedding else 0
    )
    return (
        edge_vec.new_empty(node_count, output_width),
        edge_vec.new_empty(
            node_count if write_rotation else 0,
            width,
            3,
        ),
        edge_vec.new_empty(node_count, basis_dim, width),
    )


def _backward_fake(
    descriptor_gradient: torch.Tensor,
    rotation_gradient: torch.Tensor | None,
    moment: torch.Tensor,
    edge_vec: torch.Tensor,
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    average: torch.Tensor,
    inverse_stddev: torch.Tensor,
    degree_gain: torch.Tensor,
    table: torch.Tensor,
    gate_table: torch.Tensor,
    type_one_side: int,
    smooth: int,
    axis: int,
    lower: float,
    upper: float,
    table_max: float,
    stride0: float,
    stride1: float,
    rcut: float,
    rcut_smooth: float,
    protection: float,
    neighbors: float,
) -> torch.Tensor:
    del (
        descriptor_gradient,
        rotation_gradient,
        moment,
        source,
        destination_row_ptr,
        atype,
        average,
        inverse_stddev,
        degree_gain,
        table,
        gate_table,
        type_one_side,
        smooth,
        axis,
        lower,
        upper,
        table_max,
        stride0,
        stride1,
        rcut,
        rcut_smooth,
        protection,
        neighbors,
    )
    return torch.empty_like(edge_vec)


def _generic_topology(
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from deepmd.pt_expt.utils.canonical_graph import (
        canonical_index_words,
    )

    source = canonical_index_words(source)
    physical_edge_count = int(destination_row_ptr[-1].item())
    node_count = destination_row_ptr.shape[0] - 1
    destination = torch.repeat_interleave(
        torch.arange(node_count, dtype=torch.int64, device=source.device),
        destination_row_ptr[1:] - destination_row_ptr[:-1],
        output_size=physical_edge_count,
    )
    source_i64 = source.to(torch.int64)
    destination_storage = torch.zeros_like(source_i64)
    destination_storage[:physical_edge_count] = destination
    edge_index = torch.stack((source_i64, destination_storage))
    edge_mask = (
        torch.arange(
            source.shape[0],
            dtype=torch.int64,
            device=source.device,
        )
        < physical_edge_count
    )
    destination_order = torch.arange(
        source.shape[0],
        dtype=torch.int64,
        device=source.device,
    )
    return edge_index, edge_mask, destination_order


def _cpu_forward(*args: Any) -> tuple[torch.Tensor, ...]:
    from deepmd.pt_expt.kernels.cuda.dpa1.graph_compress import (
        _cpu_forward as generic_forward,
    )

    edge_vec, source, destination_row_ptr, *tail = args
    edge_index, edge_mask, destination_order = _generic_topology(
        source,
        destination_row_ptr,
    )
    return generic_forward(
        edge_vec,
        edge_index,
        edge_mask,
        destination_order,
        destination_row_ptr,
        *tail[:12],
        True,
        *tail[12:],
    )


def _cpu_backward(*args: Any) -> torch.Tensor:
    from deepmd.pt_expt.kernels.cuda.dpa1.graph_compress import (
        _cpu_backward as generic_backward,
    )

    descriptor_gradient, rotation_gradient, moment, edge_vec = args[:4]
    source, destination_row_ptr = args[4:6]
    tail = args[6:]
    edge_index, edge_mask, destination_order = _generic_topology(
        source,
        destination_row_ptr,
    )
    return generic_backward(
        descriptor_gradient,
        rotation_gradient,
        moment,
        edge_vec,
        edge_index,
        edge_mask,
        destination_order,
        destination_row_ptr,
        *tail[:9],
        True,
        *tail[9:],
    )


def ensure_registered() -> None:
    """Register fake and CPU implementations for compact canonical operators."""
    global _cpu_library
    if _cpu_library is not None or not op_available():
        return
    torch.library.register_fake("deepmd::dpa1_canonical_compress")(_forward_fake)
    torch.library.register_fake("deepmd::dpa1_canonical_compress_backward")(
        _backward_fake
    )
    _cpu_library = torch.library.Library("deepmd", "IMPL")
    _cpu_library.impl("dpa1_canonical_compress", _cpu_forward, "CPU")
    _cpu_library.impl(
        "dpa1_canonical_compress_backward",
        _cpu_backward,
        "CPU",
    )


def dpa1_canonical_compress_energy_force(
    desc: Any,
    fit: Any,
    graph: CanonicalGraph,
    atype: torch.Tensor,
    type_embedding: torch.Tensor,
    ownership: torch.Tensor,
    atom_bias: torch.Tensor,
    do_atomic_virial: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate compressed DPA1 from a compact canonical edge stream.

    Parameters
    ----------
    desc
        Geometrically compressed DPA1 descriptor.
    fit
        Compatible mixed-type energy fitting network.
    graph
        Compact destination-major graph.
    atype
        Flat node atom types with shape ``(N,)``.
    type_embedding
        Type embedding table.
    ownership
        Energy-contributing node mask with shape ``(N,)``.
    atom_bias
        Combined fitting and atomic-model energy bias.
    do_atomic_virial
        Whether to materialize per-node virial.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        Frame energy, atom energy, force, frame virial, and atom virial.
    """
    from deepmd.pt_expt.kernels.cuda.dpa1.graph_compress import (
        mega_eligible,
    )
    from deepmd.pt_expt.kernels.edge_force_virial import (
        canonical_edge_force_virial,
        canonical_op_available,
    )
    from deepmd.pt_expt.kernels.edge_force_virial import (
        ensure_registered as ensure_force_registered,
    )
    from deepmd.pt_expt.kernels.graph_fitting import (
        ensure_registered as ensure_fitting_registered,
    )

    ensure_registered()
    ensure_fitting_registered()
    ensure_force_registered()
    if not mega_eligible(desc) or not canonical_op_available():
        raise ValueError("model is not eligible for compact canonical DPA1 inference")

    se = desc.se_atten
    compress_data = desc.compress_data[0].contiguous()
    gate_table = desc.type_embd_data.contiguous()
    inverse_stddev = torch.reciprocal(se.stddev[:, 0, :]).contiguous()
    degree_gain = (
        se.adam_degree_gain_raw.to(torch.float32).contiguous()
        if se.adam_degree_gain_raw is not None
        else compress_data.new_empty(0)
    )
    from torch.fx.experimental.proxy_tensor import (
        disable_proxy_modes_tracing,
    )

    with disable_proxy_modes_tracing():
        lower, upper, table_max, stride0, stride1 = (
            float(value) for value in desc.compress_info[0].tolist()[:5]
        )

    descriptor, _rotation, moment = torch.ops.deepmd.dpa1_canonical_compress(
        graph.edge_vec,
        graph.source,
        graph.destination_row_ptr,
        atype,
        type_embedding,
        se.mean[:, 0, :].contiguous(),
        inverse_stddev,
        degree_gain,
        compress_data,
        gate_table,
        int(se.type_one_side),
        int(desc.concat_output_tebd),
        0,
        int(se.smooth),
        int(se.axis_neuron),
        lower,
        upper,
        table_max,
        stride0,
        stride1,
        float(se.rcut),
        float(se.rcut_smth),
        float(se.env_protection),
        float(se.nnei),
        (int(se.lmax) + 1) ** 2,
    )

    from deepmd.pt_expt.kernels.graph_fitting import (
        fitting_operator_arguments,
    )

    network = fitting_operator_arguments(fit)
    atom_energy_raw, fitting_saved = torch.ops.deepmd.graph_fitting(
        descriptor,
        atype,
        network.weights,
        network.biases,
        network.residuals,
        network.head_weight,
        network.head_bias,
        atom_bias.to(torch.float64).contiguous(),
        network.activation,
    )
    energy_seed = ownership[:, None].to(atom_energy_raw.dtype)
    atom_energy = atom_energy_raw * energy_seed
    from deepmd.pt_expt.kernels.edge_force_virial import (
        frame_scalar_sum,
    )

    energy = frame_scalar_sum(atom_energy, graph.n_node)
    del descriptor
    descriptor_gradient = torch.ops.deepmd.graph_fitting_backward(
        energy_seed,
        fitting_saved,
        network.weights,
        network.biases,
        network.residuals,
        network.head_weight,
        network.activation,
    )
    del fitting_saved
    edge_gradient = torch.ops.deepmd.dpa1_canonical_compress_backward(
        descriptor_gradient,
        None,
        moment,
        graph.edge_vec,
        graph.source,
        graph.destination_row_ptr,
        atype,
        se.mean[:, 0, :].contiguous(),
        inverse_stddev,
        degree_gain,
        compress_data,
        gate_table,
        int(se.type_one_side),
        int(se.smooth),
        int(se.axis_neuron),
        lower,
        upper,
        table_max,
        stride0,
        stride1,
        float(se.rcut),
        float(se.rcut_smth),
        float(se.env_protection),
        float(se.nnei),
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
    return energy, atom_energy, force, virial, atom_virial


def evaluate(
    model: Any,
    learned: Any,
    pair_potential: Any | None,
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
    """Evaluate compressed DPA1 through the canonical engine interface."""
    del pair_potential, spin, charge_spin, coord, communicator, box, border
    descriptor = learned.descriptor
    fitting = learned.fitting_net
    atype, output_mask = model.atomic_model._prepare_graph_nodes(
        graph.n_node,
        graph.n_local,
        atype,
        graph.edge_vec,
    )
    mask = output_mask.to(torch.int32)
    energy, atom_energy, force, virial, atom_virial = (
        dpa1_canonical_compress_energy_force(
            descriptor,
            fitting,
            graph,
            atype,
            # Descriptor-owned hook: the single owner of the graph-route
            # type-embedding table.
            descriptor.graph_type_embedding_table(),
            output_mask,
            atom_bias,
            do_atomic_virial,
        )
    )
    return energy, atom_energy, force, virial, atom_virial, None, mask
