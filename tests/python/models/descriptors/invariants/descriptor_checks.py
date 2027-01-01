# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical inputs and checks for local descriptors."""

import dataclasses

import numpy as np
import torch
from torch.fx.experimental import _config as symbolic_config
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.definition.precision import (
    get_xp_precision,
)
from deepmd.dpmodel.neighbor.local.dense import (
    build_bounded_graph,
    graph_from_dense_quartet,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    NeighborSelection,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
)
from deepmd.execution.response.edges import (
    edge_force_virial,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
    build_neighbor_list,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.neighbor_lists import (
    TestCaseSingleFrameWithNlist,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.python.models.assembly.construction.component_export import (
    export_save_load_and_compare,
)
from tests.support.execution.tracing import (
    graph_shapes,
)
from tests.support.numerics.precision import (
    get_tols,
)

RCUT = 2.2
RCUT_SMTH = 0.4
SEL = [5, 2]
NSEL = sum(SEL)
NTYPES = len(SEL)

# The origin has eight candidates for seven positions, the last atom none.
# Distinct distances keep the slot statistics invariant under permutation.
_XYZ = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 0.9, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -2.0, 0.0],
        [1.06, 0.0, 0.0],
        [-0.82, 0.15, 0.0],
        [-0.1, -0.5, -1.4],
        [0.18, 1.32, 1.25],
        [-0.67, -0.76, 0.53],
        [6.0, 0.0, 0.0],
    ]
)
_TYPES = np.array([0, 0, 1, 0, 1, 1, 0, 0, 0, 1])
_PERM = [3, 1, 0, 4, 2, 5, 7, 8, 6, 9]
_COORD = np.stack([_XYZ, _XYZ[_PERM]])
_ATYPE = np.stack([_TYPES, _TYPES[_PERM]])


class DescriptorFrame(TestCaseSingleFrameWithNlist):
    """Two permutations of a frame with hand-assigned neighbor slots."""

    def setUp(self, permutation: tuple[int, ...] = (2, 0, 1, 3)) -> None:
        super().setUp(permutation)
        self.coord_ext = torch.as_tensor(self.coord_ext, device=default_device())
        self.atype_ext = torch.as_tensor(self.atype_ext, device=default_device())
        self.nlist = torch.as_tensor(self.nlist, device=default_device())
        self.mapping = torch.as_tensor(self.mapping, device=default_device())


def set_statistics(
    descriptor: torch.nn.Module,
    rng: np.random.Generator | None = None,
) -> None:
    """Give each type and slot a distinct row, including nested hybrid blocks."""
    if rng is None:
        rng = np.random.default_rng(GLOBAL_SEED)

    def populate(mean: torch.Tensor | list, std: torch.Tensor | list) -> None:
        if isinstance(mean, list):
            for child_mean, child_std in zip(mean, std, strict=True):
                populate(child_mean, child_std)
            return
        mean.copy_(mean.new_tensor(rng.normal(size=mean.shape)))
        std.copy_(std.new_tensor(0.1 + np.abs(rng.normal(size=std.shape))))

    populate(*descriptor.get_stat_mean_and_stddev())


def ranked_graph_from_slots(
    ext_coord: torch.Tensor,
    ext_atype: torch.Tensor,
    nlist: torch.Tensor,
    mapping: torch.Tensor | None,
) -> tuple[NeighborGraph, torch.Tensor]:
    """Preserve holes in supplied slots and the original center coordinates."""
    graph, types = graph_from_dense_quartet(ext_coord, ext_atype, nlist, mapping)
    nf, nloc, nnei = nlist.shape
    centers = ext_coord.reshape(nf, -1, 3)[:, :nloc, :].reshape(nf * nloc, 3)
    ranked = dataclasses.replace(
        graph,
        selection=NeighborSelection(nnei, centers, None, preserve_holes=True),
        destination_sorted=True,
    )
    return ranked, types


def sample_graph(
    descriptor: torch.nn.Module,
    precision: str,
    *,
    full: bool = False,
    coord: np.ndarray = _COORD,
    atype: np.ndarray = _ATYPE,
) -> tuple[NeighborGraph, torch.Tensor]:
    xyz = torch.as_tensor(
        coord, device=default_device(), dtype=get_xp_precision(torch, precision)
    )
    types = torch.as_tensor(atype, device=default_device())
    if full:
        graph = build_neighbor_graph(xyz, types, None, descriptor.get_rcut())
    else:
        graph = build_bounded_graph(
            xyz,
            types,
            None,
            descriptor.get_rcut(),
            descriptor.get_nsel(),
            edge_dtype=xyz.dtype,
        )
    return graph, types.flatten()


def check_consistency(
    descriptor: torch.nn.Module,
    precision: str = "float64",
    *,
    atol: float | None = None,
    charge_spin: torch.Tensor | None = None,
) -> None:
    """Compare ranked graph features with explicitly selected slots and permuted frames."""
    set_statistics(descriptor)
    graph, types = sample_graph(descriptor, precision)
    kwargs = {} if charge_spin is None else {"charge_spin": charge_spin}
    result = descriptor.call_graph(graph, types, **kwargs)
    data = descriptor.serialize()
    restored = type(descriptor).deserialize(data).to(default_device())
    rtol, default_atol = get_tols(precision)
    if atol is None:
        atol = default_atol
    torch.testing.assert_close(
        result, restored.call_graph(graph, types, **kwargs), rtol=rtol, atol=atol
    )

    nlist = build_neighbor_list(
        _COORD,
        _ATYPE,
        _ATYPE.shape[1],
        descriptor.get_rcut(),
        descriptor.get_sel(),
        distinguish_types=not descriptor.mixed_types(),
    )
    mapping = np.broadcast_to(np.arange(_ATYPE.shape[1]), _ATYPE.shape)
    slots = descriptor(
        torch.as_tensor(
            _COORD, device=types.device, dtype=get_xp_precision(torch, precision)
        ),
        types.reshape(_ATYPE.shape),
        torch.as_tensor(nlist, device=types.device),
        torch.tensor(mapping, device=types.device),
        **kwargs,
    )
    for actual, expected in zip(result[:2], slots[:2], strict=True):
        if expected is None:
            assert actual is None
            continue
        values = actual.reshape(*_ATYPE.shape, *actual.shape[1:])
        torch.testing.assert_close(values, expected, rtol=rtol, atol=atol)
        torch.testing.assert_close(values[0, _PERM], values[1], rtol=rtol, atol=atol)


def check_compression(
    descriptor: torch.nn.Module, precision: str, *, atol: float, rtol: float = 1e-7
) -> None:
    """Compare the tabulated and network embeddings on the same ranked edges."""
    graph, types = sample_graph(descriptor, precision)
    reference = descriptor.call_graph(graph, types)
    descriptor.enable_compression(0.5)
    actual = descriptor.call_graph(graph, types)
    torch.testing.assert_close(actual[:2], reference[:2], rtol=rtol, atol=atol)
    # The bounded path must depend on the frozen splines even when the
    # uncompressed embeddings are retained for conversion.
    with torch.no_grad():
        for table in descriptor.compress_data:
            table.zero_()
        zeroed = descriptor.call_graph(graph, types)
    assert not torch.allclose(zeroed.invariant, reference.invariant)


def check_attention_compression(descriptor: torch.nn.Module, precision: str) -> None:
    """Check both the slot-dependent tables and the full-neighborhood moments."""
    set_statistics(descriptor)
    # Float32 tabulation error grows with embedding magnitude. With
    # N(0, 1) biases, the measured maximum absolute error is about 3.2e-5.
    atol = 4e-5 if precision == "float32" else 1e-10
    full = sample_graph(descriptor, precision, full=True)
    original = descriptor.call_graph(*full)
    # A sparse, two-type environment exercises normalized vacant rows.
    xyz = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1], [0, -2, 0]])
    types = np.array([0, 0, 1, 0])
    perm = [2, 0, 1, 3]
    selected = sample_graph(
        descriptor,
        precision,
        coord=np.stack([xyz, xyz[perm]]),
        atype=np.stack([types, types[perm]]),
    )
    reference = descriptor.call_graph(*selected).invariant
    descriptor.enable_compression(0.5)
    torch.testing.assert_close(
        descriptor.call_graph(*selected).invariant, reference, rtol=1e-7, atol=atol
    )
    assert descriptor.uses_full_neighbors()
    compressed = descriptor.call_graph(*full)
    torch.testing.assert_close(
        compressed.invariant, original.invariant, rtol=atol, atol=atol
    )
    torch.testing.assert_close(
        compressed.rot_mat, original.rot_mat, rtol=0.0, atol=atol
    )
    assert torch.count_nonzero(compressed.rot_mat)
    # The radial table supplies all geometric channels. Concatenated type
    # embeddings are independent of the table.
    with torch.no_grad():
        descriptor.compress_data[0].zero_()
        zeroed = descriptor.call_graph(*full)
    width = descriptor.se_atten.neuron[-1] * descriptor.se_atten.axis_neuron
    assert not torch.count_nonzero(zeroed.invariant[:, :width])
    assert not torch.count_nonzero(zeroed.rot_mat)


class _DescriptorProgram(torch.nn.Module):
    """Evaluate a descriptor on the tensor inputs of a local graph program."""

    def __init__(self, descriptor: torch.nn.Module, limit: int | None) -> None:
        super().__init__()
        self.descriptor = descriptor
        self.limit = limit

    def graph(
        self, args: tuple[torch.Tensor | None, ...]
    ) -> tuple[NeighborGraph, torch.Tensor]:
        inputs = GraphInputs.from_tensor_args(
            args,
            magnetic=False,
            limit=self.limit,
            destination_sorted=self.limit is not None,
        )
        return inputs.graph, inputs.atype

    def forward(
        self, *args: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        graph, types = self.graph(args)
        return self.descriptor(graph, types)[:2]

    def gradients(
        self, *args: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        graph, types = self.graph(args)
        graph.edge_vec = graph.edge_vec.detach().requires_grad_(True)
        values = self.descriptor(graph, types).invariant
        gradient = torch.autograd.grad(values.sum(), graph.edge_vec)[0]
        force, _, _ = edge_force_virial(
            gradient,
            graph.edge_vec,
            graph.edge_index,
            graph.edge_mask,
            graph.n_node,
            node_capacity=types.shape[0],
            compute_virial=False,
        )
        return values, gradient, force


def _trace_inputs(graph: NeighborGraph, types: torch.Tensor) -> GraphInputs:
    return GraphInputs.from_graph(graph, types, n_local=graph.n_node)


def check_export(descriptor: torch.nn.Module, precision: str) -> None:
    set_statistics(descriptor)
    graph, types = sample_graph(descriptor.eval(), precision)
    sample = _trace_inputs(graph, types)
    limit = graph.selection.limit if graph.selection is not None else None
    program = _DescriptorProgram(descriptor, limit)
    args = sample.tensor_args(magnetic=False)
    module = torch.export.export(program, args).module()
    rtol, atol = get_tols(precision)
    torch.testing.assert_close(
        module(*args),
        descriptor.call_graph(graph, types)[:2],
        rtol=rtol,
        atol=atol,
    )


def check_gradient_trace(
    descriptor: torch.nn.Module, *, full: bool = False, atol: float = 1e-12
) -> tuple[_DescriptorProgram, GraphInputs, tuple[torch.Tensor, ...]]:
    """Check the concrete FX trace of features and their coordinate derivatives."""
    graph, types = sample_graph(descriptor.eval(), "float64", full=full)
    sample = _trace_inputs(graph, types)
    limit = graph.selection.limit if graph.selection is not None else None
    program = _DescriptorProgram(descriptor, limit)
    args = sample.tensor_args(magnetic=False)

    eager = program.gradients(*args)
    traced = make_fx(program.gradients)(*args)
    torch.testing.assert_close(traced(*args), eager, rtol=0.0, atol=atol)
    return program, sample, eager


def check_gradients(descriptor: torch.nn.Module, *, atol: float = 1e-12) -> None:
    """Replay the exported gradients with empty and shorter nonempty graphs."""
    program, sample, eager = check_gradient_trace(descriptor, atol=atol)
    isolated = sample_graph(
        descriptor, "float64", coord=_COORD[:1, :1], atype=_ATYPE[:1, :1]
    )
    with symbolic_config.patch(backed_size_oblivious=True):
        loaded = export_save_load_and_compare(
            program.gradients,
            sample.tensor_args(magnetic=False),
            eager,
            graph_shapes(sample),
            rtol=0.0,
            atol=atol,
            extra_inputs=_trace_inputs(*isolated).tensor_args(magnetic=False),
        )

    # A shorter nonempty frame must also preserve the coordinate derivatives.
    single = sample_graph(
        descriptor, "float64", coord=_COORD[:1, :4], atype=_ATYPE[:1, :4]
    )
    args = _trace_inputs(*single).tensor_args(magnetic=False)
    torch.testing.assert_close(
        loaded(*args), program.gradients(*args), rtol=0.0, atol=atol
    )
