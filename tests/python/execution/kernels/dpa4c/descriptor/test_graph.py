# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph descriptor values, edge derivatives and analytical pair energies."""

import dataclasses

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.compression.profile import (
    descriptor_profile,
)
from deepmd.dpmodel.descriptor.dpa4c.compression.tables import (
    build_compression_artifacts,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.execution.geometry.csr import (
    attach_edge_csr,
)
from deepmd.execution.kernels.dpa4c.reference import (
    from_graph,
)
from deepmd.execution.kernels.dpa4c.tables import (
    state_width,
)
from tests.python.execution.kernels.dpa4c.fixtures.graphs import (
    _build_graph,
    _empty_graph,
)
from tests.python.execution.kernels.dpa4c.fixtures.observations import (
    _CPU,
    _CPU_MARKS,
    _GPU,
    _GPU_MARKS,
    _contact_zones,
)
from tests.python.execution.kernels.dpa4c.fixtures.operands import (
    _CLAMP,
    _arguments,
    _build_descriptor,
    _cotangent,
    _descriptor_backward,
    _graph_slots,
)

pytestmark = pytest.mark.usefixtures("kernel_device")


@pytest.mark.parametrize(
    ("device", "channels", "lmax", "modes", "canonical", "clamped"),
    [
        pytest.param("cpu", 8, 2, 0, False, False, marks=_CPU_MARKS),
        pytest.param("cpu", 16, 2, 0, True, False, marks=_CPU_MARKS),
        pytest.param("cpu", 32, 2, 0, False, False, marks=_CPU_MARKS),
        pytest.param("cpu", 32, 2, 4, True, False, marks=_CPU_MARKS),
        pytest.param("cpu", 32, 3, 2, True, True, marks=_CPU_MARKS),
        pytest.param("cpu", 32, 3, 2, False, True, marks=_CPU_MARKS),
        pytest.param("cpu", 32, 4, 8, True, False, marks=_CPU_MARKS),
        pytest.param("cpu", 64, 2, 0, True, False, marks=_CPU_MARKS),
        pytest.param("cpu", 128, 2, 0, False, False, marks=_CPU_MARKS),
        pytest.param("cuda", 8, 2, 0, False, False, marks=_GPU_MARKS),
        pytest.param("cuda", 16, 2, 0, True, False, marks=_GPU_MARKS),
        pytest.param("cuda", 32, 2, 0, False, False, marks=_GPU_MARKS),
        pytest.param("cuda", 64, 2, 0, True, False, marks=_GPU_MARKS),
        pytest.param("cuda", 128, 2, 0, True, False, marks=_GPU_MARKS),
    ],
)
def test_forward_backward_parity(
    device: str,
    channels: int,
    lmax: int,
    modes: int,
    canonical: bool,
    clamped: bool,
) -> None:
    """Check compiled widths, degree and mode ranks against direct-table autograd.

    The last warp group is incomplete for the wide 23-node CUDA graphs.
    On CPU the explicit backward receives the state returned by the forward.
    """
    descriptor = _build_descriptor(
        channels, lmax, modes, device=device, **(_CLAMP if clamped else {})
    )
    partial = device == "cuda" and channels >= 64
    graph, atype = _build_graph(descriptor, canonical, node_count=23 if partial else 24)
    arguments = _arguments(descriptor, graph, atype)
    if device == "cpu" and channels == 8:
        slot = _graph_slots()["type_embedding"]
        values = list(arguments)
        values[slot] = values[slot].T.contiguous().T
        assert not values[slot].is_contiguous()
        arguments = tuple(values)
    edge = graph.edge_vec.detach().requires_grad_(device == "cuda")
    output, state = torch.ops.deepmd.dpa4c_graph_compress(edge, *arguments)
    assert state.shape == (
        atype.numel(),
        state_width(descriptor_profile(channels, lmax)),
    )
    reference_edge = edge.detach().requires_grad_(True)
    reference = from_graph(reference_edge, *arguments).descriptor()
    if clamped:
        assert min(_contact_zones(descriptor, graph, atype)) > 8
        portable = descriptor.call_graph(
            graph, atype, type_embedding=descriptor.type_embedding.call()
        ).invariant
        torch.testing.assert_close(reference, portable, atol=3e-5, rtol=3e-5)
    tolerance = 2e-6 if edge.is_cuda else 3e-5
    torch.testing.assert_close(output, reference, atol=tolerance, rtol=tolerance)
    if partial:
        seed = torch.randn(
            output.shape,
            device=device,
            dtype=output.dtype,
            generator=torch.Generator(device=device).manual_seed(37),
        )
    else:
        seed = _cotangent(output)
    (expected,) = torch.autograd.grad(reference, reference_edge, seed)
    if edge.is_cuda:
        (gradient,) = torch.autograd.grad(output, edge, seed)
    else:
        gradient = _descriptor_backward(seed, state, edge, *arguments)[0]
    atol, rtol = (3e-6, 3e-5) if edge.is_cuda and not partial else (8e-6, 1e-4)
    torch.testing.assert_close(gradient, expected, atol=atol, rtol=rtol)


@pytest.mark.native_cpu_ci
@_CPU
def test_compiled_backward_flattens_strided_edges() -> None:
    """The compiled graph may view the returned edge cotangent as a flat buffer."""
    descriptor = _build_descriptor(8, device="cpu")
    graph, atype = _build_graph(descriptor, canonical=False)
    arguments = _arguments(descriptor, graph, atype)
    output, state = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)
    seed = _cotangent(output)

    def flatten(edge: torch.Tensor) -> torch.Tensor:
        return _descriptor_backward(seed, state, edge, *arguments)[0].view(-1)

    edge = graph.edge_vec.T.contiguous().T
    assert not edge.is_contiguous()
    compiled = torch.compile(flatten, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(edge), flatten(graph.edge_vec))


@pytest.mark.native_cpu_ci
@_CPU
def test_uncovered_edge_slots_have_zero_gradient() -> None:
    """Trailing slots outside every CSR row contribute no values or gradients."""
    descriptor = _build_descriptor(32, device="cpu")
    graph, atype = _build_graph(descriptor, canonical=False)
    arguments = _arguments(descriptor, graph, atype)
    reference, _ = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)

    padded = torch.cat([graph.edge_vec, graph.edge_vec[:8]])
    mask = torch.cat([graph.edge_mask, torch.zeros(8, dtype=torch.bool)])
    index = torch.cat([graph.edge_index, graph.edge_index[:, :8]], dim=1)
    order = torch.cat(
        [graph.destination_order, torch.arange(8) + graph.edge_vec.shape[0]]
    )
    extended = list(arguments)
    slots = _graph_slots()
    extended[slots["edge_index"]] = index
    extended[slots["edge_mask"]] = mask
    extended[slots["destination_order"]] = order
    output, state = torch.ops.deepmd.dpa4c_graph_compress(padded, *extended)
    torch.testing.assert_close(output, reference)

    cotangent = torch.ones_like(output)
    gradient = _descriptor_backward(cotangent, state, padded, *extended)[0]
    assert torch.all(gradient[graph.edge_vec.shape[0] :] == 0.0)


def _mask_all_edges(graph: NeighborGraph, nodes: int) -> NeighborGraph:
    masked = graph.mask_edges(torch.zeros_like(graph.edge_mask))
    return attach_edge_csr(masked, nodes, canonicalize=graph.destination_sorted)


@pytest.mark.native_cpu_ci
@_CPU
def test_empty_graph_produces_the_isolated_atom_descriptor() -> None:
    """Isolated nodes have the zero-moment readout and no edge gradients."""
    descriptor = _build_descriptor(32, device="cpu")
    graph, atype = _build_graph(descriptor, canonical=True)
    graph = _mask_all_edges(graph, len(atype))
    artifacts = build_compression_artifacts(descriptor, stride=0.01)
    arguments = _arguments(descriptor, graph, atype, artifacts)
    output, state = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)
    empty, _ = _empty_graph("cpu", len(atype))
    reference = from_graph(
        empty.edge_vec, *_arguments(descriptor, empty, atype, artifacts)
    ).descriptor()
    torch.testing.assert_close(output, reference, atol=3e-5, rtol=3e-5)
    gradient = _descriptor_backward(
        _cotangent(output), state, graph.edge_vec, *arguments
    )[0]
    assert torch.count_nonzero(gradient) == 0
    assert torch.isfinite(output).all()
    assert torch.isfinite(state).all()
    torch.testing.assert_close(state[:, 0], torch.full_like(state[:, 0], 0.5))
    torch.testing.assert_close(state[:, 1], torch.full_like(state[:, 1], 0.5))


@pytest.mark.cuda_ci
@_GPU
@pytest.mark.usefixtures("deterministic_reductions")
def test_wide_backward_is_deterministic() -> None:
    descriptor = _build_descriptor(128, lmax=3)
    graph, atype = _build_graph(descriptor, canonical=True)
    arguments = _arguments(descriptor, graph, atype)
    output, state = torch.ops.deepmd.dpa4c_graph_compress(
        graph.edge_vec,
        *arguments,
    )
    inputs = (torch.ones_like(output), state, graph.edge_vec, *arguments)
    first = _descriptor_backward(*inputs)
    second = _descriptor_backward(*inputs)
    torch.testing.assert_close(first, second, atol=0.0, rtol=0.0)


@pytest.mark.cuda_ci
@_GPU
@pytest.mark.parametrize(("channels", "lmax", "clamp"), [(8, 2, {}), (128, 3, _CLAMP)])
def test_compressed_matches_uncompressed_descriptor(
    channels: int,
    lmax: int,
    clamp: dict[str, float],
) -> None:
    descriptor = _build_descriptor(channels, lmax, **clamp)
    graph, atype = _build_graph(descriptor, canonical=False)
    if clamp:
        frozen, transition, plain = _contact_zones(descriptor, graph, atype)
        assert frozen > 8 and transition > 8 and plain > 8
    arguments = _arguments(descriptor, graph, atype)
    compressed_edge = graph.edge_vec.detach().clone().requires_grad_(True)
    compressed, _state = torch.ops.deepmd.dpa4c_graph_compress(
        compressed_edge, *arguments
    )
    reference_edge = graph.edge_vec.detach().clone().requires_grad_(True)
    reference = descriptor.call_graph(
        dataclasses.replace(graph, edge_vec=reference_edge),
        atype,
        type_embedding=descriptor.type_embedding.call(),
    ).invariant
    torch.testing.assert_close(compressed, reference, atol=3e-5, rtol=3e-5)

    cotangent = _cotangent(compressed)
    (compressed_gradient,) = torch.autograd.grad(
        (compressed * cotangent).sum(), compressed_edge
    )
    (reference_gradient,) = torch.autograd.grad(
        (reference * cotangent).sum(), reference_edge
    )
    torch.testing.assert_close(
        compressed_gradient,
        reference_gradient,
        atol=1e-4,
        rtol=5e-4,
    )


def _pair_graph(edge_vec: torch.Tensor, *, sorted_rows: bool = False) -> NeighborGraph:
    """Give each atom a row, with one or both directed edges present."""
    edge_index = torch.tensor([[1, 0], [0, 1]], device=edge_vec.device)
    graph = NeighborGraph(
        n_node=edge_index.new_tensor([2]),
        edge_index=edge_index[:, : len(edge_vec)].contiguous(),
        edge_vec=edge_vec,
        edge_mask=torch.ones(len(edge_vec), dtype=torch.bool, device=edge_vec.device),
    )
    return attach_edge_csr(graph, 2, canonicalize=sorted_rows)


@pytest.mark.parametrize(
    ("device", "channels", "lmax"),
    [
        pytest.param("cpu", 32, 4, marks=_CPU_MARKS),
        pytest.param("cuda", 64, 3, marks=_GPU_MARKS),
    ],
)
def test_regularized_direction(device: str, channels: int, lmax: int) -> None:
    """The direction shrinks at contact, including in the angular derivative."""
    descriptor = _build_descriptor(channels, lmax, device=device)
    vectors = descriptor._EPS * torch.tensor(
        [[0.36, 0.48, 0.8], [0.0, 0.0, 0.0]], device=device
    )
    graph = _pair_graph(vectors, sorted_rows=True)
    types = torch.zeros(2, dtype=torch.long, device=device)
    arguments = _arguments(descriptor, graph, types)
    output, state = torch.ops.deepmd.dpa4c_graph_compress(vectors, *arguments)
    leaf = vectors.detach().requires_grad_(True)
    reference = from_graph(leaf, *arguments).descriptor()
    torch.testing.assert_close(output, reference, atol=2e-6, rtol=2e-6)
    seed = _cotangent(output)
    gradient = _descriptor_backward(seed, state, vectors, *arguments)[0]
    (expected,) = torch.autograd.grad(reference, leaf, seed)
    torch.testing.assert_close(gradient, expected, atol=8e-6, rtol=1e-4)


@pytest.mark.cuda_ci
@_GPU
@pytest.mark.parametrize(("channels", "lmax"), [(8, 2), (128, 3)])
def test_compressed_cutoff_matches_removed_topology(channels: int, lmax: int) -> None:
    descriptor = _build_descriptor(channels, lmax)
    edge_vec = torch.tensor(
        [[descriptor.rcut, 0.0, 0.0], [-descriptor.rcut, 0.0, 0.0]],
        device="cuda",
        requires_grad=True,
    )
    graph = _pair_graph(edge_vec)
    atype = torch.zeros(2, dtype=torch.long, device="cuda")
    artifacts = build_compression_artifacts(descriptor)
    arguments = _arguments(descriptor, graph, atype, artifacts)
    retained, _state = torch.ops.deepmd.dpa4c_graph_compress(
        edge_vec,
        *arguments,
    )
    (gradient,) = torch.autograd.grad(retained.sum(), edge_vec)

    masked = _mask_all_edges(graph, len(atype))
    removed_arguments = _arguments(descriptor, masked, atype, artifacts)
    removed_edge = edge_vec.detach().clone().requires_grad_(True)
    removed, _removed_state = torch.ops.deepmd.dpa4c_graph_compress(
        removed_edge,
        *removed_arguments,
    )
    (removed_gradient,) = torch.autograd.grad(removed.sum(), removed_edge)
    torch.testing.assert_close(retained, removed, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(
        gradient,
        torch.zeros_like(gradient),
        atol=2e-6,
        rtol=0.0,
    )
    torch.testing.assert_close(
        removed_gradient,
        torch.zeros_like(removed_gradient),
        atol=0.0,
        rtol=0.0,
    )


@pytest.mark.parametrize(
    ("device", "channels", "sorted_rows"),
    [
        pytest.param("cpu", 32, False, marks=_CPU_MARKS),
        pytest.param("cpu", 32, True, marks=_CPU_MARKS),
        pytest.param("cuda", 8, False, marks=_GPU_MARKS),
        pytest.param("cuda", 64, True, marks=_GPU_MARKS),
    ],
)
def test_in_row_mask_matches_removed_edge(
    device: str, channels: int, sorted_rows: bool
) -> None:
    """An edge switched off in its row equals an edge absent from the graph."""
    descriptor = _build_descriptor(channels, device=device)
    edge_vec = torch.tensor(
        [[1.0, 1.4, -0.1], [-0.7, 0.3, 0.4]], dtype=torch.float32, device=device
    )
    graph = _pair_graph(edge_vec, sorted_rows=sorted_rows)
    atype = torch.zeros(2, dtype=torch.long, device=device)
    artifacts = build_compression_artifacts(descriptor)
    operator = torch.ops.deepmd.dpa4c_graph_compress
    full, _ = operator(edge_vec, *_arguments(descriptor, graph, atype, artifacts))
    cotangent = _cotangent(full)

    def evaluate(topology: NeighborGraph) -> tuple[torch.Tensor, torch.Tensor]:
        edge = topology.edge_vec.detach().requires_grad_(device == "cuda")
        arguments = _arguments(descriptor, topology, atype, artifacts)
        output, state = operator(edge, *arguments)
        if edge.is_cuda:
            (gradient,) = torch.autograd.grad(output, edge, cotangent)
        else:
            gradient = _descriptor_backward(cotangent, state, edge, *arguments)[0]
        return output, gradient

    mask = torch.tensor([True, False], device=device)
    masked, masked_gradient = evaluate(dataclasses.replace(graph, edge_mask=mask))
    removed, removed_gradient = evaluate(
        _pair_graph(edge_vec[:1], sorted_rows=sorted_rows)
    )
    assert not torch.allclose(full, masked)
    torch.testing.assert_close(masked, removed, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(
        masked_gradient[:1],
        removed_gradient,
        atol=3e-6,
        rtol=3e-5,
    )
    torch.testing.assert_close(
        masked_gradient[1],
        torch.zeros_like(masked_gradient[1]),
        atol=0.0,
        rtol=0.0,
    )
    assert torch.count_nonzero(masked_gradient[0]).item() > 0


@pytest.mark.parametrize(
    ("device", "channels", "lmax", "canonical"),
    [
        pytest.param("cpu", 64, 2, True, marks=_CPU_MARKS),
        pytest.param("cuda", 8, 2, False, marks=_GPU_MARKS),
        pytest.param("cuda", 64, 2, True, marks=_GPU_MARKS),
        pytest.param("cuda", 128, 3, False, marks=_GPU_MARKS),
    ],
)
def test_frozen_edge_does_not_read_its_length(
    device: str, channels: int, lmax: int, canonical: bool
) -> None:
    """A bond below ``a e`` is read at one separation whatever its length.

    The contact clamp freezes the separation that the radial table and the
    envelope read at ``(1 + a) e / 2`` for every bond at or below ``a e``, so
    scaling such a bond leaves the descriptor unchanged and the gradient along
    the bond vanishes, while the gradient across it, through the direction the
    bond keeps, does not. The center holds a second bond outside the window,
    which makes the angle between the bonds, and hence the direction of the
    first, matter.
    """
    descriptor = _build_descriptor(channels, lmax, device=device, **_CLAMP)
    frozen_below = descriptor.contact_clamp.inner * float(
        descriptor.contact_clamp.edges[0, 0]
    )
    frozen = torch.tensor([[0.6, -0.48, 0.64]], dtype=torch.float32, device=device)
    fixed = torch.tensor([[-1.6, 0.7, 1.2]], dtype=torch.float32, device=device)
    assert fixed.norm() > descriptor.contact_clamp.edges[0, 0]
    assert fixed.norm() < descriptor.rcut
    edge_index = torch.tensor([[1, 2], [0, 0]], dtype=torch.long, device=device)
    atype = torch.zeros(3, dtype=torch.long, device=device)

    artifacts = build_compression_artifacts(descriptor)

    def evaluate(length: float) -> tuple[torch.Tensor, torch.Tensor]:
        edge_vec = torch.cat([length * frozen, fixed])
        graph = NeighborGraph(
            n_node=torch.tensor([3], dtype=torch.long, device=device),
            edge_index=edge_index,
            edge_vec=edge_vec,
            edge_mask=torch.ones(2, dtype=torch.bool, device=device),
        )
        graph = attach_edge_csr(graph, 3, canonicalize=canonical)
        arguments = _arguments(descriptor, graph, atype, artifacts)
        output, state = torch.ops.deepmd.dpa4c_graph_compress(
            graph.edge_vec, *arguments
        )
        cotangent = _cotangent(output)
        gradient = _descriptor_backward(cotangent, state, graph.edge_vec, *arguments)[0]
        # The row of the frozen bond, whose source is node 1, in either order.
        return output, gradient[graph.edge_index[0] == 1][0]

    # The lengths lie below ``a e``, so both bonds are frozen at one separation.
    near, near_gradient = evaluate(0.5 * frozen_below)
    far, far_gradient = evaluate(0.9 * frozen_below)
    torch.testing.assert_close(near, far, atol=2e-6, rtol=2e-6)
    for gradient in (near_gradient, far_gradient):
        along = (gradient * frozen[0]).sum()
        across = (gradient - along * frozen[0]).norm()
        assert along.abs() < 1e-5 * across
        assert across > 1e-4


@pytest.mark.parametrize(
    ("device", "channels", "lmax", "radial_modes", "canonical", "clamped", "mode"),
    [
        pytest.param("cpu", 32, 2, 0, False, True, "zbl", marks=_CPU_MARKS),
        pytest.param("cpu", 32, 2, 0, True, False, "nlh", marks=_CPU_MARKS),
        pytest.param("cuda", 8, 2, 0, False, True, "zbl", marks=_GPU_MARKS),
        pytest.param("cuda", 8, 2, 0, True, False, "nlh", marks=_GPU_MARKS),
        pytest.param("cuda", 32, 4, 2, True, True, "zbl", marks=_GPU_MARKS),
        pytest.param("cuda", 128, 3, 4, False, True, "nlh", marks=_GPU_MARKS),
        pytest.param("cuda", 128, 3, 4, True, False, "zbl", marks=_GPU_MARKS),
    ],
)
def test_pair_potential_matches_the_portable_term(
    device: str,
    channels: int,
    canonical: bool,
    clamped: bool,
    lmax: int,
    radial_modes: int,
    mode: str,
) -> None:
    """A zero descriptor seed isolates the pair energy and its radial slope.

    The three CUDA widths select two-, four- and eight-lane reductions. The
    CPU implementation and the portable backward also see two limiting bonds
    at near-zero separation and just inside the pair cutoff.
    """
    from deepmd.dpmodel.composition.terms.inner_potential import (
        InnerPotential,
        atomic_pair_energies,
    )

    descriptor = _build_descriptor(
        channels, lmax, radial_modes, device=device, **(_CLAMP if clamped else {})
    )
    graph, atype = _build_graph(descriptor, canonical)
    arguments = _arguments(descriptor, graph, atype)
    potential = InnerPotential(type_map=["O", "H"], mode=mode, precision="float32")
    pair_table = torch.as_tensor(potential.pair_table, device=device)
    # Ghost nodes carry no energy, so their cotangent vanishes.
    seed = (torch.arange(atype.numel(), device=device) % 3 != 0).to(torch.float64)
    source, destination = graph.edge_index
    end = pair_table[atype[destination] * 3 + atype[source], 8]
    vectors = graph.edge_vec.clone()
    if device == "cpu":
        near, close = torch.nonzero(graph.edge_mask & seed[destination].bool())[:2, 0]
        vectors[near] = vectors[close] = 0
        vectors[near, 0] = end[near] * 0.999
        vectors[close, 0] = 1e-8
    output, state = torch.ops.deepmd.dpa4c_graph_compress(vectors, *arguments)
    edge = vectors.double().requires_grad_(True)
    reference = atomic_pair_energies(
        edge, graph.edge_index, atype, graph.edge_mask, pair_table, atype.numel()
    )
    (reference_gradient,) = torch.autograd.grad((reference[:, 0] * seed).sum(), edge)
    assert reference.max() > 1.0
    length = vectors.norm(dim=-1)
    assert ((length < end) & graph.edge_mask).sum() > 8
    assert ((length >= end) & graph.edge_mask).sum() > 8
    zero = torch.zeros_like(output)
    results = [
        torch.ops.deepmd.dpa4c_graph_compress_backward(
            zero, state, vectors, *arguments, pair_table, seed
        )
    ]
    if device == "cpu":
        results.append(
            from_graph(vectors, *arguments).cotangents(zero, pair_table, seed)
        )
    for edge_gradient, _, _, pair_energy in results:
        if device == "cpu":
            assert reference_gradient[near, 0] < 0
            torch.testing.assert_close(
                edge_gradient[near].double(),
                reference_gradient[near],
                atol=0,
                rtol=1e-3,
            )
        torch.testing.assert_close(pair_energy, reference, atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(
            edge_gradient.double(), reference_gradient, atol=3e-5, rtol=3e-5
        )
    no_pair = vectors.new_empty(0)
    plain_gradient, _, _, absent = torch.ops.deepmd.dpa4c_graph_compress_backward(
        torch.zeros_like(output), state, vectors, *arguments, no_pair, no_pair
    )
    assert absent.numel() == 0
    assert torch.count_nonzero(plain_gradient).item() == 0
    if device == "cpu":
        return

    # A pair term without energy cotangent leaves the descriptor gradient of
    # the plain backward. Without a clamp that gradient comes from the plain
    # specialization, which the compiler schedules and contracts independently
    # of the bridged one, so the two agree to single-precision rounding, far
    # below any slope of the pair term.
    cotangent = _cotangent(output)
    descriptor_gradient = _descriptor_backward(
        cotangent, state, graph.edge_vec, *arguments
    )[0]
    unseeded_gradient = torch.ops.deepmd.dpa4c_graph_compress_backward(
        cotangent,
        state,
        graph.edge_vec,
        *arguments,
        pair_table,
        torch.zeros_like(seed),
    )[0]
    scale = descriptor_gradient.abs().max().item()
    torch.testing.assert_close(
        unseeded_gradient, descriptor_gradient, atol=1e-6 * scale, rtol=1e-6
    )


@pytest.mark.cuda_ci
@_GPU
@pytest.mark.parametrize(("channels", "bridged"), [(8, False), (32, True)])
@pytest.mark.parametrize("sorted_rows", [False, True])
def test_padding_type_edge_has_zero_gradient(
    channels: int, bridged: bool, sorted_rows: bool
) -> None:
    """A padding endpoint removes both directions, regardless of CSR order."""
    descriptor = _build_descriptor(channels, **(_CLAMP if bridged else {}))
    vectors = torch.tensor([[1.0, 0.2, -0.1], [-1.0, -0.2, 0.1]], device="cuda")
    graph = _pair_graph(vectors, sorted_rows=sorted_rows)
    atype = torch.tensor([0, descriptor.ntypes], device="cuda")
    operator = torch.ops.deepmd.dpa4c_graph_compress
    arguments = _arguments(descriptor, graph, atype)
    output, state = operator(graph.edge_vec, *arguments)
    empty, _ = _empty_graph("cuda", len(atype))
    reference = operator(empty.edge_vec, *_arguments(descriptor, empty, atype))
    torch.testing.assert_close((output, state), reference, rtol=0, atol=0)
    gradient = _descriptor_backward(
        _cotangent(output), state, graph.edge_vec, *arguments
    )[0]
    assert torch.count_nonzero(gradient) == 0


@pytest.mark.cuda_ci
@_GPU
def test_int32_edge_indices() -> None:
    descriptor = _build_descriptor(8)
    graph, atype = _build_graph(descriptor, canonical=False)
    graph32 = dataclasses.replace(
        graph,
        edge_index=graph.edge_index.to(torch.int32),
        destination_order=graph.destination_order.to(torch.int32),
    )
    artifacts = build_compression_artifacts(descriptor)
    operator = torch.ops.deepmd.dpa4c_graph_compress

    def evaluate(edges: NeighborGraph) -> tuple[torch.Tensor, ...]:
        arguments = _arguments(descriptor, edges, atype, artifacts)
        output, state = operator(edges.edge_vec, *arguments)
        gradient = _descriptor_backward(
            _cotangent(output), state, edges.edge_vec, *arguments
        )[0]
        return output, state, gradient

    torch.testing.assert_close(evaluate(graph32), evaluate(graph))


@pytest.mark.cuda_ci
@_GPU
def test_canonical_table_lookup_clamps_far_edges() -> None:
    """Destination-sorted graphs clamp distances beyond table_max without NaN."""
    descriptor = _build_descriptor(32)
    vectors = torch.tensor(
        [[1.5, 0.0, 0.0], [1.0e8, 0.0, 0.0]], device="cuda", dtype=torch.float32
    )
    edge_index = torch.tensor([[1, 1], [0, 0]], device="cuda", dtype=torch.int64)
    edge_mask = torch.tensor([True, True], device="cuda", dtype=torch.bool)
    order = torch.tensor([0, 1], device="cuda", dtype=torch.int64)
    row_ptr = torch.tensor([0, 2, 2], device="cuda", dtype=torch.int64)
    n_node = torch.tensor([2], device="cuda", dtype=torch.int64)
    atype = torch.tensor([0, 1], device="cuda", dtype=torch.int64)
    operator = torch.ops.deepmd.dpa4c_graph_compress

    def run(*, sorted_rows: bool) -> tuple[torch.Tensor, torch.Tensor]:
        edge_vec = vectors.clone().requires_grad_(True)
        graph = NeighborGraph(
            edge_index=edge_index,
            edge_vec=edge_vec,
            edge_mask=edge_mask,
            n_node=n_node,
            destination_order=order,
            destination_row_ptr=row_ptr,
            destination_sorted=sorted_rows,
        )
        arguments = _arguments(descriptor, graph, atype)
        output, state = operator(edge_vec, *arguments)
        gradient = _descriptor_backward(
            _cotangent(output), state, edge_vec, *arguments
        )[0]
        return output, gradient

    canonical_out, canonical_grad = run(sorted_rows=True)
    general_out, general_grad = run(sorted_rows=False)
    assert torch.isfinite(canonical_out).all()
    assert torch.isfinite(canonical_grad).all()
    torch.testing.assert_close(canonical_out, general_out, rtol=0, atol=0)
    torch.testing.assert_close(canonical_grad, general_grad, rtol=0, atol=0)
