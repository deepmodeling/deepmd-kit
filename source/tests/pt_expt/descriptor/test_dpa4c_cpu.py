# SPDX-License-Identifier: LGPL-3.0-or-later
"""Numerical contract of the compressed DPA4C CPU operators.

The CPU kernels evaluate the same compressed equations as the CUDA ones and
reduce in a different order, so the contract is a tolerance against the
portable reference rather than a bitwise identity. Every structural parameter
the kernels specialize on -- the scalar width, the angular degree, the mode
rank, and the two topology forms -- is covered, because each selects a
different compiled body or a different addressing mode.
"""

import math
from typing import (
    Any,
)

import pytest
import torch

from deepmd.dpmodel.utils.neighbor_graph import (
    NeighborGraph,
    attach_edge_csr,
    graph_from_dense_quartet,
)
from deepmd.pt.utils.nlist import (
    extend_input_and_build_neighbor_list,
)
from deepmd.pt_expt.descriptor.dpa4c import (
    DescrptDPA4C,
)
from deepmd.pt_expt.kernels.dpa4c.graph_compress import (
    _LOW_RANK_SLOPE_LENGTH,
    _portable_inputs,
    _radial_knots,
    _reference_backward,
    _reference_descriptor,
    _reference_forward,
    build_compression_artifacts,
    build_low_rank_table,
    build_radial_table,
    compressed_operator_arguments,
    contact_edges_input,
    descriptor_profile,
    dpa4c_graph_compress,
    ensure_registered,
    op_available,
)
from deepmd.pt_expt.kernels.edge_force_virial import (
    edge_force_virial,
)
from deepmd.pt_expt.kernels.edge_force_virial import op_available as force_op_available
from deepmd.pt_expt.kernels.graph_fitting import op_available as fitting_op_available
from deepmd.pt_expt.kernels.utils import (
    backend_device_type,
)

_CPU = pytest.mark.skipif(
    backend_device_type() != "cpu" or not op_available(),
    reason="the CPU backend and the compiled DPA4C CPU operator are required",
)
_CPU_FORCE = pytest.mark.skipif(
    backend_device_type() != "cpu" or not force_op_available(),
    reason="the CPU backend and the compiled force operator are required",
)
_CPU_FITTING = pytest.mark.skipif(
    backend_device_type() != "cpu" or not fitting_op_available(),
    reason="the CPU backend and the compiled fitting operator are required",
)


#: Element symbols of the two test types.
_TYPE_MAP = ["O", "H"]

#: Data edges of the three type pairs in Å, in the order OO, OH, HH, wide
#: enough that the random test cluster populates the frozen zone, the
#: transition zone and the plain zone of the contact clamp of every pair.
#: The pairs differ, so a kernel that gathered the edge of the wrong pair would
#: misplace the window.
_EDGES = {(0, 0): 2.4, (0, 1): 2.0, (1, 1): 1.6}

#: Inner fraction of the contact clamp of the test descriptors.
_CLAMP = {"contact_clamp": 0.6}


def _set_contact_edges(descriptor: DescrptDPA4C) -> None:
    """Replace the data edges of the clamp of a descriptor by ``_EDGES``.

    The edges are a runtime buffer of the clamp, updated in place during
    training; the test cluster is random, so its shortest contacts are not the
    covalent bond lengths a fresh clamp starts from.
    """
    edges = descriptor.contact_clamp.edges
    with torch.no_grad():
        for (center, neighbor), value in _EDGES.items():
            edges[center, neighbor] = value
            edges[neighbor, center] = value


def _build_descriptor(
    channels: int,
    lmax: int = 2,
    radial_modes: int = 0,
    **clamp: float,
) -> DescrptDPA4C:
    descriptor = DescrptDPA4C(
        rcut=3.0,
        ntypes=2,
        channels=channels,
        lmax=lmax,
        n_radial=8,
        radial_modes=radial_modes,
        precision="float32",
        seed=17,
        type_map=_TYPE_MAP,
        **clamp,
    ).eval()
    if descriptor.contact_clamp is not None:
        _set_contact_edges(descriptor)
    return descriptor


def _contact_zones(
    descriptor: DescrptDPA4C,
    graph: Any,
    atype: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Count the valid edges frozen, in transition and beyond the data edge.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        The number of valid edges at or below ``a e``, between ``a e`` and
        ``e``, and at or beyond ``e``, for the data edge ``e`` of each pair.
    """
    source, destination = graph.edge_index[0], graph.edge_index[1]
    distance = graph.edge_vec.norm(dim=-1)
    edge = descriptor.contact_clamp.edges.to(distance.dtype)[
        atype[destination], atype[source]
    ]
    inner = descriptor.contact_clamp.inner
    valid = graph.edge_mask
    frozen = (distance <= inner * edge) & valid
    plain = (distance >= edge) & valid
    return frozen.sum(), (valid & ~frozen & ~plain).sum(), plain.sum()


def test_fixed_basis_types_freeze_the_basis() -> None:
    """``/fix`` basis types keep the DPA4C basis parameters out of training."""
    for family in ("bessel", "gaussian"):
        fixed = DescrptDPA4C(
            rcut=3.0,
            ntypes=2,
            channels=8,
            lmax=2,
            n_radial=8,
            precision="float32",
            seed=17,
            type_map=_TYPE_MAP,
            basis_type=f"{family}/fix",
        )
        assert fixed.radial_basis.basis_family == family
        assert not fixed.radial_basis.adam_freqs.requires_grad
        frozen = [name for name, p in fixed.named_parameters() if not p.requires_grad]
        assert frozen == ["radial_basis.adam_freqs"]
        assert fixed.serialize()["basis_type"] == f"{family}/fix"


def test_adam_route_patterns_name_the_first_radial_layer() -> None:
    """The descriptor routes the layer that reads the radial basis to AdamW.

    The attention of a multi-block descriptor stays on the default route.
    """
    descriptor = DescrptDPA4C(
        rcut=[3.0, 2.5],
        n_blocks=2,
        ntypes=2,
        channels=8,
        lmax=2,
        n_radial=8,
        radial_modes=2,
        precision="float32",
        seed=17,
        type_map=_TYPE_MAP,
    )
    patterns = descriptor.adam_route_patterns()
    assert patterns == ["radial_embedding.layers.0."]
    names = [name for name, _ in descriptor.named_parameters()]
    routed = [name for name in names if any(pattern in name for pattern in patterns)]
    assert routed == ["radial_embedding.layers.0.w"]


def _build_graph(descriptor: DescrptDPA4C, canonical: bool, node_count: int = 24):
    generator = torch.Generator().manual_seed(23)
    coordinate = 5.0 * torch.rand(
        1,
        node_count,
        3,
        dtype=torch.float32,
        generator=generator,
    )
    atype = torch.arange(node_count).reshape(1, -1) % 2
    coord_ext, atype_ext, mapping, nlist = extend_input_and_build_neighbor_list(
        coordinate,
        atype,
        descriptor.rcut,
        [48],
        mixed_types=True,
        box=None,
    )
    graph, flat_type = graph_from_dense_quartet(coord_ext, atype_ext, nlist, mapping)
    return attach_edge_csr(graph, flat_type.shape[0], canonicalize=canonical), flat_type


def _arguments(descriptor: DescrptDPA4C, graph, atype: torch.Tensor) -> tuple:
    ensure_registered()
    artifacts = build_compression_artifacts(descriptor, stride=0.01)
    return (
        graph.edge_index,
        graph.edge_mask,
        graph.destination_order,
        graph.destination_row_ptr,
        atype,
        artifacts["data"],
        artifacts["basis_table"],
        artifacts["basis_matrix"],
        artifacts["pair_film"],
        artifacts["pair_mixing"],
        artifacts["type_embedding"],
        artifacts["readout_matrices"],
        artifacts["coupling_meta"],
        artifacts["coupling_entry"],
        artifacts["coupling_value"],
        artifacts["output_mean"],
        artifacts["output_inv_std"],
        artifacts["spin_type"][:0],
        artifacts["spin_pair"],
        artifacts["spin_type"],
        contact_edges_input(descriptor),
        bool(graph.destination_sorted),
        int(descriptor.lmax),
        *(float(value) for value in artifacts["info"]),
        0.0 if descriptor.contact_clamp is None else descriptor.contact_clamp.inner,
    )


def _descriptor_backward(
    cotangent: torch.Tensor,
    state: torch.Tensor,
    edge_vec: torch.Tensor,
    *arguments: Any,
) -> tuple[torch.Tensor, ...]:
    """Differentiate the descriptor alone, without an analytical pair potential."""
    no_pair = edge_vec.new_empty(0)
    return torch.ops.deepmd.dpa4c_graph_compress_backward(
        cotangent, state, edge_vec, *arguments, no_pair, no_pair
    )[:3]


def _spin_free(arguments: tuple) -> tuple:
    """Drop the low-rank table and the native spin block for the CPU reference.

    The reference reads the radial table itself, and the CPU kernel implements
    no spin.
    """
    portable = _portable_inputs(arguments)
    return (*portable[:15], *portable[18:])


def _check_parity(descriptor: DescrptDPA4C, canonical: bool) -> None:
    graph, atype = _build_graph(descriptor, canonical)
    arguments = _arguments(descriptor, graph, atype)
    output, state = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)
    assert state.shape == (
        atype.shape[0],
        descriptor_profile(descriptor.channels, descriptor.lmax).state_width,
    )

    reference_edge = graph.edge_vec.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        reference = _reference_descriptor(reference_edge, *_spin_free(arguments))
    torch.testing.assert_close(output, reference, atol=3.0e-5, rtol=3.0e-5)

    cotangent = torch.linspace(-0.7, 1.3, output.numel()).reshape_as(output)
    (reference_gradient,) = torch.autograd.grad(
        (reference * cotangent).sum(), reference_edge
    )
    gradient = _descriptor_backward(cotangent, state, graph.edge_vec, *arguments)[0]
    torch.testing.assert_close(gradient, reference_gradient, atol=8.0e-6, rtol=1.0e-4)


@_CPU
@pytest.mark.parametrize("channels", [8, 16, 32, 64, 128])
@pytest.mark.parametrize("canonical", [False, True])
def test_forward_backward_parity(channels: int, canonical: bool) -> None:
    """Both topology forms reproduce the portable compressed descriptor."""
    _check_parity(_build_descriptor(channels), canonical)


@_CPU
@pytest.mark.parametrize("canonical", [False, True])
def test_contact_clamp_parity(canonical: bool) -> None:
    """The clamped separation reproduces the portable descriptor.

    The reference evaluates the clamp in its own form, so it is first pinned
    to the descriptor equations and then serves the kernel comparison. The
    test cluster populates the frozen zone, the transition zone and the plain
    zone of the clamp.
    """
    descriptor = _build_descriptor(32, lmax=3, radial_modes=2, **_CLAMP)
    graph, atype = _build_graph(descriptor, canonical)
    frozen, transition, plain = _contact_zones(descriptor, graph, atype)
    assert frozen > 8 and transition > 8 and plain > 8
    reference = _reference_descriptor(
        graph.edge_vec, *_spin_free(_arguments(descriptor, graph, atype))
    )
    portable, _ = descriptor.call_graph(
        graph, atype, type_embedding=descriptor.type_embedding.call()
    )
    torch.testing.assert_close(reference, portable, atol=3.0e-5, rtol=3.0e-5)
    _check_parity(descriptor, canonical)


@_CPU
@pytest.mark.parametrize("mode", ["zbl", "nlh"])
@pytest.mark.parametrize("clamped", [True, False])
@pytest.mark.parametrize("canonical", [False, True])
def test_pair_potential_matches_the_portable_term(
    canonical: bool,
    clamped: bool,
    mode: str,
) -> None:
    """The backward scan evaluates the truncated pair potential of a bridged model.

    A vanishing descriptor cotangent isolates the term: the edge gradient is
    then the pair slope alone, weighted by the energy cotangent of the
    destination, and the scan returns the pair energy of every node. The
    portable reference backs the traced form of the fused operator. Without a
    contact clamp the pair table alone selects the bridged backward, behind a
    plain forward. The scan reads the coefficients of whichever potential
    filled the table, so both supported modes ride the same kernel.

    The end radii of the pairs lie inside the cluster, so the test covers
    bonds on both sides of the truncation.
    """
    from deepmd.dpmodel.atomic_model.inner_potential import (
        InnerPotential,
    )
    from deepmd.pt_expt.kernels.dpa4c.graph_compress import (
        _reference_backward,
    )

    descriptor = _build_descriptor(32, **(_CLAMP if clamped else {}))
    graph, atype = _build_graph(descriptor, canonical)
    arguments = _arguments(descriptor, graph, atype)
    potential = InnerPotential(type_map=["O", "H"], mode=mode, precision="float32")
    pair_table = torch.as_tensor(potential.pair_table)
    # Ghost nodes carry no energy, so their cotangent vanishes.
    seed = (torch.arange(atype.shape[0], device="cpu") % 3 != 0).to(torch.float64)

    source, destination = graph.edge_index
    end = pair_table[atype[destination] * 3 + atype[source], 8]
    # Isolate the small radial force just inside one pair's cutoff.
    near = torch.nonzero(graph.edge_mask & seed[destination].bool())[0, 0]
    vectors = graph.edge_vec.clone()
    vectors[near] = 0
    vectors[near, 0] = end[near] * 0.999
    close = torch.nonzero(graph.edge_mask & seed[destination].bool())[1, 0]
    vectors[close] = 0
    vectors[close, 0] = 1e-8
    output, state = torch.ops.deepmd.dpa4c_graph_compress(vectors, *arguments)
    edge = vectors.double().requires_grad_(True)
    reference = potential.call(
        edge, graph.edge_index, atype, graph.edge_mask, atype.shape[0]
    )[0]
    (reference_gradient,) = torch.autograd.grad((reference[:, 0] * seed).sum(), edge)
    assert reference.max() > 1.0
    length = vectors.norm(dim=-1)
    assert ((length < end) & graph.edge_mask).sum() > 8
    assert ((length >= end) & graph.edge_mask).sum() > 8
    for backward in (
        torch.ops.deepmd.dpa4c_graph_compress_backward,
        _reference_backward,
    ):
        edge_gradient, _, _, pair_energy = backward(
            torch.zeros_like(output),
            state,
            vectors,
            *arguments,
            pair_table,
            seed,
        )
        assert reference_gradient[near, 0] < 0
        torch.testing.assert_close(
            edge_gradient[near].double(), reference_gradient[near], atol=0, rtol=1e-3
        )
        torch.testing.assert_close(pair_energy, reference, atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(
            edge_gradient.double(), reference_gradient, atol=3e-5, rtol=3e-5
        )

    no_pair = graph.edge_vec.new_empty(0)
    plain_gradient, _, _, absent = torch.ops.deepmd.dpa4c_graph_compress_backward(
        torch.zeros_like(output), state, vectors, *arguments, no_pair, no_pair
    )
    assert absent.numel() == 0
    assert torch.count_nonzero(plain_gradient).item() == 0


@_CPU
@pytest.mark.parametrize("lmax", [2, 3, 4])
@pytest.mark.parametrize("radial_modes", [0, 2, 4, 8])
def test_degree_and_mode_parity(lmax: int, radial_modes: int) -> None:
    """Every compiled angular degree and mode rank reproduces the reference."""
    _check_parity(_build_descriptor(32, lmax=lmax, radial_modes=radial_modes), True)


@_CPU
def test_masked_edges_are_ignored() -> None:
    """A masked edge contributes nothing and receives a zero cotangent.

    The mask is the only reason a CSR row may address an edge the descriptor
    must not read, so the two paths through it are asserted directly rather
    than left to the size of a tolerance.
    """
    descriptor = _build_descriptor(32)
    graph, atype = _build_graph(descriptor, canonical=False)
    arguments = _arguments(descriptor, graph, atype)
    reference, _ = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)

    padded = torch.cat([graph.edge_vec, graph.edge_vec[:8]])
    mask = torch.cat([graph.edge_mask, torch.zeros(8, dtype=torch.bool)])
    index = torch.cat([graph.edge_index, graph.edge_index[:, :8]], dim=1)
    order = torch.cat(
        [graph.destination_order, torch.arange(8) + graph.edge_vec.shape[0]]
    )
    extended = (index, mask, order, *arguments[3:])
    output, state = torch.ops.deepmd.dpa4c_graph_compress(padded, *extended)
    torch.testing.assert_close(output, reference)

    cotangent = torch.ones_like(output)
    gradient = _descriptor_backward(cotangent, state, padded, *extended)[0]
    assert torch.all(gradient[graph.edge_vec.shape[0] :] == 0.0)


@_CPU_FORCE
def test_force_virial_matches_the_scatter_reference() -> None:
    """The CSR assembly reproduces the array-API scatter it replaces."""
    from deepmd.dpmodel.utils.neighbor_graph import (
        edge_force_virial as reference_assembly,
    )

    descriptor = _build_descriptor(16)
    graph, atype = _build_graph(descriptor, canonical=True)
    generator = torch.Generator().manual_seed(11)
    edge_gradient = torch.randn(
        graph.edge_vec.shape, dtype=torch.float64, generator=generator
    )
    edge_vec = graph.edge_vec.to(torch.float64)

    force, atom_virial, virial, _ = edge_force_virial(
        edge_gradient,
        edge_vec,
        graph.edge_index,
        graph.edge_mask,
        graph.destination_order,
        graph.destination_row_ptr,
        graph.source_order,
        graph.source_row_ptr,
        graph.n_node,
        edge_gradient.new_empty(0),
        atype.shape[0],
        True,
    )
    expected_force, expected_atom_virial, expected_virial = reference_assembly(
        edge_gradient,
        edge_vec,
        graph.edge_index,
        graph.edge_mask,
        graph.n_node,
        node_capacity=atype.shape[0],
    )
    torch.testing.assert_close(force, expected_force)
    torch.testing.assert_close(atom_virial, expected_atom_virial)
    torch.testing.assert_close(virial, expected_virial)


@_CPU_FORCE
def test_build_graph_csr_rejects_unsorted_destinations() -> None:
    """The optimized CSR builder rejects an invalid destination ordering."""
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="destinations must be sorted"):
        torch.ops.deepmd.build_graph_csr(edge_index, 2, 2)


@_CPU_FITTING
@pytest.mark.parametrize("activation", ["tanh", "silu"])
def test_fitting_matches_the_dense_network(activation: str) -> None:
    """The fused fitting reproduces the plain MLP, forward and backward.

    Both activations are covered because they differ in what the forward
    leaves for the backward: tanh's derivative is algebraic in its output, so
    the state is the activation, while silu's needs its argument.
    """
    from deepmd.dpmodel.fitting.ener_fitting import (
        EnergyFittingNet as EnergyFittingNetDP,
    )
    from deepmd.pt_expt.fitting.ener_fitting import (
        EnergyFittingNet,
    )
    from deepmd.pt_expt.kernels.graph_fitting import (
        fitting_operator_arguments,
    )

    torch.manual_seed(5)
    fitting = EnergyFittingNet(
        ntypes=2,
        dim_descrpt=24,
        neuron=[32, 32, 32],
        resnet_dt=False,
        activation_function=activation,
        precision="float32",
        mixed_types=True,
        seed=3,
    ).eval()
    arguments = fitting_operator_arguments(fitting)
    descriptor = torch.randn(19, 24, dtype=torch.float32)
    atype = torch.arange(19) % 2
    bias = torch.zeros(2, dtype=torch.float64)

    leaf = descriptor.clone().requires_grad_(True)
    with torch.enable_grad():
        reference = EnergyFittingNetDP.call_graph(fitting, leaf, atype)["energy"]
    energy, saved = torch.ops.deepmd.graph_fitting(
        descriptor,
        atype,
        arguments.weights,
        arguments.biases,
        arguments.residuals,
        arguments.head_weight,
        arguments.head_bias,
        bias,
        arguments.activation,
    )
    torch.testing.assert_close(
        energy.reshape(-1),
        reference.detach().double().reshape(-1),
        atol=2e-5,
        rtol=2e-5,
    )

    cotangent = torch.linspace(-1.0, 1.0, 19, dtype=torch.float64).reshape(-1, 1)
    gradient = torch.ops.deepmd.graph_fitting_backward(
        cotangent,
        saved,
        arguments.weights,
        arguments.biases,
        arguments.residuals,
        arguments.head_weight,
        arguments.activation,
    )
    (expected,) = torch.autograd.grad((reference.double() * cotangent).sum(), leaf)
    torch.testing.assert_close(gradient, expected.float(), atol=2e-5, rtol=2e-5)

    with pytest.raises(RuntimeError, match="atype must be contiguous CPU int64"):
        torch.ops.deepmd.graph_fitting(
            descriptor,
            atype[:-1],
            arguments.weights,
            arguments.biases,
            arguments.residuals,
            arguments.head_weight,
            arguments.head_bias,
            bias,
            arguments.activation,
        )
    with pytest.raises(RuntimeError, match="bias_atom_e must be contiguous CPU fp64"):
        torch.ops.deepmd.graph_fitting(
            descriptor,
            atype,
            arguments.weights,
            arguments.biases,
            arguments.residuals,
            arguments.head_weight,
            arguments.head_bias,
            bias.reshape(1, -1),
            arguments.activation,
        )

    for invalid_type in (-1, bias.numel()):
        with pytest.raises(
            IndexError, match=r"atype values must satisfy 0 <= atype < 2"
        ):
            torch.ops.deepmd.graph_fitting(
                descriptor[:1],
                torch.tensor([invalid_type], dtype=torch.int64),
                arguments.weights,
                arguments.biases,
                arguments.residuals,
                arguments.head_weight,
                arguments.head_bias,
                bias,
                arguments.activation,
            )

    empty_energy, empty_saved = torch.ops.deepmd.graph_fitting(
        descriptor[:0],
        atype[:0],
        arguments.weights,
        arguments.biases,
        arguments.residuals,
        arguments.head_weight,
        arguments.head_bias,
        bias,
        arguments.activation,
    )
    assert empty_energy.shape == (0, 1)
    assert empty_saved.numel() == 0


@_CPU_FITTING
def test_fitting_tanh_saturates_for_large_inputs() -> None:
    """The vectorized tanh remains finite when the unused series would overflow."""
    from deepmd.pt_expt.fitting.ener_fitting import (
        EnergyFittingNet,
    )
    from deepmd.pt_expt.kernels.graph_fitting import (
        fitting_operator_arguments,
    )

    fitting = EnergyFittingNet(
        ntypes=1,
        dim_descrpt=12,
        neuron=[16],
        resnet_dt=False,
        activation_function="tanh",
        precision="float32",
        mixed_types=True,
        seed=3,
    ).eval()
    arguments = fitting_operator_arguments(fitting)
    descriptor = torch.full((4, 12), 1.0e8, dtype=torch.float32)
    energy, _ = torch.ops.deepmd.graph_fitting(
        descriptor,
        torch.zeros(4, dtype=torch.int64),
        arguments.weights,
        arguments.biases,
        arguments.residuals,
        arguments.head_weight,
        arguments.head_bias,
        torch.zeros(1, dtype=torch.float64),
        arguments.activation,
    )

    assert torch.isfinite(energy).all()


@_CPU
def test_prepared_table_is_reused_across_calls() -> None:
    """A second call on the same artifacts reuses the re-laid-out tables.

    The re-layout costs a pass over a few megabytes, which is amortized only
    if it happens once per model rather than once per step. The observable
    consequence is that two calls agree exactly, since a rebuilt table would
    still agree; the assertion here is on the cost, measured as the ratio of
    the second call to the first on a system small enough that the table
    dominates.
    """
    import time

    descriptor = _build_descriptor(128)
    graph, atype = _build_graph(descriptor, canonical=True, node_count=8)
    arguments = _arguments(descriptor, graph, atype)

    start = time.perf_counter()
    first, _ = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)
    first_seconds = time.perf_counter() - start

    start = time.perf_counter()
    second, _ = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)
    second_seconds = time.perf_counter() - start

    torch.testing.assert_close(first, second)
    assert second_seconds < 0.5 * first_seconds


@_CPU
@pytest.mark.parametrize("canonical", [False, True])
def test_leading_table_views_keep_their_interval_count(canonical: bool) -> None:
    """A short leading view must not supply the prepared table for a full one."""
    descriptor = _build_descriptor(16, radial_modes=2)
    graph, atype = _build_graph(descriptor, canonical=canonical)
    arguments = _arguments(descriptor, graph, atype)
    table = arguments[5]
    short_arguments = (*arguments[:5], table[:1], *arguments[6:])
    assert short_arguments[5].data_ptr() == table.data_ptr()
    # Populate the cache using only the first interval. The subsequent call
    # needs later intervals from the same storage and the same data address.
    torch.ops.deepmd.dpa4c_graph_compress(
        torch.zeros_like(graph.edge_vec), *short_arguments
    )
    output, state = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)

    reference_edge = graph.edge_vec.detach().clone().requires_grad_(True)
    reference = _reference_descriptor(reference_edge, *_spin_free(arguments))
    torch.testing.assert_close(output, reference, atol=3.0e-5, rtol=3.0e-5)
    cotangent = torch.linspace(-0.7, 1.3, output.numel()).reshape_as(output)
    (reference_gradient,) = torch.autograd.grad(
        (reference * cotangent).sum(), reference_edge
    )
    gradient = _descriptor_backward(cotangent, state, graph.edge_vec, *arguments)[0]
    torch.testing.assert_close(gradient, reference_gradient, atol=8.0e-6, rtol=1.0e-4)


def _check_cached_table_views(graph: Any, arguments: tuple) -> None:
    """Compare shared-storage views with freshly prepared native tables."""
    output, state = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)
    fresh = tuple(
        argument.clone() if index in (5, 8, 9) else argument
        for index, argument in enumerate(arguments)
    )
    reference, reference_state = torch.ops.deepmd.dpa4c_graph_compress(
        graph.edge_vec, *fresh
    )
    torch.testing.assert_close(output, reference, atol=0, rtol=0)
    torch.testing.assert_close(state, reference_state, atol=0, rtol=0)
    cotangent = torch.linspace(-0.7, 1.3, output.numel()).reshape_as(output)
    gradient = _descriptor_backward(cotangent, state, graph.edge_vec, *arguments)[0]
    reference_gradient = _descriptor_backward(
        cotangent, reference_state, graph.edge_vec, *fresh
    )[0]
    torch.testing.assert_close(gradient, reference_gradient, atol=0, rtol=0)


@_CPU
@pytest.mark.parametrize("radial_modes", [0, 2])
def test_leading_pair_table_views_keep_their_type_count(radial_modes: int) -> None:
    """The full type table needs pair rows absent from a shorter leading view."""
    descriptor = _build_descriptor(16, radial_modes=radial_modes)
    graph, atype = _build_graph(descriptor, canonical=True)
    arguments = _arguments(descriptor, graph, atype)
    short = list(arguments)
    # The smaller configuration has one real type and one padding type.
    # Its warm-up graph contains only the real type, so every read is valid.
    short[4] = torch.zeros_like(atype)
    short[8] = arguments[8][:4]
    short[9] = arguments[9][:4]
    short[10] = arguments[10][:2]
    short[20] = arguments[20][:2]
    for index in (5, 8, 9):
        assert short[index].is_contiguous()
        assert short[index].data_ptr() == arguments[index].data_ptr()
    torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *short)

    _check_cached_table_views(graph, arguments)


@_CPU
@pytest.mark.parametrize(
    ("channels", "radial_modes"), [(8, 4), (16, 2)], ids=["channels", "modes"]
)
def test_reshaped_table_views_keep_their_layout(
    channels: int, radial_modes: int
) -> None:
    """Identical storage addresses do not imply identical coefficient packing."""
    descriptor = _build_descriptor(16, radial_modes=4)
    graph, atype = _build_graph(descriptor, canonical=True)
    arguments = _arguments(descriptor, graph, atype)
    smaller = list(
        _arguments(_build_descriptor(channels, radial_modes=radial_modes), graph, atype)
    )
    for index in (5, 8, 9):
        original = arguments[index]
        target = smaller[index]
        smaller[index] = original.flatten()[: target.numel()].view(target.shape)
        assert smaller[index].is_contiguous()
        assert smaller[index].data_ptr() == original.data_ptr()
    assert smaller[5].shape[0] == arguments[5].shape[0]
    # Warm the larger layout first: even a stale cache leaves sufficient
    # buffer space for the smaller call, but its coefficient packing is wrong.
    torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)

    _check_cached_table_views(graph, tuple(smaller))


@_CPU
@pytest.mark.parametrize("rewrite", ["rebound", "in_place"])
@pytest.mark.parametrize("table", [8, 9], ids=["pair_film", "pair_mixing"])
def test_new_pair_tables_reach_the_kernel(table: int, rewrite: str) -> None:
    """New ordered pair tables reach the kernel beside the same radial table.

    A charge-state rebuild leaves the radial table bound and brings new
    ordered pair tables in one of two ways: the eager descriptor binds new
    tensors, while a frozen lower has its constants rewritten in place, after
    which AOTInductor wraps the same bytes in a new tensor, as the DLPack
    import does here. In neither case may the call be served the tables
    prepared for the previous contents. The FiLM and mode-mixing tables
    follow the radial and low-rank tables among the operator arguments.
    """
    descriptor = _build_descriptor(16, radial_modes=2)
    graph, atype = _build_graph(descriptor, canonical=False)
    arguments = list(_arguments(descriptor, graph, atype))
    first, _ = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)
    contents = 1.5 * arguments[table] + 0.2
    if rewrite == "in_place":
        arguments[table] = torch.from_dlpack(arguments[table].copy_(contents))
    else:
        arguments[table] = contents
    second, _ = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)

    reference = _reference_descriptor(graph.edge_vec, *_spin_free(tuple(arguments)))
    torch.testing.assert_close(second, reference, atol=3.0e-5, rtol=3.0e-5)
    assert (second - first).abs().max() > 1.0e-3


@_CPU
@pytest.mark.parametrize("table", ["data", "pair_film", "pair_mixing"])
@pytest.mark.parametrize("load", ["copy", "assign", "assign_alias"])
@pytest.mark.parametrize("inference", [False, True])
def test_loaded_compression_tables_replace_prepared_tables(
    table: str, load: str, inference: bool
) -> None:
    """Loading a snapshot must not reuse tables prepared before the load."""
    descriptor = _build_descriptor(16, radial_modes=2)
    artifacts = build_compression_artifacts(descriptor, stride=0.01)
    graph, atype = _build_graph(descriptor, canonical=True)
    with torch.inference_mode(inference):
        # Cloning here also covers inference tensors, which have no version
        # counters for a native cache to consult.
        descriptor._set_compression(
            {name: value.clone() for name, value in artifacts.items()}
        )
        assert descriptor.compress_data.is_inference() == inference

        def arguments() -> tuple:
            return (
                graph.edge_index,
                graph.edge_mask,
                graph.destination_order,
                graph.destination_row_ptr,
                atype,
                *compressed_operator_arguments(descriptor),
                bool(graph.destination_sorted),
                descriptor.lmax,
                *descriptor._compression_scalars,
            )

        ensure_registered()
        before, _ = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments())
        state = descriptor.state_dict()
        if load != "assign_alias":
            state = {name: value.clone() for name, value in state.items()}
        # The alias case retains the state dict's original shared storage,
        # including when assign=True restores those very tensors.
        state[f"compress_{table}"].mul_(1.5).add_(0.2)
        descriptor.load_state_dict(state, assign=load != "copy")
        after, _ = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments())
        _check_cached_table_views(graph, arguments())
        assert (after - before).abs().max() > 1.0e-3


@_CPU
@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("partial", [False, True])
def test_loaded_compression_metadata_reaches_the_kernel(
    assign: bool, partial: bool
) -> None:
    """A same-shaped replacement table must use its own radial stride."""
    descriptor = _build_descriptor(16, radial_modes=2, **_CLAMP)
    replacement = _build_descriptor(16, radial_modes=2, **_CLAMP)
    # Both valid strides need twelve rows, so an ordinary state load can
    # replace the coefficients without changing the buffer's shape.
    descriptor.enable_compression(0.5, table_stride_1=0.25)
    replacement.enable_compression(0.5, table_stride_1=0.26)
    assert descriptor.compress_data.shape == replacement.compress_data.shape
    graph, atype = _build_graph(descriptor, canonical=True)
    expected = dpa4c_graph_compress(replacement, graph, atype)
    dpa4c_graph_compress(descriptor, graph, atype)
    clamp = descriptor._compression_scalars[descriptor.compress_info.numel() :]

    # A parent exercises the state-key prefix for full and partial loads.
    parent = torch.nn.ModuleList([descriptor])
    state = torch.nn.ModuleList([replacement]).state_dict()
    if partial:
        state = {
            name: value
            for name, value in state.items()
            if name in ("0.compress_data", "0.compress_info")
        }
    parent.load_state_dict(state, assign=assign, strict=not partial)
    output = dpa4c_graph_compress(descriptor, graph, atype)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    assert descriptor._compression_scalars == (
        *replacement.compress_info.tolist(),
        *clamp,
    )


def test_loaded_contact_edges_reach_the_compressed_kernel() -> None:
    """A state load moves the frozen copy of the contact edges with the clamp."""
    descriptor = _build_descriptor(16, radial_modes=2, **_CLAMP)
    replacement = _build_descriptor(16, radial_modes=2, **_CLAMP)
    with torch.no_grad():
        replacement.contact_clamp.edges.mul_(0.5)
    descriptor.enable_compression(0.5, table_stride_1=0.25)
    before = descriptor.compress_contact_edges.clone()
    # The replacement is not compressed, so only the shared weights and the
    # clamp are loaded.
    descriptor.load_state_dict(replacement.state_dict(), strict=False)
    loaded = contact_edges_input(descriptor)
    assert not torch.equal(loaded, before)
    torch.testing.assert_close(
        descriptor.compress_contact_edges, loaded, atol=0, rtol=0
    )


@pytest.mark.parametrize("assign", [False, True])
def test_compression_state_can_load_after_inference_mode(assign: bool) -> None:
    """An inference-mode load must not prevent a later ordinary state load."""
    descriptor = _build_descriptor(16, radial_modes=2)
    descriptor.enable_compression(0.5, table_stride_1=0.01)
    # Load through a parent to exercise the descriptor's state-key prefix.
    parent = torch.nn.ModuleList([descriptor])
    # Keep the input ordinary to isolate whether rebinding under the caller's
    # inference mode creates buffers that the next ordinary load cannot update.
    # Loading inference tensors themselves is covered by the cache tests above.
    state = {name: value.clone() for name, value in parent.state_dict().items()}
    with torch.inference_mode():
        parent.load_state_dict(state, assign=assign)
    parent.load_state_dict(state)
    for name, value in parent.state_dict().items():
        torch.testing.assert_close(value, state[name], atol=0, rtol=0)


@_CPU
def test_spin_descriptor_keeps_the_reference_path() -> None:
    """A spin-conditioned descriptor is declined rather than mis-evaluated.

    The CPU kernels carry no magnetic branch, so the decline has to come from
    the availability gate. Structural eligibility is unaffected: the tables
    still belong to the snapshot, which a CUDA host can consume.
    """
    from deepmd.pt_expt.kernels.dpa4c.graph_compress import (
        ef_op_available,
        mega_eligible,
        op_available,
    )

    with_spin = DescrptDPA4C(
        rcut=3.0,
        ntypes=2,
        channels=32,
        lmax=2,
        n_radial=8,
        precision="float32",
        seed=17,
        type_map=_TYPE_MAP,
        use_spin=[True, False],
    ).eval()
    assert mega_eligible(with_spin)
    assert op_available()
    assert not op_available(spin=True)
    assert not ef_op_available(spin=True)


@_CPU
def test_empty_graph_produces_the_isolated_atom_descriptor() -> None:
    """A node with no edge reduces to the moment floor rather than to a NaN.

    The normalizer is ``sqrt(mass + 1/4)``, so an isolated atom is finite by
    construction; the guard matters because a deployed system routinely
    carries padding nodes that own no edge at all.
    """
    descriptor = _build_descriptor(32)
    graph, atype = _build_graph(descriptor, canonical=True)
    arguments = _arguments(descriptor, graph, atype)
    empty_rows = torch.zeros_like(graph.destination_row_ptr)
    output, state = torch.ops.deepmd.dpa4c_graph_compress(
        graph.edge_vec, *arguments[:3], empty_rows, *arguments[4:]
    )
    assert torch.isfinite(output).all()
    assert torch.isfinite(state).all()
    torch.testing.assert_close(state[:, 0], torch.full_like(state[:, 0], 0.5))
    torch.testing.assert_close(state[:, 1], torch.full_like(state[:, 1], 0.5))


@pytest.mark.parametrize("node_count", [0, 2])
def test_empty_multiblock_reference_preserves_feature_width(node_count: int) -> None:
    """Zero-edge graphs retain the declared node and feature axes through backward."""
    descriptor = _build_descriptor(8, n_blocks=2).cpu()
    counts = torch.tensor([node_count], dtype=torch.int64, device="cpu")
    order = torch.empty(0, dtype=torch.int64, device="cpu")
    rows = torch.zeros(node_count + 1, dtype=torch.int64, device="cpu")
    graph = NeighborGraph(
        n_node=counts,
        n_local=counts,
        edge_index=torch.empty(2, 0, dtype=torch.int64, device="cpu"),
        edge_vec=torch.empty(0, 3, dtype=torch.float32, device="cpu"),
        edge_mask=torch.empty(0, dtype=torch.bool, device="cpu"),
        destination_order=order,
        destination_row_ptr=rows,
        source_order=order,
        source_row_ptr=rows,
    )
    atype = torch.arange(node_count, dtype=torch.int64, device="cpu") % 2
    expected, _ = descriptor.call_graph(graph, atype)
    artifacts = build_compression_artifacts(descriptor)
    arguments = _arguments(descriptor, graph, atype)
    output, state = _reference_forward(
        graph.edge_vec, *arguments, blocks_record=artifacts["blocks"]
    )
    assert output.shape == (node_count, descriptor.get_dim_out())
    torch.testing.assert_close(output, expected)
    gradients = _reference_backward(
        torch.ones_like(output),
        state,
        graph.edge_vec,
        *arguments,
        graph.edge_vec.new_empty(0),
        graph.edge_vec.new_empty(0),
        blocks_record=artifacts["blocks"],
    )
    assert gradients[0].shape == (0, 3)
    for gradient in gradients:
        assert torch.isfinite(gradient).all()


def _restrict_scalar_rank(descriptor: DescrptDPA4C, rank: int) -> None:
    """Confine the scalar-only radial channels to a span of ``rank`` functions.

    The radial map is the bias-free output layer applied to a shared hidden
    state, so replacing the output columns from ``C1`` on by combinations of
    ``rank`` of them confines those channels to the span of ``rank`` functions
    at every distance.
    """
    first = descriptor_profile(descriptor.channels, descriptor.lmax).degree_channels[1]
    weight = descriptor.radial_embedding.layers[-1].w
    generator = torch.Generator(device=weight.device).manual_seed(31)
    mixing = torch.randn(
        rank,
        descriptor.channels - first,
        generator=generator,
        device=weight.device,
        dtype=weight.dtype,
    ) / math.sqrt(rank)
    with torch.no_grad():
        weight[:, first:] = weight[:, first : first + rank] @ mixing


def _channel_coefficients(table: torch.Tensor, width: int) -> torch.Tensor:
    """Return the quintic coefficients of a table with shape ``(S, width, 6)``.

    A table row holds the leading four coefficients of every channel, then the
    trailing two.
    """
    quartets = table[:, : 4 * width].reshape(table.shape[0], width, 4)
    pairs = table[:, 4 * width :].reshape(table.shape[0], width, 2)
    return torch.cat([quartets, pairs], dim=-1)


@pytest.mark.parametrize(
    ("channels", "lmax", "radial_modes"),
    [(64, 2, 0), (64, 3, 4), (128, 3, 4)],
)
def test_low_rank_table_reconstructs_the_radial_table(
    channels: int,
    lmax: int,
    radial_modes: int,
) -> None:
    """The low-rank basis and its expansion reproduce the scalar-only channels.

    The quintic coefficients are linear in the knot data, so the expansion of
    the basis coefficients reproduces the coefficients of every scalar-only
    channel of the radial table up to the rounding of their fp32 storage, and
    the degree-one channels and the mode profiles are tabulated unchanged.
    """
    descriptor = _build_descriptor(channels, lmax, radial_modes)
    _restrict_scalar_rank(descriptor, rank=8)
    basis_table, basis_matrix = build_low_rank_table(descriptor)
    direct, _info = build_radial_table(descriptor)
    first = descriptor_profile(channels, lmax).degree_channels[1]
    basis = basis_matrix.shape[0]
    assert basis_matrix.shape == (32, channels - first)
    direct_coefficients = _channel_coefficients(
        direct.double(), channels + radial_modes
    )
    basis_coefficients = _channel_coefficients(
        basis_table.double(), first + basis + radial_modes
    )
    assert torch.equal(basis_coefficients[:, :first], direct_coefficients[:, :first])
    assert torch.equal(
        basis_coefficients[:, first + basis :], direct_coefficients[:, channels:]
    )
    expanded = torch.einsum(
        "skj,kc->scj",
        basis_coefficients[:, first : first + basis],
        basis_matrix.double(),
    )
    scalar = direct_coefficients[:, first:channels]
    scale = scalar.abs().amax(dim=0, keepdim=True).clamp_min(1e-30)
    torch.testing.assert_close(expanded / scale, scalar / scale, atol=1e-5, rtol=0)


@pytest.mark.parametrize("channels", [64, 128])
def test_full_rank_radial_map_keeps_the_direct_table(channels: int) -> None:
    """A radial map whose scalar-only channels exceed the basis keeps none.

    The knot data of the scalar-only channels is replaced by independent
    random samples, which span as many functions as there are such channels,
    more than the basis holds, so the compression leaves both low-rank
    artifacts empty and the single-type scans read the radial table.
    """
    descriptor = _build_descriptor(channels)
    first = descriptor_profile(channels, descriptor.lmax).degree_channels[1]
    generator = torch.Generator().manual_seed(7)

    def full_rank(knot_data: torch.Tensor) -> torch.Tensor:
        knot_data = knot_data.clone()
        knot_data[:, first:channels] = torch.randn(
            knot_data.shape[0],
            channels - first,
            dtype=knot_data.dtype,
            generator=generator,
        )
        return knot_data

    knots = tuple(full_rank(data) for data in _radial_knots(descriptor, 0.002))
    basis_table, basis_matrix = build_low_rank_table(descriptor, knots=knots)
    assert basis_table.numel() == 0
    assert basis_matrix.numel() == 0


def test_coarse_knots_keep_the_direct_table() -> None:
    """Knots too few to determine the basis leave the direct table in place.

    A stride so coarse that the knots give no more samples than the basis has
    functions would let any channels pass the reproduction check, so no basis
    is adopted, while the same descriptor adopts one at the default stride.
    """
    descriptor = _build_descriptor(64)
    _restrict_scalar_rank(descriptor, rank=8)
    assert build_low_rank_table(descriptor)[1].shape[0] == 32
    basis_table, basis_matrix = build_low_rank_table(
        descriptor, stride=descriptor.rcut / 8
    )
    assert basis_table.numel() == 0
    assert basis_matrix.numel() == 0


def test_unfolded_mode_counts_keep_the_direct_table() -> None:
    """A descriptor with more modes than the folded scans carry keeps none.

    Its single-type scans read the ordered pair of every edge, so they never
    read a low-rank table, which compression therefore does not build even
    for scalar-only channels of low rank.
    """
    descriptor = _build_descriptor(64, radial_modes=8)
    _restrict_scalar_rank(descriptor, rank=8)
    basis_table, basis_matrix = build_low_rank_table(descriptor)
    assert basis_table.numel() == 0
    assert basis_matrix.numel() == 0


def test_envelope_weighted_low_rank_table_adopts_physical_subspace() -> None:
    """Envelope-weighted low-rank tabulation ignores unphysical core/cutoff noise.

    Scalar-only channels that are rank-8 on [min_nbor_dist, rcut] up to full-rank
    variation confined to the short-range core (r < min_nbor_dist) or damped by
    the C³ cutoff envelope near rcut fail the unweighted [0, rcut] check at
    1e-8, whereas physical envelope-weighted tabulation adopts a 32-basis table
    that accurately reconstructs the enveloped values and radial slopes on
    [min_nbor_dist, rcut].
    """
    descriptor = _build_descriptor(64)
    _restrict_scalar_rank(descriptor, rank=8)
    stride = 0.01
    min_nbor = 0.75
    first = descriptor_profile(64, descriptor.lmax).degree_channels[1]
    values, deriv1, deriv2 = (t.clone() for t in _radial_knots(descriptor, stride))

    r_knots = (
        torch.arange(values.shape[0], dtype=torch.float64, device=values.device)[
            :, None
        ]
        * stride
    )
    core_window = torch.exp(-((r_knots / 0.25) ** 4))
    generator = torch.Generator().manual_seed(19)
    noise_dirs = torch.randn(
        values.shape[0], 64 - first, dtype=torch.float64, generator=generator
    )
    values[:, first:64] = values[:, first:64] + 0.25 * core_window * noise_dirs
    deriv1[:, first:64] = (
        deriv1[:, first:64]
        + 0.25 * (-4.0 * (r_knots**3) / (0.25**4)) * core_window * noise_dirs
    )
    knots = (values, deriv1, deriv2)

    # Default unweighted [0, rcut] algebraic check rejects due to r < 0.75 core rank
    unweighted_tbl, unweighted_mat = build_low_rank_table(
        descriptor, stride=stride, knots=knots
    )
    assert unweighted_tbl.numel() == 0
    assert unweighted_mat.numel() == 0

    # Physical envelope-weighted check on r >= min_nbor adopts the low-rank table
    tol = 2.0e-3
    basis_table, basis_matrix = build_low_rank_table(
        descriptor,
        stride=stride,
        knots=knots,
        min_nbor_dist=min_nbor,
        tolerance=tol,
        envelope_weighted=True,
    )
    assert basis_matrix.shape == (32, 64 - first)
    assert basis_table.shape[0] == values.shape[0] - 1

    direct, _info = build_radial_table(descriptor, stride=stride, knots=knots)
    direct_coeff = _channel_coefficients(direct.double(), 64)
    basis_coeff = _channel_coefficients(basis_table.double(), first + 32)
    expanded = torch.einsum(
        "skj,kc->scj",
        basis_coeff[:, first : first + 32],
        basis_matrix.double(),
    )
    rcut_f = float(descriptor.rcut)
    r_left = r_knots[:-1]
    x = (r_left / rcut_f).clamp(0.0, 1.0)
    u = 1.0 - x
    env = (u**4) * (1.0 + x * (4.0 + x * (10.0 + x * (20.0 + x * 35.0))))
    env_p = (-280.0 / rcut_f) * (x**4) * (u**3)
    phys = r_left[:, 0] >= min_nbor

    val_true = direct_coeff[phys, first:64, 0] * env[phys]
    der_true = (
        direct_coeff[phys, first:64, 1] * env[phys]
        + direct_coeff[phys, first:64, 0] * env_p[phys]
    )
    val_rec = expanded[phys, :, 0] * env[phys]
    der_rec = expanded[phys, :, 1] * env[phys] + expanded[phys, :, 0] * env_p[phys]
    assert bool(
        ((val_rec - val_true).abs().amax(0) <= tol * val_true.abs().amax(0)).all()
    )
    assert bool(
        ((der_rec - der_true).abs().amax(0) <= tol * der_true.abs().amax(0)).all()
    )


def test_low_rank_table_off_grid_min_nbor_dist_covers_left_bracketing_knot() -> None:
    """Off-grid min_nbor_dist includes its left bracketing knot in the stencil.

    At stride=0.01 and min_nbor_dist=0.755, the first permitted distance lies
    inside interval [0.75, 0.76], so knot 75 (r=0.75) participates in quintic
    interpolation and must be included in both SVD fitting and reproduction
    checking.
    """
    descriptor = _build_descriptor(64)
    _restrict_scalar_rank(descriptor, rank=8)
    stride = 0.01
    min_nbor = 0.755
    left_idx = math.floor(min_nbor / stride)
    assert left_idx == 75
    first = descriptor_profile(64, descriptor.lmax).degree_channels[1]
    values, deriv1, deriv2 = (t.clone() for t in _radial_knots(descriptor, stride))

    # Inject core noise strictly before the left bracketing knot (r < 0.75):
    # off-grid min_nbor_dist=0.755 must adopt and reproduce knot 75 accurately.
    r_knots = (
        torch.arange(values.shape[0], dtype=torch.float64, device=values.device)[
            :, None
        ]
        * stride
    )
    core_mask = r_knots[:, 0] < left_idx * stride
    generator = torch.Generator().manual_seed(23)
    noise = torch.randn(
        int(core_mask.sum()), 64 - first, dtype=torch.float64, generator=generator
    )
    values[core_mask, first:64] += 0.25 * noise
    deriv1[core_mask, first:64] += 0.25 * noise
    knots = (values, deriv1, deriv2)

    tol = 2.0e-3
    basis_table, basis_matrix = build_low_rank_table(
        descriptor,
        stride=stride,
        knots=knots,
        min_nbor_dist=min_nbor,
        tolerance=tol,
        envelope_weighted=True,
    )
    assert basis_matrix.shape == (32, 64 - first)
    direct, _info = build_radial_table(descriptor, stride=stride, knots=knots)
    direct_coeff = _channel_coefficients(direct.double(), 64)
    basis_coeff = _channel_coefficients(basis_table.double(), first + 32)
    expanded = torch.einsum(
        "skj,kc->scj",
        basis_coeff[left_idx : left_idx + 1, first : first + 32],
        basis_matrix.double(),
    )
    # The left bracketing interval [0.75, 0.76] must reproduce the exact channel
    # values and slopes at knot 75 (not leak unchecked core error).
    ref_val = direct_coeff[left_idx : left_idx + 1, first:64, 0]
    ref_der = direct_coeff[left_idx : left_idx + 1, first:64, 1]
    torch.testing.assert_close(expanded[:, :, 0], ref_val, rtol=tol, atol=1e-5)
    torch.testing.assert_close(expanded[:, :, 1], ref_der, rtol=tol, atol=1e-5)

    # Injecting full-rank perturbation at the left bracketing knot 75 (across
    # independent rank-exceeding channels) must be detected on the [0.75, 0.76]
    # stencil when there are already >= 33 independent active directions.
    values_bad, deriv1_bad, deriv2_bad = (
        t.clone() for t in _radial_knots(descriptor, stride)
    )
    gen_bad = torch.Generator().manual_seed(29)
    # Create 32 independent directions for knots > 75 plus a 33rd orthogonal
    # direction localized strictly at knot 75.
    n_scalar = 64 - first
    assert n_scalar >= 33
    q_mat, _ = torch.linalg.qr(
        torch.randn(n_scalar, 33, dtype=torch.float64, generator=gen_bad)
    )
    values_bad[:, first:64] = 0.0
    deriv1_bad[:, first:64] = 0.0
    deriv2_bad[:, first:64] = 0.0
    for k in range(32):
        values_bad[left_idx + 1 + k, first:64] = q_mat[:, k]
    values_bad[left_idx, first:64] = q_mat[:, 32]
    bad_tbl, bad_mat = build_low_rank_table(
        descriptor,
        stride=stride,
        knots=(values_bad, deriv1_bad, deriv2_bad),
        min_nbor_dist=min_nbor,
        tolerance=1e-3,
        envelope_weighted=True,
    )
    assert bad_tbl.numel() == 0
    assert bad_mat.numel() == 0


def test_envelope_weighted_undersampling_excludes_zero_rcut_knot() -> None:
    """Knots at r >= rcut have zero envelope/slope and do not count as samples.

    For stride = rcut / 32 and min_nbor_dist = rcut / 2, knots 16..32 span 17
    knots (34 rows), but knot 32 sits at rcut where both env and env' vanish.
    Only 16 knots (< rcut) contribute at most 32 nonzero rows <= basis (32),
    so full-rank channels must return empty low-rank tensors while the direct
    radial table still retains the cutoff knot.
    """
    descriptor = _build_descriptor(64)
    stride = float(descriptor.rcut) / 32.0
    min_nbor = float(descriptor.rcut) / 2.0
    basis_table, basis_matrix = build_low_rank_table(
        descriptor,
        stride=stride,
        min_nbor_dist=min_nbor,
        tolerance=1e-3,
        envelope_weighted=True,
    )
    assert basis_table.numel() == 0
    assert basis_matrix.numel() == 0
    direct, info = build_radial_table(descriptor, stride=stride)
    assert direct.shape[0] == 32
    assert float(info[1]) == pytest.approx(float(descriptor.rcut))

    # Non-power-of-2 stride where N * (rcut / N) rounds 1 ULP below rcut:
    # knot 47 has env ~ 1e-62, env' ~ -6e-47 and must not bypass the guard.
    stride_47 = float(descriptor.rcut) / 47.0
    min_nbor_47 = 31.0 * stride_47
    first = descriptor_profile(64, descriptor.lmax).degree_channels[1]
    vals_47, d1_47, d2_47 = (t.clone() for t in _radial_knots(descriptor, stride_47))
    gen = torch.Generator().manual_seed(47)
    vals_47[:, first:64] = torch.randn(
        vals_47.shape[0], 64 - first, dtype=torch.float64, generator=gen
    )
    d1_47[:, first:64] = torch.randn(
        d1_47.shape[0], 64 - first, dtype=torch.float64, generator=gen
    )
    tbl_47, mat_47 = build_low_rank_table(
        descriptor,
        stride=stride_47,
        knots=(vals_47, d1_47, d2_47),
        min_nbor_dist=min_nbor_47,
        tolerance=1e-8,
        envelope_weighted=True,
    )
    assert tbl_47.numel() == 0
    assert mat_47.numel() == 0


def test_envelope_weighted_rejects_all_zero_and_small_amplitude_channel_errors() -> (
    None
):
    """Per-channel checking rejects all-zero targets and small-channel errors."""
    descriptor = _build_descriptor(64)
    stride = 0.01
    first = descriptor_profile(64, descriptor.lmax).degree_channels[1]
    n_scalar = 64 - first
    values, deriv1, deriv2 = (t.clone() for t in _radial_knots(descriptor, stride))

    # 1. Identically zero scalar targets must not adopt an arbitrary SVD basis.
    zeros_val = values.clone()
    zeros_d1 = deriv1.clone()
    zeros_d2 = deriv2.clone()
    zeros_val[:, first:64] = 0.0
    zeros_d1[:, first:64] = 0.0
    zeros_d2[:, first:64] = 0.0
    z_tbl, z_mat = build_low_rank_table(
        descriptor,
        stride=stride,
        knots=(zeros_val, zeros_d1, zeros_d2),
        min_nbor_dist=0.5,
        tolerance=1e-3,
        envelope_weighted=True,
    )
    assert z_tbl.numel() == 0
    assert z_mat.numel() == 0

    # 2. A small-amplitude channel (scale 1e-4 relative to dominant channels)
    # supported on a single active knot orthogonal to 32 disjoint multi-knot
    # dominant channels has strictly smaller normalized L2 norm (~1.0 vs >=2.4),
    # so SVD drops it completely: global max error is ~1e-4 (< tol=1e-2), while
    # per-channel relative error is 1.0 (> tol=1e-2) and must be rejected.
    synth_val = values.clone()
    synth_d1 = deriv1.clone()
    synth_d2 = deriv2.clone()
    synth_val[:, first:64] = 0.0
    synth_d1[:, first:64] = 0.0
    synth_d2[:, first:64] = 0.0
    for c in range(32):
        lo = 55 + 7 * c
        synth_val[lo : lo + 7, first + c] = 1.0
    # Disjoint single-knot channel at knot 50 (r=0.50, env~0.999, |env'|<<1):
    synth_val[50, 63] = 1e-4
    s_tbl, s_mat = build_low_rank_table(
        descriptor,
        stride=stride,
        knots=(synth_val, synth_d1, synth_d2),
        min_nbor_dist=0.5,
        tolerance=1e-2,
        envelope_weighted=True,
    )
    assert s_tbl.numel() == 0
    assert s_mat.numel() == 0

    # 3. A nonzero constant channel (identically zero derivative) combined with
    # low-rank channels must still be accepted under unweighted tabulation
    # without 1e-16 SVD roundoff causing a false rejection.
    _restrict_scalar_rank(descriptor, rank=8)
    const_val, const_d1, const_d2 = (
        t.clone() for t in _radial_knots(descriptor, stride)
    )
    const_val[:, 63] = 1.0
    const_d1[:, 63] = 0.0
    const_d2[:, 63] = 0.0
    c_tbl, c_mat = build_low_rank_table(
        descriptor,
        stride=stride,
        knots=(const_val, const_d1, const_d2),
        envelope_weighted=False,
    )
    assert c_mat.shape == (32, n_scalar)
    assert c_tbl.shape[0] == const_val.shape[0] - 1

    # 4. A channel that vanishes on the active physical domain (r >= 0.75) while
    # taking large values/slopes in the excluded core (r < 0.75) must not
    # overflow to Inf/NaN in basis_table or spuriously fail adoption.
    dead_val, dead_d1, dead_d2 = (t.clone() for t in _radial_knots(descriptor, stride))
    r_knots = (
        torch.arange(dead_val.shape[0], dtype=torch.float64, device=dead_val.device)
        * stride
    )
    core_mask = r_knots < 0.75
    dead_val[:, 63] = 0.0
    dead_d1[:, 63] = 0.0
    dead_d2[:, 63] = 0.0
    dead_val[core_mask, 63] = 5.0
    dead_d1[core_mask, 63] = -20.0
    d_tbl, d_mat = build_low_rank_table(
        descriptor,
        stride=stride,
        knots=(dead_val, dead_d1, dead_d2),
        min_nbor_dist=0.75,
        tolerance=1e-3,
        envelope_weighted=True,
    )
    assert d_mat.shape == (32, n_scalar)
    assert d_tbl.shape[0] == dead_val.shape[0] - 1
    assert bool(torch.isfinite(d_tbl).all())
    assert bool(torch.isfinite(d_mat).all())


def test_low_rank_zero_value_nonzero_slope_channel_scale_symmetry() -> None:
    """Channels with zero knot values and nonzero slopes use value_scale in Step 2."""
    descriptor = _build_descriptor(64)
    _restrict_scalar_rank(descriptor, rank=8)
    stride = 0.01
    first = descriptor_profile(64, descriptor.lmax).degree_channels[1]
    n_scalar = 64 - first

    # 1. Rank-9 channels where channel 63 has raw_value_scale == 0 and
    # raw_slope_scale > 0 must be accepted without spurious ~1e-16 SVD roundoff
    # rejection under both unweighted and envelope-weighted checks.
    zv_val, zv_d1, zv_d2 = (t.clone() for t in _radial_knots(descriptor, stride))
    r_grid = (
        torch.arange(zv_val.shape[0], dtype=torch.float64, device=zv_val.device)
        * stride
    )
    zv_val[:, 63] = 0.0
    zv_d1[:, 63] = torch.sin(r_grid)
    zv_d2[:, 63] = torch.cos(r_grid)
    for env_weighted, min_nbor, tol in ((False, 0.0, 1e-8), (True, 0.5, 1e-3)):
        tbl, mat = build_low_rank_table(
            descriptor,
            stride=stride,
            knots=(zv_val, zv_d1, zv_d2),
            min_nbor_dist=min_nbor,
            tolerance=tol,
            envelope_weighted=env_weighted,
        )
        assert mat.shape == (32, n_scalar)
        assert tbl.shape[0] == zv_val.shape[0] - 1

    # 2. When a rank-33 value spike leaks onto a zero-value / nonzero-slope
    # channel above tolerance * (raw_slope_scale * _LOW_RANK_SLOPE_LENGTH) while
    # all slope errors and other channels' value errors stay within tolerance,
    # Step 2 must reject at tolerance=0.08 and accept when relaxed to 0.25.
    leak_val = torch.zeros_like(zv_val)
    leak_d1 = torch.zeros_like(zv_d1)
    leak_d2 = torch.zeros_like(zv_d2)
    for c in range(31):
        lo = 140 + 5 * c
        leak_val[lo : lo + 5, first + c] = 1.0
    leak_val[5, first + 31] = _LOW_RANK_SLOPE_LENGTH
    leak_d1[20:120, first + 31] = 5.0
    leak_d1[20:120, 63] = 1.0

    rej_tbl, rej_mat = build_low_rank_table(
        descriptor,
        stride=stride,
        knots=(leak_val, leak_d1, leak_d2),
        tolerance=0.08,
        envelope_weighted=False,
    )
    assert rej_tbl.numel() == 0
    assert rej_mat.numel() == 0

    acc_tbl, acc_mat = build_low_rank_table(
        descriptor,
        stride=stride,
        knots=(leak_val, leak_d1, leak_d2),
        tolerance=0.25,
        envelope_weighted=False,
    )
    assert acc_mat.shape == (32, n_scalar)
    assert acc_tbl.shape[0] == leak_val.shape[0] - 1


def test_low_rank_table_validates_domain_and_tolerance_arguments() -> None:
    """Invalid stride, min_nbor_dist, or tolerance arguments raise ValueError."""
    descriptor = _build_descriptor(64)
    for bad_stride in (0.0, -0.01, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="stride"):
            build_low_rank_table(descriptor, stride=bad_stride)
    for bad_min_nbor in (-0.1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="min_nbor_dist"):
            build_low_rank_table(descriptor, min_nbor_dist=bad_min_nbor)
    for bad_tol in (0.0, -1e-3, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="tolerance"):
            build_low_rank_table(descriptor, tolerance=bad_tol)
    # min_nbor_dist at or beyond rcut leaves no active knots and returns empty
    for cutoff_min in (float(descriptor.rcut), float(descriptor.rcut) + 1.0):
        tbl, mat = build_low_rank_table(
            descriptor, min_nbor_dist=cutoff_min, envelope_weighted=True
        )
        assert tbl.numel() == 0
        assert mat.numel() == 0


def test_build_compression_artifacts_forwards_low_rank_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build_compression_artifacts forwards low_rank_* kwargs to build_low_rank_table."""
    import deepmd.pt_expt.kernels.dpa4c.graph_compress as gc

    descriptor = _build_descriptor(64)
    _restrict_scalar_rank(descriptor, rank=8)
    captured: dict[str, Any] = {}
    orig_build = gc.build_low_rank_table

    def spy_build(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        captured.update(kwargs)
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(gc, "build_low_rank_table", spy_build)
    artifacts = build_compression_artifacts(
        descriptor,
        stride=0.01,
        low_rank_min_nbor_dist=0.755,
        low_rank_tolerance=2.0e-3,
        low_rank_envelope_weighted=True,
    )
    assert captured["min_nbor_dist"] == 0.755
    assert captured["tolerance"] == 2.0e-3
    assert captured["envelope_weighted"] is True
    assert artifacts["basis_matrix"].shape == (
        32,
        64 - descriptor_profile(64, 2).degree_channels[1],
    )
