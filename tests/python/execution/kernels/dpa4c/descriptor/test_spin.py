# SPDX-License-Identifier: LGPL-3.0-or-later
"""Spin-conditioned descriptor, magnetic derivatives and rotation symmetry."""

import dataclasses

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.compression.profile import (
    descriptor_profile,
    supports_compression_profile,
)
from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.nn.state.module import (
    set_buffer,
)
from deepmd.execution.kernels.dpa4c.reference import (
    from_graph,
)
from deepmd.execution.kernels.dpa4c.selection import (
    bind_descriptor,
)
from deepmd.execution.kernels.dpa4c.tables import (
    state_width,
)
from tests.python.execution.kernels.dpa4c.fixtures.graphs import (
    _build_graph,
    _device_filling_nodes,
    _empty_graph,
)
from tests.python.execution.kernels.dpa4c.fixtures.observations import (
    _GPU,
    _GPU_MARKS,
    _assert_close_at_scale,
    _compressed_call,
)
from tests.python.execution.kernels.dpa4c.fixtures.operands import (
    _CLAMP,
    _TYPE_MAP,
    _WIDE_TYPE_MAP,
    _arguments,
    _build_descriptor,
    _cotangent,
    _descriptor_backward,
    _moments,
    _restrict_scalar_rank,
)

pytestmark = pytest.mark.usefixtures("kernel_device")


@pytest.mark.parametrize(
    ("device", "channels"),
    [
        pytest.param("cpu", 8, marks=pytest.mark.cpu_ci),
        pytest.param("cuda", 32, marks=_GPU_MARKS),
    ],
)
@pytest.mark.parametrize("spin_mode", ["orbit", "exchange"])
def test_empty_spin_graph_preserves_feature_axes(
    device: str, channels: int, spin_mode: str
) -> None:
    """An empty moment axis still selects the spin profile and its gradients."""
    descriptor = _build_descriptor(channels, device=device, spin_mode=spin_mode)
    graph, atype = _empty_graph(device)
    arguments = _arguments(descriptor, graph, atype, spin=graph.edge_vec)
    if device == "cuda":
        output, state = torch.ops.deepmd.dpa4c_graph_compress(
            graph.edge_vec, *arguments
        )
    else:
        output, state = from_graph(graph.edge_vec, *arguments).forward()
    profile = descriptor_profile(channels, 2, True, spin_mode)
    assert output.shape == (0, profile.output_width)
    assert state.shape == (0, state_width(profile))
    if device == "cuda":
        gradients = _descriptor_backward(
            torch.empty_like(output), state, graph.edge_vec, *arguments
        )
        assert [g.shape for g in gradients] == [(0, 3)] * 3


@pytest.mark.cuda_ci
@_GPU
@pytest.mark.parametrize(
    (
        "channels",
        "lmax",
        "radial_modes",
        "type_count",
        "clamped",
        "system",
        "spin_mode",
    ),
    [
        (8, 2, 0, 1, False, "small", "orbit"),
        (32, 2, 4, 2, False, "small", "orbit"),
        (32, 4, 0, 1, True, "small", "exchange"),
        (64, 3, 0, 1, True, "small", "orbit"),
        (32, 2, 4, 2, False, "coscheduled", "exchange"),
        (64, 3, 4, 3, True, "coscheduled", "orbit"),
        (64, 3, 2, 6, False, "unsplit", "exchange"),
        (128, 3, 2, 1, False, "unsplit", "orbit"),
        (128, 3, 4, 8, True, "coscheduled", "exchange"),
        (128, 3, 8, 2, True, "coscheduled", "orbit"),
    ],
)
def test_spin_compressed_matches_portable(
    monkeypatch: pytest.MonkeyPatch,
    channels: int,
    lmax: int,
    radial_modes: int,
    type_count: int,
    clamped: bool,
    system: str,
    spin_mode: str,
) -> None:
    """Compare the descriptor, coordinate gradient and magnetic force.

    The 24-atom clusters exercise single- and mixed-type kernels. Larger
    graphs span the four- and eight-slot scans for two or four radial modes
    and the pairwise fallback for eight modes, including co-scheduled rows.
    """
    multiprocessors = torch.cuda.get_device_properties("cuda").multi_processor_count
    node_count = {
        "small": 24,
        "unsplit": 2 * multiprocessors + 17,
        "coscheduled": _device_filling_nodes(),
    }[system]
    descriptor = _build_descriptor(
        channels,
        lmax,
        radial_modes,
        type_map=(
            _TYPE_MAP if system == "small" else _WIDE_TYPE_MAP[: max(type_count, 4)]
        ),
        spin_mode=spin_mode,
        **(_CLAMP if clamped else {}),
    )
    assert supports_compression_profile(descriptor)
    graph, atype = _build_graph(
        descriptor,
        canonical=True,
        node_count=node_count,
        side=5.0 * (node_count / 24) ** (1.0 / 3.0),
        types=range(type_count),
    )
    _check_spin_compression(descriptor, graph, atype, monkeypatch)


def _check_spin_compression(
    descriptor: DescrptDPA4C,
    graph: NeighborGraph,
    atype: torch.Tensor,
    monkeypatch: pytest.MonkeyPatch,
    *,
    check_basis: bool = False,
) -> None:
    """Differentiate one nonuniform projection with respect to bonds and spins."""
    spin = _moments(len(atype), atype.device, seed=11)

    def run() -> tuple[torch.Tensor, ...]:
        moment = spin.detach().clone().requires_grad_(True)
        edge_vec = graph.edge_vec.detach().clone().requires_grad_(True)
        output = bind_descriptor(descriptor)(
            descriptor,
            dataclasses.replace(graph, edge_vec=edge_vec),
            atype,
            spin=moment,
        ).invariant
        cotangent = _cotangent(output)
        gradients = torch.autograd.grad((output * cotangent).sum(), [edge_vec, moment])
        return (output, *gradients)

    reference = run()
    descriptor.enable_compression(0.5)
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    assert descriptor.compress
    with pytest.raises(ValueError, match="requires a per-node magnetic moment"):
        bind_descriptor(descriptor)(descriptor, graph, atype)
    gradient = (1e-4, 5e-4) if descriptor.contact_clamp is not None else (8e-6, 1e-4)
    tolerances = ((3e-5, 3e-5), gradient, gradient)

    def compare() -> None:
        with _compressed_call():
            actual = run()
        for (atol, rtol), value, expected in zip(
            tolerances, actual, reference, strict=True
        ):
            _assert_close_at_scale(value, expected, atol=atol, rtol=rtol)

    compare()
    if check_basis:
        assert descriptor.compress_basis_matrix.shape == (64, 112)
        empty = descriptor.compress_basis_table.new_empty(0)
        set_buffer(descriptor, "compress_basis_table", empty)
        set_buffer(descriptor, "compress_basis_matrix", empty.clone())
        compare()


@pytest.mark.cuda_ci
@_GPU
@pytest.mark.parametrize("spin_mode", ["orbit", "exchange"])
def test_spin_magnetic_force_splits_into_onsite_and_neighbour(
    monkeypatch: pytest.MonkeyPatch, spin_mode: str
) -> None:
    """Check both magnetic cotangents and the saved moments used to compute them."""
    descriptor = _build_descriptor(32, spin_mode=spin_mode)
    graph, atype = _build_graph(descriptor, canonical=True)
    spin = _moments(len(atype), atype.device, seed=11)
    arguments = _arguments(descriptor, graph, atype, spin=spin)
    # The geometry and magnetic inputs have distinct gradient precisions.
    edge = graph.edge_vec.double()
    output, state = torch.ops.deepmd.dpa4c_graph_compress(edge, *arguments)
    seed = _cotangent(output)
    actual = _descriptor_backward(seed, state, edge, *arguments)
    expected = from_graph(edge, *arguments).cotangents(seed)
    for gradient, reference in zip(actual[1:], expected[1:3], strict=True):
        assert torch.count_nonzero(reference) > 0
        torch.testing.assert_close(gradient, reference, atol=8e-6, rtol=1e-4)

    descriptor.enable_compression(0.5)
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    spin.requires_grad_()
    with _compressed_call():
        value = bind_descriptor(descriptor)(
            descriptor, graph, atype, spin=spin
        ).invariant
    with torch.no_grad():
        spin.add_(0.25)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(value.sum(), spin)


@pytest.mark.cuda_ci
@_GPU
def test_spin_bond_family_couples_the_kernel_to_the_edge_direction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The compiled spin path reads the edge direction, and only through it.

    Rotating the neighbourhood while holding the moments fixed leaves every
    spin family except the bond-projected one invariant, so a kernel that
    omitted that family would return an unchanged readout. Rotating the
    moments alongside the geometry restores the invariance, which is what
    separates a genuine bond coupling from a defect in the geometric block.
    """
    descriptor = _build_descriptor(32, spin_mode="orbit")
    graph, atype = _build_graph(descriptor, canonical=True)
    spin = _moments(len(atype), atype.device, seed=11)
    angle = 0.4
    rotation = torch.tensor(
        [
            [float(np.cos(angle)), -float(np.sin(angle)), 0.0],
            [float(np.sin(angle)), float(np.cos(angle)), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
        device="cuda",
    )

    def run(edge_vec: torch.Tensor, moment: torch.Tensor) -> torch.Tensor:
        output = bind_descriptor(descriptor)(
            descriptor,
            dataclasses.replace(graph, edge_vec=edge_vec),
            atype,
            spin=moment,
        ).invariant
        return output

    portable = run(graph.edge_vec, spin)
    descriptor.enable_compression(0.5)
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    with _compressed_call():
        upright = run(graph.edge_vec, spin)
    _assert_close_at_scale(upright, portable, atol=3e-5, rtol=3e-5)
    rotated = run(graph.edge_vec @ rotation.T, spin)
    assert not torch.allclose(rotated, upright, atol=1e-4)
    covariant = run(graph.edge_vec @ rotation.T, spin @ rotation.T)
    torch.testing.assert_close(covariant, upright, atol=3e-5, rtol=3e-5)


@pytest.mark.cuda_ci
@_GPU
def test_registered_autograd_refuses_the_magnetic_moment() -> None:
    """A direct operator call cannot silently lose the magnetic force.

    The operator emits that cotangent in two pieces and the per-edge piece is
    reduced onto source nodes through the source CSR, which the schema does
    not carry. The registration therefore cannot close the magnetic force, and
    refusing is the only alternative to reporting a vanishing one.
    """
    descriptor = _build_descriptor(32, spin_mode="orbit")
    graph, atype = _build_graph(descriptor, canonical=True)
    spin = _moments(len(atype), atype.device, seed=11).requires_grad_()
    output, _state = torch.ops.deepmd.dpa4c_graph_compress(
        graph.edge_vec,
        *_arguments(descriptor, graph, atype, spin=spin),
    )
    with pytest.raises(RuntimeError, match="source CSR topology"):
        output.sum().backward()


@pytest.mark.cuda_ci
@_GPU
def test_exchange_spin_rotates_independently_and_matches_finite_difference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exchange invariants and their VJP respect independent spin rotations."""
    descriptor = _build_descriptor(32, spin_mode="exchange")
    graph, atype = _build_graph(descriptor, canonical=True)
    generator = torch.Generator(device="cuda").manual_seed(111)
    spin = torch.randn(atype.shape[0], 3, generator=generator, device="cuda")
    rotation, _ = torch.linalg.qr(torch.randn(3, 3, generator=generator, device="cuda"))
    descriptor.enable_compression(0.5)
    monkeypatch.setenv("DP_CUDA_INFER", "1")

    spin_slice = descriptor.spin_output_slice()

    def evaluate(moment: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        moment = moment.detach().requires_grad_(True)
        output = bind_descriptor(descriptor)(
            descriptor, graph, atype, spin=moment
        ).invariant
        return output, torch.autograd.grad(
            output[:, spin_slice].double().sum(), moment
        )[0]

    with _compressed_call():
        output, gradient = evaluate(spin)
    rotated_output, rotated_gradient = evaluate(spin @ rotation)
    torch.testing.assert_close(rotated_output, output, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(
        rotated_gradient, gradient @ rotation, atol=3e-5, rtol=1e-4
    )
    direction = torch.randn(spin.shape, generator=generator, device="cuda")
    direction /= torch.linalg.vector_norm(direction)
    step = 2e-3
    plus = evaluate(spin + step * direction)[0][:, spin_slice].double().sum()
    minus = evaluate(spin - step * direction)[0][:, spin_slice].double().sum()
    torch.testing.assert_close(
        (plus - minus) / (2 * step),
        (gradient.double() * direction).sum(),
        atol=2e-3,
        rtol=2e-3,
    )


@pytest.mark.cuda_ci
@_GPU
@pytest.mark.parametrize(
    ("spin_mode", "single_type"), [("orbit", False), ("exchange", True)]
)
def test_native_certified_basis_preserves_descriptor_and_vjp(
    monkeypatch: pytest.MonkeyPatch,
    spin_mode: str,
    single_type: bool,
) -> None:
    """Certified native geometry and its raw-table route retain the same VJP."""
    descriptor = _build_descriptor(128, 3, 4, spin_mode=spin_mode)
    _restrict_scalar_rank(descriptor, rank=8)
    graph, atype = _build_graph(descriptor, canonical=True)
    if single_type:
        atype = torch.zeros_like(atype)
    _check_spin_compression(descriptor, graph, atype, monkeypatch, check_basis=True)
