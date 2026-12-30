# SPDX-License-Identifier: LGPL-3.0-or-later
"""Radial interpolation, conditioned tables and compression snapshots."""

import math
from collections.abc import (
    Sequence,
)

import pytest
import torch

from deepmd.execution.descriptors.dpa4c import (
    DescrptDPA4C,
)
from deepmd.execution.kernels.dpa4c.graph_compress import (
    _radial_knots,
    _table_lookup,
    build_compression_artifacts,
    build_low_rank_table,
    build_radial_table,
)
from deepmd.execution.kernels.dpa4c.profile import (
    descriptor_profile,
)

from .canonical import (
    _check_canonical_against_reference,
)
from .support import (
    _CLAMP,
    _GPU,
    _TYPE_MAP,
    _arguments,
    _build_descriptor,
    _build_graph,
    _compressed_call,
    _restrict_scalar_rank,
)


@_GPU
def test_radial_table_interpolates_with_continuous_curvature() -> None:
    """Check interpolation over the cutoff and C2 continuity at a knot."""
    descriptor = _build_descriptor(8)
    table, info = build_radial_table(descriptor)
    radius = torch.linspace(0.0, descriptor.rcut, 2001, device="cuda")
    reference = descriptor.radial_embedding(descriptor.radial_basis(radius[:, None]))
    actual = _table_lookup(
        table, radius, float(info[0]), float(info[1]), descriptor.channels
    )
    torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-6)

    stride = float(info[0])
    knot = 617 * stride
    cotangent = torch.linspace(
        -0.7,
        1.3,
        descriptor.channels,
        device="cuda",
    )

    def derivatives(radius_value: float) -> list[torch.Tensor]:
        radius = torch.tensor(
            [radius_value],
            dtype=torch.float32,
            device="cuda",
            requires_grad=True,
        )
        value = (
            _table_lookup(
                table,
                radius,
                stride,
                float(info[1]),
                descriptor.channels,
            )[0]
            * cotangent
        ).sum()
        first = torch.autograd.grad(value, radius, create_graph=True)[0]
        second = torch.autograd.grad(first, radius, create_graph=True)[0]
        return [value, first[0], second[0]]

    left = derivatives(knot - 1e-6)
    right = derivatives(knot + 1e-6)
    tolerances = (3e-6, 1e-4, 2e-3)
    for lhs, rhs, atol in zip(left, right, tolerances, strict=True):
        torch.testing.assert_close(lhs, rhs, atol=atol, rtol=0.0)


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
    [(64, 2, 0), (128, 3, 4)],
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
    descriptor = _build_descriptor(channels, lmax, radial_modes, device="cpu")
    _restrict_scalar_rank(descriptor, rank=8)
    # Both representations interpolate the same values and derivatives.
    knots = _radial_knots(descriptor, 0.002)
    basis_table, basis_matrix = build_low_rank_table(descriptor, knots=knots)
    direct, _info = build_radial_table(descriptor, knots=knots)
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


def test_full_rank_radial_map_keeps_the_direct_table() -> None:
    """A basis narrower than the scalar subspace must be rejected."""
    channels = 64
    descriptor = _build_descriptor(channels, device="cpu")
    profile = descriptor_profile(channels, descriptor.lmax)
    assert 0 < profile.basis < channels - profile.degree_channels[1]
    # An orthogonal set of knot values gives the scalar columns full rank
    # independently of the learned radial map or the slope weight.
    values = torch.eye(channels, dtype=torch.float64, device=descriptor.stddev.device)
    knots = (values, torch.zeros_like(values), torch.zeros_like(values))
    basis_table, basis_matrix = build_low_rank_table(descriptor, knots=knots)
    assert basis_table.numel() == 0
    assert basis_matrix.numel() == 0


def test_coarse_knots_keep_the_direct_table() -> None:
    """Knots too few to determine the basis leave the direct table in place.

    A stride so coarse that the knots give no more samples than the basis has
    functions would let any channels pass the reproduction check, so no basis
    is adopted, while the same descriptor adopts one at the default stride.
    """
    descriptor = _build_descriptor(64, device="cpu")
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
    descriptor = _build_descriptor(64, radial_modes=8, device="cpu")
    _restrict_scalar_rank(descriptor, rank=8)
    basis_table, basis_matrix = build_low_rank_table(descriptor)
    assert basis_table.numel() == 0
    assert basis_matrix.numel() == 0


def test_native_basis_rejects_independent_radial_channels() -> None:
    """A native basis rejects a scalar family with more independent functions."""
    spin_mode = "exchange"
    descriptor = _build_descriptor(128, 3, device="cpu", spin_mode=spin_mode)
    assert descriptor_profile(128, 3, True, spin_mode).basis == 64
    stride = 0.002
    radius = torch.arange(1501, dtype=torch.float64)[:, None] * stride
    frequency = torch.arange(1, 129, dtype=torch.float64)[None, :] * (
        2 * math.pi / descriptor.rcut
    )
    values = torch.sin(radius * frequency)
    first = frequency * torch.cos(radius * frequency)
    second = -frequency * frequency * values
    table, matrix = build_low_rank_table(
        descriptor, stride, knots=(values, first, second)
    )
    assert table.numel() == matrix.numel() == 0


@_GPU
def test_output_calibration_matches_uncompressed_descriptor() -> None:
    descriptor = _build_descriptor(8)
    output_width = descriptor.get_dim_out()
    mean = torch.linspace(
        -0.4,
        0.6,
        output_width,
        dtype=torch.float32,
        device="cuda",
    )
    stddev = torch.linspace(
        0.7,
        1.9,
        output_width,
        dtype=torch.float32,
        device="cuda",
    )
    descriptor.set_stat_mean_and_stddev(mean, stddev)
    graph, atype = _build_graph(descriptor, canonical=False)
    reference = descriptor.call_graph(graph, atype).invariant
    actual, _state = torch.ops.deepmd.dpa4c_graph_compress(
        graph.edge_vec,
        *_arguments(descriptor, graph, atype),
    )
    torch.testing.assert_close(actual, reference, atol=3e-5, rtol=3e-5)


@_GPU
def test_descriptor_compression_routing_and_serialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    descriptor = _build_descriptor(64)
    graph, atype = _build_graph(descriptor, canonical=False)
    reference = descriptor.call_graph(graph, atype).invariant
    descriptor.enable_compression(min_nbor_dist=0.5)
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    with _compressed_call():
        actual = descriptor.call_graph(graph, atype).invariant
    restored = DescrptDPA4C.deserialize(descriptor.serialize()).cuda().eval()
    with _compressed_call():
        restored_output = restored.call_graph(graph, atype).invariant
    torch.testing.assert_close(actual, reference, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(restored_output, actual)
    with pytest.raises(RuntimeError, match="immutable inference snapshot"):
        descriptor.train()


@_GPU
def test_a_snapshot_without_the_low_rank_table_reads_the_direct_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A compressed snapshot without the low-rank artifacts reads the radial table.

    A payload that omits ``basis_table`` and ``basis_matrix`` restores both
    as empty on both backends, which selects the direct table: on a
    single-type canonical graph, where the scans would read a low-rank table,
    the restored descriptor evaluates bit for bit as the original with its
    low-rank artifacts cleared, and differs from the original that reads
    them. It writes the empty artifacts back.
    """
    import copy

    from deepmd.dpmodel.descriptor.dpa4c import DescrptDPA4C as DPDescrptDPA4C

    descriptor = _build_descriptor(64)
    _restrict_scalar_rank(descriptor, rank=8)
    descriptor.enable_compression(min_nbor_dist=0.5)
    data = descriptor.serialize()
    variables = data["compress"]["@variables"]
    assert variables["basis_table"].size > 0
    del variables["basis_table"], variables["basis_matrix"]
    restored_dpmodel = DPDescrptDPA4C.deserialize(copy.deepcopy(data))
    assert restored_dpmodel.compress_basis_table.size == 0
    assert restored_dpmodel.compress_basis_matrix.size == 0
    restored = DescrptDPA4C.deserialize(copy.deepcopy(data)).cuda().eval()

    low_rank = _check_canonical_against_reference(descriptor, False, monkeypatch)
    empty = descriptor.compress_basis_table.new_empty(0)
    descriptor._store_compression_buffer("basis_table", empty)
    descriptor._store_compression_buffer("basis_matrix", empty.clone())
    direct = _check_canonical_against_reference(descriptor, False, monkeypatch)
    actual = _check_canonical_against_reference(restored, False, monkeypatch)
    assert torch.equal(actual[2], direct[2])
    assert not torch.equal(low_rank[2], direct[2])
    written = restored.serialize()["compress"]["@variables"]
    assert written["basis_table"].size == 0
    assert written["basis_matrix"].size == 0


@_GPU
def test_compression_uses_immutable_type_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    descriptor = _build_descriptor(8)
    graph, atype = _build_graph(descriptor, canonical=False)
    descriptor.enable_compression(min_nbor_dist=0.5)
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    reference = descriptor.call_graph(graph, atype).invariant
    alternative = descriptor.type_embedding.call().detach().clone() + 0.25
    actual = descriptor.call_graph(
        graph,
        atype,
        type_embedding=alternative,
    ).invariant
    torch.testing.assert_close(actual, reference, atol=0.0, rtol=0.0)

    monkeypatch.setenv("DP_CUDA_INFER", "0")
    portable = descriptor.call_graph(
        graph,
        atype,
        type_embedding=alternative,
    ).invariant
    assert not torch.allclose(portable, reference)


@_GPU
def test_post_compression_statistics_update_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    descriptor = _build_descriptor(8)
    graph, atype = _build_graph(descriptor, canonical=False)
    descriptor.enable_compression(min_nbor_dist=0.5)
    output_width = descriptor.get_dim_out()
    mean = torch.linspace(-0.2, 0.3, output_width, device="cuda")
    stddev = torch.linspace(0.8, 1.6, output_width, device="cuda")
    descriptor.set_stat_mean_and_stddev(mean, stddev)

    monkeypatch.setenv("DP_CUDA_INFER", "0")
    reference = descriptor.call_graph(graph, atype).invariant
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    actual = descriptor.call_graph(graph, atype).invariant
    torch.testing.assert_close(actual, reference, atol=3e-5, rtol=3e-5)


def _build_charge_descriptor(
    channels: int = 8,
    radial_modes: int = 0,
    default_chg_spin: Sequence[float] | None = (2.0, 3.0),
) -> DescrptDPA4C:
    """Return a charge-conditioned descriptor with an active condition head.

    The condition output projection is zero initialized, so it is replaced by
    deterministic weights: a parity test against an inert condition would
    pass for the wrong reason. The mode mixing is strengthened as in
    `_build_descriptor`.
    """
    descriptor = _build_descriptor(
        channels,
        radial_modes=radial_modes,
        add_chg_spin_ebd=True,
        default_chg_spin=None if default_chg_spin is None else list(default_chg_spin),
    )
    head = descriptor.charge_spin_embedding.network.layers[-1]
    generator = torch.Generator(device="cuda").manual_seed(11)
    with torch.no_grad():
        head.w.copy_(
            torch.randn(
                head.w.shape,
                dtype=torch.float32,
                device="cuda",
                generator=generator,
            )
            * 0.5
        )
    return descriptor


@_GPU
@pytest.mark.parametrize(("channels", "radial_modes"), [(8, 0), (128, 4)])
def test_charge_condition_folds_into_the_frozen_tables(
    monkeypatch: pytest.MonkeyPatch,
    channels: int,
    radial_modes: int,
) -> None:
    """Compression must reproduce the conditioned portable descriptor.

    The frame condition reaches only the finite type and ordered pair tables,
    so folding it there leaves every artifact shape and the compiled kernel
    untouched. Parity against the portable path is what establishes that the
    fold is the same function the edge axis evaluates.
    """
    descriptor = _build_charge_descriptor(channels, radial_modes)
    assert descriptor.get_dim_chg_spin() == 2
    graph, atype = _build_graph(descriptor, canonical=False)
    reference = descriptor.call_graph(
        graph, atype, charge_spin=torch.tensor([[2.0, 3.0]], device="cuda")
    ).invariant
    descriptor.enable_compression(min_nbor_dist=0.5)
    assert descriptor.get_dim_chg_spin() == 0
    assert descriptor.supports_charge_spin()
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    with _compressed_call():
        actual = descriptor.call_graph(graph, atype).invariant
    torch.testing.assert_close(actual, reference, atol=3e-5, rtol=3e-5)

    # An inactive condition head could also agree with the portable path.
    # Keep the same weights and radial table and replace only the baked state.
    descriptor.apply_charge_state([0.0, 1.0])
    with _compressed_call():
        neutral = descriptor.call_graph(graph, atype).invariant
    assert not torch.allclose(actual, neutral)


@_GPU
def test_compression_requires_a_baked_charge_state() -> None:
    # Without a default there is no state to fold, and a snapshot that
    # silently evaluated the unconditioned tables would be a different model.
    descriptor = _build_charge_descriptor(default_chg_spin=None)
    with pytest.raises(ValueError, match="`default_chg_spin`"):
        descriptor.enable_compression(min_nbor_dist=0.5)


@_GPU
def test_compression_rejects_float64_descriptor() -> None:
    descriptor = (
        DescrptDPA4C(
            rcut=3.0,
            ntypes=2,
            channels=8,
            lmax=2,
            n_radial=8,
            precision="float64",
            seed=17,
            type_map=_TYPE_MAP,
        )
        .cuda()
        .eval()
    )
    with pytest.raises(ValueError, match="requires descriptor precision `float32`"):
        descriptor.enable_compression(min_nbor_dist=0.5)


@_GPU
@pytest.mark.parametrize(
    ("channels", "lmax", "radial_modes", "bridged"),
    [(64, 2, 0, False), (64, 3, 4, True), (128, 3, 4, False)],
)
def test_low_rank_table_matches_the_reference(
    channels: int,
    lmax: int,
    radial_modes: int,
    bridged: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The low-rank single-type scans match the CPU reference.

    Scalar-only channels confined to few functions are reproduced by the
    basis, so the compression adopts the low-rank table, which the single-type
    scans read in place of the radial table, while the reference evaluates the
    radial table itself. The low-rank scans sum other terms than the direct
    ones, so their forces differ from those of the same descriptor without the
    basis in the last bits, which shows that they ran.
    """
    clamp = _CLAMP if bridged else {}
    descriptor = _build_descriptor(channels, lmax, radial_modes, **clamp)
    _restrict_scalar_rank(descriptor, rank=8)
    artifacts = build_compression_artifacts(descriptor)
    first = descriptor_profile(channels, lmax).degree_channels[1]
    assert artifacts["basis_matrix"].shape == (32, channels - first)
    assert artifacts["basis_table"].shape == (
        artifacts["data"].shape[0],
        6 * (first + 32 + radial_modes),
    )
    descriptor._set_compression(artifacts)
    _check_canonical_against_reference(
        descriptor, bridged, monkeypatch, compare_direct=True
    )


@_GPU
def test_compressed_operator_reads_the_measured_density_floor() -> None:
    """The frozen floor is the option times the mass the descriptor measured."""
    descriptor = _build_descriptor(8, density_floor=8.0)
    with torch.no_grad():
        descriptor.envelope_mass.fill_(3.0)
    graph, atype = _build_graph(descriptor, canonical=False)
    arguments = _arguments(descriptor, graph, atype)
    # The operator scalars close with the floor, the inner clamp fraction
    # following it, so the mass reaches the kernel through the artifacts.
    assert arguments[-2] == 24.0
    compressed, _state = torch.ops.deepmd.dpa4c_graph_compress(
        graph.edge_vec,
        *arguments,
    )
    reference = descriptor.call_graph(
        graph,
        atype,
        type_embedding=descriptor.type_embedding.call(),
    ).invariant
    torch.testing.assert_close(compressed, reference, atol=3e-5, rtol=3e-5)
    # A descriptor that silently kept the default floor would disagree.
    plain, _state = torch.ops.deepmd.dpa4c_graph_compress(
        graph.edge_vec,
        *(*arguments[:-2], float(descriptor._DEGREE_NORM_FLOOR), arguments[-1]),
    )
    assert (compressed - plain).abs().max() > 1.0e-3
