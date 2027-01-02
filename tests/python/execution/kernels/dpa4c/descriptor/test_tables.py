# SPDX-License-Identifier: LGPL-3.0-or-later
"""Radial interpolation, conditioned tables and compression snapshots."""

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.compression.features import (
    _table_lookup,
)
from deepmd.dpmodel.descriptor.dpa4c.compression.profile import (
    descriptor_profile,
)
from deepmd.dpmodel.descriptor.dpa4c.compression.tables import (
    _radial_knots,
    _radial_tables,
    build_compression_artifacts,
)
from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.dpmodel.nn.state.module import (
    set_buffer,
)
from deepmd.execution.kernels.dpa4c.selection import (
    bind_descriptor,
)
from tests.python.execution.kernels.dpa4c.fixtures.compact_reference import (
    _check_canonical_against_reference,
)
from tests.python.execution.kernels.dpa4c.fixtures.graphs import (
    _build_graph,
)
from tests.python.execution.kernels.dpa4c.fixtures.observations import (
    _GPU,
    _compressed_call,
)
from tests.python.execution.kernels.dpa4c.fixtures.operands import (
    _CLAMP,
    _TYPE_MAP,
    _arguments,
    _build_descriptor,
    _graph_slots,
    _restrict_scalar_rank,
)

pytestmark = pytest.mark.usefixtures("kernel_device")


@pytest.mark.cpu_ci
def test_radial_table_interpolates_with_continuous_curvature() -> None:
    """Check the radial map and the first two derivatives at every interior knot."""
    descriptor = _build_descriptor(64, device="cpu")
    _restrict_scalar_rank(descriptor, rank=8)
    artifacts = build_compression_artifacts(descriptor)
    table, info = artifacts["data"], artifacts["info"]
    radius = torch.linspace(0.0, descriptor.rcut, 2001)
    reference = descriptor.radial_embedding(descriptor.radial_basis(radius[:, None]))
    actual = _table_lookup(
        table, radius, float(info[0]), float(info[1]), descriptor.channels
    )
    torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-6)

    # Probe every interval between knots. Rounding the mixed weights to
    # fp32 perturbs the exact rank, so compare the actual maps and slopes.
    matrix = artifacts["basis_matrix"].double()
    split = descriptor.channels - matrix.shape[1]
    width = split + matrix.shape[0]
    basis = artifacts["basis_table"].double()
    midpoint = (torch.arange(len(table), dtype=torch.float64) + 0.5) * info[0]
    descriptor.double()

    def radial(r: torch.Tensor) -> torch.Tensor:
        return descriptor.radial_embedding(descriptor.radial_basis(r[:, None]))[
            :, split:
        ]

    def expanded(r: torch.Tensor) -> torch.Tensor:
        values = _table_lookup(basis, r, float(info[0]), float(info[1]), width)
        return values[:, split:] @ matrix

    tangent = torch.ones_like(midpoint)
    torch.testing.assert_close(
        torch.func.jvp(expanded, (midpoint,), (tangent,)),
        torch.func.jvp(radial, (midpoint,), (tangent,)),
        atol=2e-6,
        rtol=2e-6,
    )

    # Evaluate each left polynomial at its right endpoint and compare with
    # the constant, linear and quadratic terms of the following interval.
    coefficients = _channel_coefficients(table.double(), descriptor.channels)
    stride = float(info[0])
    for tolerance in (3e-6, 1e-4, 2e-3):
        powers = torch.arange(coefficients.shape[-1], dtype=torch.float64)
        left = (coefficients[:-1] * stride**powers).sum(-1)
        right = coefficients[1:, :, 0]
        torch.testing.assert_close(left, right, atol=tolerance, rtol=0.0)
        coefficients = coefficients[:, :, 1:] * powers[1:]


def _channel_coefficients(table: torch.Tensor, width: int) -> torch.Tensor:
    """Return the quintic coefficients of a table with shape ``(S, width, 6)``.

    A table row holds the leading four coefficients of every channel, then the
    trailing two.
    """
    quartets = table[:, : 4 * width].reshape(table.shape[0], width, 4)
    pairs = table[:, 4 * width :].reshape(table.shape[0], width, 2)
    return torch.cat([quartets, pairs], dim=-1)


@pytest.mark.cpu_ci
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
    profile = descriptor_profile(channels, lmax)
    first = profile.degree_channels[1]
    stride = 0.002
    # Impose rank eight on the knot data. Rounding in independent dot
    # products can be amplified by the inverse fifth power of the stride.
    columns = torch.arange(channels - first)
    knots = _radial_knots(descriptor, stride)
    for data in knots:
        data[:, first:channels] = torch.ldexp(
            data[:, first + columns % 8], -(columns // 8)
        )
    direct, _, basis_table, basis_matrix = _radial_tables(
        descriptor, profile, stride, knots
    )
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


@pytest.mark.cpu_ci
@pytest.mark.parametrize(
    ("channels", "lmax", "spin_mode", "basis"),
    [(64, 2, None, 32), (128, 3, "exchange", 64)],
)
def test_full_rank_radial_map_keeps_the_direct_table(
    channels: int, lmax: int, spin_mode: str | None, basis: int
) -> None:
    """A basis narrower than the scalar subspace must be rejected."""
    descriptor = _build_descriptor(channels, lmax, device="cpu", spin_mode=spin_mode)
    profile = descriptor_profile(
        channels, lmax, spin_mode is not None, descriptor.spin_mode
    )
    assert profile.basis == basis
    assert 0 < profile.basis < channels - profile.degree_channels[1]
    # An orthogonal set of knot values gives the scalar columns full rank
    # independently of the learned radial map or the slope weight.
    values = torch.eye(channels, dtype=torch.float64, device=descriptor.stddev.device)
    knots = (values, torch.zeros_like(values), torch.zeros_like(values))
    _, _, basis_table, basis_matrix = _radial_tables(descriptor, profile, 0.002, knots)
    assert basis_table.numel() == 0
    assert basis_matrix.numel() == 0


@pytest.mark.cpu_ci
def test_low_rank_table_checks_between_knots() -> None:
    """Constant values and zero slopes can hide independent curvatures."""
    descriptor = _build_descriptor(64, device="cpu")
    profile = descriptor_profile(64, 2)
    scalar = 64 - profile.degree_channels[1]
    values = torch.ones(2 * scalar + 1, 64, dtype=torch.float64)
    slope = torch.zeros_like(values)
    curvature = torch.zeros_like(values)
    curvature[:-1:2, -scalar:] = torch.eye(scalar)
    _, _, basis, matrix = _radial_tables(
        descriptor, profile, 0.002, (values, slope, curvature)
    )
    assert basis.numel() == matrix.numel() == 0


@pytest.mark.cpu_ci
def test_coarse_knots_keep_the_direct_table() -> None:
    """Knots too few to determine the basis leave the direct table in place.

    A stride so coarse that the knots give no more samples than the basis has
    functions would let any channels pass the reproduction check, so no basis
    is adopted, while the same descriptor adopts one at the default stride.
    """
    descriptor = _build_descriptor(64, device="cpu")
    _restrict_scalar_rank(descriptor, rank=8)
    assert build_compression_artifacts(descriptor)["basis_matrix"].shape[0] == 32
    artifacts = build_compression_artifacts(descriptor, stride=descriptor.rcut / 8)
    basis_table, basis_matrix = artifacts["basis_table"], artifacts["basis_matrix"]
    assert basis_table.numel() == 0
    assert basis_matrix.numel() == 0


@pytest.mark.cpu_ci
def test_unfolded_mode_counts_keep_the_direct_table() -> None:
    """A descriptor with more modes than the folded scans carry keeps none.

    Its single-type scans read the ordered pair of every edge, so they never
    read a low-rank table, which compression therefore does not build even
    for scalar-only channels of low rank.
    """
    descriptor = _build_descriptor(64, radial_modes=8, device="cpu")
    _restrict_scalar_rank(descriptor, rank=8)
    artifacts = build_compression_artifacts(descriptor)
    basis_table, basis_matrix = artifacts["basis_table"], artifacts["basis_matrix"]
    assert basis_table.numel() == 0
    assert basis_matrix.numel() == 0


@pytest.mark.cuda_ci
@_GPU
@pytest.mark.parametrize("after_compression", [False, True], ids=["initial", "refresh"])
def test_output_calibration_matches_uncompressed_descriptor(
    after_compression: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An initial or refreshed calibration reaches the compressed operator."""
    descriptor = _build_descriptor(8)
    graph, atype = _build_graph(descriptor, canonical=False)
    if after_compression:
        descriptor.enable_compression(min_nbor_dist=0.5)
    width = descriptor.get_dim_out()
    mean = torch.linspace(-0.4, 0.6, width, device="cuda")
    stddev = torch.linspace(0.7, 1.9, width, device="cuda")
    descriptor.set_stat_mean_and_stddev(mean, stddev)
    monkeypatch.setenv("DP_CUDA_INFER", "0")
    reference = bind_descriptor(descriptor)(descriptor, graph, atype).invariant
    if not after_compression:
        descriptor.enable_compression(min_nbor_dist=0.5)
        direct, _ = torch.ops.deepmd.dpa4c_graph_compress(
            graph.edge_vec, *_arguments(descriptor, graph, atype)
        )
        torch.testing.assert_close(direct, reference, atol=3e-5, rtol=3e-5)
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    with _compressed_call():
        actual = bind_descriptor(descriptor)(descriptor, graph, atype).invariant
    torch.testing.assert_close(actual, reference, atol=3e-5, rtol=3e-5)


@pytest.mark.cpu_ci
def test_compression_rejects_invalid_stride_before_freezing() -> None:
    descriptor = _build_descriptor(8, device="cpu")
    for stride in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="finite positive table stride"):
            descriptor.enable_compression(0.0, table_stride_1=stride)
        assert not descriptor.compress


@pytest.mark.cpu_ci
@pytest.mark.parametrize("spin_mode", [None, "exchange"])
def test_block_records_match_the_snapshot(spin_mode: str | None) -> None:
    """The block count, profile and FP32 cutoffs determine the attention records."""
    descriptor = _build_descriptor(
        8, device="cpu", n_blocks=2, rcut=[3.0, 2.3], spin_mode=spin_mode
    )
    descriptor.enable_compression(0.5)
    snapshot = descriptor.serialize()
    restored = DescrptDPA4C.deserialize(snapshot).cpu()
    restored.load_state_dict({"compress_info": descriptor.compress_info}, strict=False)
    torch.testing.assert_close(restored.compress_blocks, descriptor.compress_blocks)

    variables = snapshot["compress"]["@variables"]
    blocks = variables.pop("blocks")
    with pytest.raises(ValueError, match="blocks"):
        DescrptDPA4C.deserialize(snapshot)
    for invalid in (blocks[:0], blocks[:, :-1]):
        variables["blocks"] = invalid
        with pytest.raises(ValueError, match="blocks"):
            DescrptDPA4C.deserialize(snapshot)
    wrong = descriptor.compress_blocks.clone()
    wrong[0, 0] = 1.0
    with pytest.raises(ValueError, match="block cutoffs"):
        restored.load_state_dict({"compress_blocks": wrong}, strict=False)
    torch.testing.assert_close(restored.compress_blocks, descriptor.compress_blocks)


@pytest.mark.cpu_ci
def test_compression_info_matches_descriptor_cutoff() -> None:
    """Single-block deserialization and prefixed partial loads validate compress_info."""
    descriptor = _build_descriptor(8, device="cpu", n_blocks=1, rcut=3.0)
    descriptor.enable_compression(0.5, table_stride_1=0.25)
    snapshot = descriptor.serialize()
    restored = DescrptDPA4C.deserialize(snapshot).cpu()
    original_info = restored.compress_info.clone()
    original_scalars = restored._compression_scalars

    # Keep the descriptor and radial table covering 3.0 Å while lowering info[2].
    variables = snapshot["compress"]["@variables"]
    bad_cutoff = variables["info"].copy()
    bad_cutoff[2] = 2.0
    variables["info"] = bad_cutoff
    with pytest.raises(ValueError, match="compression cutoff"):
        DescrptDPA4C.deserialize(snapshot)

    # Reject truncated metadata and a table_max below the descriptor cutoff.
    variables["info"] = original_info[:4].numpy()
    with pytest.raises(ValueError, match="compression info must have shape"):
        DescrptDPA4C.deserialize(snapshot)
    short_extent = original_info.numpy().copy()
    short_extent[1] = 2.0
    variables["info"] = short_extent
    with pytest.raises(ValueError, match="table_max must cover rcut"):
        DescrptDPA4C.deserialize(snapshot)

    # A prefixed partial state load must fail before replacing existing buffers.
    parent = torch.nn.ModuleList([restored])
    bad_tensor = original_info.clone()
    bad_tensor[2] = 2.0
    with pytest.raises(ValueError, match="compression cutoff"):
        parent.load_state_dict({"0.compress_info": bad_tensor}, strict=False)
    torch.testing.assert_close(restored.compress_info, original_info, atol=0, rtol=0)
    assert restored._compression_scalars == original_scalars


@pytest.mark.cpu_ci
@pytest.mark.parametrize("assign", [False, True])
def test_partial_snapshot_preserves_the_grid_and_charge_state(assign: bool) -> None:
    """A rejected update cannot modify tables, fixed state or derived edges."""

    def snapshot(stride: float) -> torch.nn.ModuleList:
        desc = _build_descriptor(
            16,
            radial_modes=2,
            device="cpu",
            add_chg_spin_ebd=True,
            default_chg_spin=[2, 3],
            **_CLAMP,
        )
        with torch.no_grad():
            desc.charge_spin_embedding.network.layers[-1].w.fill_(0.5)
        desc.enable_compression(0.5, table_stride_1=stride)
        return torch.nn.ModuleList([desc])

    parent = snapshot(0.25)
    desc = parent[0]
    original = {key: value.clone() for key, value in parent.state_dict().items()}
    scalars = desc._compression_scalars
    edges = desc.compress_contact_edges
    data = desc.compress_data
    graph, atype = _build_graph(desc, canonical=True)
    before = desc.call_graph(graph, atype).invariant
    replacement = snapshot(0.26)
    replacement[0].apply_charge_state([0, 1])
    state = replacement.state_dict()
    longer = snapshot(0.24)
    longer[0].apply_charge_state([0, 1])
    malformed = replacement.state_dict()
    del malformed["0.contact_clamp.edges"]
    partial = replacement.state_dict()
    for key in list(partial):
        if key != "0.compress_pair_film":
            del partial[key]
    for invalid, error in (
        ({"0.compress_info": state["0.compress_info"]}, "stride"),
        ({"0.compress_info": longer[0].compress_info}, "extent"),
        (longer.state_dict(), "compress_data"),
        (malformed, "contact clamp"),
        (partial, "charge state"),
    ):
        with pytest.raises(ValueError, match=error):
            parent.load_state_dict(invalid, strict=False, assign=assign)
        torch.testing.assert_close(dict(parent.state_dict()), original, atol=0, rtol=0)
        assert desc._compression_scalars == scalars
        assert desc.compress_contact_edges is edges
        assert desc.compress_data is data
        assert desc.default_chg_spin == [2, 3]
        torch.testing.assert_close(
            desc.call_graph(graph, atype).invariant, before, atol=0, rtol=0
        )

    # An unrelated fragment can retain the source module metadata.
    del partial["0.compress_pair_film"]
    partial["0.compress_info"] = desc.compress_info.clone()
    with torch.inference_mode():
        parent.load_state_dict(partial, strict=False, assign=assign)
    assert desc.default_chg_spin == [2, 3]
    # A copy converts to the destination precision. Assignment preserves
    # the source dtype, which must already match the compressed layout.
    # PyTorch stores the assignment flag in the input module metadata.
    # Give each load its own copy of that metadata.
    assignment = replacement.state_dict()
    assignment["0.compress_data"] = state["0.compress_data"].double()
    with pytest.raises(ValueError, match="dtype"):
        parent.load_state_dict(assignment, assign=True)
    assert desc.default_chg_spin == [2, 3]
    state["0.compress_data"] = assignment["0.compress_data"]
    parent.load_state_dict(state)
    assert desc.compress_data.dtype == torch.float32
    assert desc.default_chg_spin == [0, 1]
    assert desc._compression_scalars == replacement[0]._compression_scalars
    torch.testing.assert_close(
        desc.call_graph(graph, atype).invariant,
        replacement[0].call_graph(graph, atype).invariant,
        atol=0,
        rtol=0,
    )


@pytest.mark.cpu_ci
def test_partial_snapshot_preserves_the_low_rank_expansion() -> None:
    """A direct spline and its nonempty low-rank representation change together."""

    def snapshot(stride: float) -> DescrptDPA4C:
        desc = _build_descriptor(64, radial_modes=2, device="cpu")
        _restrict_scalar_rank(desc, rank=8)
        desc.enable_compression(0.5, table_stride_1=stride)
        assert desc.compress_basis_matrix.numel()
        return desc

    desc = snapshot(0.05)
    replacement = snapshot(0.0505)
    state = replacement.state_dict()
    radial = ("compress_info", "compress_data")
    basis = ("compress_basis_table", "compress_basis_matrix")
    for keys in (radial, basis, (basis[0],), (basis[1],), (*radial, basis[0])):
        with pytest.raises(ValueError, match="low-rank"):
            desc.load_state_dict({key: state[key] for key in keys}, strict=False)
    update = {key: state[key] for key in (*radial, *basis)}
    desc.load_state_dict(update, strict=False)
    for key, value in update.items():
        torch.testing.assert_close(getattr(desc, key), value, atol=0, rtol=0)


@pytest.mark.cpu_ci
def test_coupling_layout_is_fixed_by_the_descriptor() -> None:
    """Equal table lengths do not guarantee valid component indices."""
    descriptor = _build_descriptor(32, 3, device="cpu")
    descriptor.enable_compression(min_nbor_dist=0.5)
    snapshot = descriptor.serialize()
    tables = snapshot["compress"]["@variables"]
    for name in ("coupling_value", "coupling_entry"):
        tables[name] = tables[name][:-1]
    with pytest.raises(ValueError, match="coupling_entry"):
        DescrptDPA4C.deserialize(snapshot)
    state = descriptor.state_dict()
    entries = state["compress_coupling_entry"].clone()
    entries[0] = 255
    with pytest.raises(ValueError, match="coupling_entry"):
        descriptor.load_state_dict({"compress_coupling_entry": entries}, strict=False)
    assert not torch.equal(descriptor.compress_coupling_entry, entries)


@pytest.mark.cuda_ci
@_GPU
def test_descriptor_compression_routing_and_serialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    descriptor = _build_descriptor(64, trainable=False)
    graph, atype = _build_graph(descriptor, canonical=False)
    reference = bind_descriptor(descriptor)(descriptor, graph, atype).invariant
    descriptor.enable_compression(min_nbor_dist=0.5)
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    with _compressed_call():
        actual = bind_descriptor(descriptor)(descriptor, graph, atype).invariant
    restored = DescrptDPA4C.deserialize(descriptor.serialize()).cuda().eval()
    with _compressed_call():
        restored_output = bind_descriptor(restored)(restored, graph, atype).invariant
    torch.testing.assert_close(actual, reference, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(restored_output, actual)
    with pytest.raises(RuntimeError, match="immutable inference snapshot"):
        descriptor.train()


@pytest.mark.cuda_ci
@_GPU
def test_a_snapshot_without_the_low_rank_table_reads_the_direct_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Absent basis tables survive a round trip and select the direct scan."""
    import copy

    from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
        DescrptDPA4C as DPDescrptDPA4C,
    )

    descriptor = _build_descriptor(64)
    _restrict_scalar_rank(descriptor, rank=8)
    descriptor.enable_compression(min_nbor_dist=0.5)
    data = descriptor.serialize()
    variables = data["compress"]["@variables"]
    assert variables["basis_table"].size > 0
    del variables["basis_table"], variables["basis_matrix"], variables["blocks"]
    restored_dpmodel = DPDescrptDPA4C.deserialize(copy.deepcopy(data))
    assert restored_dpmodel.compress_basis_table.numel() == 0
    assert restored_dpmodel.compress_basis_matrix.numel() == 0
    restored = DescrptDPA4C.deserialize(copy.deepcopy(data)).cuda().eval()

    empty = descriptor.compress_basis_table.new_empty(0)
    set_buffer(descriptor, "compress_basis_table", empty)
    set_buffer(descriptor, "compress_basis_matrix", empty.clone())
    direct = _check_canonical_against_reference(descriptor, False, monkeypatch)
    actual = _check_canonical_against_reference(restored, False, monkeypatch)
    torch.testing.assert_close(actual, direct, atol=0.0, rtol=0.0)
    written = restored.serialize()["compress"]["@variables"]
    assert written["basis_table"].size == 0
    assert written["basis_matrix"].size == 0


def _build_charge_descriptor(
    channels: int, lmax: int, radial_modes: int
) -> DescrptDPA4C:
    """Return a charge-conditioned descriptor with an active condition head.

    The condition output projection is zero initialized, so it is replaced by
    deterministic weights: a parity test against an inert condition would
    pass for the wrong reason. The mode mixing is strengthened as in
    `_build_descriptor`.
    """
    descriptor = _build_descriptor(
        channels,
        lmax,
        radial_modes=radial_modes,
        add_chg_spin_ebd=True,
        default_chg_spin=[2.0, 3.0],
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


@pytest.mark.cuda_ci
@_GPU
@pytest.mark.parametrize(("channels", "lmax", "radial_modes"), [(8, 2, 0), (128, 3, 4)])
def test_charge_condition_folds_into_the_frozen_tables(
    monkeypatch: pytest.MonkeyPatch,
    channels: int,
    lmax: int,
    radial_modes: int,
) -> None:
    """Compression must reproduce the conditioned portable descriptor.

    The frame condition reaches only the finite type and ordered pair tables,
    so folding it there leaves every artifact shape and the compiled kernel
    untouched. Parity against the portable path is what establishes that the
    fold is the same function the edge axis evaluates.
    """
    descriptor = _build_charge_descriptor(channels, lmax, radial_modes)
    assert descriptor.get_dim_chg_spin() == 2
    graph, atype = _build_graph(descriptor, canonical=False)
    charged, neutral = [
        bind_descriptor(descriptor)(
            descriptor, graph, atype, charge_spin=torch.tensor([state], device="cuda")
        ).invariant
        for state in ([2.0, 3.0], [0.0, 1.0])
    ]
    assert not torch.allclose(charged, neutral)
    descriptor.enable_compression(min_nbor_dist=0.5)
    assert descriptor.get_dim_chg_spin() == 0
    assert descriptor.supports_charge_spin()
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    with _compressed_call():
        actual = bind_descriptor(descriptor)(descriptor, graph, atype).invariant
    torch.testing.assert_close(actual, charged, atol=3e-5, rtol=3e-5)

    descriptor.apply_charge_state([0.0, 1.0])
    with _compressed_call():
        updated = bind_descriptor(descriptor)(descriptor, graph, atype).invariant
    torch.testing.assert_close(updated, neutral, atol=3e-5, rtol=3e-5)
    assert not torch.allclose(actual, updated)


@pytest.mark.cpu_ci
def test_compression_requires_a_baked_charge_state() -> None:
    # Without a default there is no state to fold, and a snapshot that
    # silently evaluated the unconditioned tables would be a different model.
    descriptor = _build_descriptor(
        8, device="cpu", add_chg_spin_ebd=True, default_chg_spin=None
    )
    with pytest.raises(ValueError, match="`default_chg_spin`"):
        descriptor.enable_compression(min_nbor_dist=0.5)


@pytest.mark.cpu_ci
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
        .cpu()
        .eval()
    )
    with pytest.raises(ValueError, match="requires descriptor precision `float32`"):
        descriptor.enable_compression(min_nbor_dist=0.5)


@pytest.mark.cuda_ci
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
    radial table itself. Scaling only the corresponding coefficients in
    each representation tests which table contributes to the atomic energies.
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


@pytest.mark.cuda_ci
@_GPU
def test_compressed_operator_reads_the_measured_density_floor() -> None:
    """The frozen floor is the option times the mass the descriptor measured."""
    descriptor = _build_descriptor(8, density_floor=8.0)
    with torch.no_grad():
        descriptor.envelope_mass.fill_(3.0)
    graph, atype = _build_graph(descriptor, canonical=False)
    arguments = _arguments(descriptor, graph, atype)
    floor = _graph_slots()["degree_floor"]
    assert arguments[floor] == 24.0
    compressed, _state = torch.ops.deepmd.dpa4c_graph_compress(
        graph.edge_vec,
        *arguments,
    )
    reference = bind_descriptor(descriptor)(
        descriptor,
        graph,
        atype,
        type_embedding=descriptor.type_embedding.call(),
    ).invariant
    torch.testing.assert_close(compressed, reference, atol=3e-5, rtol=3e-5)
    # A descriptor that silently kept the default floor would disagree.
    plain_inputs = list(arguments)
    plain_inputs[floor] = float(descriptor._DEGREE_NORM_FLOOR)
    plain, _state = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *plain_inputs)
    assert (compressed - plain).abs().max() > 1.0e-3
