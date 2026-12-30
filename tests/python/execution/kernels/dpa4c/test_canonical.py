# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compact topology, fused energy, force reduction and frame ownership."""

import dataclasses
import math
from typing import (
    Any,
)

import pytest
import torch

from deepmd.execution.descriptors.dpa4c import (
    DescrptDPA4C,
)
from deepmd.execution.kernels.dpa4c.graph_compress import (
    build_compression_artifacts,
    dpa4c_graph_compress_energy_force,
)

from .canonical import (
    _check_canonical_against_reference,
    _energy_derivatives,
    _to_cpu,
)
from .support import (
    _CLAMP,
    _GPU,
    _WIDE_TYPE_MAP,
    _arguments,
    _build_descriptor,
    _build_graph,
    _canonical_cluster,
    _descriptor_backward,
    _device_filling_nodes,
    _energy_fitting,
    _fused_arguments,
    _restrict_scalar_rank,
    _with_spin,
)

pytestmark = _GPU


@pytest.mark.parametrize(
    ("channels", "index_dtype", "clamped", "spin_mode"),
    [
        (8, torch.int64, False, None),
        (64, torch.uint32, True, None),
        (64, torch.int64, True, "exchange"),
        (64, torch.uint32, False, "orbit"),
        (128, torch.uint32, False, None),
        (128, torch.int64, False, "exchange"),
    ],
)
def test_compact_canonical_parity(
    channels: int,
    index_dtype: torch.dtype,
    clamped: bool,
    spin_mode: str | None,
) -> None:
    descriptor = _build_descriptor(
        channels, spin_mode=spin_mode, **(_CLAMP if clamped else {})
    )
    graph, atype = _build_graph(descriptor, canonical=True)
    arguments = _arguments(descriptor, graph, atype)
    if spin_mode is not None:
        moment = torch.randn(atype.shape[0], 3, device="cuda")
        arguments = _with_spin(arguments, moment)
    generic_output, generic_state = torch.ops.deepmd.dpa4c_graph_compress(
        graph.edge_vec,
        *arguments,
    )
    canonical_arguments = (
        graph.edge_index[0].to(index_dtype),
        graph.destination_row_ptr,
        atype,
        *arguments[5:21],
        *arguments[22:],
    )
    compact_output, compact_state = torch.ops.deepmd.dpa4c_canonical_compress(
        graph.edge_vec,
        *canonical_arguments,
    )
    torch.testing.assert_close(compact_output, generic_output)
    torch.testing.assert_close(compact_state, generic_state)

    cotangent = torch.randn_like(generic_output)
    generic_gradient = _descriptor_backward(
        cotangent,
        generic_state,
        graph.edge_vec,
        *arguments,
    )
    compact_gradient = torch.ops.deepmd.dpa4c_canonical_compress_backward(
        cotangent,
        compact_state,
        graph.edge_vec,
        *canonical_arguments,
    )
    torch.testing.assert_close(
        compact_gradient,
        generic_gradient,
        atol=2e-6,
        rtol=2e-6,
    )


@pytest.mark.parametrize("channels", [8, 128])
def test_compact_inplace_backward_reuses_state(channels: int) -> None:
    descriptor = _build_descriptor(channels)
    graph, atype = _build_graph(descriptor, canonical=True, node_count=23)
    arguments = _arguments(descriptor, graph, atype)
    canonical_arguments = (
        graph.edge_index[0].to(torch.uint32),
        graph.destination_row_ptr,
        atype,
        *arguments[5:21],
        *arguments[22:],
    )
    output, state = torch.ops.deepmd.dpa4c_canonical_compress(
        graph.edge_vec,
        *canonical_arguments,
    )
    cotangent = torch.randn_like(output)
    reference = torch.ops.deepmd.dpa4c_canonical_compress_backward(
        cotangent,
        state,
        graph.edge_vec,
        *canonical_arguments,
    )
    inplace_state = state.clone()
    actual = torch.ops.deepmd.dpa4c_canonical_compress_backward_inplace(
        cotangent,
        inplace_state,
        graph.edge_vec,
        *canonical_arguments,
    )
    torch.testing.assert_close(actual, reference, atol=0.0, rtol=0.0)
    assert not torch.equal(inplace_state, state)


@pytest.mark.parametrize(
    ("channels", "fitting_width", "fitting_depth"),
    [(8, 32, 1), (8, 64, 2), (128, 256, 3)],
)
def test_fused_energy_force_parity(
    channels: int,
    fitting_width: int,
    fitting_depth: int,
) -> None:
    descriptor = _build_descriptor(channels)
    graph, atype = _build_graph(descriptor, canonical=False)
    artifacts = build_compression_artifacts(descriptor)
    descriptor._set_compression(artifacts)
    fitting = _energy_fitting(descriptor, fitting_width, fitting_depth)
    fitting.bias_atom_e = torch.tensor(
        [[0.3], [-0.2]],
        dtype=torch.float64,
        device="cuda",
    )
    ownership = torch.ones(atype.shape[0], dtype=torch.bool, device="cuda")
    fused = dpa4c_graph_compress_energy_force(
        descriptor,
        fitting,
        graph,
        atype,
        ownership,
        fitting.bias_atom_e[:, 0],
        atype.shape[0],
        True,
    )

    edge_vec = graph.edge_vec.detach().clone().requires_grad_(True)
    arguments = _arguments(descriptor, graph, atype, artifacts)
    node_descriptor, _state = torch.ops.deepmd.dpa4c_graph_compress(
        edge_vec,
        *arguments,
    )
    atom_energy = fitting.call_graph(node_descriptor, atype)[fitting.var_name]
    force, virial, atom_virial = _energy_derivatives(graph, edge_vec, atom_energy)
    torch.testing.assert_close(
        fused[1],
        atom_energy.to(torch.float64),
        atol=1e-6,
        rtol=1e-6,
    )
    torch.testing.assert_close(fused[2], force, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(fused[3], virial, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(fused[4], atom_virial, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    ("channels", "lmax", "radial_modes", "low_rank", "system", "type_count"),
    [
        (8, 2, 0, False, "split", 2),
        (64, 3, 4, False, "split", 6),
        (64, 3, 4, False, "unsplit", 2),
        (64, 2, 0, True, "unsplit", 6),
        (128, 3, 4, True, "coscheduled", 6),
    ],
)
def test_compact_canonical_tiling_is_equivalent(
    channels: int,
    lmax: int,
    radial_modes: int,
    low_rank: bool,
    system: str,
    type_count: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare tiled and whole runs bitwise across row schedules.

    A tile owns contiguous complete rows. Its scan must use the schedule
    selected for the whole system even if the tile alone would split rows,
    use a different slot count or fall below the co-scheduling threshold.
    """
    multiprocessors = torch.cuda.get_device_properties("cuda").multi_processor_count
    node_count, tiles = {
        "split": (97, (7, 32, 96)),
        "unsplit": (16 * multiprocessors + 17, (100, 4 * multiprocessors)),
        "coscheduled": (
            _device_filling_nodes(),
            (12 * multiprocessors, 24 * multiprocessors),
        ),
    }[system]
    from deepmd.execution.kernels.dpa4c.canonical import (
        dpa4c_canonical_compress_energy_force,
    )

    descriptor = _build_descriptor(
        channels, lmax, radial_modes, type_map=_WIDE_TYPE_MAP[:type_count]
    )
    if low_rank:
        _restrict_scalar_rank(descriptor, rank=8)
    _, graph, atype = _canonical_cluster(
        descriptor,
        node_count=node_count,
        side=5.0 * (node_count / 97) ** (1.0 / 3.0),
        types=range(type_count),
    )
    artifacts = build_compression_artifacts(descriptor)
    assert (artifacts["basis_table"].numel() > 0) is low_rank
    descriptor._set_compression(artifacts)
    fitting = _energy_fitting(descriptor, 64)

    def run() -> tuple[torch.Tensor, ...]:
        return dpa4c_canonical_compress_energy_force(
            descriptor,
            fitting,
            graph,
            atype,
            fitting.bias_atom_e[:, 0],
        )

    monkeypatch.setenv("DP_NODE_TILE", "0")
    reference = run()
    for tile in tiles:
        monkeypatch.setenv("DP_NODE_TILE", str(tile))
        for actual, expected in zip(run(), reference, strict=True):
            assert torch.equal(actual, expected), f"tile {tile}"


@pytest.mark.parametrize(("bridged", "frames", "halo"), [(False, 1, 0), (True, 2, 3)])
def test_fused_canonical_cpu_reference_matches_the_kernel(
    bridged: bool,
    frames: int,
    halo: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CPU implementation of the fused canonical operator reproduces it.

    The operator runs once on CUDA through the energy-force helper and once on
    CPU copies of the same arguments, where it dispatches to the reference
    sequence of descriptor, fitting, fitting backward and descriptor backward,
    with the pair potential when the model is bridged. A batch of two frames
    takes the multi-frame path of the operator, its frame lookup and its
    segment sums, with the last ``halo`` nodes of each frame unowned.
    """
    clamp = _CLAMP if bridged else {}
    descriptor = _build_descriptor(8, **clamp)
    descriptor._set_compression(build_compression_artifacts(descriptor))
    _check_canonical_against_reference(
        descriptor,
        bridged,
        monkeypatch,
        node_count=24,
        types=(0, 1),
        halo=halo,
        frames=frames,
    )


@pytest.mark.parametrize(
    ("channels", "lmax", "radial_modes", "bridged", "spin_mode"),
    [
        (32, 2, 0, False, None),
        (64, 2, 0, True, None),
        (64, 3, 2, False, None),
        (64, 2, 8, False, None),
        (32, 2, 0, False, "exchange"),
        (64, 3, 4, False, "orbit"),
        (128, 3, 4, True, "exchange"),
    ],
)
def test_single_type_canonical_matches_the_reference(
    channels: int,
    lmax: int,
    radial_modes: int,
    bridged: bool,
    spin_mode: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check folded coefficients, native spin and the eight-mode pairwise path."""
    descriptor = _build_descriptor(
        channels, lmax, radial_modes, spin_mode=spin_mode, **(_CLAMP if bridged else {})
    )
    descriptor._set_compression(build_compression_artifacts(descriptor))
    _check_canonical_against_reference(descriptor, bridged, monkeypatch)


@pytest.mark.parametrize(
    ("single_type", "placeholders"), [(True, False), (False, True)]
)
def test_canonical_halo_nodes_match_the_reference(
    single_type: bool,
    placeholders: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unowned trailing nodes and source-CSR placeholders match the reference.

    The nodes past ``n_local`` lend their bonds to the owned nodes but carry
    no energy of their own, and the two-entry placeholders that stand in for
    the source CSR of a caller that declines the per-atom virial leave that
    output zero.
    """
    descriptor = _build_descriptor(64, 3, 4, **_CLAMP)
    descriptor._set_compression(build_compression_artifacts(descriptor))
    kernel = _check_canonical_against_reference(
        descriptor,
        True,
        monkeypatch,
        types=(1,) if single_type else (0, 1),
        halo=9,
        placeholders=placeholders,
    )
    assert not kernel[6][-9:].any()
    if placeholders:
        assert not kernel[4].any()


def _force_case(
    frames: int, spin: bool
) -> tuple[DescrptDPA4C, Any, Any, torch.Tensor, torch.Tensor | None]:
    """Return a compressed model and input frames for the fixed-point force checks."""
    descriptor = _build_descriptor(64, spin_mode="orbit" if spin else None)
    descriptor._set_compression(build_compression_artifacts(descriptor))
    _, graph, atype = _canonical_cluster(descriptor, frames=frames)
    moments = None
    if spin:
        generator = torch.Generator(device="cuda").manual_seed(13)
        moments = torch.randn(
            atype.shape[0], 3, dtype=torch.float32, device="cuda", generator=generator
        )
    return descriptor, _energy_fitting(descriptor), graph, atype, moments


def _assert_broken_frames(
    outputs: tuple[torch.Tensor, ...],
    broken: torch.Tensor,
    n_node: torch.Tensor,
    spin: bool,
) -> None:
    """Only broken frames report NaN energy and forces on all their nodes."""
    energy, _, force, _, _, force_mag, _ = outputs
    broken = broken.to(energy.device)
    assert torch.isnan(energy[broken]).all()
    assert torch.isfinite(energy[~broken]).all()
    nodes = torch.repeat_interleave(broken, n_node.to(energy.device))
    for values in (force, force_mag) if spin else (force,):
        assert nodes.numel() == values.shape[0]
        assert torch.isnan(values[nodes]).all()
        assert torch.isfinite(values[~nodes]).all()


@pytest.mark.parametrize(("frames", "spin"), [(1, False), (2, True)])
def test_non_finite_energy_marks_the_forces_of_its_frame(
    frames: int, spin: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A non-finite frame bias marks the same forces on CUDA and CPU."""
    descriptor, fitting, graph, atype, moments = _force_case(frames, spin)
    # Only the first frame carries the spin-active type with a non-finite bias.
    broken = torch.arange(frames, device="cuda") == 0
    atype = torch.repeat_interleave((~broken).to(atype.dtype), graph.n_node)
    atom_bias = torch.tensor([math.nan, 0.0], dtype=torch.float64, device="cuda")
    arguments = _fused_arguments(
        monkeypatch, descriptor, fitting, graph, atype, atom_bias, moments
    )
    operator = torch.ops.deepmd.dpa4c_canonical_compress_energy_force
    for inputs in (arguments, _to_cpu(arguments)):
        _assert_broken_frames(operator(*inputs), broken, graph.n_node, spin)


def test_an_incomplete_source_csr_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A source CSR is complete or two-entry placeholders, and nothing else.

    The operator and its CPU reference refuse a source CSR of any other
    extent rather than reading a per-atom virial from it.
    """
    descriptor = _build_descriptor(8)
    descriptor._set_compression(build_compression_artifacts(descriptor))
    _, graph, atype = _canonical_cluster(descriptor, node_count=24)
    fitting = _energy_fitting(descriptor)
    operator = torch.ops.deepmd.dpa4c_canonical_compress_energy_force
    truncated = dataclasses.replace(graph, source_row_ptr=graph.source_row_ptr[:-1])
    arguments = _fused_arguments(
        monkeypatch, descriptor, fitting, truncated, atype, fitting.bias_atom_e[:, 0]
    )
    for inputs in (arguments, _to_cpu(arguments)):
        with pytest.raises(RuntimeError, match="source CSR"):
            operator(*inputs)


@pytest.mark.parametrize("spin", [False, True])
def test_an_empty_graph_has_no_energy(
    spin: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A graph without nodes has zero frame totals and empty node outputs.

    The canonical graph of an empty system keeps its two storage slots, which
    name a node that does not exist. The operator and its CPU reference
    return a zero energy and virial for every frame and node outputs of the
    declared layout without reading those slots.
    """
    from deepmd.execution.neighbor.canonical_graph import (
        canonical_graph_from_pairs,
    )

    descriptor = _build_descriptor(32, spin_mode="orbit" if spin else None)
    descriptor._set_compression(build_compression_artifacts(descriptor))
    empty = torch.empty(0, dtype=torch.int64, device="cuda")
    graph = canonical_graph_from_pairs(
        empty,
        empty,
        torch.empty(0, 3, dtype=torch.float32, device="cuda"),
        torch.zeros(2, dtype=torch.int64, device="cuda"),
        0,
    )
    moments = torch.empty(0, 3, dtype=torch.float32, device="cuda") if spin else None
    fitting = _energy_fitting(descriptor)
    arguments = _fused_arguments(
        monkeypatch,
        descriptor,
        fitting,
        graph,
        empty,
        fitting.bias_atom_e[:, 0],
        moments,
    )
    operator = torch.ops.deepmd.dpa4c_canonical_compress_energy_force
    for inputs in (arguments, _to_cpu(arguments)):
        energy, atom_energy, force, virial, atom_virial, force_mag, mask = operator(
            *inputs
        )
        assert torch.equal(energy, energy.new_zeros(2, 1))
        assert torch.equal(virial, virial.new_zeros(2, 3, 3))
        assert energy.dtype == virial.dtype == torch.float64
        assert atom_energy.shape == (0, 1)
        assert force.shape == (0, 3)
        assert atom_virial.shape == (0, 3, 3)
        assert force_mag.shape == ((0, 3) if spin else (0,))
        assert mask.shape == (0,)


@pytest.mark.parametrize(("frames", "spin"), [(2, False), (1, True), (2, True)])
def test_out_of_range_forces_mark_their_frame(
    frames: int, spin: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A contribution at or above 2^30 eV/Å must mark only its own frame.

    Bisection on the CPU reference finds the scale where the largest
    destination row or source edge reaches this bound. The final node totals
    have a separate 2^31 range, so the linearity check respects both limits.

    For spin, divide the moments by 2^10 and multiply the conditioning gate
    by 2^10. The conditioned moments and coordinate forces stay unchanged,
    but magnetic cotangents grow by 2^10 and reach the limit first.
    """
    from deepmd.execution.kernels.dpa4c import (
        canonical,
    )

    descriptor, fitting, graph, atype, moments = _force_case(frames, spin)
    operator = torch.ops.deepmd.dpa4c_canonical_compress_energy_force
    arguments = _fused_arguments(
        monkeypatch,
        descriptor,
        fitting,
        graph,
        atype,
        fitting.bias_atom_e[:, 0],
        moments,
    )
    reference = _to_cpu(arguments)
    names = [argument.name for argument in operator.default._schema.arguments]
    head_slot = names.index("w_head")

    def evaluate(values: list[Any], scale: float) -> tuple[torch.Tensor, ...]:
        scaled = list(values)
        scaled[head_slot] = values[head_slot] * scale
        return operator(*scaled)

    def threshold_of(values: list[Any]) -> float:
        """Return the weight scale that brings the largest contribution to 2^30."""

        def marked_at(limit: float) -> bool:
            with monkeypatch.context() as patch:
                patch.setattr(canonical, "_FORCE_FIXED_LIMIT", limit)
                energy, *_ = evaluate(values, 1.0)
            return bool(torch.isnan(energy).any())

        # The largest contribution of the unscaled weight lies between a limit
        # that marks a frame and one that marks none; the bisection of their
        # exponents narrows the bracket below a relative 1e-7.
        low, high = -40.0, 30.0
        assert marked_at(2.0**low)
        assert not marked_at(2.0**high)
        for _ in range(30):
            middle = 0.5 * (low + high)
            if marked_at(2.0**middle):
                low = middle
            else:
                high = middle
        return 2.0 ** (30.0 - high)

    # === The largest contribution of the unscaled weight ===
    threshold = threshold_of(reference)
    if spin:
        # === The magnetic contributions reach the limit first ===
        spin_slot, type_slot = names.index("spin"), names.index("spin_type")

        def rescaled(values: list[Any]) -> list[Any]:
            values = list(values)
            values[spin_slot] = values[spin_slot] * 2.0**-10
            values[type_slot] = values[type_slot].clone()
            values[type_slot][:, 0] *= 2.0**10
            return values

        arguments, reference = rescaled(arguments), rescaled(reference)
        unscaled_threshold, threshold = threshold, threshold_of(reference)
        assert threshold < unscaled_threshold / 16

    for inputs in (reference, arguments):
        # Within the range, the forces scale with the weight.
        _, _, force, *_ = evaluate(inputs, 1.0)
        largest_total = force.abs().max().item()
        scale = min(threshold, 2.0**31 / largest_total) * (1.0 - 1e-3)
        energy, _, scaled, *_ = evaluate(inputs, scale)
        assert torch.isfinite(energy).all()
        torch.testing.assert_close(
            scaled, force * scale, rtol=1e-5, atol=1e-5 * scale * largest_total
        )

        # Below the limit, no frame is marked.
        energy, *_ = evaluate(inputs, threshold * (1.0 - 1e-3))
        assert torch.isfinite(energy).all()

    # Above the limit, the CPU reference identifies the affected frames.
    scale = threshold * (1.0 + 1e-3)
    expected = evaluate(reference, scale)
    broken = torch.isnan(expected[0]).flatten()
    assert broken.any()
    _assert_broken_frames(expected, broken, graph.n_node, spin)
    _assert_broken_frames(evaluate(arguments, scale), broken, graph.n_node, spin)
