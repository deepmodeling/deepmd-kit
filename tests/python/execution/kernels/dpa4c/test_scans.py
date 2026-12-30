# SPDX-License-Identifier: LGPL-3.0-or-later
"""CUDA scan scheduling, type slots, row sharing and bond prefetch."""

import dataclasses
import functools
import re
from typing import (
    Any,
)

import pytest
import torch

from deepmd.execution.descriptors.dpa4c import (
    DescrptDPA4C,
)
from deepmd.execution.kernels.dpa4c.graph_compress import (
    _reference_descriptor,
    all_shapes_available,
    build_compression_artifacts,
)
from deepmd.execution.kernels.dpa4c.profile import (
    descriptor_profile,
)

from .canonical import (
    _check_canonical_against_reference,
    _padded_storage,
)
from .support import (
    _CLAMP,
    _GPU,
    _WIDE_TYPE_MAP,
    _arguments,
    _assert_close_at_scale,
    _build_descriptor,
    _build_graph,
    _canonical_cluster,
    _cotangent,
    _device_filling_nodes,
    _energy_fitting,
    _restrict_scalar_rank,
    _run_in_process,
    _spin_free,
)

pytestmark = _GPU


@pytest.mark.parametrize(
    ("channels", "lmax", "radial_modes", "type_count", "clamped", "low_rank", "system"),
    [
        (8, 3, 2, 2, True, False, "canonical"),
        (16, 3, 4, 2, False, False, "permuted"),
        (32, 4, 8, 2, True, False, "permuted"),
        (64, 2, 0, 2, False, True, "unsplit"),
        (64, 2, 0, 5, True, True, "unsplit"),
        (64, 3, 4, 3, True, False, "unsplit"),
        (64, 3, 4, 4, False, True, "coscheduled"),
        (64, 3, 4, 5, True, False, "coscheduled"),
        (64, 3, 4, 9, False, True, "unsplit"),
        (128, 3, 2, 2, False, False, "unsplit"),
        (128, 3, 4, 8, False, True, "coscheduled"),
        (128, 4, 8, 2, False, False, "canonical"),
    ],
)
def test_compressed_scans_match_the_portable_equations(
    channels: int,
    lmax: int,
    radial_modes: int,
    type_count: int,
    clamped: bool,
    low_rank: bool,
    system: str,
) -> None:
    """Compare descriptor values and edge gradients across CUDA scan layouts.

    The cases span narrow and wide profiles with permuted and sorted edge
    storage. Larger sorted graphs use four slots up to four types, eight
    slots up to eight types and pairwise scans for nine types. Without radial
    modes the eight-slot backward scans pairwise. The reference always reads
    the direct radial table, including when the kernel uses a rank-32 basis.
    """
    multiprocessors = torch.cuda.get_device_properties("cuda").multi_processor_count
    node_count = {
        "permuted": 24,
        "canonical": 24,
        "unsplit": 2 * multiprocessors + 17,
        "coscheduled": _device_filling_nodes(),
    }[system]
    descriptor = _build_descriptor(
        channels,
        lmax,
        radial_modes,
        type_map=_WIDE_TYPE_MAP[:type_count],
        **(_CLAMP if clamped else {}),
    )
    if low_rank:
        _restrict_scalar_rank(descriptor, rank=32)
    graph, atype = _build_graph(
        descriptor,
        canonical=system != "permuted",
        node_count=node_count,
        side=5.0 * (node_count / 24) ** (1.0 / 3.0),
        types=range(type_count),
    )
    arguments = _arguments(descriptor, graph, atype)
    assert (arguments[6].numel() > 0) is low_rank

    edge_vec = graph.edge_vec.detach().clone().requires_grad_(True)
    output, _state = torch.ops.deepmd.dpa4c_graph_compress(edge_vec, *arguments)
    reference = descriptor.call_graph(graph, atype).invariant
    _assert_close_at_scale(output, reference, atol=3e-5, rtol=3e-5)

    cotangent = _cotangent(output)
    (gradient,) = torch.autograd.grad((output * cotangent).sum(), edge_vec)
    reference_edge = graph.edge_vec.detach().clone().requires_grad_(True)
    reference_value = _reference_descriptor(reference_edge, *_spin_free(arguments))
    (reference_gradient,) = torch.autograd.grad(
        (reference_value * cotangent).sum(),
        reference_edge,
    )
    # Inside the clamp window the separation has a steep slope, and the float32
    # reference then carries a rounding error of its own that exceeds the plain
    # tolerance.
    atol, rtol = (1e-4, 5e-4) if clamped else (8e-6, 1e-4)
    _assert_close_at_scale(gradient, reference_gradient, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    ("type_count", "clamped", "perturbation"),
    [(3, False, "source"), (6, True, "mode")],
)
def test_wrong_mode_mixing_fails_the_comparisons(
    type_count: int,
    clamped: bool,
    perturbation: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rotating source or mode coefficients must break all three comparisons.

    Test the four- and eight-slot paths even at the wider clamp tolerances.
    """
    descriptor = _build_descriptor(
        64,
        3,
        4,
        type_map=_WIDE_TYPE_MAP[:type_count],
        **(_CLAMP if clamped else {}),
    )
    graph, atype = _build_graph(descriptor, canonical=True, types=range(type_count))
    artifacts = build_compression_artifacts(descriptor)
    arguments = _arguments(descriptor, graph, atype, artifacts)
    mixing = arguments[9]
    pairs = mixing.reshape(type_count + 1, type_count + 1, *mixing.shape[1:])
    wrong = pairs.clone()
    if perturbation == "source":
        wrong[:, :type_count] = pairs[:, :type_count].roll(1, dims=1)
    else:
        wrong = wrong.roll(1, dims=-1)
    wrong = wrong.reshape(mixing.shape).contiguous()
    perturbed = (*arguments[:9], wrong, *arguments[10:])

    edge_vec = graph.edge_vec.detach().clone().requires_grad_(True)
    output, _ = torch.ops.deepmd.dpa4c_graph_compress(edge_vec, *perturbed)
    reference = descriptor.call_graph(graph, atype).invariant
    with pytest.raises(AssertionError):
        _assert_close_at_scale(output, reference, atol=3e-5, rtol=3e-5)
    cotangent = _cotangent(output)
    (gradient,) = torch.autograd.grad((output * cotangent).sum(), edge_vec)
    reference_edge = graph.edge_vec.detach().clone().requires_grad_(True)
    reference_value = _reference_descriptor(reference_edge, *_spin_free(arguments))
    (reference_gradient,) = torch.autograd.grad(
        (reference_value * cotangent).sum(),
        reference_edge,
    )
    with pytest.raises(AssertionError):
        _assert_close_at_scale(gradient, reference_gradient, atol=1e-4, rtol=5e-4)

    check = functools.partial(
        _check_canonical_against_reference,
        descriptor,
        False,
        monkeypatch,
        types=range(type_count),
    )
    descriptor._set_compression(artifacts)
    forces = check()[2]
    descriptor._set_compression({**artifacts, "pair_mixing": wrong})
    wrong_forces = check()[2]
    scale = max(forces.abs().max().item(), 1.0)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(wrong_forces, forces, atol=2e-5 * scale, rtol=2e-5)


@pytest.mark.parametrize(
    ("channels", "lmax", "radial_modes", "low_rank", "system", "types", "bridged"),
    [
        (64, 2, 0, True, "unsplit", (0, 2, 3, 5, 6, 7), True),
        (64, 3, 4, False, "unsplit", (0, 1), False),
        (64, 3, 4, True, "coscheduled", (0, 2, 3, 5, 6, 7), False),
        (128, 3, 4, False, "split", (0, 2, 3, 5, 6, 7), True),
    ],
)
def test_fused_slotted_scans_match_the_reference(
    channels: int,
    lmax: int,
    radial_modes: int,
    low_rank: bool,
    system: str,
    types: tuple[int, ...],
    bridged: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare compact scans of two or six nonconsecutive types with the CPU.

    For a low-rank table the expanded basis changes the reduction order.
    A bitwise difference from the direct table verifies that this path ran.
    """
    multiprocessors = torch.cuda.get_device_properties("cuda").multi_processor_count
    node_count = {
        "split": 40,
        "unsplit": 16 * multiprocessors + 17,
        "coscheduled": _device_filling_nodes(),
    }[system]
    descriptor = _build_descriptor(
        channels,
        lmax,
        radial_modes,
        type_map=_WIDE_TYPE_MAP[:8],
        **(_CLAMP if bridged else {}),
    )
    if low_rank:
        _restrict_scalar_rank(descriptor, rank=32)
    artifacts = build_compression_artifacts(descriptor)
    assert (artifacts["basis_table"].numel() > 0) is low_rank
    descriptor._set_compression(artifacts)
    _check_canonical_against_reference(
        descriptor,
        bridged,
        monkeypatch,
        node_count=node_count,
        side=5.0 * (node_count / 40) ** (1.0 / 3.0),
        types=types,
        compare_direct=low_rank,
    )


@pytest.mark.parametrize(
    ("channels", "lmax", "modes", "rank", "spin", "system", "slot_types"),
    [
        (64, 2, 0, 0, False, "split", 2),
        (64, 2, 0, 32, False, "split", 6),
        (64, 3, 4, 0, False, "unsplit", 2),
        (128, 3, 4, 32, False, "coscheduled", 2),
        (64, 2, 0, 0, True, "unsplit", 1),
        (64, 3, 4, 0, True, "unsplit", 3),
        (64, 3, 4, 0, True, "coscheduled", 6),
        (128, 3, 4, 0, True, "coscheduled", 1),
    ],
)
def test_slotted_scans_preserve_forces(
    channels: int,
    lmax: int,
    modes: int,
    rank: int,
    spin: bool,
    system: str,
    slot_types: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Isolated atoms change the scan selection without changing any bond.

    A nine-type graph scans pairwise. A smaller set can fold the mode or
    low-rank coefficients into the reduction, which changes the last bits.
    Without either, both launches must agree exactly.
    """
    sms = torch.cuda.get_device_properties("cuda").multi_processor_count
    count = {
        "split": 40,
        "unsplit": 16 * sms + 17,
        "coscheduled": _device_filling_nodes(),
    }[system]
    descriptor = _build_descriptor(
        channels,
        lmax,
        modes,
        type_map=_WIDE_TYPE_MAP,
        spin_mode="orbit" if spin else None,
    )
    if rank:
        _restrict_scalar_rank(descriptor, rank=rank)
    artifacts = build_compression_artifacts(descriptor)
    if not spin:
        assert bool(artifacts["basis_table"].numel()) == bool(rank)
    descriptor._set_compression(artifacts)
    side = 5.0 * (count / 40) ** (1.0 / 3.0)
    types = (0,) if spin else (0, 1)
    if slot_types == 1:
        _check_canonical_against_reference(
            descriptor, False, monkeypatch, node_count=count, side=side, types=types
        )
    _, graph, atype = _canonical_cluster(descriptor, count, side, types=types)
    # The interacting atoms carry type 0 alone or types 0 and 1. Repeating a
    # type on an isolated node preserves the size and launch configuration.
    first = 1 if spin else 2
    all_types = torch.arange(first, len(_WIDE_TYPE_MAP), device=atype.device)
    few_types = all_types % slot_types
    _compare_isolated_types(
        descriptor, graph, atype, few_types, all_types, folded=bool(rank or modes)
    )


def _compare_isolated_types(
    descriptor: DescrptDPA4C,
    graph: Any,
    atype: torch.Tensor,
    isolated: torch.Tensor,
    control: torch.Tensor,
    *,
    folded: bool,
) -> None:
    """Close both CSR views with empty rows and compare the interacting nodes."""
    from deepmd.execution.kernels.dpa4c.canonical import (
        dpa4c_canonical_compress_energy_force,
    )

    extra = isolated.numel()
    nodes = atype.numel()
    extended = dataclasses.replace(
        graph,
        n_node=graph.n_node + extra,
        n_local=graph.n_local + extra,
        destination_row_ptr=torch.cat(
            [graph.destination_row_ptr, graph.destination_row_ptr[-1:].expand(extra)]
        ),
        source_row_ptr=torch.cat(
            [graph.source_row_ptr, graph.source_row_ptr[-1:].expand(extra)]
        ),
    )
    moments = None
    if descriptor.spin is not None:
        moments = torch.randn(
            nodes + extra,
            3,
            dtype=torch.float32,
            device="cuda",
            generator=torch.Generator(device="cuda").manual_seed(13),
        )
    fitting = _energy_fitting(descriptor)

    def run(types: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return dpa4c_canonical_compress_energy_force(
            descriptor,
            fitting,
            extended,
            torch.cat([atype, types]),
            fitting.bias_atom_e[:, 0],
            moments,
        )

    actual, reference = run(isolated), run(control)
    assert not actual[2][nodes:].any()
    assert not reference[2][nodes:].any()
    if extra == 1:
        torch.testing.assert_close(
            actual[1][:nodes], reference[1][:nodes], atol=2e-5, rtol=2e-5
        )
    for index in (2, 5) if moments is not None else (2,):
        left, right = actual[index][:nodes], reference[index][:nodes]
        if index == 5 and extra > 1:
            torch.testing.assert_close(left, right, atol=2e-5, rtol=2e-5)
        elif extra == 1:
            _assert_close_at_scale(right, left, atol=2e-5, rtol=2e-5)
        else:
            _assert_close_at_scale(left, right, atol=2e-5, rtol=2e-5)
        assert torch.equal(left, right) is not folded


#: An edge scan of 32-bit indices in a kernel trace: its direction, its rows
#: per block, its warps per row and its scan follow the index type among its
#: template arguments, the scan as its value in `deepmd_dpa4c::Scan`.
_EDGE_SCAN = re.compile(
    r"(forward|edge_backward)_kernel<[^>]*unsigned int, (\d+), (\d+), "
    r"\(deepmd_dpa4c::Scan\)(\d)>"
)

#: Values of `deepmd_dpa4c::Scan` of the single-type scans, which read the
#: radial or the low-rank table, and of the slotted scans of four and of eight
#: slots.
_SINGLE_TYPE_SCANS = {1, 2}
_SLOTTED_SCANS = {3, 4, 5, 6}


def _edge_scans(trace: Any) -> list[tuple[str, int, int, int, float]]:
    """Return the edge scans of 32-bit indices of a CUDA kernel trace.

    Every entry holds the direction, the rows per block, the warps per row and
    the scan of one kernel (see `_EDGE_SCAN`), and its duration in µs.
    """
    scans = []
    for event in trace.events():
        match = _EDGE_SCAN.search(event.name)
        if match is not None:
            direction, rows, split, scan = match.groups()
            duration = event.time_range.elapsed_us()
            scans.append((direction, int(rows), int(split), int(scan), duration))
    return scans


def _row_split_scans(
    channels: int,
    lmax: int,
    radial_modes: int,
    rank: int,
    spin: bool,
    types: tuple[int, ...],
) -> list[list]:
    """Trace the power-of-two row sharing transitions on the current device."""
    from torch.profiler import (
        ProfilerActivity,
        profile,
    )

    descriptor = _build_descriptor(
        channels,
        lmax,
        radial_modes,
        type_map=_WIDE_TYPE_MAP,
        spin_mode="orbit" if spin else None,
    )
    if rank:
        _restrict_scalar_rank(descriptor, rank=rank)
    artifacts = build_compression_artifacts(descriptor)
    native_basis = spin and descriptor_profile(channels, lmax, has_spin=True).basis
    assert (artifacts["basis_table"].numel() > 0) is bool(rank or native_basis)
    descriptor._set_compression(artifacts)
    # Each doubling halves the eligible warps per row. Scale by SM count
    # to reach the transition region directly and keep every type present.
    sms = torch.cuda.get_device_properties("cuda").multi_processor_count
    start = max(len(types), sms // 2)
    layouts = []
    for shift in range(8):
        node_count = start << shift
        with (
            pytest.MonkeyPatch.context() as patch,
            profile(activities=[ProfilerActivity.CUDA]) as trace,
        ):
            _check_canonical_against_reference(
                descriptor,
                False,
                patch,
                node_count=node_count,
                side=5.0 * (node_count / 40) ** (1.0 / 3.0),
                types=types,
            )
        scans = sorted(
            {
                (direction, scan, split)
                for direction, _, split, scan, _ in _edge_scans(trace)
            }
        )
        assert scans, f"the trace of {node_count} atoms records no edge scan"
        layouts.append([node_count, scans])
        if all(split == 1 for _, _, split in scans):
            return layouts
    raise AssertionError(f"an edge scan still shares its rows at {node_count} atoms")


_FEW = (0, 1)
_SIX = (0, 2, 3, 5, 6, 8)
_NINE = tuple(range(9))


def _row_split_profiles() -> dict[str, list[list]]:
    """Collect all row transitions in one isolated CUDA profiler process."""
    return {
        "four slots": _row_split_scans(64, 2, 0, 32, False, _FEW),
        "eight slots": _row_split_scans(128, 3, 4, 32, False, _SIX),
        "spin": _row_split_scans(64, 3, 4, 0, True, _SIX),
        "pairwise": _row_split_scans(64, 3, 4, 32, False, _NINE),
    }


def test_rows_shared_among_warps_match_the_reference() -> None:
    """Check every power-of-two split in forward and backward scans."""
    for profile, layouts in _run_in_process(_row_split_profiles).items():
        splits: dict[tuple[str, int], list[int]] = {}
        for _, scans in layouts:
            for direction, scan, split in scans:
                splits.setdefault((direction, scan), []).append(split)
        directions = {direction for direction, _ in splits}
        assert directions == {"forward", "edge_backward"}, profile
        for kernel, taken in splits.items():
            assert len(taken) == len(layouts), (profile, kernel)
            assert taken[0] > 1, (profile, kernel)
            assert taken == sorted(taken, reverse=True), (profile, kernel)
            expected = {taken[0] >> k for k in range(taken[0].bit_length())}
            assert set(taken) == expected, (profile, kernel)


@pytest.mark.parametrize("spin", [False, True])
def test_bond_prefetch_leaves_every_output_unchanged(spin: bool) -> None:
    """Grow bond storage past L2 without adding edges to either CSR.

    This triggers prefetching in split, independent and co-scheduled scans.
    Both the ordinary and spin operators must preserve every output bit.
    """
    from deepmd.execution.kernels.dpa4c.canonical import (
        dpa4c_canonical_compress_energy_force,
    )

    descriptor = _build_descriptor(
        128, 3, 4, type_map=_WIDE_TYPE_MAP, spin_mode="orbit" if spin else None
    )
    if not spin:
        _restrict_scalar_rank(descriptor, rank=32)
    descriptor._set_compression(build_compression_artifacts(descriptor))
    fitting = _energy_fitting(descriptor)
    properties = torch.cuda.get_device_properties("cuda")
    multiprocessors = properties.multi_processor_count
    # Bytes of the fp32 bond vector of one storage slot.
    slot_bytes = 3 * 4
    prefetch_slots = properties.L2_cache_size // slot_bytes + 1
    for node_count in (40, 16 * multiprocessors + 17, _device_filling_nodes()):
        _, graph, atype = _canonical_cluster(
            descriptor,
            node_count=node_count,
            side=5.0 * (node_count / 40) ** (1.0 / 3.0),
            types=_SIX,
        )
        storage = graph.source.shape[0]
        assert storage < prefetch_slots, node_count
        moments = None
        if spin:
            generator = torch.Generator(device="cuda").manual_seed(13)
            moments = torch.randn(
                atype.shape[0],
                3,
                dtype=torch.float32,
                device="cuda",
                generator=generator,
            )
        outputs = [
            dpa4c_canonical_compress_energy_force(
                descriptor, fitting, edges, atype, fitting.bias_atom_e[:, 0], moments
            )
            for edges in (graph, _padded_storage(graph, prefetch_slots - storage))
        ]
        for index, (compact, padded) in enumerate(zip(*outputs, strict=True)):
            assert torch.equal(compact, padded), (node_count, index)


@pytest.mark.parametrize(
    ("channels", "lmax", "radial_modes", "spin", "folded"),
    [
        (64, 2, 0, False, True),
        (128, 3, 4, False, True),
        (64, 2, 8, False, False),
        (64, 2, 0, True, False),
        (128, 3, 4, True, True),
    ],
)
def test_single_type_systems_take_the_folded_scans(
    channels: int, lmax: int, radial_modes: int, spin: bool, folded: bool
) -> None:
    """One isolated atom switches between a uniform and a mixed system.

    Eight modes exceed the folded scan. A native spin profile folds only
    when its scalar basis is certified.
    """
    descriptor = _build_descriptor(
        channels, lmax, radial_modes, spin_mode="orbit" if spin else None
    )
    artifacts = build_compression_artifacts(descriptor)
    if spin:
        assert bool(artifacts["basis_table"].numel()) == folded
    descriptor._set_compression(artifacts)
    _, graph, atype = _canonical_cluster(descriptor)
    system_type = 0 if spin else 1
    atype = torch.full_like(atype, system_type)
    _compare_isolated_types(
        descriptor,
        graph,
        atype,
        atype[:1],
        1 - atype[:1],
        folded=folded,
    )


def _device_filling_scans(
    single_type: bool, spin: bool
) -> list[tuple[str, int, int, int, float]]:
    """Compare the fused operator with its CPU reference on a device-filling system.

    The system holds two blocks of 24 rows per multiprocessor and 17 atoms
    more, of one type or of two, at a density of 0.08 atoms per cubic Å, which
    puts about 40 atoms within the 5 Å cutoff of an atom inside the cube. Its
    descriptor has 128 channels and degree two, and four radial modes when it
    is spin-free and none when it is spin-conditioned. Returns the edge scans
    that the comparison launched (see `_edge_scans`).
    """
    from torch.profiler import (
        ProfilerActivity,
        profile,
    )

    node_count = _device_filling_nodes()
    descriptor = _build_descriptor(
        128, 2, 0 if spin else 4, rcut=5.0, spin_mode="orbit" if spin else None
    )
    descriptor._set_compression(build_compression_artifacts(descriptor))
    with (
        pytest.MonkeyPatch.context() as patch,
        profile(activities=[ProfilerActivity.CUDA]) as trace,
    ):
        _check_canonical_against_reference(
            descriptor,
            False,
            patch,
            node_count=node_count,
            side=(node_count / 0.08) ** (1.0 / 3.0),
            types=(1,) if single_type else (0, 1),
        )
    return _edge_scans(trace)


@pytest.mark.parametrize(
    ("single_type", "spin"), [(False, False), (True, False), (False, True)]
)
def test_coscheduled_scans_match_the_reference(
    single_type: bool,
    spin: bool,
) -> None:
    """Observe a co-scheduled launch spanning a 4 Å lockstep window.

    In each direction the serving kernel runs longest because the remaining
    kernels retire immediately. Spin without radial modes scans pairwise in
    the single-type kernels. Multi-type spin-free systems use slots.
    """
    if not all_shapes_available():
        pytest.skip(
            "co-scheduled (128, lmax=2) test requires DEEPMD_ENABLE_DPA4_ALL_SHAPES=ON"
        )
    scans = _run_in_process(_device_filling_scans, single_type, spin)
    assert scans
    # Blocks of more than the four independent rows of a slotted or a spin
    # scan are co-scheduled ones.
    slotted = not (single_type or spin)
    serving = _SLOTTED_SCANS if slotted else _SINGLE_TYPE_SCANS
    for direction in ("forward", "edge_backward"):
        _, rows, _, scan, _ = max(
            (entry for entry in scans if entry[0] == direction),
            key=lambda entry: entry[4],
        )
        assert rows > 4, direction
        assert scan in serving, direction
