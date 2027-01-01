# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compact topology, fused energy, force reduction and frame ownership."""

import dataclasses
import math
from typing import (
    Any,
)

import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.descriptor.dpa4c.compression.tables import (
    build_compression_artifacts,
)
from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.execution.binding.vacuum import (
    fused_atom_bias,
)
from deepmd.execution.exchange.local import (
    BorderPlan,
)
from deepmd.execution.geometry.compact import (
    canonical_graph_from_pairs,
)
from deepmd.execution.kernels.dpa4c.readout import (
    dpa4c_canonical_compress_energy_force,
)
from deepmd.execution.kernels.dpa4c.selection import (
    resolve_fused_energy_force,
)
from deepmd.execution.kernels.matching.registration import (
    operator_available,
)
from deepmd.execution.kernels.readout.fitting import (
    fitting_operator_arguments,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
    is_nvidia,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.model_inputs.dpa4c import (
    _compressed_config,
    activate_blocks,
)
from tests.python.execution.graph_inputs.dpa4c import (
    compact_sample,
)
from tests.python.execution.graph_inputs.periodic import (
    compact_graph,
    periodic_images,
)
from tests.python.execution.kernels.dpa4c.fixtures.compact_reference import (
    _check_canonical_against_reference,
    _energy_derivatives,
    _to_cpu,
)
from tests.python.execution.kernels.dpa4c.fixtures.graphs import (  # noqa: F401
    _build_graph,
    _canonical_cluster,
    _device_filling_nodes,
    release_graph_template,
)
from tests.python.execution.kernels.dpa4c.fixtures.observations import (
    _CPU_MARKS,
    _GPU,
    _assert_close_at_scale,
)
from tests.python.execution.kernels.dpa4c.fixtures.operands import (
    _CLAMP,
    _WIDE_TYPE_MAP,
    _arguments,
    _build_descriptor,
    _cotangent,
    _descriptor_backward,
    _energy_fitting,
    _fused_arguments,
    _graph_slots,
    _moments,
    _restrict_scalar_rank,
)

_CANONICAL = pytest.mark.skipif(
    not is_nvidia(backend_device_type())
    or not operator_available("dpa4c_canonical_compress_energy_force"),
    reason="Requires the CUDA canonical DPA4C operator",
)
_CANONICAL_MARKS = (pytest.mark.cuda_ci, _CANONICAL)


pytestmark = pytest.mark.usefixtures("kernel_device")


@pytest.mark.cuda_ci
@_CANONICAL
@pytest.mark.parametrize("channels", [8, 64])
def test_source_csr_placeholders(
    monkeypatch: pytest.MonkeyPatch, channels: int
) -> None:
    """Two-entry source CSR placeholders suppress only the per-atom virial."""
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    model = build(_compressed_config(channels)).to(default_device()).eval()
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    sample, compact = compact_sample(model)
    atomic = model.atomic_model
    fitting = fitting_operator_arguments(atomic.fitting_net, gated=False, prepack=True)
    bias = fused_atom_bias(atomic, atomic)
    complete = dpa4c_canonical_compress_energy_force(
        atomic.descriptor, fitting, compact, sample.atype, bias
    )
    short = compact.without_source_csr()
    assert short.source_row_ptr.numel() == short.source_order.numel() == 2
    declined = dpa4c_canonical_compress_energy_force(
        atomic.descriptor, fitting, short, sample.atype, bias
    )
    assert complete[4].any()
    assert not declined[4].any()
    for index, value in enumerate(complete):
        if index != 4:
            assert torch.equal(declined[index], value)
    with pytest.raises(ValueError, match="n_blocks > 1"):
        dpa4c_canonical_compress_energy_force(
            atomic.descriptor,
            fitting,
            compact,
            sample.atype,
            bias,
            border=BorderPlan.single_domain(default_device()),
        )


@pytest.mark.cuda_ci
@_CANONICAL
def test_multiblock_reads_border_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """The communicator and both halo tensors must reach the fused operator."""
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    config = _compressed_config(32)
    config["descriptor"]["n_blocks"] = 2
    model = build(config).to(default_device()).eval()
    atomic = model.atomic_model
    activate_blocks(atomic.descriptor)
    atomic.descriptor.enable_compression(min_nbor_dist=0.5)
    fitting = fitting_operator_arguments(atomic.fitting_net, gated=False, prepack=True)
    points = torch.tensor([[0.0, 0.1, 0.1], [4.0, 0.2, 0.2]], device=default_device())
    images, owner, plan = periodic_images(points, 5.0, 3.0)
    graph = compact_graph(images, 2, 3.0)
    bias = fused_atom_bias(atomic, atomic)

    def evaluate(border: BorderPlan) -> tuple[torch.Tensor, ...]:
        return dpa4c_canonical_compress_energy_force(
            atomic.descriptor, fitting, graph, owner, bias, border=border
        )

    expected = evaluate(plan)
    assert plan.send_nodes.numel() == 2
    padded = torch.cat((plan.send_nodes, plan.send_nodes.flip(0)))
    torch.testing.assert_close(
        evaluate(dataclasses.replace(plan, send_nodes=padded)), expected
    )
    changed = evaluate(dataclasses.replace(plan, send_nodes=plan.send_nodes.flip(0)))
    assert not torch.equal(changed[0], expected[0])
    for field in ("send_nodes", "swaps", "communicator"):
        with pytest.raises(
            RuntimeError, match="send list, the swaps and the communicator"
        ):
            evaluate(dataclasses.replace(plan, **{field: None}))


def _compact_arguments(arguments: tuple, index_dtype: torch.dtype) -> tuple:
    """Remove generic ordering and masking fields for destination-sorted edges."""
    slots = _graph_slots()
    return (
        arguments[slots["edge_index"]][0].to(index_dtype),
        arguments[slots["destination_row_ptr"]],
        arguments[slots["atype"]],
        *arguments[slots["table"] : slots["canonical"]],
        *arguments[slots["lmax"] :],
    )


@pytest.mark.parametrize(
    ("channels", "lmax", "index_dtype", "clamped", "spin_mode"),
    [
        (8, 2, torch.int64, False, None),
        (64, 2, torch.uint32, True, None),
        (64, 2, torch.int64, True, "exchange"),
        (64, 2, torch.uint32, False, "orbit"),
        (128, 3, torch.uint32, False, None),
        (128, 3, torch.int64, False, "exchange"),
    ],
)
@pytest.mark.cuda_ci
@_GPU
def test_compact_canonical_parity(
    channels: int,
    lmax: int,
    index_dtype: torch.dtype,
    clamped: bool,
    spin_mode: str | None,
) -> None:
    descriptor = _build_descriptor(
        channels, lmax, spin_mode=spin_mode, **(_CLAMP if clamped else {})
    )
    graph, atype = _build_graph(descriptor, canonical=True)
    spin = _moments(len(atype), atype.device, seed=13) if spin_mode else None
    arguments = _arguments(descriptor, graph, atype, spin=spin)
    generic_output, generic_state = torch.ops.deepmd.dpa4c_graph_compress(
        graph.edge_vec,
        *arguments,
    )
    canonical_arguments = _compact_arguments(arguments, index_dtype)
    compact_output, compact_state = torch.ops.deepmd.dpa4c_canonical_compress(
        graph.edge_vec,
        *canonical_arguments,
    )
    torch.testing.assert_close(compact_output, generic_output)
    torch.testing.assert_close(compact_state, generic_state)

    cotangent = _cotangent(generic_output)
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


@pytest.mark.parametrize(("channels", "lmax"), [(8, 2), (128, 3)])
@pytest.mark.cuda_ci
@_GPU
def test_compact_inplace_backward_reuses_state(channels: int, lmax: int) -> None:
    descriptor = _build_descriptor(channels, lmax)
    graph, atype = _build_graph(descriptor, canonical=True, node_count=23)
    arguments = _arguments(descriptor, graph, atype)
    canonical_arguments = _compact_arguments(arguments, torch.uint32)
    output, state = torch.ops.deepmd.dpa4c_canonical_compress(
        graph.edge_vec,
        *canonical_arguments,
    )
    cotangent = _cotangent(output)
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
    ("channels", "lmax", "fitting_width", "fitting_depth"),
    [(8, 2, 32, 1), (8, 2, 64, 2), (128, 3, 256, 3)],
)
@pytest.mark.cuda_ci
@_GPU
def test_fused_energy_force_parity(
    channels: int,
    lmax: int,
    fitting_width: int,
    fitting_depth: int,
) -> None:
    descriptor = _build_descriptor(channels, lmax)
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
    operator = resolve_fused_energy_force(descriptor, fitting, graph)
    assert operator is not None
    fused = operator(
        graph, atype, ownership, fitting.bias_atom_e[:, 0], atype.shape[0], True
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
@pytest.mark.cuda_ci
@_GPU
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
@pytest.mark.cuda_ci
@_GPU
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
@pytest.mark.cuda_ci
@_GPU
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
@pytest.mark.cuda_ci
@_GPU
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


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=_CPU_MARKS),
        pytest.param("cuda", marks=_CANONICAL_MARKS),
    ],
)
def test_canonical_frame_capacity(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only rows inside the frame blocks can supply types and magnetic moments."""
    descriptor = _build_descriptor(32, spin_mode="orbit", device=device)
    descriptor._set_compression(build_compression_artifacts(descriptor))
    fitting = _energy_fitting(descriptor)
    neighbors, graph, types = _canonical_cluster(
        descriptor, node_count=5, side=1.5, halo=1, types=(0,)
    )
    spin = _moments(len(types), types.device, seed=13)
    bias = fitting.bias_atom_e[:, 0]
    reference = dpa4c_canonical_compress_energy_force(
        descriptor, fitting, graph, types, bias, spin
    )
    # The last real row is a magnetic halo atom with no energy of its own.
    assert not reference[1][-1].count_nonzero()
    assert reference[5][-1].count_nonzero()
    padded = dataclasses.replace(
        graph,
        destination_row_ptr=torch.cat(
            [graph.destination_row_ptr, graph.destination_row_ptr[-1:]]
        ),
        source_row_ptr=torch.cat([graph.source_row_ptr, graph.source_row_ptr[-1:]]),
    )
    padded_types = torch.cat([types, types.new_tensor([17])])
    padded_spin = torch.cat([spin, spin.new_full((1, 3), torch.nan)])

    def evaluate() -> tuple[torch.Tensor, ...]:
        arguments = _fused_arguments(
            monkeypatch,
            descriptor,
            fitting,
            padded,
            padded_types.int().repeat_interleave(2)[::2],
            bias,
            padded_spin,
        )
        operator = torch.ops.deepmd.dpa4c_canonical_compress_energy_force
        values = operator(*arguments)
        if device == "cuda":
            expected = operator(*_to_cpu(arguments))
            for actual, ref in zip(values, expected, strict=True):
                _assert_close_at_scale(actual.cpu(), ref, atol=2e-5, rtol=2e-5)
        return values

    results = evaluate()
    for actual, expected in zip(results, reference, strict=True):
        torch.testing.assert_close(actual[: len(expected)], expected)
        assert not actual[len(expected) :].count_nonzero()

    source, destination = neighbors.edge_index
    halo = len(types) - 1
    owners = destination[neighbors.edge_mask & (source == halo) & (destination < halo)]
    assert owners.numel()
    padded_types[halo] = 1
    changed = evaluate()
    assert not changed[1][halo:].count_nonzero()
    assert not torch.allclose(changed[1][owners], results[1][owners])


def _force_case(
    frames: int, spin: bool, nodes: int = 40
) -> tuple[DescrptDPA4C, Any, Any, torch.Tensor, torch.Tensor | None]:
    """Return a compressed model and input frames for the fixed-point force checks."""
    descriptor = _build_descriptor(64, spin_mode="orbit" if spin else None)
    descriptor._set_compression(build_compression_artifacts(descriptor))
    _, graph, atype = _canonical_cluster(
        descriptor, node_count=nodes, side=1.5 if nodes == 2 else 5.0, frames=frames
    )
    moments = None
    if spin:
        moments = _moments(len(atype), atype.device, seed=13)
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
@pytest.mark.cuda_ci
@_GPU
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


@pytest.mark.cuda_ci
@_GPU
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
@pytest.mark.cuda_ci
@_GPU
def test_an_empty_graph_has_no_energy(
    spin: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A graph without nodes has zero frame totals and empty node outputs.

    The canonical graph of an empty system keeps its two storage slots, which
    name a node that does not exist. The operator and its CPU reference
    return a zero energy and virial for every frame and node outputs of the
    declared layout without reading those slots.
    """
    from deepmd.execution.geometry.compact import (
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

    from deepmd.execution.kernels.dpa4c.tables import (
        compressed_operator_arguments,
    )

    tensors = (
        graph.edge_vec.T.contiguous().T,
        graph.source,
        graph.destination_row_ptr,
        empty,
        *compressed_operator_arguments(descriptor, moments),
        int(descriptor.lmax),
        *descriptor._compression_scalars,
    )
    for args in (tensors, _to_cpu(tensors)):
        values, state = torch.ops.deepmd.dpa4c_canonical_compress(*args)
        assert values.shape == (0, descriptor.get_dim_out())
        for backward in (
            torch.ops.deepmd.dpa4c_canonical_compress_backward,
            torch.ops.deepmd.dpa4c_canonical_compress_backward_inplace,
        ):
            edge, onsite, neighbor = backward(values, state, *args)
            assert edge.is_contiguous()
            assert onsite.shape == ((0, 3) if spin else (0,))
            assert neighbor.shape == ((2, 3) if spin else (0,))
            torch.testing.assert_close(edge, torch.zeros_like(args[0]))
            assert not torch.count_nonzero(neighbor)


@pytest.mark.parametrize(
    ("frames", "spin", "nodes"),
    [(2, False, 2), (2, False, 40), (1, True, 40), (2, True, 40)],
)
@pytest.mark.cuda_ci
@_GPU
def test_out_of_range_forces_mark_their_frame(
    frames: int, spin: bool, nodes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A single contribution or a source sum can overflow in just one frame.

    Reducing moments by 2^10 and multiplying the conditioning gate by 2^10
    leaves coordinate forces unchanged but amplifies the magnetic gradients.
    For these geometries the magnetic source sum reaches its limit before
    any individual contribution. The on-site term partially cancels it.
    """
    from deepmd.execution.kernels.dpa4c import (
        compact_ops,
    )

    descriptor, fitting, graph, atype, moments = _force_case(frames, spin, nodes)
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

    if spin:
        spin_slot, type_slot = names.index("spin"), names.index("spin_type")
        for values in (arguments, reference):
            values[spin_slot] = values[spin_slot] * 2.0**-10
            values[type_slot] = values[type_slot].clone()
            values[type_slot][:, 0] *= 2.0**10

    # Find the first overflow using the independent CPU accumulation.
    low, high = 1.0, 2.0**60
    baseline = evaluate(reference, low)
    assert torch.isfinite(baseline[0]).all()
    assert torch.isnan(evaluate(reference, high)[0]).any()
    for _ in range(20):
        middle = math.sqrt(low * high)
        if torch.isnan(evaluate(reference, middle)[0]).any():
            high = middle
        else:
            low = middle

    indices = (2, 5) if spin else (2,)
    for sign in (1, -1):
        safe = sign * low * (1.0 - 1e-3)
        for inputs in (reference, arguments):
            scaled = evaluate(inputs, safe)
            assert torch.isfinite(scaled[0]).all()
            for index in indices:
                _assert_close_at_scale(
                    scaled[index].cpu(), baseline[index] * safe, atol=1e-5, rtol=1e-5
                )

        scale = sign * high * (1.0 + 1e-3)
        expected = evaluate(reference, scale)
        broken = expected[0].isnan().flatten()
        assert broken.sum() == 1
        # In a dimer each node has only one incoming and one outgoing edge.
        # In the dense clusters a sum overflows before any single term.
        with monkeypatch.context() as patch:
            patch.setattr(compact_ops, "_FORCE_FIXED_TOTAL_LIMIT", math.inf)
            unchecked = evaluate(reference, scale)
        if nodes == 2:
            assert torch.equal(unchecked[0].isnan(), expected[0].isnan())
        else:
            assert torch.isfinite(unchecked[0]).all()
            if spin:
                # The on-site term brings the final magnetic force back in range.
                assert unchecked[2].abs().max() < 2.0**31
                assert unchecked[5].abs().max() < 2.0**31
            else:
                assert unchecked[2].abs().max() > 2.0**31

        actual = evaluate(arguments, scale)
        for result in (expected, actual):
            _assert_broken_frames(result, broken, graph.n_node, spin)
        assert torch.equal(actual[1].cpu().isnan(), expected[1].isnan())
        if frames > 1:
            normal = torch.repeat_interleave(~broken, graph.n_node.cpu())
            for index in indices:
                _assert_close_at_scale(
                    actual[index].cpu()[normal],
                    expected[index][normal],
                    atol=2e-5,
                    rtol=2e-5,
                )


@pytest.mark.parametrize(
    ("device", "physical_edges", "blocks"),
    [
        pytest.param("cpu", 2, 2, marks=_CPU_MARKS),
        pytest.param("cuda", 0, 1, marks=_CANONICAL_MARKS),
        pytest.param("cuda", 1, 1, marks=_CANONICAL_MARKS),
        pytest.param("cuda", 2, 1, marks=_CANONICAL_MARKS),
        pytest.param("cuda", 2, 2, marks=_CANONICAL_MARKS),
    ],
)
def test_single_node_self_images(device: str, physical_edges: int, blocks: int) -> None:
    """Two slots can hold a source permutation or two unused zeros.

    Image edges carry stress even when their gradients exceed the fixed-point
    force range. Translating the only node leaves both images unchanged.
    """
    descriptor = _build_descriptor(32, n_blocks=blocks, device=device)
    if descriptor.n_blocks > 1:
        activate_blocks(descriptor, seed=97)
    descriptor._set_compression(build_compression_artifacts(descriptor))
    fitting = _energy_fitting(descriptor)
    if physical_edges == 2:
        with torch.no_grad():
            fitting.nets[0].layers[-1].w.mul_(2.0**46)
    vectors = {
        0: [],
        1: [[1.0, 0.0, 0.0]],
        2: [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
    }[physical_edges]
    center = torch.zeros(physical_edges, dtype=torch.int64, device=device)
    source = torch.zeros(physical_edges, dtype=torch.int64, device=device)
    vec = torch.tensor(vectors, dtype=torch.float32, device=device).reshape(
        physical_edges, 3
    )
    atype = torch.zeros(1, dtype=torch.int64, device=device)

    results = []
    for with_source_csr in (True, False):
        graph = canonical_graph_from_pairs(
            center,
            source,
            vec,
            torch.ones(1, dtype=torch.int64, device=device),
            1,
            with_source_csr=with_source_csr,
        )
        energy, _, force, virial, atomic, _, _ = dpa4c_canonical_compress_energy_force(
            descriptor, fitting, graph, atype, fitting.bias_atom_e[:, 0]
        )
        assert torch.isfinite(energy).all()
        assert torch.count_nonzero(force) == 0
        if with_source_csr:
            torch.testing.assert_close(atomic.double(), virial, atol=1e-6, rtol=1e-5)
            if physical_edges:
                assert torch.count_nonzero(virial) > 0
        else:
            assert torch.count_nonzero(atomic) == 0
        results.append((energy, force, virial))

    if physical_edges == 2:
        # The two unit bonds are parallel to the strain axis.
        assert abs(virial[0, 0, 0]) > 2.0**31
        step = 1.0 / 128
        energies = []
        for strain in (-step, step):
            strained = dataclasses.replace(
                graph, edge_vec=graph.edge_vec * (1 + strain)
            )
            energies.append(
                dpa4c_canonical_compress_energy_force(
                    descriptor, fitting, strained, atype, fitting.bias_atom_e[:, 0]
                )[0]
            )
        derivative = (energies[0] - energies[1]) / (2 * step)
        torch.testing.assert_close(
            virial[0, 0, 0], derivative.squeeze(), rtol=0.01, atol=0.0
        )

    full, lean = results
    for actual, expected in zip(lean, full, strict=True):
        torch.testing.assert_close(actual, expected)


@pytest.mark.cuda_ci
@_CANONICAL
@pytest.mark.parametrize(
    ("frames", "channels", "lmax", "radial_modes"),
    [(1, 8, 2, 0), (2, 64, 3, 4), (2, 128, 3, 4)],
)
def test_gpu_multinode_request_sequence(
    frames: int,
    channels: int,
    lmax: int,
    radial_modes: int,
) -> None:
    """Restoring source CSR preserves frame results and restores per-atom virials."""
    descriptor = _build_descriptor(channels, lmax=lmax, radial_modes=radial_modes)
    descriptor._set_compression(build_compression_artifacts(descriptor))
    fitting = _energy_fitting(descriptor)

    position = torch.tensor(
        [[0.0, 0.0, 0.0], [1.1, 0.2, 0.0], [0.1, 1.2, 0.3], [8.0, 8.0, 8.0]],
        dtype=torch.float32,
        device="cuda",
    )
    center_one = torch.tensor([1, 0, 2, 1, 0, 2], device="cuda")
    source_one = torch.tensor([0, 2, 1, 2, 1, 0], device="cuda")
    center = torch.cat([center_one + 4 * frame for frame in range(frames)])
    source = torch.cat([source_one + 4 * frame for frame in range(frames)])
    edge_vec = torch.cat(
        [
            (position[source_one] - position[center_one]) * (1.0 + 0.1 * frame)
            for frame in range(frames)
        ]
    )
    n_node = torch.full((frames,), 4, dtype=torch.int64, device="cuda")
    atype = torch.tensor([0, 1, 0, 1], device="cuda").repeat(frames)
    full = canonical_graph_from_pairs(center, source, edge_vec, n_node, 4 * frames)
    lean = canonical_graph_from_pairs(
        center, source, edge_vec, n_node, 4 * frames, with_source_csr=False
    )

    assert full.source_row_ptr.numel() == 4 * frames + 1
    assert full.source_order.numel() == 6 * frames
    assert lean.source_row_ptr.numel() == lean.source_order.numel() == 2

    results = []
    with torch.no_grad():
        for graph in (full, lean, full):
            outputs = dpa4c_canonical_compress_energy_force(
                descriptor, fitting, graph, atype, fitting.bias_atom_e[:, 0]
            )
            results.append(tuple(value.clone() for value in outputs))

    assert torch.count_nonzero(results[0][3]) > 0
    if frames > 1:
        assert not torch.equal(results[0][0][0], results[0][0][1])
    torch.testing.assert_close(
        results[0][4].double().reshape(frames, 4, 3, 3).sum(1),
        results[0][3],
        atol=1e-6,
        rtol=1e-5,
    )
    assert torch.count_nonzero(results[1][4]) == 0
    for index in (0, 1, 2, 3, 6):
        assert torch.isfinite(results[0][index]).all()
        assert torch.equal(results[0][index], results[1][index])
        assert torch.equal(results[0][index], results[2][index])
    assert torch.isfinite(results[0][4]).all()
    assert torch.equal(results[0][4], results[2][4])
