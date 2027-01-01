# SPDX-License-Identifier: LGPL-3.0-or-later
"""Prepared CPU table identity, view layout and state replacement."""

from typing import (
    Any,
)

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.compression.tables import (
    build_compression_artifacts,
    contact_edges_input,
)
from deepmd.execution.kernels.device.nv.readout.dpa4c import (
    dpa4c_graph_compress,
)
from deepmd.execution.kernels.dpa4c.reference import (
    from_graph,
)
from tests.python.execution.kernels.dpa4c.fixtures.graphs import (
    _build_graph,
)
from tests.python.execution.kernels.dpa4c.fixtures.observations import (
    _CPU,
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


@pytest.mark.native_cpu_ci
@_CPU
def test_leading_table_views_keep_their_interval_count() -> None:
    """A short leading view must not supply the prepared table for a full one."""
    descriptor = _build_descriptor(16, radial_modes=2, rcut=6.0, device="cpu")
    graph, atype = _build_graph(descriptor, canonical=True)
    # The last knot at 1250 times 0.0048 Å rounds just below the cutoff.
    artifacts = build_compression_artifacts(descriptor, stride=0.0048)
    arguments = _arguments(descriptor, graph, atype, artifacts)
    slots = _graph_slots()
    slot = slots["table"]
    table = arguments[slot]
    short_arguments = list(arguments)
    short_arguments[slot] = table[:1]
    short_arguments[slots["table_max"]] = arguments[slots["table_stride"]]
    short_arguments[slots["rcut"]] = arguments[slots["table_stride"]]
    assert short_arguments[slot].data_ptr() == table.data_ptr()
    # Populate the cache using only the first interval. The subsequent call
    # needs later intervals from the same storage and the same data address.
    torch.ops.deepmd.dpa4c_graph_compress(
        torch.zeros_like(graph.edge_vec), *short_arguments
    )
    output, state = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)

    reference_edge = graph.edge_vec.detach().clone().requires_grad_(True)
    reference = from_graph(reference_edge, *arguments).descriptor()
    torch.testing.assert_close(output, reference, atol=3.0e-5, rtol=3.0e-5)
    cotangent = _cotangent(output)
    (reference_gradient,) = torch.autograd.grad(
        (reference * cotangent).sum(), reference_edge
    )
    gradient = _descriptor_backward(cotangent, state, graph.edge_vec, *arguments)[0]
    torch.testing.assert_close(gradient, reference_gradient, atol=8.0e-6, rtol=1.0e-4)


def _check_cached_table_views(graph: Any, arguments: tuple) -> None:
    """Compare shared-storage views with freshly prepared native tables."""
    output, state = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)
    repeated = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)
    torch.testing.assert_close(repeated, (output, state), atol=0, rtol=0)
    slots = _graph_slots()
    copied = {slots[key] for key in ("table", "pair_film", "pair_mixing")}
    fresh = tuple(
        argument.clone() if index in copied else argument
        for index, argument in enumerate(arguments)
    )
    reference, reference_state = torch.ops.deepmd.dpa4c_graph_compress(
        graph.edge_vec, *fresh
    )
    torch.testing.assert_close(output, reference, atol=0, rtol=0)
    torch.testing.assert_close(state, reference_state, atol=0, rtol=0)
    cotangent = _cotangent(output)
    gradient = _descriptor_backward(cotangent, state, graph.edge_vec, *arguments)[0]
    reference_gradient = _descriptor_backward(
        cotangent, reference_state, graph.edge_vec, *fresh
    )[0]
    torch.testing.assert_close(gradient, reference_gradient, atol=0, rtol=0)


@pytest.mark.native_cpu_ci
@_CPU
@pytest.mark.parametrize("radial_modes", [0, 2])
def test_leading_pair_table_views_keep_their_type_count(radial_modes: int) -> None:
    """The full type table needs pair rows absent from a shorter leading view."""
    descriptor = _build_descriptor(16, radial_modes=radial_modes, device="cpu")
    graph, atype = _build_graph(descriptor, canonical=True)
    arguments = _arguments(descriptor, graph, atype)
    short = list(arguments)
    # The smaller configuration has one real type and one padding type.
    # Its warm-up graph contains only the real type, so every read is valid.
    slots = _graph_slots()
    short[slots["atype"]] = torch.zeros_like(atype)
    for name, rows in (
        ("pair_film", 4),
        ("pair_mixing", 4),
        ("type_embedding", 2),
        ("contact_edges", 2),
    ):
        index = slots[name]
        short[index] = arguments[index][:rows]
    for name in ("table", "pair_film", "pair_mixing"):
        index = slots[name]
        assert short[index].is_contiguous()
        assert short[index].data_ptr() == arguments[index].data_ptr()
    torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *short)

    _check_cached_table_views(graph, arguments)


@pytest.mark.native_cpu_ci
@_CPU
@pytest.mark.parametrize(
    ("channels", "radial_modes"), [(8, 4), (16, 2)], ids=["channels", "modes"]
)
def test_reshaped_table_views_keep_their_layout(
    channels: int, radial_modes: int
) -> None:
    """Identical storage addresses do not imply identical coefficient packing."""
    descriptor = _build_descriptor(16, radial_modes=4, device="cpu")
    graph, atype = _build_graph(descriptor, canonical=True)
    arguments = _arguments(descriptor, graph, atype)
    smaller = list(
        _arguments(
            _build_descriptor(channels, radial_modes=radial_modes, device="cpu"),
            graph,
            atype,
        )
    )
    slots = _graph_slots()
    for name in ("table", "pair_film", "pair_mixing"):
        index = slots[name]
        original = arguments[index]
        target = smaller[index]
        smaller[index] = original.flatten()[: target.numel()].view(target.shape)
        assert smaller[index].is_contiguous()
        assert smaller[index].data_ptr() == original.data_ptr()
    slot = slots["table"]
    assert smaller[slot].shape[0] == arguments[slot].shape[0]
    # Warm the larger layout first: even a stale cache leaves sufficient
    # buffer space for the smaller call, but its coefficient packing is wrong.
    torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)

    _check_cached_table_views(graph, tuple(smaller))


@pytest.mark.native_cpu_ci
@_CPU
def test_prepared_tables_release_source_storage() -> None:
    """The process cache must not keep discarded compression snapshots alive."""
    from torch.multiprocessing.reductions import (
        StorageWeakRef,
    )

    descriptor = _build_descriptor(16, radial_modes=2, device="cpu")
    graph, atype = _build_graph(descriptor, canonical=True)
    arguments = _arguments(descriptor, graph, atype)
    slots = _graph_slots()
    storage = [
        StorageWeakRef(arguments[slots[name]].untyped_storage())
        for name in ("table", "pair_film", "pair_mixing")
    ]
    torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)
    del arguments
    assert all(ref.expired() for ref in storage)


@pytest.mark.native_cpu_ci
@_CPU
@pytest.mark.parametrize("rewrite", ["rebound", "in_place", "rewrapped"])
@pytest.mark.parametrize("table", ["pair_film", "pair_mixing"])
def test_new_pair_tables_reach_the_kernel(table: str, rewrite: str) -> None:
    """Rebinding, mutation and a fresh wrapper over rewritten storage invalidate packing."""
    descriptor = _build_descriptor(16, radial_modes=2, device="cpu")
    graph, atype = _build_graph(descriptor, canonical=False)
    arguments = list(_arguments(descriptor, graph, atype))
    first, _ = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)
    slot = _graph_slots()[table]
    contents = 1.5 * arguments[slot] + 0.2
    if rewrite == "rebound":
        arguments[slot] = contents
    else:
        arguments[slot].copy_(contents)
        if rewrite == "rewrapped":
            arguments[slot] = torch.from_dlpack(arguments[slot])
    second, _ = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *arguments)

    _check_cached_table_views(graph, tuple(arguments))
    assert (second - first).abs().max() > 1.0e-3


@pytest.mark.native_cpu_ci
@_CPU
@pytest.mark.parametrize(
    ("table", "load", "inference"),
    [
        ("data", "copy", False),
        ("data", "assign_alias", True),
        ("pair_film", "copy", True),
        ("pair_film", "assign_alias", True),
        ("pair_mixing", "assign", True),
        ("pair_mixing", "assign_alias", False),
    ],
)
def test_loaded_compression_tables_replace_prepared_tables(
    table: str, load: str, inference: bool
) -> None:
    """An aliased load must invalidate each prepared table independently.

    Copy and rebinding also cover ordinary and inference tensors, respectively.
    """
    descriptor = _build_descriptor(16, radial_modes=2, device="cpu")
    artifacts = build_compression_artifacts(descriptor, stride=0.01)
    graph, atype = _build_graph(descriptor, canonical=True)
    with torch.inference_mode(inference):
        # Cloning here also covers inference tensors, which have no version
        # counters for a native cache to consult.
        descriptor._set_compression(
            {name: value.clone() for name, value in artifacts.items()}
        )
        assert descriptor.compress_data.is_inference() == inference

        before, _ = torch.ops.deepmd.dpa4c_graph_compress(
            graph.edge_vec, *_arguments(descriptor, graph, atype)
        )
        state = descriptor.state_dict()
        if load != "assign_alias":
            state = {name: value.clone() for name, value in state.items()}
        # The alias case retains the state dict's original shared storage,
        # including when assign=True restores those very tensors.
        state[f"compress_{table}"].mul_(1.5).add_(0.2)
        descriptor.load_state_dict(state, assign=load != "copy")
        current = _arguments(descriptor, graph, atype)
        after, _ = torch.ops.deepmd.dpa4c_graph_compress(graph.edge_vec, *current)
        _check_cached_table_views(graph, current)
        assert (after - before).abs().max() > 1.0e-3


@pytest.mark.native_cpu_ci
@_CPU
@pytest.mark.parametrize(("assign", "partial"), [(False, True), (True, False)])
def test_loaded_compression_metadata_reaches_the_kernel(
    assign: bool, partial: bool
) -> None:
    """A same-shaped replacement table must use its own radial stride."""
    descriptor = _build_descriptor(16, radial_modes=2, device="cpu", **_CLAMP)
    replacement = _build_descriptor(16, radial_modes=2, device="cpu", **_CLAMP)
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


@pytest.mark.cpu_ci
def test_loaded_contact_edges_reach_the_compressed_kernel() -> None:
    """A state load moves the frozen copy of the contact edges with the clamp."""
    descriptor = _build_descriptor(16, radial_modes=2, device="cpu", **_CLAMP)
    replacement = _build_descriptor(16, radial_modes=2, device="cpu", **_CLAMP)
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


@pytest.mark.cpu_ci
@pytest.mark.parametrize("assign", [False, True])
def test_compression_state_can_load_after_inference_mode(assign: bool) -> None:
    """An inference-mode load must not prevent a later ordinary state load."""
    descriptor = _build_descriptor(16, radial_modes=2, device="cpu")
    descriptor.enable_compression(0.5, table_stride_1=0.01)
    # Load through a parent to exercise the descriptor's state-key prefix.
    parent = torch.nn.ModuleList([descriptor])
    # Keep the input ordinary to isolate whether rebinding under the caller's
    # inference mode creates buffers that the next ordinary load cannot update.
    # Loading inference tensors themselves is covered by the cache tests above.
    state = {name: value.clone() for name, value in parent.state_dict().items()}
    with torch.inference_mode():
        parent.load_state_dict(state, assign=assign)
    replacement = {name: value.clone() for name, value in state.items()}
    key = "0.compress_data"
    replacement[key].view(-1)[0] += 1.0
    assert not torch.equal(parent.state_dict()[key], replacement[key])
    parent.load_state_dict(replacement)
    torch.testing.assert_close(dict(parent.state_dict()), replacement, atol=0, rtol=0)
