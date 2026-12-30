# SPDX-License-Identifier: LGPL-3.0-or-later
"""Native assembly of directed edge gradients into node and frame outputs."""

import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    build_edge_csr,
)
from deepmd.dpmodel.neighbor.graph import edge_force_virial as scatter
from deepmd.execution.kernels.dispatch import (
    backend_device_type,
)
from deepmd.execution.kernels.graph.edge_force_virial import (
    canonical_edge_force_virial,
    edge_force_virial,
    op_available,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)

pytestmark = pytest.mark.skipif(
    not op_available(), reason="Requires native force and virial assembly"
)


def test_masked_ragged_assembly() -> None:
    """Interior masks affect both endpoints and the source magnetic reduction."""
    # Nine virial components per frame exceed the CUDA grid-y limit. In each
    # frame, every node receives a self image and an edge from its predecessor.
    sizes = [1, 4, 2, 7] * 2048
    counts = torch.tensor(sizes, device=DEVICE)
    total = sum(sizes)
    nodes = torch.arange(total, device=DEVICE)
    end = counts.cumsum(0)
    previous = nodes - 1
    previous[end - counts] = end - 1
    source = torch.cat((nodes, previous))
    index = torch.stack((source, nodes.repeat(2)))
    generator = torch.Generator(device=DEVICE).manual_seed(31)
    mask = torch.rand(len(source), generator=generator, device=DEVICE) > 0.2
    gradient, vectors, spin = torch.randn(
        3, len(source), 3, generator=generator, device=DEVICE, dtype=torch.float64
    )
    # Build the topology before masking so invalid edges remain inside CSR rows.
    *_, dst_order, dst_rows, src_order, src_rows = build_edge_csr(
        index, vectors, torch.ones_like(mask), total
    )
    args = (
        gradient,
        vectors,
        index,
        mask,
        dst_order,
        dst_rows,
        src_order,
        src_rows,
        counts,
    )
    force, atomic, frame, magnetic = edge_force_virial(*args, spin, total, True)
    expected = scatter(gradient, vectors, index, mask, counts, node_capacity=total)
    torch.testing.assert_close((force, atomic, frame), expected, atol=1e-12, rtol=1e-12)
    reference = spin.new_zeros(total, 3).index_add(0, source[mask], spin[mask])
    torch.testing.assert_close(magnetic, reference, atol=1e-12, rtol=1e-12)

    plain, absent, virial, no_spin = edge_force_virial(
        *args, spin.new_empty(0), total, False
    )
    assert absent.shape == (0, 3, 3)
    assert no_spin.shape == (0,)
    torch.testing.assert_close((plain, virial), (force, frame), atol=0, rtol=0)


def test_spin_gradient_on_empty_edges() -> None:
    """A rank-two empty cotangent still produces one magnetic force per node."""
    counts = torch.tensor([2], device=DEVICE)
    rows = counts.new_zeros(3)
    order = counts.new_empty(0)
    vectors = torch.empty(0, 3, device=DEVICE, dtype=torch.float64)
    *_, magnetic = edge_force_virial(
        vectors,
        vectors,
        order.view(2, 0),
        order.bool(),
        order,
        rows,
        order,
        rows,
        counts,
        vectors,
        2,
        True,
    )
    torch.testing.assert_close(magnetic, vectors.new_zeros(2, 3))


def test_compact_assembly_ignores_guards() -> None:
    """A compact graph excludes the storage suffix using its row pointers alone."""
    index = torch.tensor([[2, 0, 0, 2, 0, 0, 0], [0, 0, 1, 2, 2, 0, 0]], device=DEVICE)
    counts = torch.tensor([3], device=DEVICE)
    positions = torch.arange(7, device=DEVICE)
    mask = positions < 5
    dst_order, dst_rows, src_order, src_rows = torch.ops.deepmd.build_graph_csr(
        index, 3, 5
    )
    torch.testing.assert_close(dst_order, positions)
    torch.testing.assert_close(dst_rows, counts.new_tensor([0, 2, 3, 5]))
    torch.testing.assert_close(src_rows, counts.new_tensor([0, 3, 3, 5]))
    torch.testing.assert_close(
        index[0, src_order[:5]], counts.new_tensor([0, 0, 0, 2, 2])
    )
    torch.testing.assert_close(src_order[5:], positions[5:])

    generator = torch.Generator(device=DEVICE).manual_seed(7)
    gradient, vectors = torch.randn(
        2, 7, 3, generator=generator, device=DEVICE, dtype=torch.float32
    )
    no_spin = vectors.new_empty(0)
    compact = canonical_edge_force_virial(
        gradient, vectors, dst_rows, src_rows, src_order, counts, no_spin, 3, True
    )
    generic = edge_force_virial(
        gradient,
        vectors,
        index,
        mask,
        dst_order[:0],
        dst_rows,
        src_order,
        src_rows,
        counts,
        no_spin,
        3,
        True,
    )
    expected = scatter(gradient, vectors, index, mask, counts, node_capacity=3)
    for actual in (compact, generic):
        torch.testing.assert_close(actual[:3], expected, atol=1e-5, rtol=1e-5)
        assert actual[3].shape == (0,)


@pytest.mark.skipif(backend_device_type() != "cpu", reason="CPU CSR validation")
def test_build_graph_csr_rejects_unsorted_destinations() -> None:
    """The optimized CSR builder rejects an invalid destination ordering."""
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="destinations must be sorted"):
        torch.ops.deepmd.build_graph_csr(edge_index, 2, 2)
