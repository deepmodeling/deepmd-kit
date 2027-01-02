# SPDX-License-Identifier: LGPL-3.0-or-later
import dataclasses
from typing import (
    Any,
)

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.dpmodel.neighbor.local.dense import (
    graph_from_dense_quartet,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)
from deepmd.tensors import (
    segments,
)
from tests.python.models.descriptors.dpa4c.features.descriptor_inputs import (
    CONFIG,
    active_descriptor,
    dense_inputs,
    evaluate,
    tensor_cluster,
)


@pytest.mark.cpu_ci
def test_requires_full_neighborhood() -> None:
    """Full neighborhoods require the graph lower regardless of selection metadata."""
    descriptor = DescrptDPA4C(
        rcut=4.0, ntypes=2, channels=8, lmax=2, n_radial=4, seed=1
    )
    assert descriptor.requires_full_neighbors()
    with pytest.raises(NotImplementedError, match="full neighbor list"):
        descriptor.select_ranked_neighbors()
    assert descriptor.uses_full_neighbors()


@pytest.mark.cpu_ci
def test_single_reduction_dense_graph_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    descriptor = DescrptDPA4C(**CONFIG)
    calls = 0
    segment_sum = segments.segment_sum

    def count_segment_sum(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return segment_sum(*args, **kwargs)

    monkeypatch.setattr(segments, "segment_sum", count_segment_sum)
    dense = evaluate(descriptor)
    assert calls == 1
    coord, atype = tensor_cluster()
    graph = build_neighbor_graph(coord, atype, None, descriptor.get_rcut())
    atype_local = atype.reshape(-1)
    calls = 0
    features = descriptor.call_graph(graph, atype_local)
    graph_output, rotation = features.invariant, features.rot_mat
    assert calls == 1
    assert rotation is None
    torch.testing.assert_close(
        graph_output.reshape(dense.shape),
        dense,
        atol=1e-12,
        rtol=1e-12,
    )


def test_complete_source_neighborhoods_do_not_require_ownership() -> None:
    descriptor = active_descriptor(n_blocks=2).eval()
    coord, atype, mapping, nlist = dense_inputs(descriptor, *tensor_cluster())
    graph, local_types = graph_from_dense_quartet(coord, atype, nlist, mapping)
    reference = descriptor.call_graph(graph, local_types).invariant
    subset = dataclasses.replace(graph, n_local=graph.n_node - 1)
    actual = descriptor.call_graph(subset, local_types).invariant
    # CUDA node reductions may accumulate the same edges in another order.
    torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-12)

    # Only the graph interface can exchange features across ranks.
    with pytest.raises(NotImplementedError, match="call_graph"):
        descriptor(coord, atype, nlist, mapping=mapping, comm_dict={})
