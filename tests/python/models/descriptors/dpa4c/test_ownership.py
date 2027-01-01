# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full neighborhoods, source ownership and shared parameter identity."""

import dataclasses
from typing import (
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c import (
    DescrptDPA4C,
)
from deepmd.dpmodel.neighbor import graph as neighbor_graph
from deepmd.dpmodel.neighbor.graph import (
    graph_from_dense_quartet,
)

from .support import (
    ATYPE,
    CONFIG,
    COORD,
    dense_inputs,
    evaluate,
)
from .tensors import (
    tensor_cluster,
    tensor_descriptor,
)

SHARED_CONFIG = {
    **CONFIG,
    "type_map": ["O", "H"],
    "basis_type": "bessel",
    "radial_modes": 1,
    "trainable": True,
    "seed": 0,
}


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
    segment_sum = neighbor_graph.segment_sum

    def count_segment_sum(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return segment_sum(*args, **kwargs)

    monkeypatch.setattr(neighbor_graph, "segment_sum", count_segment_sum)
    dense = evaluate(descriptor)
    assert calls == 1
    graph = neighbor_graph.build_neighbor_graph(
        COORD, ATYPE, None, descriptor.get_rcut()
    )
    atype_local = ATYPE.reshape(-1)
    calls = 0
    features = descriptor.call_graph(graph, atype_local)
    graph_output, rotation = features.invariant, features.rot_mat
    assert calls == 1
    assert rotation is None
    np.testing.assert_allclose(
        graph_output.reshape(dense.shape),
        dense,
        atol=1e-12,
        rtol=1e-12,
    )


def test_complete_source_neighborhoods_do_not_require_ownership() -> None:
    descriptor = tensor_descriptor(n_blocks=2).eval()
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


@pytest.mark.cpu_ci
@pytest.mark.parametrize(
    "divergence",
    [
        {"rcut": 4.0},
        {"ntypes": 3, "type_map": ["O", "H", "C"]},
        {"channels": 16},
        {"lmax": 3},
        {"basis_type": "gaussian"},
        {"n_radial": 8},
        {"radial_modes": 2},
        {"trainable": False},
        {"type_map": ["H", "O"]},
        {"precision": "float32"},
    ],
)
def test_sharing_rejects_incompatible_structures(
    divergence: dict[str, Any],
) -> None:
    """Check each field that determines the interpretation of shared weights."""
    base = DescrptDPA4C(**SHARED_CONFIG)
    replica = DescrptDPA4C(**{**SHARED_CONFIG, "seed": 1, **divergence})
    with pytest.raises(ValueError, match="DPA4C sharing requires matching") as error:
        replica.share_params(base, 0)
    assert all(key in str(error.value) for key in divergence)


@pytest.mark.cpu_ci
def test_shared_replica_retains_the_task_prior() -> None:
    prior = np.array([[1.0], [-1.0], [0.0]])
    base = DescrptDPA4C(**SHARED_CONFIG, periodic_prior=prior)
    replica = DescrptDPA4C(**{**SHARED_CONFIG, "seed": 1}, periodic_prior=-prior)
    reference = evaluate(DescrptDPA4C(**SHARED_CONFIG, periodic_prior=-prior))
    original = evaluate(base)
    assert not np.allclose(original, reference)
    replica.share_params(base, 0)
    np.testing.assert_array_equal(evaluate(replica), reference)
    replica.change_type_map(["H", "O"])
    np.testing.assert_array_equal(evaluate(replica, COORD, 1 - ATYPE), reference)
    replica.change_type_map(["H"])
    np.testing.assert_array_equal(evaluate(base), original)


def test_sharing_keeps_the_branch_local_exclusion_mask() -> None:
    """Shared weights preserve each task's excluded pairs and measured scales."""
    base = tensor_descriptor()
    replica = tensor_descriptor(exclude_types=[[0, 1]])
    coord, atype = tensor_cluster()
    sample = [{"coord": coord, "atype": atype}]
    base.compute_input_stats(sample)
    replica.compute_input_stats(sample)
    assert not torch.equal(replica.stddev, base.stddev)
    expected = evaluate(replica, coord, atype).detach()
    assert not torch.equal(expected, evaluate(base, coord, atype))
    replica.share_params(base, 0)
    for name, parameter in base.named_parameters():
        assert replica.get_parameter(name) is parameter
    replica.eval()
    assert base.readout.training
    torch.testing.assert_close(evaluate(replica, coord, atype), expected)


def test_shared_spin_reference_counts_real_atoms() -> None:
    """Pool squared moments over unequal samples without counting padding."""
    base = tensor_descriptor(use_spin=[True, False])
    replica = tensor_descriptor(use_spin=[True, False])
    coord, atype = tensor_cluster()
    base.compute_input_stats(
        [{"coord": coord, "atype": atype, "spin": torch.zeros_like(coord)}]
    )
    coord = torch.nn.functional.pad(coord.repeat(3, 1, 1), (0, 0, 1, 0))
    atype = torch.nn.functional.pad(atype.repeat(3, 1), (1, 0), value=-1)
    atype[1] = -1
    spin = torch.zeros_like(coord)
    spin[..., 2] = 3.0 * (atype == 0)
    spin[atype < 0] = 100.0
    replica.compute_input_stats([{"coord": coord, "atype": atype, "spin": spin}])
    torch.testing.assert_close(replica.mean, base.mean)
    torch.testing.assert_close(replica.stddev, base.stddev)
    # Two frames at half the sampling weight contribute the same number
    # of observations as the single frame with zero magnetic moments.
    replica.share_params(base, 0, model_prob=0.5)
    expected = base.mean.new_tensor([(9.0 / 2.0) ** 0.5, 1.0, 1.0])
    for descriptor in (base, replica):
        torch.testing.assert_close(descriptor.spin.spin_reference, expected)
