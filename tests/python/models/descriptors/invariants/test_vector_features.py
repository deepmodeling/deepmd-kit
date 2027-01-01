# SPDX-License-Identifier: LGPL-3.0-or-later
"""Scalar and vector features on the same graph under rigid rotations."""

import dataclasses

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.local.dense import (
    graph_from_dense_quartet,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.python.models.vacuum.inputs import (
    make_model,
)


@pytest.mark.parametrize("kind", ["dpa4", "dpa4c"])
def test_cartesian_node_features(kind: str) -> None:
    """Requesting final vectors preserves scalar features under rigid rotation."""
    descriptor = make_model(kind).descriptor.eval()
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.2, 0.3, -0.6]]],
        dtype=torch.float64,
        device=default_device(),
    )
    atype = torch.tensor([[0, 1]], dtype=torch.int64, device=default_device())
    graph, types = graph_from_dense_quartet(
        coord, atype, atype.new_tensor([[[1], [0]]]), None
    )
    plain = descriptor.call_graph(graph, types)
    assert plain.l1 is None
    features = descriptor.call_graph(graph, types, return_l1=True)
    assert features.rot_mat is None
    assert features.l1.shape == (2, 3, descriptor.get_l1_channels())
    assert torch.linalg.vector_norm(features.l1) > 1e-8
    torch.testing.assert_close(features.invariant, plain.invariant, rtol=0, atol=0)
    rotation, _ = torch.linalg.qr(
        coord.new_tensor(np.random.default_rng(71).normal(size=(3, 3)))
    )
    rotated = descriptor.call_graph(
        dataclasses.replace(graph, edge_vec=graph.edge_vec @ rotation),
        types,
        return_l1=True,
    )
    torch.testing.assert_close(
        rotated.invariant, features.invariant, atol=1e-11, rtol=0
    )
    torch.testing.assert_close(rotated.l1, rotation.T @ features.l1, atol=1e-11, rtol=0)
