# SPDX-License-Identifier: LGPL-3.0-or-later
"""Scalar and vector features on the same graph under rigid rotations."""

import dataclasses

import numpy as np
import pytest

from deepmd.dpmodel.neighbor.graph import (
    graph_from_dense_quartet,
)

from ....cases.models.vacuum import (
    make_model,
)


@pytest.mark.parametrize("kind", ["dpa4", "dpa4c"])
def test_cartesian_node_features(kind: str) -> None:
    """Requesting final vectors preserves scalar features under rigid rotation."""
    descriptor = make_model(kind).descriptor
    coord = np.array([[[0.0, 0.0, 0.0], [1.2, 0.3, -0.6]]])
    atype = np.array([[0, 1]], dtype=np.int64)
    graph, types = graph_from_dense_quartet(coord, atype, np.array([[[1], [0]]]), None)
    plain = descriptor.call_graph(graph, types)
    assert plain.l1 is None
    features = descriptor.call_graph(graph, types, return_l1=True)
    assert features.rot_mat is None
    assert features.l1.shape == (2, 3, descriptor.get_l1_channels())
    assert np.linalg.norm(features.l1) > 1e-8
    np.testing.assert_array_equal(features.invariant, plain.invariant)
    rotation, _ = np.linalg.qr(np.random.default_rng(71).normal(size=(3, 3)))
    rotated = descriptor.call_graph(
        dataclasses.replace(graph, edge_vec=graph.edge_vec @ rotation),
        types,
        return_l1=True,
    )
    np.testing.assert_allclose(
        rotated.invariant, features.invariant, atol=1e-11, rtol=0, equal_nan=False
    )
    np.testing.assert_allclose(
        rotated.l1, rotation.T @ features.l1, atol=1e-11, rtol=0, equal_nan=False
    )
