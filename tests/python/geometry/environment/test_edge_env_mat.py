# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.environment.matrix import (
    EnvMat,
    edge_env_mat,
    slot_env_mat,
)
from deepmd.dpmodel.neighbor.local.dense import (
    from_dense_quartet,
)
from deepmd.dpmodel.neighbor.local.selection import (
    mixed_slots,
    vacant_rows,
)
from deepmd.execution.geometry.csr import (
    attach_edge_csr,
)
from deepmd.execution.kernels.graph.force_virial import (
    edge_force_virial as native_response,
)
from deepmd.execution.kernels.matching.registration import (
    has_op,
)
from deepmd.execution.response.edges import (
    edge_force_virial,
)
from deepmd.tensors.device import (
    default_device,
)


class TestEdgeEnvMat(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.rcut, self.rcut_smth = 4.0, 0.5
        self.nf, self.nloc, self.nnei = 1, 4, 6
        self.ext_coord = rng.normal(size=(self.nf, self.nloc, 3)) * 1.5
        self.atype = np.array([[0, 1, 0, 1]], dtype=np.int64)
        nlist = -np.ones((self.nf, self.nloc, self.nnei), dtype=np.int64)
        for i in range(self.nloc):
            ns = [j for j in range(self.nloc) if j != i][: self.nnei]
            nlist[0, i, : len(ns)] = ns
        self.nlist = nlist
        self.mapping = np.arange(self.nloc, dtype=np.int64)[None]
        self.nt = 2
        self.davg = rng.normal(size=(self.nt, 4))
        self.dstd = np.abs(rng.normal(size=(self.nt, 4))) + 0.5

    def test_environment_protection_and_padding(self) -> None:
        """Compare occupied slots and switches at each protection offset."""
        shape = (self.nt, self.nnei, 4)
        mean = np.broadcast_to(self.davg[:, None], shape)
        std = np.broadcast_to(self.dstd[:, None], shape)
        graph = from_dense_quartet(self.ext_coord, self.nlist, self.mapping)
        center_type = self.atype.reshape(-1)[graph.edge_index[1]]
        occupied = self.nlist >= 0
        results = []
        for protection in (0.0, 1e-2):
            dense, _, expected_sw = EnvMat(self.rcut, self.rcut_smth, protection)(
                self.ext_coord, self.atype, self.nlist, mean, std
            )
            rows, switch = edge_env_mat(
                graph.edge_vec,
                center_type,
                self.davg,
                self.dstd,
                self.rcut,
                self.rcut_smth,
                protection=protection,
                edge_mask=graph.edge_mask,
                return_sw=True,
            )
            results.append(rows[graph.edge_mask])
            np.testing.assert_allclose(
                results[-1], dense[occupied], rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                switch[graph.edge_mask], expected_sw[occupied], rtol=1e-12, atol=1e-12
            )
            np.testing.assert_array_equal(switch[~graph.edge_mask], 0.0)
        assert not np.allclose(*results)
        unmasked = edge_env_mat(
            graph.edge_vec, center_type, self.davg, self.dstd, self.rcut, self.rcut_smth
        )
        np.testing.assert_allclose(
            unmasked[graph.edge_mask], results[0], rtol=1e-12, atol=1e-12
        )

    def test_vacant_slots_ignore_unsafe_coordinates(self) -> None:
        coord = np.array(
            [[[65504, 0, 0], [-65504, 0, 0], [np.nan, 0, 0]]], dtype=np.float16
        )
        with np.errstate(over="raise", invalid="raise"):
            env, diff, sw = EnvMat(4.0, 2.0)(
                coord, np.array([[0, 0, -1]]), np.full((1, 3, 1), -1)
            )
        for result in (env, diff, sw):
            np.testing.assert_array_equal(result, 0)

    def test_slot_statistics_with_holes(self) -> None:
        """Occupied rows and grouped vacancies reproduce dense normalization."""
        self.nlist[:, :, 1] = -1
        mean = np.repeat(self.davg[:, None], self.nnei, axis=1)
        mean[:, 4:] *= 2
        std = np.broadcast_to(self.dstd[:, None], mean.shape)
        dense, _, _ = EnvMat(self.rcut, self.rcut_smth).call(
            self.ext_coord, self.atype, self.nlist, mean, std
        )
        graph = from_dense_quartet(
            self.ext_coord, self.nlist, self.mapping, compact=False
        )
        edges, slot, count = mixed_slots(graph, self.nloc, preserve_holes=True)
        rows = slot_env_mat(
            graph,
            self.atype[0],
            edges,
            slot,
            mean,
            std,
            self.rcut,
            self.rcut_smth,
            0.0,
            precision="float64",
        )
        owner, extra, repeats, first = vacant_rows(
            count, slot, self.atype[0], rows.vacant()
        )
        np.testing.assert_allclose(rows.env, dense[0, rows.dst, slot])
        np.testing.assert_allclose(extra, dense[0, owner, first])
        np.testing.assert_array_equal(first, np.tile([1, 3, 4], self.nloc))
        np.testing.assert_array_equal(repeats, np.tile([1, 1, 2], self.nloc))


@pytest.mark.native_ci
@pytest.mark.skipif(
    not has_op("edge_force_virial", default_device()),
    reason="Requires native CSR reductions",
)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("components", [1, 4], ids=["radial", "angular"])
def test_environment_response(dtype: torch.dtype, components: int) -> None:
    """Trace slot statistics through forces, source virials and weight gradients."""
    # A periodic self image strains with the box but cannot accelerate its
    # owner. Both real neighbors sit beyond a long run of unoccupied slots.
    width = 65536 if components == 1 else 5
    positions = torch.tensor(
        [[[0, 0, 0], [1, 0.5, 1], [0.25, -0.5, 0.125]]],
        dtype=dtype,
        device=default_device(),
        requires_grad=True,
    )
    owners = torch.tensor([[0, 1, 0]], device=default_device())
    slots = owners.new_full((1, 2, width), -1)
    slots[0, 0, 1] = 2
    slots[0, :, -1] = owners.new_tensor([1, 0])
    graph = from_dense_quartet(positions, slots, owners, compact=False)
    graph = attach_edge_csr(graph, slots.shape[0] * slots.shape[1])
    types = owners.new_tensor([1, 0])
    edges, columns, _ = mixed_slots(graph, 2, preserve_holes=True)
    assert columns.tolist() == [1, width - 1, width - 1]
    mean = torch.arange(2 * width * components, device=default_device(), dtype=dtype)
    mean = (mean.reshape(2, width, components) % 17) / 8
    scale = 0.5 + mean
    rows = slot_env_mat(
        graph,
        types,
        edges,
        columns,
        mean,
        scale,
        2.0,
        1.0,
        0.0,
        precision="float64" if dtype == torch.float64 else "float32",
        radial_only=components == 1,
    )
    weights = torch.linspace(
        -0.8, 1.0, 3 * components, device=default_device(), dtype=dtype
    )
    weights = weights.reshape_as(rows.env).requires_grad_()
    (gradient,) = torch.autograd.grad(
        rows.env, graph.edge_vec, weights, create_graph=True
    )

    # Two reciprocal edges have length 1.5 at the switch midpoint. Its
    # exact value and derivative are 1/2 and -15/8. The self image is inside
    # the unsmoothed radius. Only first geometric derivatives enter the loss.
    vectors = positions.new_tensor([[0.25, -0.5, 0.125], [1, 0.5, 1], [-1, -0.5, -1]])
    vectors.requires_grad_()
    length = vectors.norm(dim=1, keepdim=True)
    switch = torch.cat((length.new_ones((1, 1)), 0.5 - 1.875 * (length[1:] - 1.5)))
    raw = torch.cat((1 / length, vectors / length.square()), dim=1)[:, :components]
    offsets = torch.stack((mean[1, 1], mean[1, -1], mean[0, -1]))
    expected = (raw * switch - offsets) / (0.5 + offsets)
    torch.testing.assert_close(rows.env, expected)
    (g,) = torch.autograd.grad(expected, vectors, weights, create_graph=True)
    force = torch.stack((g[1] - g[2], g[2] - g[1]))
    work = -g[:, :, None] * vectors[:, None, :]
    atomic = torch.stack((work[0] + work[2], work[1]))
    reference = force, atomic, atomic.sum(0, keepdim=True)
    args = gradient, graph.edge_vec, graph.edge_index, graph.edge_mask
    native = native_response(
        gradient.detach(),
        graph.edge_vec.detach(),
        graph.edge_index,
        graph.edge_mask,
        graph.destination_order,
        graph.destination_row_ptr,
        graph.source_order,
        graph.source_row_ptr,
        graph.n_node,
        positions.new_empty(0),
        2,
        True,
    )
    actual = edge_force_virial(*args, graph.n_node, node_capacity=2)
    torch.testing.assert_close(native[:3], reference)
    torch.testing.assert_close(actual, reference)
    probes = [
        torch.arange(v.numel(), device=default_device(), dtype=dtype).reshape_as(v)
        for v in reference
    ]
    torch.testing.assert_close(
        torch.autograd.grad(actual, weights, probes),
        torch.autograd.grad(reference, weights, probes),
    )
