# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np

from deepmd.dpmodel.neighbor.env_mat import (
    EnvMat,
)
from deepmd.dpmodel.neighbor.graph import (
    edge_env_mat,
    from_dense_quartet,
)
from deepmd.dpmodel.neighbor.graph.env import (
    slot_env_mat,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    mixed_slots,
    vacant_rows,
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
