# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full 5-tuple ABI parity between ``DescrptDPA1._call_graph_adapter``
(``from_dense_quartet -> call_graph``) and the legacy dense descriptor
output, for binding AND non-binding ``sel``.

The public ``dd.call`` does NOT route through the adapter (it is the
cross-backend dense reference; the adapter is bit-exact only in the
trivial-statistics regime these fresh models are in), so the adapter is
exercised directly. The dense reference is reconstructed by calling the
BLOCK directly (``dd.se_atten.call``) and applying the descriptor-level
``concat_output_tebd`` step by hand (mirroring dpa1.py).
"""

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.dpmodel.neighbor.graph import (
    from_dense_quartet,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
)


class TestDpa1DescriptorCallGraph:
    def _make(self, sel: list[int], exclude_types: list | None = None) -> DescrptDPA1:
        return DescrptDPA1(
            rcut=4.0,
            rcut_smth=0.5,
            sel=sel,
            exclude_types=exclude_types or [],
            ntypes=2,
            attn_layer=0,
            axis_neuron=2,
            neuron=[6, 12],
        )

    def setup_method(self) -> None:
        rng = np.random.default_rng(2)
        self.nloc = 4
        self.coord = rng.normal(size=(1, self.nloc, 3)) * 1.5
        self.atype = np.array([[0, 1, 0, 1]], dtype=np.int64)

    def _dense_reference(self, dd, ext_coord, ext_atype, nlist):
        """Reconstruct the original dense descriptor 5-tuple (pre-swap)."""
        tebd = dd.type_embedding.call()
        nf, nall = ext_atype.shape
        atype_embd_ext = np.reshape(
            np.take(tebd, np.reshape(ext_atype, (-1,)), axis=0),
            (nf, nall, dd.tebd_dim),
        )
        grrg, g2, h2, rot_mat, sw = dd.se_atten.call(
            nlist,
            ext_coord,
            ext_atype,
            atype_embd_ext=atype_embd_ext,
            mapping=None,
            type_embedding=tebd,
        )
        nloc = nlist.shape[1]
        # descriptor-level concat_output_tebd (mirror dpa1.py)
        atype_embd = atype_embd_ext[:, :nloc, :]
        if dd.concat_output_tebd:
            grrg = np.concatenate(
                [grrg, np.reshape(atype_embd, (nf, nloc, dd.tebd_dim))], axis=-1
            )
        return grrg, rot_mat, None, None, sw

    @pytest.mark.parametrize(
        "sel,exclude_types", [([30], []), ([1], []), ([30], [(0, 1)])]
    )
    def test_descriptor_graph_equals_dense_full_tuple(
        self, sel: list[int], exclude_types: list
    ) -> None:
        """Check the full tuple for truncated, padded and pair-excluded rows."""
        dd = self._make(sel, exclude_types)
        assert dd.uses_graph_lower()
        (
            ext_coord,
            ext_atype,
            mapping,
            nlist,
        ) = extend_input_and_build_neighbor_list(
            self.coord,
            self.atype,
            dd.get_rcut(),
            dd.get_sel(),
            mixed_types=dd.mixed_types(),
            box=None,
        )
        # dense reference captured via the block
        ref = self._dense_reference(dd, ext_coord, ext_atype, nlist)
        out = dd._call_graph_adapter(ext_coord, ext_atype, nlist, mapping)
        assert len(out) == 5
        # grrg
        np.testing.assert_allclose(out[0], ref[0], rtol=1e-12, atol=1e-12)
        # rot_mat
        np.testing.assert_allclose(out[1], ref[1], rtol=1e-12, atol=1e-12)
        # positions [2], [3] are always None for this descriptor
        assert out[2] is None
        assert out[3] is None
        # sw
        np.testing.assert_allclose(out[4], ref[4], rtol=1e-12, atol=1e-12)

        if exclude_types:
            graph = from_dense_quartet(ext_coord, nlist, mapping, compact=False)
            features = dd.call_graph(
                graph, self.atype.reshape(-1), type_embedding=dd.type_embedding.call()
            )
            assert np.isfinite(features.invariant).all()

    def test_eligible_no_mapping_with_ghosts_falls_back(self) -> None:
        """An eligible (concat) attn_layer=0 descriptor called with mapping=None
        on a PERIODIC system (nall > nloc ghosts) must run the dense body and
        match it (the public ``call`` is unconditionally dense; under the old
        routing gate this pinned the mapping-less fallback, since the graph
        path requires an explicit ghost mapping).
        """
        dd = self._make([30])
        box = np.eye(3, dtype=np.float64)[None] * 6.0
        ext_coord, ext_atype, mapping, nlist = extend_input_and_build_neighbor_list(
            self.coord,
            self.atype,
            dd.get_rcut(),
            dd.get_sel(),
            mixed_types=dd.mixed_types(),
            box=box,
        )
        assert ext_atype.shape[1] > self.nloc  # ghosts present
        ref = self._dense_reference(dd, ext_coord, ext_atype, nlist)
        out = dd.call(ext_coord, ext_atype, nlist, mapping=None)  # must not IndexError
        np.testing.assert_allclose(out[0], ref[0], rtol=1e-12, atol=1e-12)

    def test_call_is_mapping_insensitive_with_nontrivial_stats(self) -> None:
        """``call(..., mapping)`` == ``call(..., None)`` == ``_call_dense`` with
        NONZERO ``davg`` and ghosts present.

        Regression for the removed graph-adapter routing gate: ``mapping`` only
        enables ghost folding on graph routes and must never change the dense
        numerics. Under the old gate, passing ``mapping`` silently switched an
        eligible ``call`` to ``_call_graph_adapter``, whose output differs from
        the dense reference whenever ``davg != 0`` (the dense phantom
        padding-slot ``-davg/dstd`` leak the graph path deliberately omits) --
        so the same physical system gave different descriptors depending on
        whether the caller supplied ``mapping``. Nonzero stats are injected
        precisely because the fresh-model default (``davg == 0``) is the one
        regime where the two routes coincide and the bug is invisible.
        """
        rng = np.random.default_rng(7)
        dd = self._make([30])
        nnei = sum(dd.get_sel())
        dd.se_atten.mean = rng.normal(size=(2, nnei, 4))
        dd.se_atten.stddev = 0.1 + np.abs(rng.normal(size=(2, nnei, 4)))
        box = np.eye(3, dtype=np.float64)[None] * 6.0
        ext_coord, ext_atype, mapping, nlist = extend_input_and_build_neighbor_list(
            self.coord,
            self.atype,
            dd.get_rcut(),
            dd.get_sel(),
            mixed_types=dd.mixed_types(),
            box=box,
        )
        assert ext_atype.shape[1] > self.nloc  # ghosts present
        with_mapping = dd.call(ext_coord, ext_atype, nlist, mapping=mapping)
        without_mapping = dd.call(ext_coord, ext_atype, nlist, mapping=None)
        dense = dd._call_dense(ext_coord, ext_atype, nlist)
        np.testing.assert_allclose(
            with_mapping[0], without_mapping[0], rtol=0.0, atol=0.0
        )
        np.testing.assert_allclose(with_mapping[0], dense[0], rtol=0.0, atol=0.0)

    def test_single_rank_extension_keeps_type_invariant(self) -> None:
        """The ghost-free graph types a neighbor as ``atype[mapping[neighbor]]``
        (its local owner). This is correct because a real single-rank extension
        is type-consistent: ``extend_coord_with_ghosts`` tiles the local atype, so
        ``atype_ext[k] == atype[mapping[k]]`` for every extended atom -- a ghost is
        a periodic image of its owner and shares its type. This test pins that
        invariant (an inconsistent ``mapping`` like the universal fixture's old
        buggy permutation is NOT a valid single-rank extension) and confirms the
        graph adapter matches dense on the resulting quartet.
        """
        dd = self._make([30])
        box = np.eye(3, dtype=np.float64)[None] * 6.0
        ext_coord, ext_atype, mapping, nlist = extend_input_and_build_neighbor_list(
            self.coord,
            self.atype,
            dd.get_rcut(),
            dd.get_sel(),
            mixed_types=dd.mixed_types(),
            box=box,
        )
        assert ext_atype.shape[1] > self.nloc  # ghosts present
        # the single-rank type invariant the ghost-free graph relies on
        nf, nall = ext_atype.shape
        for f in range(nf):
            np.testing.assert_array_equal(
                ext_atype[f], ext_atype[f][mapping[f]]
            )  # atype_ext[k] == atype[mapping[k]]
        ref = self._dense_reference(dd, ext_coord, ext_atype, nlist)
        out = dd._call_graph_adapter(ext_coord, ext_atype, nlist, mapping)
        np.testing.assert_allclose(out[0], ref[0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out[1], ref[1], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out[4], ref[4], rtol=1e-12, atol=1e-12)

    def test_call_graph_returns_flat_node_axis(self) -> None:
        """call_graph output lives on the flat (N,) node axis, not (nf, nloc)."""
        dd = self._make([30])
        ext_coord, ext_atype, mapping, nlist = extend_input_and_build_neighbor_list(
            self.coord,
            self.atype,
            dd.get_rcut(),
            dd.get_sel(),
            mixed_types=dd.mixed_types(),
            box=None,
        )
        graph = from_dense_quartet(ext_coord, nlist, mapping, compact=True)
        atype_local = self.atype.reshape(-1)
        features = dd.call_graph(
            graph, atype_local, type_embedding=dd.type_embedding.call()
        )
        grrg, rot_mat = features.invariant, features.rot_mat
        n = atype_local.shape[0]
        assert grrg.shape[0] == n and grrg.ndim == 2
        assert rot_mat.shape[0] == n and rot_mat.ndim == 3


class TestDpa1StripRouting:
    """Strip is now graph-eligible: ``uses_graph_lower()`` admits it, ``call``
    routes through the graph adapter, and the adapter (``static_nnei``) is
    bit-exact with the legacy ``_call_dense`` for EVERY strip config -- including
    ``smooth_type_embedding=True`` at ``attn_layer>0`` (the adapter reproduces
    the dense phantom-neighbor terms, unlike the direct carry-all ``call_graph``).
    """

    def setup_method(self) -> None:
        rng = np.random.default_rng(7)
        self.nloc = 4
        self.coord = rng.normal(size=(1, self.nloc, 3)) * 1.5
        self.atype = np.array([[0, 1, 0, 1]], dtype=np.int64)

    def _make(self, type_one_side: bool, smooth: bool, attn_layer: int) -> DescrptDPA1:
        return DescrptDPA1(
            rcut=4.0,
            rcut_smth=0.5,
            sel=[20],  # non-binding
            ntypes=2,
            attn_layer=attn_layer,
            axis_neuron=2,
            neuron=[6, 12],
            tebd_input_mode="strip",
            type_one_side=type_one_side,
            smooth_type_embedding=smooth,
            resnet_dt=False,
        )

    def test_uses_graph_lower_strip_gate(self) -> None:
        """The gate admits non-compressed strip (and exclude_types, now
        graph-native via the pair-exclude seam); only compression forces dense.
        """
        dd = self._make(type_one_side=False, smooth=True, attn_layer=2)
        assert dd.uses_graph_lower() is True  # strip is now graph-eligible
        # negative contract: compression keeps the descriptor on the dense path
        dd.compress = True
        assert dd.uses_graph_lower() is False
        dd.compress = False
        # exclude_types is now graph-native (owned by the pair-exclude seam), so
        # strip + exclude_types stays graph-eligible.
        dd_excl = DescrptDPA1(
            rcut=4.0,
            rcut_smth=0.5,
            sel=[20],
            ntypes=2,
            attn_layer=2,
            tebd_input_mode="strip",
            exclude_types=[(0, 1)],
            resnet_dt=False,
        )
        assert dd_excl.uses_graph_lower() is True

    @pytest.mark.parametrize(
        "type_one_side,smooth,attn_layer",
        [
            (False, True, 0),
            (True, False, 0),
            (False, False, 2),
            (True, True, 2),
            (False, True, 2),
        ],
    )
    def test_call_strip_graph_equals_dense(
        self, type_one_side, smooth, attn_layer
    ) -> None:
        """The strip graph adapter is bit-exact with ``_call_dense`` for a
        fresh model (trivial statistics -- the adapter's bit-exact regime;
        the public ``call`` itself is always dense).
        """
        dd = self._make(type_one_side, smooth, attn_layer)
        assert dd.uses_graph_lower() is True  # strip is graph-eligible
        (
            ext_coord,
            ext_atype,
            mapping,
            nlist,
        ) = extend_input_and_build_neighbor_list(
            self.coord,
            self.atype,
            dd.get_rcut(),
            dd.get_sel(),
            mixed_types=dd.mixed_types(),
            box=None,
        )
        adapter = dd._call_graph_adapter(ext_coord, ext_atype, nlist, mapping)
        dense = dd._call_dense(ext_coord, ext_atype, nlist)
        assert len(adapter) == len(dense)
        for r, d in zip(adapter, dense, strict=True):
            if r is None:
                assert d is None
                continue
            assert not np.any(np.isnan(r))
            np.testing.assert_allclose(r, d, rtol=1e-12, atol=1e-12)
