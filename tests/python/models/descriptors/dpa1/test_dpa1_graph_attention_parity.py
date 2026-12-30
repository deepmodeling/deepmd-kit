# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA1 attention on padded and compact graphs.

A padded graph represents each vacant key explicitly. Smooth attention
retains its weight in the softmax denominator. A compact full-neighborhood
graph contains only the physical neighbors.
"""

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.attention import (
    GatedAttentionLayer,
)
from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.dpmodel.neighbor.graph import (
    from_dense_quartet,
    graph_from_dense_quartet,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
)

GLOBAL_SEED = 20260703


def _make(
    attn_layer: int,
    dotr: bool = False,
    smooth: bool = False,
    normalize: bool = False,
    temperature: float | None = 1.0,
    sel: tuple[int] = (20,),
    precision: str = "float64",
) -> DescrptDPA1:
    return DescrptDPA1(
        rcut=4.0,
        rcut_smth=0.5,
        sel=list(sel),
        ntypes=2,
        neuron=[6, 12],
        axis_neuron=2,
        attn=8,
        attn_layer=attn_layer,
        attn_dotr=dotr,
        attn_mask=False,
        normalize=normalize,
        smooth_type_embedding=smooth,
        temperature=temperature,
        tebd_input_mode="concat",
        type_one_side=True,
        precision=precision,
        seed=GLOBAL_SEED,
    )


class TestGraphAttentionParity:
    def setup_method(self) -> None:
        rng = np.random.default_rng(GLOBAL_SEED)
        self.nloc = 5
        self.coord = rng.normal(size=(1, self.nloc, 3)) * 1.5
        self.atype = np.array([[0, 1, 0, 1, 1]], dtype=np.int64)

    def _quartet(
        self, dd: DescrptDPA1
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return extend_input_and_build_neighbor_list(
            self.coord,
            self.atype,
            dd.get_rcut(),
            dd.get_sel(),
            mixed_types=dd.mixed_types(),
            box=None,
        )

    def _assert_static_features(self, dd: DescrptDPA1) -> None:
        """The static graph and explicit list have identical padded pairs."""
        ext_coord, ext_atype, mapping, nlist = self._quartet(dd)
        dense = dd.call(ext_coord, ext_atype, nlist, mapping)
        graph, atype = graph_from_dense_quartet(ext_coord, ext_atype, nlist, mapping)
        features = dd.call_graph(graph, atype, static_nnei=nlist.shape[2])
        np.testing.assert_allclose(
            features.invariant,
            dense[0].reshape(atype.size, -1),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=False,
        )
        np.testing.assert_allclose(
            features.rot_mat,
            dense[1].reshape(atype.size, -1, 3),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=False,
        )

    @pytest.mark.parametrize(
        "attn_layer,sel,normalize,temperature,dotr,smooth",
        [
            (1, (20,), False, 1.0, False, False),
            (1, (3,), True, 1.0, False, False),
            (2, (3,), False, None, False, False),
            (2, (20,), True, None, False, False),
            (2, (20,), True, None, False, True),
            (2, (20,), True, None, True, False),
            (2, (20,), True, None, True, True),
        ],
    )
    def test_static_graph(
        self,
        attn_layer: int,
        sel: tuple[int],
        normalize: bool,
        temperature: float | None,
        dotr: bool,
        smooth: bool,
    ) -> None:
        dd = _make(attn_layer, dotr, smooth, normalize, temperature, sel)
        assert dd.uses_graph_lower()
        self._assert_static_features(dd)

    def test_isolated_center_and_zero_projection(self) -> None:
        """A zero projection stays finite with one active key or no keys."""
        attention = GatedAttentionLayer(
            nnei=2,
            embed_dim=3,
            hidden_dim=4,
            bias=False,
            smooth=False,
            seed=GLOBAL_SEED,
        )
        mask = np.array([[True, False], [False, False]])
        with np.errstate(invalid="raise", divide="raise"):
            output, weights = attention(np.zeros((2, 2, 3)), mask)
        np.testing.assert_array_equal(output, 0.0)
        np.testing.assert_array_equal(
            weights[:, 0], [[[1, 0], [0, 0]], [[0, 0], [0, 0]]]
        )

    def test_half_precision_padded_directions(self) -> None:
        """The direction of a padding row remains zero in half precision."""
        dd = _make(2, dotr=True, normalize=True, precision="float16")
        coord, atype, mapping, nlist = self._quartet(dd)
        graph, local = graph_from_dense_quartet(coord, atype, nlist, mapping)
        with np.errstate(invalid="raise", divide="raise"):
            dense = dd.call(coord, atype, nlist, mapping)
            features = dd.call_graph(graph, local, static_nnei=nlist.shape[2])
        assert np.isfinite(dense[0]).all()
        assert np.isfinite(features.invariant).all()

    @pytest.mark.parametrize("attn_layer", [1, 2])
    def test_block_compact_graph_no_smooth(self, attn_layer: int) -> None:
        dd = _make(attn_layer, dotr=True, normalize=True)
        blk = dd.se_atten
        ext_coord, ext_atype, mapping, nlist = self._quartet(dd)
        tebd = dd.type_embedding.call()
        nf, nall = ext_atype.shape
        atype_embd_ext = np.reshape(
            np.take(tebd, np.reshape(ext_atype, (-1,)), axis=0),
            (nf, nall, dd.tebd_dim),
        )
        dense_g, *_ = blk.call(
            nlist,
            ext_coord,
            ext_atype,
            atype_embd_ext=atype_embd_ext,
            mapping=None,
            type_embedding=tebd,
        )
        ng = from_dense_quartet(ext_coord, nlist, mapping)  # compact=True
        graph_g, _ = blk.call_graph(
            ng, np.reshape(ext_atype, (-1,)), type_embedding=tebd
        )
        np.testing.assert_allclose(
            graph_g.reshape(dense_g.shape), dense_g, rtol=1e-12, atol=1e-12
        )

    def test_block_compact_graph_smooth_clean_divergence(self) -> None:
        """Compact smooth attention excludes the padding terms in the denominator."""
        dd = _make(1, smooth=True)
        blk = dd.se_atten
        ext_coord, ext_atype, mapping, nlist = self._quartet(dd)
        tebd = dd.type_embedding.call()
        nf, nall = ext_atype.shape
        atype_embd_ext = np.reshape(
            np.take(tebd, np.reshape(ext_atype, (-1,)), axis=0),
            (nf, nall, dd.tebd_dim),
        )
        dense_g, *_ = blk.call(
            nlist,
            ext_coord,
            ext_atype,
            atype_embd_ext=atype_embd_ext,
            mapping=None,
            type_embedding=tebd,
        )
        ng = from_dense_quartet(ext_coord, nlist, mapping)
        graph_g, _ = blk.call_graph(
            ng, np.reshape(ext_atype, (-1,)), type_embedding=tebd
        )
        graph_g = graph_g.reshape(dense_g.shape)
        # close (the artifact is a small denominator perturbation) ...
        np.testing.assert_allclose(graph_g, dense_g, rtol=1e-3, atol=1e-3)
        # ... but NOT bit-equal: the phantom-padding terms are really gone
        assert np.max(np.abs(graph_g - dense_g)) > 1e-9

    def test_torch_block_matches_numpy(self) -> None:
        import torch

        dd = _make(2, dotr=True, smooth=True, normalize=True, temperature=None)
        blk = dd.se_atten
        ext_coord, ext_atype, mapping, nlist = self._quartet(dd)
        tebd = dd.type_embedding.call()
        ng = from_dense_quartet(ext_coord, nlist, mapping, compact=False)
        ref, _ = blk.call_graph(
            ng,
            np.reshape(ext_atype, (-1,)),
            type_embedding=tebd,
            static_nnei=nlist.shape[2],
        )
        ng_t = from_dense_quartet(
            torch.from_numpy(ext_coord),
            torch.from_numpy(nlist),
            torch.from_numpy(mapping),
            compact=False,
        )
        out, _ = blk.call_graph(
            ng_t,
            torch.from_numpy(np.reshape(ext_atype, (-1,))),
            type_embedding=torch.from_numpy(tebd),
            static_nnei=nlist.shape[2],
        )
        np.testing.assert_allclose(out.numpy(), ref, rtol=1e-12, atol=1e-12)

    def test_se_atten_v2_graph_equals_dense(self) -> None:
        """The stripped descriptor preserves smooth attention on a padded graph."""
        from deepmd.dpmodel.descriptor.se_atten_v2 import (
            DescrptSeAttenV2,
        )

        dd = DescrptSeAttenV2(
            rcut=4.0, rcut_smth=0.5, sel=[20], ntypes=2, attn_layer=2, seed=GLOBAL_SEED
        )
        assert dd.uses_graph_lower()
        self._assert_static_features(dd)


class TestBindingSelDivergence:
    """With a binding limit, the full graph attends over additional neighbors."""

    def test_carry_all_attention_differs_at_binding_sel(self) -> None:
        from deepmd.dpmodel.neighbor.graph import (
            build_neighbor_graph,
        )

        rng = np.random.default_rng(GLOBAL_SEED)
        nloc = 6
        coord = rng.random((1, nloc, 3)) * 2.0  # dense blob => binding sel=2
        atype = np.array([[0, 1, 0, 1, 1, 0]], dtype=np.int64)
        dd = _make(2, dotr=True, sel=(2,))
        ext_coord, ext_atype, mapping, nlist = extend_input_and_build_neighbor_list(
            coord, atype, dd.get_rcut(), dd.get_sel(), mixed_types=True, box=None
        )
        assert (nlist >= 0).all(), "fixture must be sel-binding (all slots full)"
        tebd = dd.type_embedding.call()
        atype_embd_ext = np.reshape(
            np.take(tebd, np.reshape(ext_atype, (-1,)), axis=0),
            (1, ext_atype.shape[1], dd.tebd_dim),
        )
        dense_g, *_ = dd.se_atten.call(
            nlist,
            ext_coord,
            ext_atype,
            atype_embd_ext=atype_embd_ext,
            mapping=None,
            type_embedding=tebd,
        )
        graph = build_neighbor_graph(coord, atype, None, dd.get_rcut())
        graph_g, _ = dd.se_atten.call_graph(
            graph, atype.reshape(-1), type_embedding=tebd
        )
        assert np.max(np.abs(graph_g.reshape(dense_g.shape) - dense_g)) > 1e-6, (
            "carry-all attention must diverge from sel-truncated dense"
        )
