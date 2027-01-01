# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA1 attention on padded and compact graphs.

A padded graph represents each vacant key explicitly. Smooth attention
retains its weight in the softmax denominator. A compact full-neighborhood
graph contains only the physical neighbors.
"""

import dataclasses

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.attention import (
    GatedAttentionLayer,
)
from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    NeighborSelection,
    build_neighbor_graph,
    from_dense_quartet,
    graph_from_dense_quartet,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    mixed_slots,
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


def _explicit_block(
    descriptor: DescrptDPA1,
    coord: np.ndarray,
    atype: np.ndarray,
    nlist: np.ndarray,
) -> np.ndarray:
    table = descriptor.type_embedding.call()
    values = descriptor.se_atten.call(
        nlist,
        coord,
        atype,
        atype_embd_ext=table[atype],
        mapping=None,
        type_embedding=table,
    )[0]
    return values.reshape(atype.size, -1)


def _ranked_from_quartet(
    ext_coord: np.ndarray,
    ext_atype: np.ndarray,
    nlist: np.ndarray,
    mapping: np.ndarray | None,
) -> tuple[NeighborGraph, np.ndarray]:
    graph, atype = graph_from_dense_quartet(ext_coord, ext_atype, nlist, mapping)
    nf, nloc, nnei = nlist.shape
    centers = ext_coord.reshape(nf, -1, 3)[:, :nloc, :].reshape(nf * nloc, 3)
    ranked = dataclasses.replace(
        graph,
        selection=NeighborSelection(nnei, centers, None, preserve_holes=True),
        destination_sorted=True,
    )
    return ranked, atype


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

    def _assert_ranked_features(self, dd: DescrptDPA1) -> None:
        """The ranked graph and explicit list have identical occupied and vacant slots."""
        ext_coord, ext_atype, mapping, nlist = self._quartet(dd)
        dense = dd.call(ext_coord, ext_atype, nlist, mapping)
        graph, atype = _ranked_from_quartet(ext_coord, ext_atype, nlist, mapping)
        features = dd.call_graph(graph, atype)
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
    def test_ranked_graph(
        self,
        attn_layer: int,
        sel: tuple[int],
        normalize: bool,
        temperature: float | None,
        dotr: bool,
        smooth: bool,
    ) -> None:
        dd = _make(attn_layer, dotr, smooth, normalize, temperature, sel)
        assert dd.uses_full_neighbors()
        self._assert_ranked_features(dd)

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
        graph, local = _ranked_from_quartet(coord, atype, nlist, mapping)
        with np.errstate(invalid="raise", divide="raise"):
            dense = dd.call(coord, atype, nlist, mapping)
            features = dd.call_graph(graph, local)
        assert np.isfinite(dense[0]).all()
        assert np.isfinite(features.invariant).all()

    @pytest.mark.parametrize("attn_layer", [1, 2])
    def test_block_compact_graph_no_smooth(self, attn_layer: int) -> None:
        dd = _make(attn_layer, dotr=True, normalize=True)
        blk = dd.se_atten
        ext_coord, ext_atype, mapping, nlist = self._quartet(dd)
        tebd = dd.type_embedding.call()
        dense_g = _explicit_block(dd, ext_coord, ext_atype, nlist)
        ng = from_dense_quartet(ext_coord, nlist, mapping)  # compact=True
        graph_g, _ = blk.call_graph(
            ng, np.reshape(ext_atype, (-1,)), type_embedding=tebd
        )
        np.testing.assert_allclose(
            graph_g.reshape(dense_g.shape), dense_g, rtol=1e-12, atol=1e-12
        )

    def test_smooth_attention_counts_only_explicit_padding(self) -> None:
        """One physical key contributes in both cases. Only the padded list has empty keys."""
        coord = np.array([[[0.0, 0.0, 0.0], [1.3, 0.2, -0.1]]])
        atype = np.array([[0, 1]])
        neighbors = np.array([[[1], [0]]])
        compact = _make(1, smooth=True, sel=(1,))
        padded = _make(1, smooth=True, sel=(20,))
        graph = build_neighbor_graph(coord, atype, None, compact.get_rcut())
        expected = _explicit_block(compact, coord, atype, neighbors)
        # The same seed and slot-independent statistics give identical maps.
        # Each moment is divided by nnei before the invariant contraction.
        actual, _ = padded.se_atten.call_graph(
            graph, atype.ravel(), type_embedding=padded.type_embedding.call()
        )
        scale = padded.se_atten.nnei**2
        np.testing.assert_allclose(actual * scale, expected, rtol=1e-12, atol=1e-12)
        slots = np.pad(neighbors, ((0, 0), (0, 0), (0, 19)), constant_values=-1)
        with_padding = _explicit_block(padded, coord, atype, slots)
        ranked, types = _ranked_from_quartet(coord, atype, slots, None)
        fixed, _ = padded.se_atten.call_graph(
            ranked,
            types,
            type_embedding=padded.type_embedding.call(),
            slots=mixed_slots(ranked, types.size),
        )
        np.testing.assert_allclose(fixed, with_padding, rtol=1e-12, atol=1e-12)
        assert np.max(np.abs(actual - with_padding)) > 1e-9

    def test_torch_block_matches_numpy(self) -> None:
        import torch

        from deepmd.execution.descriptors.dpa1 import DescrptDPA1 as TorchDPA1

        dd = _make(2, dotr=True, smooth=True, normalize=True, temperature=None)
        blk = dd.se_atten
        ext_coord, ext_atype, mapping, nlist = self._quartet(dd)
        tebd = dd.type_embedding.call()
        ng, local_types = _ranked_from_quartet(ext_coord, ext_atype, nlist, mapping)
        ref = blk.call_graph(
            ng,
            local_types,
            type_embedding=tebd,
            slots=mixed_slots(ng, local_types.size),
        )
        ng_t = from_dense_quartet(
            torch.from_numpy(ext_coord),
            torch.from_numpy(nlist),
            torch.from_numpy(mapping),
            compact=False,
        )
        nf, nloc, nnei = nlist.shape
        centers_t = torch.from_numpy(
            ext_coord.reshape(nf, -1, 3)[:, :nloc, :].reshape(nf * nloc, 3)
        )
        ng_t = dataclasses.replace(
            ng_t,
            selection=NeighborSelection(nnei, centers_t, None, preserve_holes=True),
            destination_sorted=True,
        )
        tensor_model = TorchDPA1.deserialize(dd.serialize()).cpu()
        types_t = torch.from_numpy(local_types)
        out = tensor_model.se_atten.call_graph(
            ng_t,
            types_t,
            type_embedding=tensor_model.type_embedding(),
            slots=mixed_slots(ng_t, types_t.numel()),
        )
        for actual, expected in zip(out, ref, strict=True):
            torch.testing.assert_close(
                actual, torch.from_numpy(expected), rtol=1e-12, atol=1e-12
            )

    def test_se_atten_v2_graph_equals_dense(self) -> None:
        """The stripped descriptor preserves smooth attention on a ranked graph."""
        from deepmd.dpmodel.descriptor.se_atten_v2 import (
            DescrptSeAttenV2,
        )

        dd = DescrptSeAttenV2(
            rcut=4.0, rcut_smth=0.5, sel=[20], ntypes=2, attn_layer=2, seed=GLOBAL_SEED
        )
        assert dd.uses_full_neighbors()
        self._assert_ranked_features(dd)

    def test_full_attention_uses_neighbors_beyond_sel(self) -> None:
        """Every atom of this cluster has five neighbors, while sel retains two."""
        coord = np.random.default_rng(GLOBAL_SEED).random((1, 6, 3)) * 2.0
        atype = np.array([[0, 1, 0, 1, 1, 0]])
        short = _make(2, dotr=True, sel=(2,))
        full = _make(2, dotr=True, sel=(5,))
        distance = np.linalg.norm(coord[:, :, None] - coord[:, None, :], axis=-1)
        assert np.max(distance) < short.get_rcut()
        neighbors = np.argsort(distance, axis=-1)[:, :, 1:]
        graph = build_neighbor_graph(coord, atype, None, short.get_rcut())
        actual, _ = short.se_atten.call_graph(
            graph, atype.ravel(), type_embedding=short.type_embedding.call()
        )
        expected = _explicit_block(full, coord, atype, neighbors)
        np.testing.assert_allclose(
            actual * short.se_atten.nnei**2,
            expected * full.se_atten.nnei**2,
            rtol=1e-12,
            atol=1e-12,
        )
        truncated = _explicit_block(short, coord, atype, neighbors[:, :, :2])
        assert np.max(np.abs(actual - truncated)) > 1e-6
