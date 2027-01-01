# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA1 attention on padded and compact graphs.

A padded graph represents each vacant key explicitly. Smooth attention
retains its weight in the softmax denominator. A compact full-neighborhood
graph contains only the physical neighbors.
"""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.dpa1.embedding import (
    GatedAttentionLayer,
)
from deepmd.dpmodel.neighbor.local.dense import (
    from_dense_quartet,
)
from deepmd.dpmodel.neighbor.local.selection import (
    mixed_slots,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
    extend_input_and_build_neighbor_list,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.python.models.descriptors.invariants.descriptor_checks import (
    ranked_graph_from_slots,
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
    coord: torch.Tensor,
    atype: torch.Tensor,
    nlist: torch.Tensor,
) -> torch.Tensor:
    table = descriptor.type_embedding()
    values = descriptor.se_atten(
        nlist,
        coord,
        atype,
        atype_embd_ext=table[atype],
        mapping=None,
        type_embedding=table,
    )[0]
    return values.reshape(atype.numel(), -1)


class TestGraphAttentionParity:
    def setup_method(self) -> None:
        rng = np.random.default_rng(GLOBAL_SEED)
        self.nloc = 5
        self.coord = torch.as_tensor(
            rng.normal(size=(1, self.nloc, 3)) * 1.5, device=default_device()
        )
        self.atype = torch.tensor(
            [[0, 1, 0, 1, 1]], dtype=torch.int64, device=default_device()
        )

    def _quartet(
        self, dd: DescrptDPA1
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
        dense = dd(ext_coord, ext_atype, nlist, mapping)
        graph, atype = ranked_graph_from_slots(ext_coord, ext_atype, nlist, mapping)
        features = dd.call_graph(graph, atype)
        torch.testing.assert_close(
            features.invariant,
            dense[0].reshape(atype.numel(), -1),
            rtol=1e-12,
            atol=1e-12,
        )
        torch.testing.assert_close(
            features.rot_mat,
            dense[1].reshape(atype.numel(), -1, 3),
            rtol=1e-12,
            atol=1e-12,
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
        mask = torch.tensor([[True, False], [False, False]], device=default_device())
        output, weights = attention(
            torch.zeros((2, 2, 3), dtype=torch.float64, device=default_device()), mask
        )
        assert not torch.count_nonzero(output)
        torch.testing.assert_close(
            weights[:, 0],
            weights.new_tensor([[[1, 0], [0, 0]], [[0, 0], [0, 0]]]),
            atol=0,
            rtol=0,
        )

    def test_half_precision_padded_directions(self) -> None:
        """The direction of a padding row remains zero in half precision."""
        dd = _make(2, dotr=True, normalize=True, precision="float16")
        coord, atype, mapping, nlist = self._quartet(dd)
        graph, local = ranked_graph_from_slots(coord, atype, nlist, mapping)
        dense = dd(coord, atype, nlist, mapping)
        features = dd.call_graph(graph, local)
        assert torch.isfinite(dense[0]).all()
        assert torch.isfinite(features.invariant).all()

    @pytest.mark.parametrize("attn_layer", [1, 2])
    def test_block_compact_graph_no_smooth(self, attn_layer: int) -> None:
        dd = _make(attn_layer, dotr=True, normalize=True)
        blk = dd.se_atten
        ext_coord, ext_atype, mapping, nlist = self._quartet(dd)
        tebd = dd.type_embedding()
        dense_g = _explicit_block(dd, ext_coord, ext_atype, nlist)
        ng = from_dense_quartet(ext_coord, nlist, mapping)  # compact=True
        graph_g, _ = blk.call_graph(ng, ext_atype.flatten(), type_embedding=tebd)
        torch.testing.assert_close(
            graph_g.reshape(dense_g.shape), dense_g, rtol=1e-12, atol=1e-12
        )

    def test_smooth_attention_counts_only_explicit_padding(self) -> None:
        """One physical key contributes in both cases. Only the padded list has empty keys."""
        coord = torch.tensor(
            [[[0.0, 0.0, 0.0], [1.3, 0.2, -0.1]]],
            dtype=torch.float64,
            device=default_device(),
        )
        atype = torch.tensor([[0, 1]], device=default_device())
        neighbors = torch.tensor([[[1], [0]]], device=default_device())
        compact = _make(1, smooth=True, sel=(1,))
        padded = _make(1, smooth=True, sel=(20,))
        graph = build_neighbor_graph(coord, atype, None, compact.get_rcut())
        expected = _explicit_block(compact, coord, atype, neighbors)
        # The same seed and slot-independent statistics give identical maps.
        # Each moment is divided by nnei before the invariant contraction.
        actual, _ = padded.se_atten.call_graph(
            graph, atype.ravel(), type_embedding=padded.type_embedding()
        )
        scale = padded.se_atten.nnei**2
        torch.testing.assert_close(actual * scale, expected, rtol=1e-12, atol=1e-12)
        slots = torch.nn.functional.pad(neighbors, (0, 19), value=-1)
        with_padding = _explicit_block(padded, coord, atype, slots)
        ranked, types = ranked_graph_from_slots(coord, atype, slots, None)
        fixed, _ = padded.se_atten.call_graph(
            ranked,
            types,
            type_embedding=padded.type_embedding(),
            slots=mixed_slots(ranked, types.numel()),
        )
        torch.testing.assert_close(fixed, with_padding, rtol=1e-12, atol=1e-12)
        assert torch.max(torch.abs(actual - with_padding)) > 1e-9

    def test_se_atten_v2_graph_equals_dense(self) -> None:
        """The stripped descriptor preserves smooth attention on a ranked graph."""
        from deepmd.dpmodel.descriptor.dpa1.descriptor import (
            DescrptSeAttenV2,
        )

        dd = DescrptSeAttenV2(
            rcut=4.0, rcut_smth=0.5, sel=[20], ntypes=2, attn_layer=2, seed=GLOBAL_SEED
        )
        assert dd.uses_full_neighbors()
        self._assert_ranked_features(dd)

    def test_full_attention_uses_neighbors_beyond_sel(self) -> None:
        """Every atom of this cluster has five neighbors, while sel retains two."""
        coord = torch.as_tensor(
            np.random.default_rng(GLOBAL_SEED).random((1, 6, 3)) * 2.0,
            device=default_device(),
        )
        atype = torch.tensor([[0, 1, 0, 1, 1, 0]], device=default_device())
        short = _make(2, dotr=True, sel=(2,))
        full = _make(2, dotr=True, sel=(5,))
        distance = torch.linalg.vector_norm(
            coord[:, :, None] - coord[:, None, :], axis=-1
        )
        assert torch.max(distance) < short.get_rcut()
        neighbors = torch.argsort(distance, axis=-1)[:, :, 1:]
        graph = build_neighbor_graph(coord, atype, None, short.get_rcut())
        actual, _ = short.se_atten.call_graph(
            graph, atype.ravel(), type_embedding=short.type_embedding()
        )
        expected = _explicit_block(full, coord, atype, neighbors)
        torch.testing.assert_close(
            actual * short.se_atten.nnei**2,
            expected * full.se_atten.nnei**2,
            rtol=1e-12,
            atol=1e-12,
        )
        truncated = _explicit_block(short, coord, atype, neighbors[:, :, :2])
        assert torch.max(torch.abs(actual - truncated)) > 1e-6
