# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA1 descriptor outputs on explicit, ranked and full neighborhoods."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.neighbor.environment.matrix import (
    compute_smooth_weight,
)
from deepmd.dpmodel.neighbor.local.dense import (
    build_bounded_graph,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
    extend_input_and_build_neighbor_list,
)
from deepmd.tensors.device import (
    default_device,
)


def _assert_ranked_features(
    dd: DescrptDPA1,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compare selected edges and vacant slots against the explicit neighbor list."""
    ext_coord, ext_atype, mapping, nlist = extend_input_and_build_neighbor_list(
        coord, atype, dd.get_rcut(), dd.get_sel(), mixed_types=True, box=box
    )
    dense = dd(ext_coord, ext_atype, nlist, mapping)
    invariant, rotation, g2, h2, sw = dense
    assert g2 is None and h2 is None
    if box is not None:
        assert ext_atype.shape[1] > atype.shape[1]
        torch.testing.assert_close(ext_atype, atype.gather(1, mapping))
        without_mapping = dd(ext_coord, ext_atype, nlist)
        for index in (0, 1, 4):
            torch.testing.assert_close(
                dense[index], without_mapping[index], atol=0, rtol=0
            )

    # Only the explicit list exposes a switch for every slot.
    xyz = ext_coord.reshape(*ext_atype.shape, 3)
    neighbors = xyz[
        torch.arange(len(xyz), device=default_device())[:, None, None], nlist
    ]
    distance = torch.linalg.vector_norm(
        neighbors - xyz[:, : atype.shape[1], None], axis=-1
    )
    valid = (nlist >= 0) & dd.se_atten.emask(nlist, ext_atype)
    expected = compute_smooth_weight(distance, dd.get_rcut_smth(), dd.get_rcut())
    torch.testing.assert_close(sw[..., 0], expected * valid, rtol=1e-12, atol=1e-12)

    graph = build_bounded_graph(
        coord, atype, box, dd.get_rcut(), dd.get_nsel(), edge_dtype=coord.dtype
    )
    features = dd.call_graph(graph, atype.reshape(-1))
    torch.testing.assert_close(
        features.invariant,
        invariant.reshape(atype.numel(), -1),
        rtol=1e-12,
        atol=1e-12,
    )
    torch.testing.assert_close(
        features.rot_mat,
        rotation.reshape(atype.numel(), -1, 3),
        rtol=1e-12,
        atol=1e-12,
    )

    return features.invariant, features.rot_mat


class TestDpa1DescriptorCallGraph:
    def _make(
        self, sel: list[int], exclude_types: list | None = None, *, lmax: int = 1
    ) -> DescrptDPA1:
        return DescrptDPA1(
            rcut=4.0,
            rcut_smth=0.5,
            sel=sel,
            lmax=lmax,
            exclude_types=exclude_types or [],
            ntypes=2,
            attn_layer=0,
            axis_neuron=2,
            neuron=[6, 12],
            seed=2,
        )

    def setup_method(self) -> None:
        rng = np.random.default_rng(2)
        self.coord = torch.as_tensor(
            rng.normal(size=(1, 4, 3)) * 1.5, device=default_device()
        )
        self.atype = torch.tensor(
            [[0, 1, 0, 1]], dtype=torch.int64, device=default_device()
        )

    @pytest.mark.parametrize(
        "sel,exclude_types", [([30], []), ([1], []), ([30], [(0, 1)])]
    )
    def test_descriptor_graph_equals_dense(
        self, sel: list[int], exclude_types: list
    ) -> None:
        """Check truncated, padded and pair-excluded rows."""
        dd = self._make(sel, exclude_types)
        assert dd.uses_full_neighbors()
        ranked = _assert_ranked_features(dd, self.coord, self.atype)
        if sel == [30] and not exclude_types:
            graph = build_neighbor_graph(self.coord, self.atype, None, dd.get_rcut())
            features = dd.call_graph(graph, self.atype.reshape(-1))
            assert features.invariant.shape == (self.atype.numel(), dd.get_dim_out())
            assert features.rot_mat.shape == (self.atype.numel(), dd.get_dim_emb(), 3)
            for actual, expected in zip(features[:2], ranked, strict=True):
                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
            table = dd.graph_type_embedding_table().clone()
            table[0] += 0.5
            changed = dd.call_graph(graph, self.atype.reshape(-1), type_embedding=table)
            assert not torch.allclose(changed.invariant, features.invariant)

    @pytest.mark.parametrize("lmax,sel", [(1, 30), (3, 3)])
    def test_periodic_mapping_and_slot_statistics(self, lmax: int, sel: int) -> None:
        """Periodic owners preserve types and explicit lists ignore the mapping.

        Slot-dependent means expose both a misplaced ghost neighbor and a
        missing normalized contribution from a vacant slot.
        """
        rng = np.random.default_rng(7)
        dd = self._make([sel], lmax=lmax)
        shape = (2, dd.get_nsel(), 4)
        dd.set_stat_mean_and_stddev(
            self.coord.new_tensor(rng.normal(size=shape)),
            self.coord.new_tensor(0.1 + np.abs(rng.normal(size=shape))),
        )
        box = torch.eye(3, dtype=torch.float64, device=default_device())[None] * 6.0
        _assert_ranked_features(dd, self.coord, self.atype, box)


class TestDpa1StripRouting:
    """Strip embeddings support both full and ranked neighborhoods."""

    def setup_method(self) -> None:
        rng = np.random.default_rng(7)
        self.coord = torch.as_tensor(
            rng.normal(size=(1, 4, 3)) * 1.5, device=default_device()
        )
        self.atype = torch.tensor(
            [[0, 1, 0, 1]], dtype=torch.int64, device=default_device()
        )

    def _make(
        self,
        type_one_side: bool,
        smooth: bool,
        attn_layer: int,
        *,
        excluded: bool = False,
    ) -> DescrptDPA1:
        return DescrptDPA1(
            rcut=4.0,
            rcut_smth=0.5,
            sel=[20],
            ntypes=2,
            attn_layer=attn_layer,
            axis_neuron=2,
            neuron=[6, 12],
            tebd_input_mode="strip",
            exclude_types=[(0, 1)] if excluded else [],
            type_one_side=type_one_side,
            smooth_type_embedding=smooth,
            resnet_dt=False,
            seed=7,
        )

    @pytest.mark.parametrize("excluded", [False, True])
    def test_compressed_strip_neighborhoods(self, excluded: bool) -> None:
        """Compare each neighborhood with its own uncompressed calculation."""
        dd = self._make(
            type_one_side=False, smooth=True, attn_layer=2, excluded=excluded
        )
        assert dd.uses_full_neighbors()
        graph = build_neighbor_graph(self.coord, self.atype, None, dd.get_rcut())
        types = self.atype.reshape(-1)
        full = dd.call_graph(graph, types)
        ranked = _assert_ranked_features(dd, self.coord, self.atype)
        dd.enable_compression(0.5)
        assert dd.compress and not dd.geo_compress
        assert dd.uses_full_neighbors()
        compressed_full = dd.call_graph(graph, types)
        compressed_ranked = _assert_ranked_features(dd, self.coord, self.atype)
        for actual, expected in zip(
            (*compressed_full[:2], *compressed_ranked),
            (*full[:2], *ranked),
            strict=True,
        ):
            torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

        if not excluded:
            dd.type_embd_data.zero_()
            altered, _ = _assert_ranked_features(dd, self.coord, self.atype)
            width = dd.se_atten.get_dim_out()
            assert not torch.allclose(altered[:, :width], ranked[0][:, :width])
            torch.testing.assert_close(
                altered[:, width:], ranked[0][:, width:], atol=0, rtol=0
            )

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
        self, type_one_side: bool, smooth: bool, attn_layer: int
    ) -> None:
        """Ranked strip attention includes vacant keys in smooth normalization."""
        dd = self._make(type_one_side, smooth, attn_layer)
        assert dd.uses_full_neighbors()
        _assert_ranked_features(dd, self.coord, self.atype)
