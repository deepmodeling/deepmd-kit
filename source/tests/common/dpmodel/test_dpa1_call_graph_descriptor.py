# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA1 descriptor outputs on explicit, padded and full neighborhoods."""

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.dpmodel.neighbor.env_mat import (
    compute_smooth_weight,
)
from deepmd.dpmodel.neighbor.graph import (
    build_neighbor_graph,
    graph_from_dense_quartet,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
)


def _assert_static_features(
    dd: DescrptDPA1,
    coord: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray | None = None,
) -> None:
    """Compare a padded graph against the same explicit neighbor list."""
    ext_coord, ext_atype, mapping, nlist = extend_input_and_build_neighbor_list(
        coord, atype, dd.get_rcut(), dd.get_sel(), mixed_types=True, box=box
    )
    dense = dd.call(ext_coord, ext_atype, nlist, mapping)
    invariant, rotation, g2, h2, sw = dense
    assert g2 is None and h2 is None
    if box is not None:
        assert ext_atype.shape[1] > atype.shape[1]
        np.testing.assert_array_equal(ext_atype, np.take_along_axis(atype, mapping, 1))
        without_mapping = dd.call(ext_coord, ext_atype, nlist)
        for index in (0, 1, 4):
            np.testing.assert_array_equal(dense[index], without_mapping[index])

    # Only the explicit list exposes a switch for every slot.
    xyz = ext_coord.reshape(*ext_atype.shape, 3)
    neighbors = xyz[np.arange(len(xyz))[:, None, None], nlist]
    distance = np.linalg.norm(neighbors - xyz[:, : atype.shape[1], None], axis=-1)
    valid = (nlist >= 0) & dd.se_atten.emask.build_type_exclude_mask(nlist, ext_atype)
    expected = compute_smooth_weight(distance, dd.get_rcut_smth(), dd.get_rcut())
    np.testing.assert_allclose(sw[..., 0], expected * valid, rtol=1e-12, atol=1e-12)

    graph, local = graph_from_dense_quartet(ext_coord, ext_atype, nlist, mapping)
    features = dd.call_graph(graph, local, static_nnei=nlist.shape[2])
    np.testing.assert_allclose(
        features.invariant,
        invariant.reshape(atype.size, -1),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=False,
    )
    np.testing.assert_allclose(
        features.rot_mat,
        rotation.reshape(atype.size, -1, 3),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=False,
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
            seed=2,
        )

    def setup_method(self) -> None:
        rng = np.random.default_rng(2)
        self.coord = rng.normal(size=(1, 4, 3)) * 1.5
        self.atype = np.array([[0, 1, 0, 1]], dtype=np.int64)

    @pytest.mark.parametrize(
        "sel,exclude_types", [([30], []), ([1], []), ([30], [(0, 1)])]
    )
    def test_descriptor_graph_equals_dense(
        self, sel: list[int], exclude_types: list
    ) -> None:
        """Check truncated, padded and pair-excluded rows."""
        dd = self._make(sel, exclude_types)
        assert dd.uses_graph_lower()
        _assert_static_features(dd, self.coord, self.atype)

    def test_periodic_mapping_and_slot_statistics(self) -> None:
        """Periodic owners preserve types and explicit lists ignore the mapping."""
        box = np.eye(3, dtype=np.float64)[None] * 6.0
        dd = self._make([30])
        _assert_static_features(dd, self.coord, self.atype, box)

        # Slot-dependent statistics distinguish the explicit list from
        # a graph normalized using only the first statistics row.
        rng = np.random.default_rng(7)
        shape = (2, dd.get_nsel(), 4)
        dd.set_stat_mean_and_stddev(
            rng.normal(size=shape), 0.1 + np.abs(rng.normal(size=shape))
        )
        coord, atype, mapping, nlist = extend_input_and_build_neighbor_list(
            self.coord,
            self.atype,
            dd.get_rcut(),
            dd.get_sel(),
            mixed_types=True,
            box=box,
        )
        with_mapping = dd.call(coord, atype, nlist, mapping)
        without_mapping = dd.call(coord, atype, nlist)
        for index in (0, 1, 4):
            np.testing.assert_array_equal(with_mapping[index], without_mapping[index])

    def test_call_graph_returns_flat_node_axis(self) -> None:
        """Full neighborhoods return one feature and rotation per local atom."""
        dd = self._make([30])
        graph = build_neighbor_graph(self.coord, self.atype, None, dd.get_rcut())
        features = dd.call_graph(graph, self.atype.reshape(-1))
        assert features.invariant.shape == (self.atype.size, dd.get_dim_out())
        assert features.rot_mat.shape == (self.atype.size, dd.get_dim_emb(), 3)


class TestDpa1StripRouting:
    """Strip embeddings on full and explicitly padded neighborhoods."""

    def setup_method(self) -> None:
        rng = np.random.default_rng(7)
        self.coord = rng.normal(size=(1, 4, 3)) * 1.5
        self.atype = np.array([[0, 1, 0, 1]], dtype=np.int64)

    def _make(self, type_one_side: bool, smooth: bool, attn_layer: int) -> DescrptDPA1:
        return DescrptDPA1(
            rcut=4.0,
            rcut_smth=0.5,
            sel=[20],
            ntypes=2,
            attn_layer=attn_layer,
            axis_neuron=2,
            neuron=[6, 12],
            tebd_input_mode="strip",
            type_one_side=type_one_side,
            smooth_type_embedding=smooth,
            resnet_dt=False,
            seed=7,
        )

    def test_uses_graph_lower_strip_gate(self) -> None:
        """Type-only compression uses explicit lists even without exclusions."""
        dd = self._make(type_one_side=False, smooth=True, attn_layer=2)
        assert dd.uses_graph_lower()
        with pytest.warns(UserWarning, match="only type embedding is compressed"):
            dd.enable_compression(0.5)
        assert not dd.uses_graph_lower()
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
        assert dd_excl.uses_graph_lower()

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
        """Smooth attention includes padded keys in the softmax denominator."""
        dd = self._make(type_one_side, smooth, attn_layer)
        assert dd.uses_graph_lower()
        _assert_static_features(dd, self.coord, self.atype)
