# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regression tests for virtual placeholders in dpmodel SpinModel inputs."""

import numpy as np
import pytest

from deepmd.config.factory import (
    get_model,
)
from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.model.spin_graph import (
    build_spin_graph,
)
from deepmd.dpmodel.model.spin_model import (
    SpinModel,
)

MODEL_CONFIG = {
    "type_map": ["A", "B", "C"],
    "descriptor": {
        "type": "se_e2_a",
        "sel": [4, 4, 4],
        "rcut_smth": 0.5,
        "rcut": 4.0,
        "neuron": [3, 6],
        "axis_neuron": 2,
        "precision": "float64",
        "type_one_side": True,
        "seed": 1,
    },
    "fitting_net": {
        "type": "ener",
        "neuron": [5, 5],
        "precision": "float64",
        "seed": 1,
    },
    # Keep the final real type magnetic so an accidental ``mask[-1]`` lookup
    # is observable instead of being hidden by a zero scale.
    "spin": {"use_spin": [False, False, True], "virtual_scale": [0.5]},
}


@pytest.fixture
def model() -> SpinModel:
    """Build a small NumPy spin model with a magnetic final real type."""
    return get_model(MODEL_CONFIG)


def test_spin_expansion_preserves_virtual_types(model: SpinModel) -> None:
    """A padding atom and its spin partner must both stay virtual."""
    coord = np.arange(9, dtype=np.float64).reshape(1, 3, 3)
    atype = np.array([[0, -1, 2]], dtype=np.int32)
    spin = np.ones_like(coord)

    coord_updated, atype_updated = model.process_spin_input(coord, atype, spin)

    np.testing.assert_array_equal(atype_updated, [[0, -1, 2, 3, -1, 5]])
    np.testing.assert_array_equal(coord_updated[:, 4], coord[:, 1])
    np.testing.assert_array_equal(model.magnetic_mask(atype)[:, 1], False)

    prediction = model(coord, atype, spin, box=None)
    np.testing.assert_array_equal(prediction["atom_energy"][:, 1], 0.0)
    np.testing.assert_array_equal(prediction["mask_mag"][:, 1], False)

    changed_coord = coord.copy()
    changed_spin = spin.copy()
    changed_coord[:, 1] += 100.0
    changed_spin[:, 1] += 100.0
    changed_prediction = model(changed_coord, atype, changed_spin, box=None)
    np.testing.assert_allclose(changed_prediction["energy"], prediction["energy"])
    np.testing.assert_allclose(
        changed_prediction["atom_energy"][:, [0, 2]],
        prediction["atom_energy"][:, [0, 2]],
    )


@pytest.mark.parametrize("scale", [-0.5, 0.0])
def test_magnetic_activity_is_independent_of_scale(scale: float) -> None:
    """A signed or zero displacement leaves the configured magnetic types active."""
    spin_config = {**MODEL_CONFIG["spin"], "virtual_scale": [scale]}
    model = get_model({**MODEL_CONFIG, "spin": spin_config})
    atype = np.array([[0, -1, 2]], dtype=np.int32)
    coord = np.arange(9, dtype=np.float64).reshape(1, 3, 3)
    prediction = model(coord, atype, np.ones_like(coord))
    np.testing.assert_array_equal(prediction["mask_mag"], (atype == 2)[..., None])
    shift = model.virtual_displacement(
        np.ones_like(coord), atype, model.virtual_scale_mask
    )
    np.testing.assert_array_equal(shift[:, 2], scale)
    np.testing.assert_array_equal(shift[:, :2], 0.0)


def test_virtual_sites_follow_the_element_order() -> None:
    """Physical labels, magnetic masks and signed scales survive a type permutation."""
    descriptor = {
        **MODEL_CONFIG["descriptor"],
        "type": "dpa1",
        "sel": 12,
        "attn_layer": 0,
    }
    spin = {"use_spin": [True, False, True], "virtual_scale": [0.2, -0.7]}
    model = get_model({**MODEL_CONFIG, "descriptor": descriptor, "spin": spin})
    coord = np.array([[[0.0, 0.0, 0.0], [1.6, 0.0, 0.0], [0.0, 1.3, 0.0]]])
    moments = np.array([[[0.2, 1.0, 0.1], [0.1, -0.3, 0.2], [0.2, 0.3, 0.4]]])
    before = model(coord, np.array([[0, 1, 2]]), moments)
    model.change_type_map(["B", "A", "C"])
    restored = SpinModel.deserialize(model.serialize())
    for target in (model, restored):
        after = target(coord, np.array([[1, 0, 2]]), moments)
        np.testing.assert_array_equal(after["mask_mag"], before["mask_mag"])
        np.testing.assert_allclose(after["energy"], before["energy"], rtol=1e-10)


def test_real_type_sequence_bias_override(model: SpinModel) -> None:
    sample = {
        "coord": np.arange(9, dtype=np.float64).reshape(1, 3, 3),
        "atype": np.array([[0, 1, 2]], dtype=np.int32),
        "spin": np.ones((1, 3, 3), dtype=np.float64),
    }
    preset = {"energy": [1.0, 2.0, 3.0]}
    configured = get_model({**MODEL_CONFIG, "preset_out_bias": preset})
    configured.change_out_bias([sample])
    model.change_out_bias([sample], preset_out_bias=preset)
    for target in (configured, model):
        np.testing.assert_allclose(
            to_numpy_array(target.get_out_bias()).reshape(-1),
            [1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
        )


def test_external_sites_preserve_ownership_and_padding(model: SpinModel) -> None:
    """Neither local nor ghost padding participates in the physical graph."""
    types = np.array([2, -1, 0, -1], dtype=np.int32)
    coord = np.zeros((4, 3))
    coord[:, 0] = [0.0, 0.1, 1.2, 0.3]
    spin = np.ones_like(coord)
    edges = np.array([[0, 1, 2, 3, 0], [0, 0, 0, 0, 1]])

    def evaluate() -> dict:
        graph, sites = build_spin_graph(
            model,
            coord,
            types,
            spin,
            np.array([4]),
            np.array([2]),
            edges,
            np.ones(5, dtype=bool),
        )
        np.testing.assert_array_equal(sites, [2, -1, 5, -1, 0, -1, 3, -1])
        assert not np.isin(graph.edge_index, [1, 3, 5, 7]).any()
        src, dst = graph.edge_index
        assert np.count_nonzero((dst == 0) & (src == 2)) == 1
        for real, virtual in ((1, 3), (3, 7)):
            np.testing.assert_array_equal(graph.selection.centers[virtual], coord[real])
        return model.call_lower_graph(
            sites,
            graph.n_node,
            graph.edge_index,
            graph.edge_vec,
            graph.edge_mask,
            n_local=graph.n_local,
            selection=graph.selection,
            spin=spin,
        )

    result = evaluate()
    np.testing.assert_array_equal(result["mask_mag"], (types == 2)[:, None])
    np.testing.assert_array_equal(result["energy"][1:], 0.0)
    np.testing.assert_allclose(result["energy_redu"], result["energy"][:1])

    coord[[1, 3]] += 100.0
    spin[[1, 3]] += 100.0
    moved = evaluate()
    for name in ("energy_redu", "energy", "mask_mag"):
        np.testing.assert_array_equal(moved[name], result[name])


def test_virtual_type_lookup_supports_array_api_strict(model: SpinModel) -> None:
    """The masked lookup must not rely on NumPy negative-index semantics."""
    xp = pytest.importorskip("array_api_strict")
    coord = xp.asarray(np.arange(9, dtype=np.float64).reshape(1, 3, 3))
    atype = xp.asarray(np.array([[0, -1, 2]], dtype=np.int64))
    spin = xp.ones_like(coord)
    coord_updated, atype_updated = model.process_spin_input(coord, atype, spin)
    np.testing.assert_array_equal(to_numpy_array(atype_updated), [[0, -1, 2, 3, -1, 5]])
    np.testing.assert_array_equal(to_numpy_array(coord_updated)[:, 4], [[3, 4, 5]])
    np.testing.assert_array_equal(
        to_numpy_array(model.magnetic_mask(atype))[..., 0], [[False, False, True]]
    )
