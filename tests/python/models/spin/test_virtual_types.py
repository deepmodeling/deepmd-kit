# SPDX-License-Identifier: LGPL-3.0-or-later
"""Virtual sites, magnetic activity and ownership of padded atoms."""

import numpy as np
import pytest
import torch

from deepmd.atomistic.neighbors import (
    ImageEdges,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    SpinModel,
)
from deepmd.dpmodel.neighbor.local.virtual_sites import (
    build_site_graph,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
    forward_graph,
)
from deepmd.execution.geometry.spin import (
    expand_spin_graph,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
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
    """Build a small spin model with a magnetic final real type."""
    return build(MODEL_CONFIG).cpu().eval()


@pytest.mark.parametrize("strict", [False, True])
def test_spin_expansion_preserves_virtual_types(model: SpinModel, strict: bool) -> None:
    """Both sites of a padding atom retain their type and zero displacement."""
    xp = pytest.importorskip("array_api_strict") if strict else np
    coord = xp.asarray(np.arange(9, dtype=np.float64).reshape(1, 3, 3))
    atype = xp.asarray([[0, -1, 2]], dtype=xp.int64 if strict else xp.int32)
    offset = model.virtual_displacement(
        xp.ones_like(coord), atype, model.virtual_scale_mask
    )
    graph, types = build_site_graph(
        coord,
        atype,
        offset,
        model.ntypes_real,
        rcut=model.get_rcut(),
        limit=model.atomic_model.get_nsel(),
        pair_excl=model.atomic_model.pair_excl,
        coord_dtype=coord.dtype,
        edge_dtype=coord.dtype,
    )
    np.testing.assert_array_equal(to_numpy_array(types), [0, -1, 2, 3, -1, 5])
    centers = to_numpy_array(graph.selection.centers)
    np.testing.assert_array_equal(centers[:3], to_numpy_array(coord)[0])
    np.testing.assert_array_equal(centers[3:5], centers[:2])
    np.testing.assert_array_equal(centers[5], centers[2] + 0.5)
    np.testing.assert_array_equal(
        to_numpy_array(model.magnetic_mask(atype))[..., 0], [[False, False, True]]
    )


def test_spin_predictions_ignore_padding(model: SpinModel) -> None:
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.7, 0.3, 0.0], [7.0, 0.0, 0.0]]], dtype=torch.float64
    )
    atype = torch.tensor([[0, -1, 2]], dtype=torch.int32)
    spin = torch.ones_like(coord)
    box = 8.0 * torch.eye(3, dtype=coord.dtype)[None]
    physical = [0, 2]
    reference = forward_graph(
        model, coord[:, physical], atype[:, physical], spin=spin[:, physical], box=box
    )
    spin[:, 1] = torch.nan
    prediction = forward_graph(model, coord, atype, spin=spin, box=box)
    torch.testing.assert_close(prediction["energy"], reference["energy"])
    for name in ("atom_energy", "force", "force_mag", "mask_mag"):
        assert not prediction[name][:, 1].count_nonzero()
        torch.testing.assert_close(prediction[name][:, physical], reference[name])


@pytest.mark.parametrize("scale", [-0.5, 0.0])
def test_magnetic_activity_is_independent_of_scale(scale: float) -> None:
    """A signed or zero displacement leaves the configured magnetic types active."""
    spin_config = {**MODEL_CONFIG["spin"], "virtual_scale": [scale]}
    model = build({**MODEL_CONFIG, "spin": spin_config}).cpu().eval()
    atype = torch.tensor([[0, -1, 2]], dtype=torch.int32)
    coord = torch.arange(9, dtype=torch.float64).reshape(1, 3, 3)
    spin = torch.ones_like(coord)
    prediction = forward_graph(model, coord, atype, spin=spin)
    torch.testing.assert_close(prediction["mask_mag"], (atype == 2)[..., None])
    shift = model.virtual_displacement(spin, atype, model.virtual_scale_mask)
    torch.testing.assert_close(shift, scale * (atype == 2)[..., None] * spin)


def test_virtual_sites_follow_the_element_order() -> None:
    """Physical labels, magnetic masks and signed scales survive a type permutation."""
    descriptor = {
        **MODEL_CONFIG["descriptor"],
        "type": "dpa1",
        "sel": 12,
        "attn_layer": 0,
    }
    spin = {"use_spin": [True, False, True], "virtual_scale": [0.2, -0.7]}
    config = {
        **MODEL_CONFIG,
        "descriptor": descriptor,
        "spin": spin,
        "fitting_net": {**MODEL_CONFIG["fitting_net"], "vacuum_ref": True},
        "preset_out_bias": {"energy": {"A": 1.0}},
    }
    model = (
        build({**config, "pair_exclude_types": [[0, 1]], "atom_exclude_types": [1]})
        .cpu()
        .eval()
    )
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.6, 0.0, 0.0], [0.0, 1.3, 0.0]]], dtype=torch.float64
    )
    moments = coord.new_tensor([[[0.2, 1.0, 0.1], [0.1, -0.3, 0.2], [0.2, 0.3, 0.4]]])
    before = forward_graph(model, coord, torch.tensor([[0, 1, 2]]), spin=moments)

    def check_permutation(target: SpinModel, types: list[int]) -> None:
        mapped = forward_graph(target, coord, torch.tensor([types]), spin=moments)
        for key in ("energy", "force", "force_mag", "mask_mag"):
            torch.testing.assert_close(mapped[key], before[key], rtol=1e-10, atol=1e-12)

    model.change_type_map(["B", "A", "C"])
    for target in (model, SpinModel.deserialize(model.serialize()).cpu().eval()):
        check_permutation(target, [1, 0, 2])

    # The nonmagnetic D site coincides with its placeholder. It must
    # have zero isolated energy, just as if the placeholder were absent.
    elements = ["B", "D", "A", "C"]
    donor = build(
        {
            **config,
            "type_map": elements,
            "spin": {"use_spin": ["A", "B"], "virtual_scale": [0.3, 0.1, 0.4, 0.5]},
        }
    ).cpu()
    model.change_type_map(elements, donor)
    isolated = coord.new_zeros((1, 1, 3))
    for target in (model, SpinModel.deserialize(model.serialize()).cpu().eval()):
        check_permutation(target, [2, 0, 3])
        np.testing.assert_allclose(target.spin.virtual_scale, [0.0, 0.1, 0.2, -0.7])
        result = forward_graph(target, isolated, torch.tensor([[1]]), spin=isolated)
        assert result["energy"].abs().max() <= 1e-12
        atomic = target.atomic_model
        assert set(atomic.atom_exclude_types) == {0, 4, 5, 6, 7}
        assert (2, 0) in atomic.pair_excl.get_exclude_types()


def test_real_type_sequence_bias_override(model: SpinModel) -> None:
    sample = {
        "coord": np.arange(9, dtype=np.float64).reshape(1, 3, 3),
        "atype": np.array([[0, 1, 2]], dtype=np.int32),
        "spin": np.ones((1, 3, 3), dtype=np.float64),
    }
    preset = {"energy": [1.0, 2.0, 3.0]}
    configured = build({**MODEL_CONFIG, "preset_out_bias": preset}).cpu()
    configured.change_out_bias([sample])
    model.change_out_bias([sample], preset_out_bias=preset)
    for target in (configured, model):
        np.testing.assert_allclose(
            to_numpy_array(target.get_out_bias()).reshape(-1),
            [1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
        )


def test_empty_site_frames(model: SpinModel) -> None:
    """An empty rectangular batch needs neither image sites nor edges."""
    coord = np.empty((0, 3, 3))
    graph, types = build_site_graph(
        coord,
        np.empty((0, 3), dtype=np.int64),
        coord,
        model.ntypes_real,
        rcut=model.get_rcut(),
        limit=model.atomic_model.get_nsel(),
        pair_excl=model.atomic_model.pair_excl,
        coord_dtype=coord.dtype,
        edge_dtype=coord.dtype,
    )
    assert types.shape == graph.n_node.shape == (0,)
    assert graph.edge_vec.shape == (0, 3)


def test_packed_site_indices_exceed_one_byte() -> None:
    """Double the frame size and apply the type offset in the index precision."""
    coord = np.zeros((100, 3))
    coord[:, 0] = 3.0 * np.arange(100)
    empty = np.empty(0, dtype=np.int64)
    count = np.array([100], dtype=np.int8)
    graph, sites = build_site_graph(
        coord,
        np.full(100, 117, dtype=np.int8),
        np.full_like(coord, 0.1),
        118,
        count,
        count,
        rcut=1.0,
        limit=2,
        pair_excl=None,
        coord_dtype=coord.dtype,
        edge_dtype=coord.dtype,
        candidates=ImageEdges(coord, empty, empty, coord[:0]),
    )
    np.testing.assert_array_equal(graph.n_node, [200])
    np.testing.assert_array_equal(graph.n_local, [200])
    np.testing.assert_array_equal(sites, np.repeat([117, 235], 100))


def test_external_sites_preserve_ownership_and_padding(model: SpinModel) -> None:
    """Neither local nor ghost padding participates in the physical graph."""
    types = torch.tensor([2, -1, 0, -1], dtype=torch.int32)
    coord = torch.zeros((4, 3), dtype=torch.float64)
    coord[:, 0] = coord.new_tensor([0.0, 0.1, 1.2, 0.3])
    spin = torch.ones_like(coord)
    edges = torch.tensor([[0, 1, 2, 3, 0], [0, 0, 0, 0, 1]])

    def evaluate() -> dict[str, torch.Tensor]:
        graph, sites = expand_spin_graph(
            model,
            coord,
            types,
            spin,
            torch.tensor([4]),
            torch.tensor([2]),
            edges,
            torch.ones(5, dtype=torch.bool),
        )
        assert sites.tolist() == [2, -1, 5, -1, 0, -1, 3, -1]
        assert not torch.isin(graph.edge_index, torch.tensor([1, 3, 5, 7])).any()
        src, dst = graph.edge_index
        assert ((dst == 0) & (src == 2)).count_nonzero() == 1
        centers = graph.selection.centers
        torch.testing.assert_close(centers[[3, 7]], coord[[1, 3]].to(centers))
        return GraphInputs(graph, sites, spin).evaluate(model, {})

    result = evaluate()
    torch.testing.assert_close(result["mask_mag"], (types == 2)[:, None])
    assert not result["atom_energy"][1:].count_nonzero()
    torch.testing.assert_close(result["energy"], result["atom_energy"][:1])

    coord[[1, 3]] += 100.0
    spin[[1, 3]] += 100.0
    torch.testing.assert_close(evaluate(), result, rtol=0, atol=0)


def test_virtual_sites_follow_the_owner_displacement() -> None:
    """An SE-A backbone expands Ni and O sites but cannot reorder its type slots."""
    model = build(
        {
            "type_map": ["Ni", "O"],
            "descriptor": {**MODEL_CONFIG["descriptor"], "sel": [10, 10]},
            "fitting_net": MODEL_CONFIG["fitting_net"],
            "spin": {"use_spin": [True, False], "virtual_scale": [0.314]},
        }
    ).cpu()
    coord = np.arange(12, dtype=np.float64).reshape(4, 3)
    types = np.array([0, 1, 1, 0])
    spin = np.random.default_rng(12).normal(size=coord.shape)
    with pytest.raises(ValueError, match="physical candidates"):
        build_site_graph(
            coord,
            types,
            spin,
            2,
            np.array([1, 3]),
            rcut=4.0,
            limit=10,
            pair_excl=None,
            coord_dtype=coord.dtype,
            edge_dtype=coord.dtype,
        )
    graph, sites = expand_spin_graph(
        model,
        coord,
        types,
        spin,
        np.array([4]),
        np.array([4]),
        np.empty((2, 0), dtype=np.int64),
        np.empty(0, dtype=bool),
    )
    np.testing.assert_array_equal(sites, np.concatenate((types, types + 2)))
    np.testing.assert_array_equal(graph.selection.centers[:4], coord)
    expected = coord + spin * np.where(types == 0, 0.314, 0.0)[:, None]
    np.testing.assert_allclose(graph.selection.centers[4:], expected, atol=1e-12)
    with pytest.raises(NotImplementedError):
        model.change_type_map(["O", "Ni"])


@pytest.mark.parametrize(("length", "cutoff", "extent"), [(1.0, 1.0, 1), (1.8, 5.4, 3)])
def test_virtual_site_shells(length: float, cutoff: float, extent: int) -> None:
    """A companion frame or an oversized provider cannot widen the parent shell."""
    cell = np.tile(np.diag([length, 20.0, 20.0]), (2, 1, 1))
    cell[1, 0, 0] = length / 2
    points = np.zeros((2, 2, 3))
    points[0, 0, 0] = np.nextafter(length, 0.0)
    types = np.zeros((2, 2), dtype=np.int64)
    shifts = np.zeros((2 * extent + 3, 3), dtype=np.int64)
    shifts[:, 0] = np.arange(-extent - 1, extent + 2)
    dst, src, image = np.indices((2, 2, len(shifts))).reshape(3, -1)
    edges = ImageEdges(
        points[0], dst, src, points[0, src] + shifts[image] @ cell[0], shifts[image]
    )
    # For either center the other owner contributes 2 * extent images.
    # Each image carries both the real and the coincident virtual site.
    for count, provider in ((1, None), (2, None), (1, edges)):
        graph, _ = build_site_graph(
            points[:count],
            types[:count],
            np.zeros_like(points[:count]),
            1,
            rcut=cutoff,
            limit=64,
            pair_excl=None,
            coord_dtype=points.dtype,
            edge_dtype=points.dtype,
            box=cell[:count],
            candidates=provider,
        )
        source, center = graph.edge_index
        for row in range(4):
            other = (center == row) & (source % 2 != row % 2)
            assert other.sum() == 4 * extent
