# SPDX-License-Identifier: LGPL-3.0-or-later
"""Selected image slots and predictions for bounded neighbor searches.

An explicit search supplies a bounded neighborhood. The model's default
search can include every neighbor inside the cutoff.
"""

import copy

import numpy as np
import pytest
import torch

from deepmd.config.factory import get_model as get_model_dp
from deepmd.dpmodel.atomic_model.geometry import build_batch_graph as reference_batch
from deepmd.dpmodel.neighbor.default import (
    DefaultNeighborList,
)
from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    mixed_slots,
    type_slots,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.neighbor.ranked import (
    build_ranked_graph,
)
from deepmd.execution.neighbor.vesin.bounded import (
    VesinNeighborList,
)
from deepmd.execution.neighbor.vesin.search import (
    is_vesin_torch_available,
)
from deepmd.execution.runtime import (
    env,
)

from ....cases.data.graphs import (
    FixedNeighbors,
)
from ....cases.seed import (
    GLOBAL_SEED,
)

# --- compact model configs (3-type type_map), reduced layers for test speed ---
TYPE_MAP = ["O", "H", "B"]

model_se_e2_a = {
    "type_map": TYPE_MAP,
    "descriptor": {
        "type": "se_e2_a",
        "sel": [20, 20, 8],
        "rcut_smth": 0.5,
        "rcut": 4.0,
        "neuron": [6, 12],
        "resnet_dt": False,
        "axis_neuron": 4,
        "seed": 1,
    },
    "fitting_net": {"neuron": [8, 8], "resnet_dt": True, "seed": 1},
}

model_se_r = {
    "type_map": TYPE_MAP,
    "descriptor": {
        "type": "se_e2_r",
        "sel": [20, 20, 8],
        "rcut_smth": 0.5,
        "rcut": 4.0,
        "neuron": [6, 12],
        "resnet_dt": False,
        "seed": 1,
    },
    "fitting_net": {"neuron": [8, 8], "resnet_dt": True, "seed": 1},
}

model_se_e3 = {
    "type_map": TYPE_MAP,
    "descriptor": {
        "type": "se_e3",
        "sel": [12, 12, 4],
        "rcut_smth": 0.5,
        "rcut": 4.0,
        "neuron": [6, 12],
        "resnet_dt": False,
        "seed": 1,
    },
    "fitting_net": {"neuron": [8, 8], "resnet_dt": True, "seed": 1},
}

model_dpa1 = {
    "type_map": TYPE_MAP,
    "descriptor": {
        "type": "se_atten",
        "sel": 40,
        "rcut_smth": 0.5,
        "rcut": 4.0,
        "neuron": [6, 12, 24],
        "axis_neuron": 4,
        "attn": 16,
        "attn_layer": 2,
        "attn_dotr": True,
        "attn_mask": False,
        "activation_function": "tanh",
        "scaling_factor": 1.0,
        "normalize": False,
        "temperature": 1.0,
        "set_davg_zero": True,
        "type_one_side": True,
        "smooth_type_embedding": False,
        "seed": 1,
    },
    "fitting_net": {"neuron": [8, 8], "resnet_dt": True, "seed": 1},
}

model_dpa1_smooth = {
    **model_dpa1,
    "descriptor": {**model_dpa1["descriptor"], "smooth_type_embedding": True},
}

model_se_atten_v2 = {
    "type_map": TYPE_MAP,
    "descriptor": {
        "type": "se_atten_v2",
        "sel": 40,
        "rcut_smth": 0.5,
        "rcut": 4.0,
        "neuron": [6, 12, 24],
        "axis_neuron": 4,
        "attn": 16,
        "attn_layer": 2,
        "attn_dotr": True,
        "attn_mask": False,
        "activation_function": "tanh",
        "set_davg_zero": False,
        "seed": 1,
    },
    "fitting_net": {"neuron": [8, 8], "resnet_dt": True, "seed": 1},
}

model_dpa2 = {
    "type_map": TYPE_MAP,
    "descriptor": {
        "type": "dpa2",
        "repinit": {
            "rcut": 6.0,
            "rcut_smth": 2.0,
            "nsel": 30,
            "neuron": [2, 4, 8],
            "axis_neuron": 4,
            "activation_function": "tanh",
        },
        "repformer": {
            "rcut": 4.0,
            "rcut_smth": 0.5,
            "nsel": 20,
            "nlayers": 2,
            "g1_dim": 8,
            "g2_dim": 5,
            "attn2_hidden": 3,
            "attn2_nhead": 1,
            "attn1_hidden": 5,
            "attn1_nhead": 1,
            "axis_neuron": 4,
            "update_h2": False,
            "update_g1_has_conv": True,
            "update_g1_has_grrg": True,
            "update_g1_has_drrd": True,
            "update_g1_has_attn": True,
            "update_g2_has_g1g1": True,
            "update_g2_has_attn": True,
            "attn2_has_gate": True,
        },
        "seed": 1,
        "add_tebd_to_repinit_out": False,
    },
    "fitting_net": {"neuron": [8, 8], "resnet_dt": True, "seed": 1},
}

model_dpa3 = {
    "type_map": TYPE_MAP,
    "descriptor": {
        "type": "dpa3",
        "repflow": {
            "n_dim": 12,
            "e_dim": 8,
            "a_dim": 6,
            "nlayers": 2,
            "e_rcut": 6.0,
            "e_rcut_smth": 3.0,
            "e_sel": 20,
            "a_rcut": 4.0,
            "a_rcut_smth": 2.0,
            "a_sel": 10,
            "axis_neuron": 4,
            "update_angle": True,
            "update_style": "res_residual",
            "update_residual": 0.1,
            "update_residual_init": "const",
        },
        "activation_function": "tanh",
        "use_tebd_bias": False,
        "concat_output_tebd": False,
        "seed": 1,
    },
    "fitting_net": {"neuron": [8, 8], "resnet_dt": True, "seed": 1},
}

model_hybrid = {
    "type_map": TYPE_MAP,
    "descriptor": {
        "type": "hybrid",
        "list": [
            {
                "type": "se_e2_a",
                "sel": [20, 20, 8],
                "rcut_smth": 0.5,
                "rcut": 4.0,
                "neuron": [6, 12],
                "resnet_dt": False,
                "axis_neuron": 4,
                "seed": 1,
            },
            {
                "type": "se_e2_r",
                "sel": [20, 20, 8],
                "rcut_smth": 0.5,
                "rcut": 4.0,
                "neuron": [6, 12],
                "resnet_dt": False,
                "seed": 1,
            },
        ],
    },
    "fitting_net": {"neuron": [8, 8], "resnet_dt": True, "seed": 1},
}

ALL_MODELS = {
    "se_e2_a": model_se_e2_a,
    "se_r": model_se_r,
    "se_e3": model_se_e3,
    "dpa1": model_dpa1,
    "dpa1_smooth": model_dpa1_smooth,
    "se_atten_v2": model_se_atten_v2,
    "dpa2": model_dpa2,
    "dpa3": model_dpa3,
    "hybrid": model_hybrid,
}

# Smooth DPA1 attention includes vacant keys only on bounded graphs.
# DPA2 compensates for padding and retains the tighter bound.
VACANCY_SENSITIVE_ATTENTION = {"dpa1_smooth", "se_atten_v2"}


def _system(
    multiframe: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vary the cell lengths across frames to exercise padding of ghost rows."""
    lengths = np.array([6.0, 7.5, 9.0] if multiframe else [10.0])
    rng = np.random.default_rng(GLOBAL_SEED)
    coord = rng.random((len(lengths), 6, 3)) * lengths[:, None, None]
    atype = np.tile(np.array([0, 0, 1, 1, 2, 0], dtype=np.int64), (len(lengths), 1))
    box = np.eye(3).reshape(1, 9) * lengths[:, None]
    return coord, atype, box


def _per_atom_neighbor_dists(ext_coord, nlist, coord):
    """Sorted, rounded valid-neighbor distances for each local atom."""
    ext_coord = np.asarray(ext_coord).reshape(-1, 3)
    coord = np.asarray(coord).reshape(-1, 3)
    out = []
    for i in range(coord.shape[0]):
        ds = [
            round(float(np.linalg.norm(ext_coord[j] - coord[i])), 6)
            for j in np.asarray(nlist)[i]
            if j >= 0
        ]
        out.append(sorted(ds))
    return out


def test_exclusion_keeps_the_rank_of_an_equidistant_image() -> None:
    """The mixed cap and first equal-distance source bind before exclusion.

    The nearest neighbor (atom 1) is excluded. Atoms 2 and 3 tie for the
    second slot. Atom 4 is padding at the position of the center.
    """
    config = {
        "type_map": ["A", "B"],
        "pair_exclude_types": [[0, 1]],
        "descriptor": {
            "type": "se_e3_tebd",
            "sel": 2,
            "rcut_smth": 0.1,
            "rcut": 1.1,
            "neuron": [6, 12],
            "seed": 1,
        },
        "fitting_net": {"neuron": [8, 8], "seed": 1},
    }
    atomic = get_model_dp(copy.deepcopy(config)).atomic_model
    reference_model = type(atomic).deserialize(atomic.serialize())
    model = get_model(config).to(env.DEVICE)
    for component in (atomic, reference_model, model.atomic_model):
        np.testing.assert_array_equal(component.get_pair_exclude_types(), [[0, 1]])
        assert {tuple(pair) for pair in component.pair_excl.get_exclude_types()} == {
            (0, 1),
            (1, 0),
        }
    coord = np.zeros((1, 5, 3))
    coord[0, :, 0] = [0, 0.5, 1, -1, 0]
    types = np.array([[0, 1, 0, 0, -1]])
    for provider in (None, DefaultNeighborList()):
        reference, _, _ = reference_batch(
            reference_model, coord, types, None, neighbor_list=provider
        )
        batch = build_batch_graph(
            model,
            None,
            torch.as_tensor(coord, device=env.DEVICE),
            torch.as_tensor(types, device=env.DEVICE),
            None,
            None,
            neighbor_list=provider,
        )
        for graph in (reference, batch.graph):
            slots = mixed_slots(graph, 5)
            assert slots.count[0] == 1
            assert slots.slot[0] == 1
            assert graph.edge_index[0, slots.edges[0]] == 2
            assert slots.count[4] == 0


@pytest.mark.parametrize(
    ("sort_neighbors", "mixed_types"), [(False, True), (True, True), (False, False)]
)
def test_selected_image_slots(sort_neighbors: bool, mixed_types: bool) -> None:
    """An external gap preserves a mixed slot without consuming a type quota."""

    class SelectedImages(DefaultNeighborList):
        def build(
            self,
            coord: torch.Tensor,
            atype: torch.Tensor,
            box: torch.Tensor,
            rcut: float,
            sel: list[int],
            *,
            pair_excl: PairExcludeMask | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            image = coord[:, 1:2] - box[:, :1]
            owners = atype.new_tensor([[0, 1, 1]])
            rows = atype.new_tensor([[[-1, 2], [-1, -1]]])
            return torch.cat((coord, image), dim=1), atype[:, owners[0]], rows, owners

    points = torch.tensor([[[0.1, 0.0, 0.0], [1.9, 0.0, 0.0]]], dtype=torch.float64)
    types = torch.zeros((1, 2), dtype=torch.int64)
    graph = build_ranked_graph(
        points,
        types,
        torch.eye(3, dtype=points.dtype)[None] * 2,
        1.0,
        [2] if mixed_types else [1, 1],
        mixed_types=mixed_types,
        neighbor_list=SelectedImages(),
        sort_neighbors=sort_neighbors,
        edge_dtype=torch.float32,
        coord_dtype=points.dtype,
        pair_excl=None,
    )
    if mixed_types:
        slots = mixed_slots(graph, 2, preserve_holes=True)
        assert slots.slot.tolist() == [0 if sort_neighbors else 1]
    else:
        slots = next(type_slots(graph, types.flatten(), [1, 1]))
        assert slots.slot.tolist() == [0]
    assert graph.edge_index[:, slots.edges].tolist() == [[1], [0]]
    torch.testing.assert_close(
        graph.selection.displacements[slots.edges], points.new_tensor([[-0.2, 0, 0]])
    )


@pytest.mark.parametrize(
    ("row", "sel", "sort_neighbors", "expected"),
    [
        ([5, 1], [1, 0], False, [1]),
        ([2, 1], [1, 0], False, [1]),
        ([1, 2, 3], [1, 1], False, [1]),
        ([4, 1], [1, 1], False, [1]),
        ([2, 1], [1, 1], False, [2]),
        ([2, 1], [1, 1], True, [1]),
    ],
)
def test_external_candidate_selection(
    row: list[int], sel: list[int], sort_neighbors: bool, expected: list[int]
) -> None:
    """The cutoff and the mixed limit precede the per-species quotas."""
    points = torch.zeros((1, 6, 3), dtype=torch.float64)
    points[0, :5, 0] = torch.arange(5)
    points[0, 5, 0] = 0.1
    types = torch.tensor([[0, 0, 0, 1, 0, -1]])
    rows = np.full((*types.shape, len(row)), -1)
    rows[0, 0] = row
    rows[0, 5, 0] = 0
    provider = FixedNeighbors(
        points.numpy(), types.numpy(), rows, np.arange(types.shape[1])[None]
    )
    graph = build_ranked_graph(
        points,
        types,
        None,
        3.5,
        sel,
        pair_excl=None,
        mixed_types=False,
        neighbor_list=provider,
        sort_neighbors=sort_neighbors,
        edge_dtype=points.dtype,
        coord_dtype=points.dtype,
    )
    assert graph.edge_index[0, graph.edge_mask].tolist() == expected


requires_vesin = pytest.mark.skipif(
    not is_vesin_torch_available(), reason="vesin.torch is not installed"
)
requires_device_vesin = pytest.mark.skipif(
    not is_vesin_torch_available(env.DEVICE),
    reason="Vesin is unavailable on this device",
)


@pytest.mark.parametrize(("periodic", "multiframe"), [(False, False), (True, True)])
@requires_device_vesin
def test_builder_matches_default(periodic: bool, multiframe: bool) -> None:
    """Both array namespaces retain each frame's neighbors and input device."""
    coord, atype, box = _system(multiframe)
    box = box if periodic else None
    rcut, sel = 4.0, [20, 20, 8]
    ref_ext, _, ref_list, _ = DefaultNeighborList().build(coord, atype, box, rcut, sel)
    ext, _, nlist, _ = VesinNeighborList().build(coord, atype, box, rcut, sel)
    device = env.DEVICE
    positions = torch.as_tensor(coord, device=device)
    tensors = VesinNeighborList().build(
        positions,
        torch.as_tensor(atype, device=device),
        None if box is None else torch.as_tensor(box, device=device),
        rcut,
        sel,
    )
    assert all(tensor.device == positions.device for tensor in tensors)
    torch_ext, _, torch_list, _ = tensors
    for frame, points in enumerate(coord):
        expected = _per_atom_neighbor_dists(ref_ext[frame], ref_list[frame], points)
        assert _per_atom_neighbor_dists(ext[frame], nlist[frame], points) == expected
        assert (
            _per_atom_neighbor_dists(
                torch_ext[frame].cpu().numpy(), torch_list[frame].cpu().numpy(), points
            )
            == expected
        )


@pytest.mark.parametrize("periodic", [False, True])  # non-PBC vs PBC
@requires_vesin
def test_builder_empty_system(periodic: bool) -> None:
    """A zero-atom frame must not crash vesin (which rejects empty points); the
    builder returns an empty extended representation, matching the native path.
    """
    coord = np.zeros((1, 0, 3), dtype=np.float64)
    atype = np.zeros((1, 0), dtype=np.int64)
    box = (np.eye(3) * 10.0).reshape(1, 9).astype(np.float64) if periodic else None
    sel = [20, 20, 8]
    ec, ea, nl, mp = VesinNeighborList().build(coord, atype, box, 4.0, sel)
    assert ec.shape == (1, 0, 3)
    assert ea.shape == (1, 0)
    assert nl.shape == (1, 0, sum(sel))
    assert mp.shape == (1, 0)


@pytest.mark.parametrize(
    ("name", "periodic"),
    [("se_e2_a", True), ("dpa1_smooth", False), ("dpa2", True), ("hybrid", False)],
)
@requires_vesin
def test_dpmodel_equivalence(name: str, periodic: bool) -> None:
    """Energy / atomic energy (dpmodel) are invariant to the nlist strategy."""
    coord_np, atype_np, box_np = _system()
    box_np = box_np if periodic else None
    model_dict = ALL_MODELS[name]
    md = get_model_dp(copy.deepcopy(model_dict))
    assert md.atomic_model.get_pair_exclude_types() == []
    assert md.atomic_model.pair_excl is None
    r0 = md.call(coord_np, atype_np, box=box_np, neighbor_list=DefaultNeighborList())
    r1 = md.call(coord_np, atype_np, box=box_np, neighbor_list=VesinNeighborList())
    for k in ("energy", "atom_energy"):
        np.testing.assert_allclose(
            r0[k], r1[k], err_msg=f"{name} {k}", rtol=1e-9, atol=1e-9
        )


@pytest.mark.parametrize(
    ("name", "periodic", "multiframe"),
    [
        *((name, True, False) for name in ALL_MODELS),
        ("se_e2_a", True, True),
        ("dpa1", False, True),
    ],
)
@requires_device_vesin
def test_torch_equivalence(name: str, periodic: bool, multiframe: bool) -> None:
    """Compare the explicit builders and the model's default dispatch."""
    coord, atype, box = _system(multiframe)
    model = get_model(copy.deepcopy(ALL_MODELS[name])).to(env.DEVICE).eval()
    positions = torch.as_tensor(coord, device=env.DEVICE)
    types = torch.as_tensor(atype, device=env.DEVICE)
    cell = torch.as_tensor(box, device=env.DEVICE) if periodic else None
    bounded = model(
        positions.clone().requires_grad_(),
        types,
        box=cell,
        do_atomic_virial=True,
        neighbor_list=DefaultNeighborList(),
    )
    vesin = model(
        positions.clone().requires_grad_(),
        types,
        box=cell,
        do_atomic_virial=True,
        neighbor_list=VesinNeighborList(),
    )
    for key in ("energy", "atom_energy", "force", "virial", "atom_virial"):
        torch.testing.assert_close(
            bounded[key], vesin[key], rtol=1e-9, atol=1e-9, msg=f"{name} {key}"
        )

    if periodic and not multiframe:
        default = model(
            positions.clone().requires_grad_(), types, box=cell, do_atomic_virial=True
        )
        rtol, atol = (
            (1e-3, 3e-5) if name in VACANCY_SENSITIVE_ATTENTION else (1e-10, 1e-12)
        )
        for key in ("energy", "force", "virial"):
            torch.testing.assert_close(
                default[key], bounded[key], rtol=rtol, atol=atol, msg=f"{name} {key}"
            )
