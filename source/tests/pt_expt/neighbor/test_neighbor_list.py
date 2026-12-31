# SPDX-License-Identifier: LGPL-3.0-or-later
"""Selected image slots and predictions for bounded neighbor searches.

An explicit search supplies a bounded neighborhood. The model's default
search can include every neighbor inside the cutoff.
"""

import copy

import numpy as np
import pytest
import torch

from deepmd.dpmodel.model.model import get_model as get_model_dp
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
from deepmd.pt_expt.model import (
    get_model,
)
from deepmd.pt_expt.neighbor.ranked import (
    build_ranked_graph,
)
from deepmd.pt_expt.neighbor.vesin_neighbor_list import (
    VesinNeighborList,
    is_vesin_torch_available,
)
from deepmd.pt_expt.runtime import (
    env,
)

from ...seed import (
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

# Smooth DPA1 attention includes padded slots in the dense softmax but
# only physical neighbors in the graph softmax. This affects concat and
# strip embeddings. DPA2 compensates for padding and retains the tight bound.
KNOWN_GRAPH_DENSE_DIVERGENT = {"dpa1_smooth", "se_atten_v2"}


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
            return_mode: str = "extended",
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

    class Candidates(DefaultNeighborList):
        def build(
            self,
            coord: torch.Tensor,
            atype: torch.Tensor,
            box: torch.Tensor | None,
            rcut: float,
            sel: list[int],
            return_mode: str = "extended",
            pair_excl: PairExcludeMask | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            rows = atype.new_full((*atype.shape, len(row)), -1)
            rows[0, 0] = atype.new_tensor(row)
            owners = torch.arange(atype.shape[1], device=atype.device)[None]
            return coord, atype, rows, owners

    points = torch.zeros((1, 5, 3), dtype=torch.float64)
    points[0, :, 0] = torch.arange(5)
    types = torch.tensor([[0, 0, 0, 1, 0]])
    graph = build_ranked_graph(
        points,
        types,
        None,
        3.5,
        sel,
        pair_excl=None,
        mixed_types=False,
        neighbor_list=Candidates(),
        sort_neighbors=sort_neighbors,
        edge_dtype=points.dtype,
        coord_dtype=points.dtype,
    )
    assert graph.edge_index[0, graph.edge_mask].tolist() == expected


requires_vesin = pytest.mark.skipif(
    not is_vesin_torch_available(), reason="vesin.torch is not installed"
)


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("multiframe", [False, True])
@requires_vesin
def test_builder_matches_default(periodic: bool, multiframe: bool) -> None:
    """Both array namespaces retain each frame's neighbors and input device."""
    coord, atype, box = _system(multiframe)
    box = box if periodic else None
    rcut, sel = 4.0, [20, 20, 8]
    ref_ext, _, ref_list, _ = DefaultNeighborList().build(coord, atype, box, rcut, sel)
    ext, _, nlist, _ = VesinNeighborList().build(coord, atype, box, rcut, sel)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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


@pytest.mark.parametrize("name", list(ALL_MODELS))  # descriptor family
@pytest.mark.parametrize("periodic", [False, True])  # non-PBC vs PBC
@requires_vesin
def test_dpmodel_equivalence(name: str, periodic: bool) -> None:
    """Energy / atomic energy (dpmodel) are invariant to the nlist strategy."""
    coord_np, atype_np, box_np = _system()
    box_np = box_np if periodic else None
    model_dict = ALL_MODELS[name]
    md = get_model_dp(copy.deepcopy(model_dict))
    r0 = md.call(coord_np, atype_np, box=box_np, neighbor_list=DefaultNeighborList())
    r1 = md.call(coord_np, atype_np, box=box_np, neighbor_list=VesinNeighborList())
    for k in ("energy", "atom_energy"):
        np.testing.assert_allclose(
            r0[k], r1[k], err_msg=f"{name} {k}", rtol=1e-9, atol=1e-9
        )


@pytest.mark.parametrize(
    ("name", "periodic", "multiframe"),
    [
        *((name, periodic, False) for name in ALL_MODELS for periodic in (False, True)),
        ("se_e2_a", True, True),
        ("dpa1", True, True),
    ],
)
@requires_vesin
def test_pt_expt_equivalence(name: str, periodic: bool, multiframe: bool) -> None:
    """Compare the explicit builders and the model's default dispatch."""
    coord, atype, box = _system(multiframe)
    model = get_model(copy.deepcopy(ALL_MODELS[name])).to(env.DEVICE).eval()
    positions = torch.as_tensor(coord, device=env.DEVICE)
    types = torch.as_tensor(atype, device=env.DEVICE)
    cell = torch.as_tensor(box, device=env.DEVICE) if periodic else None
    dense = model(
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
            dense[key], vesin[key], rtol=1e-9, atol=1e-9, msg=f"{name} {key}"
        )

    if periodic and not multiframe:
        default = model(
            positions.clone().requires_grad_(), types, box=cell, do_atomic_virial=True
        )
        rtol, atol = (
            (1e-3, 3e-5) if name in KNOWN_GRAPH_DENSE_DIVERGENT else (1e-10, 1e-12)
        )
        for key in ("energy", "force", "virial"):
            torch.testing.assert_close(
                default[key], dense[key], rtol=rtol, atol=atol, msg=f"{name} {key}"
            )


_PeriodicSystem = tuple[np.ndarray, np.ndarray, np.ndarray, float, list[int]]


def _make_dense_periodic_system() -> _PeriodicSystem:
    """128 random atoms in an 11 A box (~5,532 periodic ghost edges).

    Sits between _MIN_GHOSTS_FOR_DEDUP_CPU (4,096) and _MIN_GHOSTS_FOR_DEDUP_GPU
    (524,288), so the same typed fixture verifies default CPU deduplication,
    forced CUDA deduplication, and default CUDA direct-path skipping.
    """
    rng = np.random.default_rng(42)
    nloc, box_len = 128, 11.0
    coord_np = rng.uniform(0.0, box_len, size=(1, nloc, 3)).astype(np.float64)
    atype_np = (np.arange(nloc, dtype=np.int64) % 2)[None, :]
    box_np = (np.eye(3) * box_len).reshape(1, 9).astype(np.float64)
    return coord_np, atype_np, box_np, 6.0, [80, 80]


def _assert_matches_default_neighbor_dists(
    ec_v: torch.Tensor,
    nl_v: torch.Tensor,
    coord_np: np.ndarray,
    atype_np: np.ndarray,
    box_np: np.ndarray,
    rcut: float,
    sel: list[int],
) -> None:
    """Assert per-atom neighbor distances match DefaultNeighborList."""
    ec_d, _, nl_d, _ = DefaultNeighborList().build(
        coord_np, atype_np, box_np, rcut, sel
    )
    assert _per_atom_neighbor_dists(
        ec_v[0].cpu().numpy(), nl_v[0].cpu().numpy(), coord_np[0]
    ) == _per_atom_neighbor_dists(ec_d, nl_d[0], coord_np[0])


@pytest.mark.parametrize(
    "device_type",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
@requires_vesin
def test_vesin_builder_deduplicates_periodic_ghosts(device_type: str) -> None:
    """Periodic ghosts with identical (j, shift) must be materialized once."""
    from contextlib import (
        nullcontext,
    )
    from unittest.mock import (
        patch,
    )

    from deepmd.pt_expt.neighbor import vesin_neighbor_list as vnl

    coord_np, atype_np, box_np, rcut, sel = _make_dense_periodic_system()
    nloc = coord_np.shape[1]

    device = torch.device(device_type)
    coord_t = torch.tensor(coord_np, dtype=torch.float64, device=device)
    atype_t = torch.tensor(atype_np, dtype=torch.int64, device=device)
    box_t = torch.tensor(box_np, dtype=torch.float64, device=device)

    builder = VesinNeighborList()
    # Compare against raw periodic edge count from vesin search
    _, jj, ss = builder._search.compute(
        coord_t[0], box_t[0].reshape(3, 3), rcut, frame=0
    )
    out_mask = torch.any(ss != 0, dim=1)
    ghost_edges = int(out_mask.sum())
    uniq_pairs = torch.unique(
        torch.cat([jj[out_mask].unsqueeze(1), ss[out_mask]], dim=1), dim=0
    )
    assert ghost_edges >= vnl._MIN_GHOSTS_FOR_DEDUP_CPU
    assert ghost_edges > uniq_pairs.shape[0]

    # On CPU this crosses the default threshold naturally; on CUDA lower the
    # GPU threshold so the full CUDA dedup path is exercised on a compact box.
    ctx = (
        patch.object(vnl, "_MIN_GHOSTS_FOR_DEDUP_GPU", 1)
        if device_type != "cpu"
        else nullcontext()
    )
    with ctx:
        ec, ea, nl, mp = builder.build(coord_t, atype_t, box_t, rcut, sel)

    nall = ec.shape[1]
    assert ea.shape == (1, nall)
    assert mp.shape == (1, nall)
    assert torch.equal(ea[0], atype_t[0, mp[0]])
    assert nall == nloc + uniq_pairs.shape[0]
    assert nall < nloc + ghost_edges

    # Every ghost coordinate must be distinct (unique (j, S) image) and the
    # remapped neighbor list must reproduce DefaultNeighborList distances.
    ghost_coords = ec[0, nloc:]
    pdist = torch.cdist(ghost_coords, ghost_coords)
    pdist.fill_diagonal_(1.0)
    assert float(pdist.min()) > 1e-6
    _assert_matches_default_neighbor_dists(
        ec, nl, coord_np, atype_np, box_np, rcut, sel
    )


def test_vesin_deduplicate_ghosts_large_shift_fallback() -> None:
    """Bit-packed fast path, 2D fallback, and empty-input guard must all agree."""
    from deepmd.pt_expt.neighbor.vesin_neighbor_list import (
        _deduplicate_ghosts,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Empty ghost tensors must return empty outputs cleanly without reducing max().
    empty_j = torch.empty((0,), dtype=torch.int64, device=device)
    empty_s = torch.empty((0, 3), dtype=torch.int64, device=device)
    uj_e, us_e, inv_e = _deduplicate_ghosts(empty_j, empty_s, nloc=10)
    assert uj_e.shape == (0,)
    assert us_e.shape == (0, 3)
    assert inv_e.shape == (0,)

    # Out-of-range shifts (|s| >= 512) trigger the 2D fallback automatically.
    ghost_j = torch.tensor([0, 3, 0, 5, 3, 5], dtype=torch.int64, device=device)
    ghost_s = torch.tensor(
        [
            [-1, 0, 1],
            [0, -1, 0],
            [-1, 0, 1],
            [600, -700, 12],
            [0, -1, 0],
            [600, -700, 12],
        ],
        dtype=torch.int64,
        device=device,
    )
    uj, us, inv = _deduplicate_ghosts(ghost_j, ghost_s, nloc=10)
    assert uj.shape[0] == 3
    torch.testing.assert_close(uj[inv], ghost_j)
    torch.testing.assert_close(us[inv], ghost_s)

    # Verify exact agreement between bit-packed path and 2D fallback triggered via
    # large logical nloc (>= 2^33) on normal shifts (without any test-only kwarg).
    ghost_s_small = torch.tensor(
        [[-1, 0, 1], [0, -1, 0], [-1, 0, 1], [1, -1, 2], [0, -1, 0], [1, -1, 2]],
        dtype=torch.int64,
        device=device,
    )
    uj_fast, us_fast, inv_fast = _deduplicate_ghosts(ghost_j, ghost_s_small, nloc=10)
    uj_fb, us_fb, inv_fb = _deduplicate_ghosts(ghost_j, ghost_s_small, nloc=1 << 33)
    assert uj_fast.shape[0] == uj_fb.shape[0] == 3
    torch.testing.assert_close(uj_fast[inv_fast], ghost_j)
    torch.testing.assert_close(us_fast[inv_fast], ghost_s_small)
    torch.testing.assert_close(uj_fb[inv_fb], ghost_j)
    torch.testing.assert_close(us_fb[inv_fb], ghost_s_small)


@requires_vesin
def test_vesin_builder_dedup_preserves_gradients_and_box_virial() -> None:
    """Deduplicating shared ghosts preserves exact forces and box virials via autograd."""
    from unittest.mock import (
        patch,
    )

    from deepmd.pt_expt.neighbor import vesin_neighbor_list as vnl

    rng = np.random.default_rng(7)
    nloc = 48
    box_len = 9.0
    coord_np = rng.uniform(0.0, box_len, size=(1, nloc, 3)).astype(np.float64)
    atype_np = rng.integers(0, 2, size=(1, nloc), dtype=np.int64)
    box_np = (np.eye(3) * box_len).reshape(1, 9).astype(np.float64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coord_d = torch.tensor(
        coord_np, dtype=torch.float64, device=device, requires_grad=True
    )
    coord_v = torch.tensor(
        coord_np, dtype=torch.float64, device=device, requires_grad=True
    )
    atype_t = torch.tensor(atype_np, dtype=torch.int64, device=device)
    box_d = torch.tensor(box_np, dtype=torch.float64, device=device, requires_grad=True)
    box_v = torch.tensor(box_np, dtype=torch.float64, device=device, requires_grad=True)

    rcut, sel = 5.0, [80, 80]
    ec_d, _, nl_d, _ = DefaultNeighborList().build(coord_d, atype_t, box_d, rcut, sel)
    builder = VesinNeighborList()
    _, _, ss = builder._search.compute(
        coord_v[0].detach(), box_v[0].detach().reshape(3, 3), rcut, frame=0
    )
    ghost_edges = int(torch.any(ss != 0, dim=1).sum())
    with (
        patch.object(vnl, "_MIN_GHOSTS_FOR_DEDUP_CPU", 1),
        patch.object(vnl, "_MIN_GHOSTS_FOR_DEDUP_GPU", 1),
    ):
        ec_v, _, nl_v, _ = builder.build(coord_v, atype_t, box_v, rcut, sel)
    assert ec_v.shape[1] < nloc + ghost_edges

    def _pair_energy(
        ec: torch.Tensor, nl: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        valid = nl >= 0
        idx = torch.where(valid, nl, torch.zeros_like(nl))
        diff = ec[0, idx[0]] - c[0, :, None, :]
        r2 = (diff * diff).sum(dim=-1)
        return torch.where(valid[0], torch.exp(-0.25 * r2), torch.zeros_like(r2)).sum()

    e_d = _pair_energy(ec_d, nl_d, coord_d)
    e_v = _pair_energy(ec_v, nl_v, coord_v)
    np.testing.assert_allclose(e_v.item(), e_d.item(), rtol=1e-12, atol=1e-12)

    gc_d, gb_d = torch.autograd.grad(e_d, (coord_d, box_d))
    gc_v, gb_v = torch.autograd.grad(e_v, (coord_v, box_v))
    np.testing.assert_allclose(
        gc_v.detach().cpu().numpy(), gc_d.detach().cpu().numpy(), rtol=1e-11, atol=1e-11
    )
    np.testing.assert_allclose(
        gb_v.detach().cpu().numpy(), gb_d.detach().cpu().numpy(), rtol=1e-11, atol=1e-11
    )


def _make_below_threshold_system(case: str) -> _PeriodicSystem:
    """Build representative periodic fixtures below the per-device dedup threshold."""
    if case == "cpu_random_14A":
        # 48 atoms in a 14 A box -> 290 periodic ghost edges (nloc < nghost < CPU threshold).
        rng = np.random.default_rng(42)
        nloc, box_len = 48, 14.0
        coord_np = rng.uniform(0.0, box_len, size=(1, nloc, 3)).astype(np.float64)
        atype_np = (np.arange(nloc, dtype=np.int64) % 2)[None, :]
        box_np = (np.eye(3) * box_len).reshape(1, 9).astype(np.float64)
        return coord_np, atype_np, box_np, 6.0, [46, 92]
    if case == "cpu_isolated_dimers":
        # 128 isolated dimers straddling x=0/L -> 256 local atoms, 256 shifted edges.
        n_dimers, box_len = 128, 14.0
        coord_np = np.zeros((1, 2 * n_dimers, 3), dtype=np.float64)
        for k in range(n_dimers):
            y = box_len * (k + 0.5)
            coord_np[0, 2 * k] = (0.8, y, 7.0)
            coord_np[0, 2 * k + 1] = (13.2, y, 7.0)
        atype_np = np.tile(np.array([0, 1], dtype=np.int64), n_dimers)[None, :]
        box_np = np.diag([box_len, box_len * n_dimers, box_len]).reshape(1, 9)
        return coord_np, atype_np, box_np, 6.0, [20, 20]
    if case == "gpu_between_cpu_and_gpu_thresholds":
        return _make_dense_periodic_system()
    raise ValueError(f"Unknown case: {case}")


@pytest.mark.parametrize(
    ("case", "device_type"),
    [
        ("cpu_random_14A", "cpu"),
        ("cpu_isolated_dimers", "cpu"),
        pytest.param(
            "gpu_between_cpu_and_gpu_thresholds",
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
@requires_vesin
def test_vesin_builder_skips_dedup_below_threshold(case: str, device_type: str) -> None:
    """Systems below the device-specific threshold keep the direct per-edge path."""
    from unittest.mock import (
        patch,
    )

    from deepmd.pt_expt.neighbor import vesin_neighbor_list as vnl

    coord_np, atype_np, box_np, rcut, sel = _make_below_threshold_system(case)
    nloc = coord_np.shape[1]
    device = torch.device(device_type)
    coord_t = torch.tensor(coord_np, dtype=torch.float64, device=device)
    atype_t = torch.tensor(atype_np, dtype=torch.int64, device=device)
    box_t = torch.tensor(box_np, dtype=torch.float64, device=device)

    builder = VesinNeighborList()
    _, _, ss = builder._search.compute(
        coord_t[0], box_t[0].reshape(3, 3), rcut, frame=0
    )
    ghost_edges = int(torch.any(ss != 0, dim=1).sum())
    threshold = (
        vnl._MIN_GHOSTS_FOR_DEDUP_CPU
        if device_type == "cpu"
        else vnl._MIN_GHOSTS_FOR_DEDUP_GPU
    )
    assert 0 < ghost_edges < threshold
    if case == "cpu_random_14A":
        assert ghost_edges > nloc
    elif case == "gpu_between_cpu_and_gpu_thresholds":
        assert ghost_edges >= vnl._MIN_GHOSTS_FOR_DEDUP_CPU

    with patch.object(
        vnl,
        "_deduplicate_ghosts",
        side_effect=AssertionError(f"dedup should be skipped for {case}"),
    ):
        ec_v, _, nl_v, _ = builder.build(coord_t, atype_t, box_t, rcut, sel)

    assert ec_v.shape[1] == nloc + ghost_edges
    _assert_matches_default_neighbor_dists(
        ec_v, nl_v, coord_np, atype_np, box_np, rcut, sel
    )
