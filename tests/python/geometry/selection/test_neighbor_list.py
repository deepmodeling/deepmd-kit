# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.atomistic.neighbors import (
    NeighborList,
    SelectedTypeSlots,
    validate_selected_rows,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.neighbor.local.dense import (
    build_bounded_graph,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.neighbor.local.neighborhood import (
    AtomicNeighborhood,
    BoundedGeometry,
    local_graph,
    select_ranked_graph,
    selected_slots,
)
from deepmd.dpmodel.neighbor.local.selection import (
    mixed_slots,
    rank_candidate_rows,
    ranked_graph_view,
    type_slots,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
    build_ranked_graph,
)
from deepmd.execution.geometry.candidates import (
    CandidateRows,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.execution.response.edges import (
    edge_force_virial,
)
from deepmd.execution.search.dense import (
    DefaultNeighborList,
    build_neighbor_list,
    extend_input_and_build_neighbor_list,
)
from deepmd.execution.search.nvalchemi_availability import (
    is_nv_available,
)
from deepmd.execution.search.nvalchemi_matrix import (
    NvNeighborList,
)
from deepmd.execution.search.vesin import (
    VesinNeighborList,
    VesinNeighborSearch,
    is_vesin_torch_available,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.graphs import (
    FixedNeighbors,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)

_RADIAL = {
    "type": "se_e2_r",
    "sel": [20, 20, 8],
    "rcut_smth": 0.5,
    "rcut": 4.0,
    "neuron": [6, 12],
    "resnet_dt": False,
    "seed": 1,
}

_ANGULAR = {**_RADIAL, "type": "se_e2_a", "axis_neuron": 4}

_ATTENTION = {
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
    "seed": 1,
}

_DPA1 = {
    **_ATTENTION,
    "type": "se_atten",
    "scaling_factor": 1.0,
    "normalize": False,
    "temperature": 1.0,
    "set_davg_zero": True,
    "type_one_side": True,
}

DESCRIPTORS = {
    "se_e2_a": _ANGULAR,
    "se_r": _RADIAL,
    "se_e3": {**_RADIAL, "type": "se_e3", "sel": [12, 12, 4]},
    "dpa1": {**_DPA1, "smooth_type_embedding": False},
    "dpa1_smooth": {**_DPA1, "smooth_type_embedding": True},
    "se_atten_v2": {**_ATTENTION, "type": "se_atten_v2", "set_davg_zero": False},
    "dpa2": {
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
    "dpa3": {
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
    "hybrid": {"type": "hybrid", "list": [copy.deepcopy(_ANGULAR), _RADIAL]},
}


def model_config(name: str) -> dict:
    """Give each model independent descriptor settings and the same energy head."""
    return {
        "type_map": ["O", "H", "B"],
        "descriptor": copy.deepcopy(DESCRIPTORS[name]),
        "fitting_net": {"neuron": [8, 8], "resnet_dt": True, "seed": 1},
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


def _selected_images(
    positions: np.ndarray | torch.Tensor,
    types: np.ndarray | torch.Tensor,
    rows: np.ndarray | torch.Tensor,
    owners: np.ndarray | torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Inspect every occupied and vacant slot independently of ghost numbering."""
    positions, types, rows, owners = (
        torch.as_tensor(x) for x in (positions, types, rows, owners)
    )
    occupied = rows >= 0
    frame, center, slot = torch.where(occupied)
    image = rows[frame, center, slot]
    return (
        occupied,
        owners[frame, image],
        types[frame, image],
        positions[frame, image] - positions[frame, center],
    )


def test_translated_cutoff_survives_cell_binning() -> None:
    """The final pair straddles two rounded grid boundaries in float32."""
    coords = np.zeros((2, 256, 3), dtype=np.float32)
    coords[:, :3, 0] = [-13.9, -1.9000002, 4.0999994]
    coords[1, 2, 0] = 4.100001
    types = np.full(coords.shape[:2], -1, dtype=np.int64)
    types[:, :3] = 0
    _, _, rows, _ = DefaultNeighborList().build(coords, types, None, 6.0, [4])
    np.testing.assert_array_equal(rows[0, :3, 0], [-1, 2, 1])
    np.testing.assert_array_equal(rows[1], -1)
    graph = build_bounded_graph(coords, types, None, 6.0, 4, edge_dtype=coords.dtype)
    np.testing.assert_array_equal(graph.edge_index, [[2, 1], [1, 2]])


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
    unmasked = build({**config, "pair_exclude_types": []}).atomic_model
    assert unmasked.get_pair_exclude_types() == []
    assert unmasked.pair_excl is None
    model = build(config).to(default_device())
    atomic = model.atomic_model
    reference_model = type(atomic).deserialize(atomic.serialize())
    for component in (atomic, reference_model):
        np.testing.assert_array_equal(component.get_pair_exclude_types(), [[0, 1]])
        assert {tuple(pair) for pair in component.pair_excl.get_exclude_types()} == {
            (0, 1),
            (1, 0),
        }
    coord = np.zeros((1, 5, 3))
    coord[0, :, 0] = [0, 0.5, 1, -1, 0]
    types = np.array([[0, 1, 0, 0, -1]])
    providers: list[NeighborList | None] = [None, DefaultNeighborList()]
    if is_vesin_torch_available(default_device()):
        providers.append(VesinNeighborList())
    if is_nv_available(default_device()):
        providers.append(NvNeighborList())
    for provider in providers:
        batch = build_batch_graph(
            model,
            None,
            torch.as_tensor(coord, device=default_device()),
            torch.as_tensor(types, device=default_device()),
            None,
            None,
            neighbor_list=provider,
        )
        graphs = [batch.graph]
        if provider is None or isinstance(provider, DefaultNeighborList):
            reference, _, _ = local_graph(
                reference_model, coord, types, None, neighbor_list=provider
            )
            graphs.append(reference)
        for graph in graphs:
            slots = mixed_slots(graph, 5)
            assert slots.count[0] == 1
            assert slots.slot[0] == 1
            assert graph.edge_index[0, slots.edges[0]] == 2
            assert slots.count[4] == 0
        # Unsaturated mixed rows with exclusions keep distance-ranked holes,
        # while phantom sites never occupy a slot or create a hole.
        for excl, expected_slots in (
            (atomic.pair_excl, [1, 2]),
            (None, [0, 1, 2]),
        ):
            graph = build_ranked_graph(
                BoundedGeometry(
                    1.1,
                    (6,),
                    True,
                    pair_excl=excl,
                    edge_precision="float64",
                ),
                torch.as_tensor(coord, device=default_device()),
                torch.as_tensor(types, device=default_device()),
                None,
                neighbor_list=provider,
            )
            slots = mixed_slots(graph, 5)
            assert slots.slot[: len(expected_slots)].tolist() == expected_slots
            assert slots.count[4] == 0
            if excl is None:
                assert bool(graph.edge_mask.all())


@pytest.mark.parametrize(
    ("sort_neighbors", "mixed_types"), [(False, True), (True, True), (False, False)]
)
@pytest.mark.parametrize("with_csr", [False, True])
def test_selected_image_slots(
    sort_neighbors: bool, mixed_types: bool, with_csr: bool
) -> None:
    """An external gap preserves a mixed slot without consuming a type quota."""
    points = torch.zeros((1, 3, 3), dtype=torch.float64)
    points[0, :, 0] = points.new_tensor([torch.nan, 0.1, 1.9])
    types = torch.tensor([[-1, 0, 0]])
    cell = torch.eye(3, dtype=points.dtype)[None] * 2
    owners = np.array([[0, 1, 2, 2]])
    image = points[:, 2:3] - cell[:, :1]
    provider = FixedNeighbors(
        torch.cat((points, image), dim=1).numpy(),
        types.numpy()[:, owners[0]],
        np.array([[[-1, -1], [-1, 3], [-1, -1]]]),
        owners,
    )
    graph = build_ranked_graph(
        BoundedGeometry(
            1.0,
            (2,) if mixed_types else (1, 1),
            mixed_types,
            sort_neighbors=sort_neighbors,
            edge_precision="float32",
        ),
        points,
        types,
        cell,
        neighbor_list=provider,
        with_csr=with_csr,
    )
    if mixed_types:
        slots = mixed_slots(graph, 3, preserve_holes=True)
        assert slots.slot.tolist() == [1]
    else:
        slots = next(type_slots(graph, types.flatten(), [1, 1]))
        assert slots.slot.tolist() == [0]
    assert graph.edge_index[:, slots.edges].tolist() == [[2], [1]]
    if with_csr:
        assert graph.destination_row_ptr.tolist() == [0, 0, 1, 1]
        torch.testing.assert_close(graph.destination_order[:1], slots.edges)
    physical = graph.selection.displacements
    torch.testing.assert_close(physical[slots.edges], points.new_tensor([[-0.2, 0, 0]]))
    for vector in (graph.edge_vec, physical):
        assert (vector[~graph.edge_mask] == 0).all()
    force, _, virial = edge_force_virial(
        torch.ones_like(physical),
        physical,
        graph.edge_index,
        graph.edge_mask,
        graph.n_node,
    )
    torch.testing.assert_close(force[:, 0], points.new_tensor([0.0, 1.0, -1.0]))
    torch.testing.assert_close(virial[0, :, 0], points.new_full((3,), 0.2))


class _SpeciesRows(NeighborList):
    def __init__(self, rows: torch.Tensor) -> None:
        self.rows = rows

    def _build(
        self,
        coord: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None,
        rcut: float,
        sel: list[int],
    ) -> SelectedTypeSlots:
        owners = torch.arange(atype.shape[1], device=atype.device)[None]
        return SelectedTypeSlots(coord, atype, self.rows, owners)


@pytest.mark.parametrize("name", ["se_r", "se_e2_a", "se_e3"])
@pytest.mark.parametrize("sel", [[2], [1, 0, 2]])
def test_final_species_slots(name: str, sel: list[int]) -> None:
    """Real and vacant statistics use the physical columns, including for one type."""
    config = model_config(name)
    config["type_map"] = config["type_map"][: len(sel)]
    config["descriptor"].update(sel=sel, precision="float64")
    model = build(config).to(default_device()).eval()
    atomic = model.atomic_model
    layout = selected_slots(AtomicNeighborhood(atomic, True))
    assert layout == tuple(sel)
    descriptor = model.get_descriptor()
    mean, scale = descriptor.get_stat_mean_and_stddev()
    mean[:] = 0.1
    mean[:, -1] = 0.4
    scale[:, -1] = 2
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]],
        dtype=torch.float64,
        device=default_device(),
        requires_grad=True,
    )
    types = torch.tensor([[0, len(sel) - 1]], device=default_device())
    width = sum(sel)
    rows = types.new_full((1, 2, width), -1)
    rows[0, 0, -1] = 1
    rows[0, 1, 0] = 0
    # The dense descriptor reads the exact supplied matrix independently
    # of graph construction and of the reduction over vacant intervals.
    expected = descriptor(coord, types, rows)[0][0]
    (gradient,) = torch.autograd.grad(expected.sum(), coord)
    assert gradient.abs().max() > 0
    external = _SpeciesRows(rows)
    physical = CandidateRows(
        types.new_tensor([0, width, 2 * width]),
        rows.flatten(),
        types.new_zeros((2 * width, 3)),
        None,
        neighbor_slots=layout,
    )
    for inputs in ({"neighbor_list": external}, {"candidates": physical}):
        graph, flat, _ = local_graph(atomic, coord, types, None, **inputs)
        actual = descriptor.call_graph(graph, flat).invariant
        torch.testing.assert_close(actual, expected)
        (pullback,) = torch.autograd.grad(actual.sum(), coord)
        torch.testing.assert_close(pullback, gradient)


def test_selected_hybrid_parent() -> None:
    """Species children allocate from all parent columns after a mixed vacancy."""
    config = model_config("hybrid")
    for child in config["descriptor"]["list"]:
        child["sel"] = [1, 1, 1]
    atomic = build(config).to(default_device()).eval().atomic_model
    layout = selected_slots(AtomicNeighborhood(atomic, True))
    assert layout == (3,)
    types = torch.tensor([[0, 0, 1]], device=default_device())
    coord = torch.zeros((1, 3, 3), dtype=torch.float64, device=default_device())
    coord[0, :, 0] = coord.new_tensor([0, 1, 2])
    rows = CandidateRows(
        types.new_tensor([0, 3, 6, 9]),
        types.new_tensor([1, -1, 2, -1, -1, -1, -1, -1, -1]),
        types.new_zeros((9, 3)),
        None,
        neighbor_slots=layout,
    )
    graph, flat, _ = local_graph(atomic, coord, types, None, candidates=rows)
    assert mixed_slots(graph, 3).slot.tolist() == [0, 2]
    child = ranked_graph_view(graph, 3, precision=None, prefix=False)
    blocks = tuple(type_slots(child, flat, [1, 1, 1]))
    assert [group.slot.tolist() for group in blocks] == [[0], [0], []]


def test_selected_row_validation() -> None:
    """Reject invalid records before gathering and recheck borrowed rows on reuse."""
    types = torch.tensor([[0, 1, -1], [1, 0, 0]], device=default_device())
    source = types.new_full((12,), -1)
    shifts = types.new_zeros((12, 3))
    offsets = torch.arange(0, 13, 2, device=default_device())

    def check() -> None:
        validate_selected_rows(offsets, source, shifts, types, True, (1, 1))

    for invalid in (-2, 0, 2, 3, 6):
        source[1] = invalid
        with pytest.raises(ValueError):
            check()
    source[1] = 1
    shifts[0, 0] = 1
    with pytest.raises(ValueError):
        check()
    shifts[0, 0] = 0
    offsets[1] = 1
    with pytest.raises(ValueError):
        check()
    offsets[1] = 2
    check()


@pytest.mark.parametrize(
    ("row", "sel", "selected", "expected"),
    [
        ([5, 1], [1, 0], False, [1]),
        ([0, 2, 1], [1, 0], False, [1]),
        ([1, 2, 3], [1, 1], False, [1]),
        ([4, 1], [2, 0], False, [1]),
        ([2, 1], [1, 1], True, [2]),
        ([2, 1], [1, 1], False, [1]),
    ],
)
def test_external_candidate_selection(
    row: list[int], sel: list[int], selected: bool, expected: list[int]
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
        points.numpy(),
        types.numpy(),
        rows,
        np.arange(types.shape[1])[None],
        selected=selected,
    )
    graph = build_ranked_graph(
        BoundedGeometry(
            3.5,
            tuple(sel),
            False,
            edge_precision="float64",
        ),
        points,
        types,
        None,
        neighbor_list=provider,
    )
    assert graph.edge_index[0, graph.edge_mask].tolist() == expected


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_extended_images_at_a_rounded_face(dtype: type) -> None:
    """Rounded translations of a wrapped owner retain their integer shell."""
    coord = np.zeros((1, 2, 3), dtype=dtype)
    coord[0, 0, 0] = np.nextafter(dtype(1), dtype(0))
    types = np.zeros((1, 2), dtype=np.int64)
    box = np.diag([1, 4, 4])[None].astype(dtype)
    shifts = [0, -1, 1, -2, 2]
    positions = np.concatenate([coord + n * box[:, :1] for n in shifts], axis=1)
    owners = np.tile(np.arange(2), (1, len(shifts)))
    rows = np.tile(np.arange(10), (1, 2, 1))
    provider = FixedNeighbors(
        positions, np.zeros_like(owners), rows, owners, selected=False
    )
    spec = BoundedGeometry(1.0, (10,), True)
    full = select_ranked_graph(spec, coord, types, box)
    assert full.edge_index.shape == (2, 8)
    external = select_ranked_graph(spec, coord, types, box, neighbor_list=provider)
    np.testing.assert_array_equal(external.edge_index, full.edge_index)
    np.testing.assert_array_equal(external.edge_vec, full.edge_vec)


def test_external_ties_before_pair_exclusions() -> None:
    """An equal-distance image wins by cell, then owner, before exclusions."""
    # Every center is one cell from its counterpart in the other frame.
    # At center 0, row 1 is shifted by -1. Rows 2 and 3 have shift zero.
    # Row 3 wins because it represents owner 1, before owner 2.
    positions = np.zeros((2, 4, 3))
    positions[:, :, 0] = [[0, -1, 0, 1], [2, 1, 2, 3]]
    positions[:, 2, 1] = 1
    types = np.array([[0, 1, 0, 1]] * 2)
    rows = np.full((2, 3, 3), -1)
    rows[:, 0] = [[1, 2, 3], [2, 3, 1]]
    provider = FixedNeighbors(
        positions, types, rows, np.array([[0, 1, 2, 1]] * 2), selected=False
    )
    coord = torch.as_tensor(positions[:, :3], device=default_device())
    cell = torch.diag(coord.new_tensor([2, 8, 8])).repeat(2, 1, 1)
    graph = build_ranked_graph(
        BoundedGeometry(
            1.5,
            (1,),
            True,
            pair_excl=PairExclusions(2, [(0, 1)]),
            edge_precision="float32",
        ),
        coord,
        torch.as_tensor(types[:, :3], device=coord.device),
        cell,
        neighbor_list=provider,
    )
    assert graph.edge_index.tolist() == [[1, 4], [0, 3]]
    assert graph.edge_vec.tolist() == [[1, 0, 0]] * 2
    assert not graph.edge_mask.any()


requires_vesin = pytest.mark.skipif(
    not is_vesin_torch_available(), reason="vesin.torch is not installed"
)

requires_device_vesin = pytest.mark.skipif(
    not is_vesin_torch_available(default_device()),
    reason="Vesin is unavailable on this device",
)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("numpy", marks=requires_vesin),
        pytest.param("torch", marks=requires_device_vesin),
    ],
)
@pytest.mark.parametrize(
    "periodic", [False, True], ids=["single-open", "batch-varying-cell"]
)
def test_builder_matches_default(backend: str, periodic: bool) -> None:
    coord, atype, box = _system(multiframe=periodic)
    box = box if periodic else None
    rcut, sel = 4.0, [20, 20, 8]
    reference = DefaultNeighborList().build(coord, atype, box, rcut, sel)
    if backend == "numpy":
        actual = VesinNeighborList().build(coord, atype, box, rcut, sel)
        assert all(isinstance(value, np.ndarray) for value in actual)
    else:
        points = torch.as_tensor(coord, device=default_device())
        tensors = VesinNeighborList().build(
            points,
            torch.as_tensor(atype, device=default_device()),
            None if box is None else torch.as_tensor(box, device=default_device()),
            rcut,
            sel,
        )
        assert all(tensor.device == points.device for tensor in tensors)
        actual = tuple(tensor.cpu().numpy() for tensor in tensors)
    torch.testing.assert_close(
        _selected_images(*actual), _selected_images(*reference), rtol=0, atol=1e-14
    )


@pytest.mark.parametrize("periodic", [False, True])
def test_builder_empty_system(periodic: bool) -> None:
    """Empty frames retain a zero-width atom axis without invoking Vesin."""
    coord = np.zeros((1, 0, 3), dtype=np.float64)
    atype = np.zeros((1, 0), dtype=np.int64)
    box = (np.eye(3) * 10.0).reshape(1, 9).astype(np.float64) if periodic else None
    sel = [20, 20, 8]
    search = VesinNeighborSearch()
    with patch.object(search, "compute", side_effect=AssertionError):
        ec, ea, nl, mp = VesinNeighborList(search=search).build(
            coord, atype, box, 4.0, sel
        )
    assert ec.shape == (1, 0, 3)
    assert ea.shape == (1, 0)
    assert nl.shape == (1, 0, sum(sel))
    assert mp.shape == (1, 0)


def test_provider_cannot_change_full_neighborhood() -> None:
    """A model supporting both policies must honor its selected full cutoff."""
    model = build(model_config("dpa1_smooth")).to(default_device()).eval()
    args = tuple(torch.as_tensor(a, device=default_device()) for a in _system())
    assert build_batch_graph(model, "dense", *args, None).graph.selection is None
    with pytest.raises(ValueError, match="full neighbor graph"):
        forward_graph(model, *args, neighbor_list=DefaultNeighborList())


_PERIODIC_MODELS = [pytest.param((name, True, False), id=name) for name in DESCRIPTORS]


@pytest.fixture(scope="module")
def predictions(request: pytest.FixtureRequest) -> tuple:
    """Evaluate the bounded reference once for each model and geometry."""
    name, periodic, multiframe = request.param
    coord, atype, box = _system(multiframe)
    model = build(model_config(name)).to(default_device()).eval()
    positions = torch.as_tensor(coord, device=default_device())
    types = torch.as_tensor(atype, device=default_device())
    cell = torch.as_tensor(box, device=default_device()) if periodic else None

    def evaluate(**kwargs: NeighborList) -> dict[str, torch.Tensor]:
        return forward_graph(
            model,
            positions.clone().requires_grad_(),
            types,
            box=cell,
            do_atomic_virial=True,
            **kwargs,
        )

    default = evaluate()
    model.restore_neighborhood(True)
    return name, evaluate, evaluate(neighbor_list=DefaultNeighborList()), default


@pytest.mark.parametrize(
    "predictions",
    [case for case in _PERIODIC_MODELS if case.id not in VACANCY_SENSITIVE_ATTENTION],
    indirect=True,
)
def test_default_dispatch(predictions: tuple) -> None:
    name, _, bounded, default = predictions
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(
            default[key], bounded[key], rtol=1e-10, atol=1e-12, msg=f"{name} {key}"
        )


@pytest.mark.parametrize(
    "predictions",
    [
        *_PERIODIC_MODELS,
        pytest.param(("se_e2_a", True, True), id="se_e2_a-periodic-batch"),
        pytest.param(("dpa1", False, True), id="dpa1-open-batch"),
        pytest.param(("dpa1_smooth", False, False), id="dpa1-smooth-open"),
        pytest.param(("hybrid", False, False), id="hybrid-open"),
    ],
    indirect=True,
)
@requires_device_vesin
def test_vesin_predictions(predictions: tuple) -> None:
    name, evaluate, bounded, _ = predictions
    vesin = evaluate(neighbor_list=VesinNeighborList())
    for key in ("energy", "atom_energy", "force", "virial", "atom_virial"):
        torch.testing.assert_close(
            bounded[key], vesin[key], rtol=1e-9, atol=1e-9, msg=f"{name} {key}"
        )


@pytest.mark.parametrize(
    "provider",
    [
        DefaultNeighborList,
        pytest.param(
            NvNeighborList,
            marks=pytest.mark.skipif(
                not is_nv_available("cpu"), reason="NVALCHEMI CPU search unavailable"
            ),
        ),
        pytest.param(VesinNeighborList, marks=requires_vesin),
    ],
)
def test_provider_applies_exclusions_after_the_limit(
    provider: type[NeighborList],
) -> None:
    coord = torch.zeros((1, 4, 3), dtype=torch.float64)
    coord[0, :, 0] = torch.arange(4)
    types = torch.tensor([[0, 1, 0, 0]])
    pairs = PairExclusions(2, [(0, 1)])
    _, extended_types, rows, _ = provider().build(
        coord, types, None, 3.5, [2], pair_excl=pairs
    )
    np.testing.assert_array_equal(extended_types, types)
    np.testing.assert_array_equal(rows[0, 0], [-1, 2])
    selected = build_neighbor_list(
        coord, types, 4, 3.5, [2], distinguish_types=False, pair_excl=pairs
    )
    np.testing.assert_array_equal(selected[0, 0], [-1, 2])
    # Unsaturated rows still rank by distance before exclusions leave holes.
    unsat_coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [10.0, 0.0, 0.0]]],
        dtype=torch.float64,
    )
    unsat_types = torch.tensor([[0, 0, 1, 0]])
    _, _, unsat_rows, _ = provider().build(
        unsat_coord, unsat_types, None, 3.5, [4], pair_excl=pairs
    )
    np.testing.assert_array_equal(unsat_rows[0, 0], [-1, 1, -1, -1])


def test_wide_shift_tie_at_the_last_slot() -> None:
    """The eighth shell of self images straddles the cap in a thin cell."""
    shifts = np.zeros((42, 3), dtype=np.int64)
    shifts[:, 0] = np.repeat(np.arange(10, -11, -1), 2)
    owners = np.tile([0, 1], 21)
    points = np.array([[0.0, 0.0, 0.0], [0.1, 0.2, 0.0]])
    vectors = points[owners] + shifts @ np.diag([0.5, 12.0, 12.0])
    keep = np.any(vectors != 0, axis=1)
    ids, slots = rank_candidate_rows(
        np.linalg.norm(vectors[keep], axis=1),
        np.array([keep.sum()]),
        31,
        5.1,
        owners=owners[keep],
        shifts=shifts[keep],
    )
    np.testing.assert_array_equal(slots, np.arange(31))
    selected = vectors[keep][ids]
    np.testing.assert_array_equal(selected[-1], [-4, 0, 0])
    assert not np.any(np.all(selected == [4, 0, 0], axis=1))


@pytest.mark.parametrize(
    "backend",
    [
        "native",
        pytest.param("vesin", marks=requires_vesin),
        pytest.param("vesin-sorted", marks=requires_vesin),
        pytest.param(
            "nv",
            marks=pytest.mark.skipif(
                not is_nv_available("cpu"), reason="NVALCHEMI CPU search unavailable"
            ),
        ),
    ],
)
def test_canonical_tie_break_by_shift_shell_and_owner(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Equal distances select the same images for every bounded provider."""
    if backend == "native":
        # Exercise cell bins on the same small geometries as the dense reference.
        monkeypatch.setattr(
            "deepmd.dpmodel.neighbor.local.bins.supports_cell_list",
            lambda *args, **kwargs: True,
        )
        provider = DefaultNeighborList()
    elif backend == "nv":
        provider = NvNeighborList()
    else:
        provider = VesinNeighborList(
            search=VesinNeighborSearch(sorted=backend == "vesin-sorted")
        )

    # Unwrapped coordinates: local shell (0, 0, 0) precedes shifted shell
    #    (-1, 0, 0) even when the shifted image has a smaller owner index.
    box = np.diag([4.0, 8.0, 8.0])[None]
    unwrapped = np.array(
        [[[8.0, 0.0, 0.0], [-11.0, 0.0, 0.0], [7.0, 0.0, 0.0], [0.0, -15.0, 0.0]]]
    )
    atype = np.array([[0, 1, 0, 1]], dtype=np.int64)
    # Skew cell 4-way tie at body center: wrapping must preserve exact ties
    #    so shell-1 (0, -1, 0) beats (0, 0, -1) and shell-2 images.
    skew = np.array([[[2.0, 0.0, 0.0], [0.5, 3.0, 0.0], [0.5, 0.5, 3.0]]])
    skew_coord = np.stack((np.zeros(3), skew[0].sum(axis=0) / 2))[None]
    skew_type = np.zeros((1, 2), dtype=np.int64)
    # The eighth self image crosses the packed lattice key range.
    thin = np.diag([0.5, 12.0, 12.0])[None]
    thin_coord = np.array([[[0.0, 0.0, 0.0], [0.1, 0.2, 0.0]]])
    thin_type = np.array([[0, 1]], dtype=np.int64)

    cases = [
        (unwrapped, atype, box, 2.5, [1, 1], False, False),
        # With room for every image, rank still selects the statistics slot.
        (unwrapped, atype, box, 2.5, [12], True, False),
        # Self images exactly at the cutoff survive the strict search.
        (np.zeros((1, 1, 3)), skew_type[:, :1], np.eye(3)[None], 1.0, [6], True, False),
        (skew_coord, skew_type, skew, 2.25, [3], True, False),
        # The last slot separates shifts (0, 2, 0) and (1, -3, 0).
        # Rounding the three translated lattice components separately
        # can reverse their distance order.
        (
            np.array([[[5.7125, 0.75, -2.0], [2.8375, 0.25, -2.0]]]),
            skew_type,
            np.array([[[7.15, 1, 0], [1.4, 0, 0], [0, 0, -4]]]),
            0.55,
            [1],
            True,
            False,
        ),
        (thin_coord, thin_type, thin, 5.1, [31], True, True),
        (
            np.array([[[0, 0, 0], [0.25, 1.25, 0]]]),
            thin_type,
            np.diag([2.0, 7.0, 7.0])[None],
            4.0,
            [1, 1],
            False,
            False,
        ),
    ]
    for coord, types, cell, rcut, sel, mixed, sort_neighbors in cases:
        xt = torch.as_tensor(coord, dtype=torch.float64)
        at = torch.as_tensor(types, dtype=torch.int64)
        bt = torch.as_tensor(cell, dtype=torch.float64)
        args = xt, at, bt, rcut, sel
        spec = BoundedGeometry(
            rcut,
            tuple(sel),
            mixed,
            sort_neighbors=sort_neighbors,
            edge_precision="float64",
        )
        ref = build_ranked_graph(spec, xt, at, bt, method="dense")
        got = build_ranked_graph(spec, xt, at, bt, neighbor_list=provider)
        torch.testing.assert_close(got.edge_index, ref.edge_index)
        torch.testing.assert_close(got.edge_vec, ref.edge_vec, rtol=0, atol=1e-14)
        if sel == [1, 1] and types.shape[1] == 2:
            self_edges = got.edge_index[0] == got.edge_index[1]
            np.testing.assert_array_equal(
                got.edge_vec[self_edges].numpy(), [[-2, 0, 0]] * 2
            )

        if backend != "native":
            actual = _selected_images(*provider.build(*args))
            expected = _selected_images(*DefaultNeighborList().build(*args))
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-14)


def test_overcut_matches_canonical() -> None:
    config = model_config("se_r")
    config["descriptor"]["sel"] = [46, 92, 4]
    model = build(config).cpu().eval()
    coord = 5.5 * np.random.default_rng(20240131).random((1, 6, 3))
    atype = np.array([[0, 0, 1, 1, 2, 2]])
    cell = 6.0 * np.eye(3)[None]
    rcut = model.get_rcut()

    def candidates(radius: float) -> FixedNeighbors:
        positions, types, owners, rows = extend_input_and_build_neighbor_list(
            coord, atype, radius, sum(model.get_sel()), mixed_types=True, box=cell
        )
        return FixedNeighbors(positions, types, rows, owners)

    inputs = tuple(map(torch.from_numpy, (coord, atype, cell)))
    reference = forward_graph(model, *inputs, neighbor_list=candidates(rcut))
    extended = candidates(rcut + 2.0)
    center, slot = np.nonzero(extended.slots[0] >= 0)
    image = extended.slots[0, center, slot]
    displacement = extended.positions.reshape(-1, 3)[image] - coord[0, center]
    assert (np.linalg.norm(displacement, axis=1) > rcut).any()
    for rows in (extended.slots, extended.slots[..., ::-1]):
        provider = FixedNeighbors(
            extended.positions, extended.types, rows, extended.owners, selected=False
        )
        actual = forward_graph(model, *inputs, neighbor_list=provider)
        for key in ("energy", "atom_energy"):
            torch.testing.assert_close(
                actual[key], reference[key], rtol=1e-10, atol=1e-10
            )
