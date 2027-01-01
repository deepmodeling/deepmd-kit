# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare frozen graph predictions with the same weights in eager models."""

import copy
import zipfile
from pathlib import (
    Path,
)
from unittest import (
    mock,
)

import numpy as np
import pytest
import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.neighbor.canonical_graph import (
    validate_canonical_graph_shapes,
    validate_reciprocal_canonical_graph,
)
from deepmd.execution.neighbor.vesin.search import (
    is_vesin_torch_available,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.export.checkpoint import (
    export_checkpoint,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.infer.frames import (
    standardize_geometry,
)
from deepmd.infer.graph.verlet import (
    VerletCache,
)

from ...cases.models.dpa1 import (
    DPA1_CONFIG,
)
from ...cases.models.water_model import _config as _water_config
from ...cases.training.checkpoints import (
    _save_pt_checkpoint,
)
from ..support.energy import (
    _assert_energy_outputs,
)
from ..support.long_range import (
    _periodic_model,
)


def _build_system(
    natoms: int = 8, seed: int = 20240626
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center a cluster of variable size in an 18 Angstrom box."""
    rng = np.random.default_rng(seed)
    box_size = 18.0
    blob = rng.random((natoms, 3)) * 5.0 + box_size * 0.5 - 2.5
    coords = blob.reshape(1, natoms, 3)
    cells = (np.eye(3) * box_size).reshape(1, 9)
    # Alternate O/H types; both species present regardless of natoms.
    atype = np.array([i % 2 for i in range(natoms)], dtype=np.int32)
    return coords, cells, atype


def _eager_reference(
    model: torch.nn.Module,
    coords: np.ndarray,
    cells: np.ndarray | None,
    atype: np.ndarray,
    aparam: np.ndarray | None = None,
) -> dict[str, torch.Tensor]:
    """Evaluate the public forward with the same weights and physical inputs."""
    natoms = atype.shape[0]
    coord_t = torch.tensor(
        coords.reshape(1, natoms, 3), dtype=torch.float64, device=DEVICE
    ).requires_grad_(True)
    atype_t = torch.tensor(atype.reshape(1, natoms), dtype=torch.int64, device=DEVICE)
    box_t = (
        torch.tensor(cells.reshape(1, 9), dtype=torch.float64, device=DEVICE)
        if cells is not None
        else None
    )
    return model(
        coord_t,
        atype_t,
        box_t,
        aparam=None if aparam is None else torch.as_tensor(aparam, device=DEVICE),
        do_atomic_virial=True,
    )


def _freeze_graph(config: dict, output: Path) -> torch.nn.Module:
    model = get_model(copy.deepcopy(config)).double().eval()
    checkpoint = output.with_suffix(".pt")
    _save_pt_checkpoint(model, config, str(checkpoint))
    export_checkpoint(str(checkpoint), str(output), lower_kind="graph")
    return model


@pytest.mark.parametrize("sel", [[1, 1], [1, 0]])
def test_ranked_graph_pte(tmp_path: Path, sel: list[int]) -> None:
    """Freeze bounded graphs to .pte and preserve selection even with zero quotas."""
    config = {
        "type_map": ["O", "H"],
        "pair_exclude_types": [[0, 0]],
        "descriptor": {
            "type": "se_e2_r",
            "sel": sel,
            "rcut": 3.0,
            "rcut_smth": 0.5,
            "neuron": [6, 12],
            "seed": 1,
        },
        "fitting_net": {"neuron": [8, 8], "seed": 1},
    }
    path = tmp_path / "model.pte"
    model = _freeze_graph(config, path)
    dp = DeepPot(str(path), auto_batch_size=False)
    assert dp.metadata["lower_input_kind"] == "graph"
    assert dp.metadata["bounded_neighbors"]
    assert dp.metadata["graph_selection_limit"] == sum(sel)
    # Site zero fills the mixed quota with oxygens before their exclusion.
    # Hydrogen sees only site zero. Placing this sole interacting center
    # at the origin eliminates cancellation in the Cartesian virial.
    coord = np.array([[[2.4, -0.3, 0], [3.2, -0.3, 0], [3.15, 0.7, 0], [0, 0, 0]]])
    atype = np.array([0, 0, 0, 1], dtype=np.int32)
    site_energy = []
    for size in (4, 1):
        x, t = coord[:, :size], atype[:size]
        observed = dp.eval(x, None, t, atomic=True)
        assert all(
            value.dtype == np.float64 and np.isfinite(value).all() for value in observed
        )
        reference = _eager_reference(model, x, None, t)
        _assert_energy_outputs(observed, reference, atomic=True)
        site_energy.append(observed[3][0, 0])
    np.testing.assert_allclose(site_energy[0], site_energy[1], rtol=1e-10, atol=1e-10)


@pytest.fixture(scope="module", params=[0, 2], ids=["attn0", "attn2"])
def graph_pt2(
    tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> tuple[Path, torch.nn.Module]:
    """Use one graph archive per lowering, including compact attention pairs."""
    config = copy.deepcopy(DPA1_CONFIG)
    config["descriptor"].update(attn_layer=request.param, smooth_type_embedding=False)
    if request.param == 0:
        config["fitting_net"]["numb_aparam"] = 1
    output = tmp_path_factory.mktemp("dpa1") / "model.pt2"
    model = _freeze_graph(config, output)
    with zipfile.ZipFile(output) as archive:
        assert "model/data/deepmd/forward_lower_with_comm.pt2" not in archive.namelist()
    return output, model


@pytest.mark.parametrize(
    "natoms, seed, pbc, exceeds_sel",
    [(8, 20240626, True, False), (36, 20240701, False, True)],
    ids=["periodic", "cluster-beyond-selection"],
)
def test_graph_pt2_deepeval_parity(
    graph_pt2: tuple[Path, torch.nn.Module],
    natoms: int,
    seed: int,
    pbc: bool,
    exceeds_sel: bool,
) -> None:
    """Dynamic graph sizes and flattened atomic parameters preserve all outputs."""
    path, model = graph_pt2
    coords, cells, atype = _build_system(natoms, seed)
    box = cells if pbc else None
    if exceeds_sel:
        # Full neighborhoods retain all neighbors, even beyond the nominal sel.
        distances = np.linalg.norm(coords[0, :, None] - coords[0, None, :], axis=-1)
        assert (distances < model.get_rcut()).sum(axis=1).max() - 1 > model.get_nsel()
    dp = DeepPot(str(path), neighbor_skin=1.0)
    assert dp.metadata["lower_input_kind"] == "graph"
    assert dp.metadata["bounded_neighbors"] is False
    assert dp.metadata["has_comm_artifact"] is False

    aparam = None
    if model.get_dim_aparam():
        aparam = np.linspace(0.1, 0.9, len(atype)).reshape(1, -1, 1)
    observed = dp.eval(coords, box, atype, atomic=True, aparam=aparam)
    reference = _eager_reference(model, coords, box, atype, aparam)
    _assert_energy_outputs(observed, reference, atomic=True)
    if aparam is not None:
        changed = dp.eval(coords, box, atype, aparam=aparam + 1.0)[0]
        assert not np.allclose(changed, observed[0])
        restored = dp.eval(coords, box, atype, aparam=aparam)[0]
        np.testing.assert_allclose(restored, observed[0], rtol=1e-10, atol=1e-10)
    elif pbc:
        # Read-only broadcast views and contiguous batches represent the same frames.
        positions = np.broadcast_to(coords, (3, natoms, 3))
        boxes = np.broadcast_to(cells, (3, 9))
        actual = dp.eval(positions, boxes, atype)
        expected = dp.eval(positions.copy(), boxes.copy(), atype)
        for value, target, single in zip(actual, expected, observed[:3], strict=True):
            assert value.shape == target.shape
            np.testing.assert_allclose(value, target, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(
                value, np.repeat(single, 3, axis=0), rtol=1e-10, atol=1e-10
            )


@pytest.mark.skipif(
    not is_vesin_torch_available(DEVICE), reason=f"Vesin is unavailable on {DEVICE}"
)
@pytest.mark.parametrize("pbc", [True, False])
def test_graph_pt2_deepeval_vesin_matches_dense(
    graph_pt2: tuple[Path, torch.nn.Module], pbc: bool
) -> None:
    """A cached shell matches a fresh dense graph as the positions change."""
    path, model = graph_pt2
    coords, cells, atype = _build_system()
    box = cells if pbc else None
    ap = np.zeros((1, len(atype), 1)) if model.get_dim_aparam() else None
    with (
        DeepPot(str(path), neighbor_graph_method="dense") as dense,
        DeepPot(str(path), neighbor_graph_method="vesin", neighbor_skin=1.0) as vesin,
    ):
        cache = vesin.session.graph.inputs.search.verlet
        reference = coords[0].copy()
        for distance in (0.0, 0.015, 0.6):
            coords[0, 0, 0] = reference[0, 0] + distance
            expected = dense.eval(coords, box, atype, aparam=ap)
            actual = vesin.eval(coords, box, atype, aparam=ap)
            for left, right in zip(actual, expected, strict=True):
                np.testing.assert_allclose(left, right, rtol=1e-10, atol=1e-10)
            if VerletCache.supports("vesin", DEVICE):
                assert cache is not None and cache.pairs is not None
                # A displacement beyond half the skin refreshes the shell.
                np.testing.assert_array_equal(
                    cache.reference, reference if distance < 0.5 else coords[0]
                )


def test_graph_pt2_single_atom_no_edges(
    graph_pt2: tuple[Path, torch.nn.Module],
) -> None:
    """An isolated atom has no compact pairs and zero force."""
    path, model = graph_pt2
    coords = np.array([[[9.0, 9.0, 9.0]]])
    atype = np.array([0], dtype=np.int32)
    ap = np.zeros((1, 1, 1)) if model.get_dim_aparam() else None
    e, f, _ = DeepPot(str(path)).eval(coords, None, atype, aparam=ap)
    ref = _eager_reference(model, coords, None, atype, ap)
    np.testing.assert_allclose(
        e, ref["energy"].detach().cpu().numpy(), rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(f.reshape(-1), 0.0, atol=1e-12)


def test_graph_evaluator_physical_frame_counts() -> None:
    """The global count excludes padding and reuses the local count for dense frames."""
    from deepmd.infer.graph.inputs import (
        InputBuilder,
    )
    from deepmd.infer.graph.neighbors import (
        NeighborSearch,
    )

    def make_inputs(*, reads_global: bool) -> InputBuilder:
        search = NeighborSearch(
            {
                "lower_input_kind": "graph",
                "bounded_neighbors": False,
                "graph_edge_dtype": "float64",
                "graph_reads_n_global": reads_global,
                "dim_fparam": 0,
                "dim_aparam": 0,
                "rcut": 3.0,
            },
            torch.device("cpu"),
            ntypes=2,
            sort_neighbors=True,
            neighbor_list=None,
            nlist_backend="auto",
            neighbor_graph_method="dense",
            neighbor_skin=0.0,
        )
        return InputBuilder(search)

    coords = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [5.0, 5.0, 5.0]],
            [[0.1, 0.0, 0.0], [1.1, 0.0, 0.0], [0.1, 1.0, 0.0], [5.1, 5.0, 5.0]],
        ],
        dtype=np.float64,
    )
    program = make_inputs(reads_global=True)
    for types in (
        np.array([0, 1, 0]),
        np.array([[0, 1, 0], [1, 0, 1]]),
        np.array([], dtype=np.int64),
    ):
        width = types.shape[-1]
        unpadded, _ = program.prepare(coords[:, :width], None, types, None, None, None)
        assert unpadded[-1] is unpadded[1]
        assert torch.equal(unpadded[-1], torch.tensor([width, width]))

    tiled, _ = program.prepare(coords, None, np.array([0, 1, 0, -1]), None, None, None)
    assert torch.equal(tiled[1], torch.tensor([4, 4]))
    assert torch.equal(tiled[-1], torch.tensor([3, 3]))

    mixed = np.array([[0, 1, 0, -1], [0, -1, 1, -1]])
    padded, _ = program.prepare(coords, None, mixed, None, None, None)
    assert torch.equal(padded[1], torch.tensor([4, 4]))
    assert torch.equal(padded[-1], torch.tensor([3, 2]))
    plain, _ = make_inputs(reads_global=False).prepare(
        coords, None, mixed, None, None, None
    )
    assert len(plain) == len(padded) - 1


@pytest.fixture(params=["cpu", "cuda"])
def verlet_device(request: pytest.FixtureRequest) -> torch.device:
    device = torch.device(request.param)
    if not VerletCache.supports("vesin", device) or (
        device.type == "cuda" and not torch.cuda.is_available()
    ):
        pytest.skip(f"Vesin Verlet search is unavailable on {device}")
    return device


def test_verlet_unwrapped_images(verlet_device: torch.device) -> None:
    """A distant image preserves motion across the cutoff within one shell."""
    points = np.zeros((2, 3))
    box = np.diag([8.0, 8.0, 8.0])
    points[1, 0] = 1.25 - 8.0 * (2**32 + 7)
    cache = VerletCache(1.0, 0.5, verlet_device)
    for x in (0.3, 0.25 + np.spacing(1.0), 0.25, 0.25 - np.spacing(1.0)):
        points[0, 0] = x
        pairs = cache.update(points, box, False)
        assert pairs is not None
        graph = pairs.compact(False, canonical=False, dtype=torch.float64)
        distance = 1.25 - x
        expected = [distance, -distance] if distance < 1 else []
        assert graph.edge_vec[graph.edge_mask, 0].tolist() == expected
    assert cache.reference is not None and cache.reference[0, 0] == 0.3


@pytest.mark.skipif(
    not VerletCache.supports("vesin", DEVICE), reason="Requires a Vesin candidate shell"
)
def test_verlet_long_range_atomic_virial() -> None:
    """A lattice translation changes the moment arm of a long-range atomic virial."""
    model = _periodic_model("les", mode="pme")
    xyz, cells, types = _build_system()
    shifted = xyz.copy()
    shifted[0, 0, 0] -= cells[0, 0]
    with (
        DeepPot(model, neighbor_graph_method="vesin") as direct,
        DeepPot(model, neighbor_graph_method="vesin", neighbor_skin=0.5) as cached,
    ):
        original, translated = (
            direct.predict(frame, cells, types, atomic=True)["atom_virial"]
            for frame in (xyz, shifted)
        )
        assert not np.allclose(original, translated)
        # Reuse the translated shell before returning to the original centers.
        for frame, expected in (
            (xyz, original),
            (shifted, translated),
            (shifted, translated),
            (xyz, original),
        ):
            actual = cached.predict(frame, cells, types, atomic=True)
            np.testing.assert_allclose(
                actual["atom_virial"], expected, atol=1e-9, rtol=1e-9
            )


def test_verlet_image_motion_and_source_order(verlet_device: torch.device) -> None:
    """Strain admits a new image only after the cached shell becomes unsafe."""
    cache = VerletCache(6.0, 1.0, verlet_device)
    cell = np.array([[2.35, 0.0, 0.0], [0.3, 12.0, 0.0], [0.4, 0.5, 13.0]])
    points = np.array([[0.0, 0.0, 0.0], [0.3, 5.9, 0.4], [1.1, 9.0, 1.2]])
    for i, length in enumerate((2.35, 2.31, 1.95)):
        cell[0, 0] = length
        pairs = cache.update(points, cell, i > 0)
        assert pairs is not None
        graph = pairs.compact(i > 0)
        validate_canonical_graph_shapes(graph, len(points))
        validate_reciprocal_canonical_graph(graph)
        count = int(graph.destination_row_ptr[-1])
        source = graph.source[:count].long()
        if i:
            torch.testing.assert_close(
                graph.source_order[:count], source.argsort(stable=True)
            )
            torch.testing.assert_close(
                graph.source_row_ptr.diff(), source.bincount(minlength=len(points))
            )
        row = source[: graph.destination_row_ptr[1].item()]
        assert (row == 0).sum() == (6 if i == 2 else 4)
        assert cache.reference_cell[0, 0] == (1.95 if i == 2 else 2.35)
    isolated = cache.update(points[:1], None, True).compact(True)
    assert isolated.source.shape == (2,)
    assert isolated.destination_row_ptr.tolist() == [0, 0]


@pytest.mark.skipif(
    DEVICE.type != "cuda"
    or not VerletCache.supports("vesin", DEVICE)
    or not hasattr(torch.ops.deepmd, "_graph_submit"),
    reason=f"Vesin graph replay requires NVIDIA operators on {DEVICE}",
)
def test_verlet_retries_when_edges_enter_the_cutoff() -> None:
    """Two parallel planes enter interaction range within one cached shell."""
    model = get_model(copy.deepcopy(DPA1_CONFIG)).double().to(DEVICE).eval()
    grid = np.indices((4, 4)).reshape(2, -1).T * 0.5
    plane = np.column_stack((np.zeros(len(grid)), grid))
    coords = np.vstack((plane, plane + np.array([model.get_rcut() + 0.25, 0, 0])))
    types = np.arange(len(coords), dtype=np.int32) % 2
    with DeepPot(
        model, neighbor_graph_method="vesin", neighbor_skin=2.0, auto_batch_size=False
    ) as dp:
        dp.eval(coords, None, types, atomic=True)
        cache = dp.session.graph.inputs.search.verlet
        pairs = cache.pairs
        generation = pairs.generation
        # Moving one plane by less than half the skin activates every cross pair.
        coords[len(plane) :, 0] -= 0.9
        live = len(coords) * (len(coords) - 1)
        with mock.patch.object(pairs, "compact", wraps=pairs.compact) as compact:
            actual = dp.eval(coords, None, types, atomic=True)
        assert cache.pairs.generation is generation
        first, retry = [call.kwargs["capacity"] for call in compact.call_args_list]
        assert first < live <= retry <= pairs.capacity
        _assert_energy_outputs(actual, _eager_reference(model, coords, None, types))


def test_host_cell_validation_and_session_recovery() -> None:
    """Host cell validation rejects singular/nonfinite cells while keeping valid oblique cells."""
    coords = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=np.float64)
    types = np.array([0, 1], dtype=np.int32)
    valid_f32 = (8.0 * np.eye(3, dtype=np.float32)).reshape(1, 3, 3)
    _, out_cells, _ = standardize_geometry(coords, valid_f32, types, 2)
    assert out_cells is valid_f32 and out_cells.dtype == np.float32

    # Valid oblique (rel_vol < 1e-6) and left-handed cells remain accepted.
    for valid_cell in (
        np.array([[[15000.0, 0.0, 0.0], [15000.0, 10.0, 0.0], [15000.0, 10.0, 10.0]]]),
        np.array([[[1e5, 0.0, 0.0], [1e5, 10.0, 0.0], [1e5, 10.0, 10.0]]]),
        np.diag([-8.0, 8.0, 8.0]).reshape(1, 3, 3),
    ):
        _, checked, _ = standardize_geometry(coords, valid_cell, types, 2)
        assert checked is valid_cell

    for non_real in (
        np.eye(3, dtype=np.complex128).reshape(1, 3, 3),
        np.eye(3, dtype=bool).reshape(1, 3, 3),
    ):
        with pytest.raises(ValueError, match="real numbers"):
            standardize_geometry(coords, non_real, types, 2)

    invalid_cells = (
        np.zeros((1, 9)),
        np.array([[[2.0, 2.0, 0.0], [2.0, 2.0, 0.0], [0.0, 0.0, 3.0]]]),
        np.diag([np.nan, 8.0, 8.0]).reshape(1, 3, 3),
        np.diag([np.inf, 8.0, 8.0]).reshape(1, 3, 3),
        (1e200 * np.eye(3)).reshape(1, 3, 3),
        (1e-200 * np.eye(3)).reshape(1, 3, 3),
        np.diag([1e160, 1e160, 1e-160]).reshape(1, 3, 3),
        np.diag([1e-200, 1e-200, 1e200]).reshape(1, 3, 3),
    )
    for bad in invalid_cells:
        with pytest.raises(ValueError, match="nonfinite or singular"):
            standardize_geometry(coords, bad, types, 2)

    # Multi-frame batches report the failing frame index; empty frames validate cells too.
    two_frames = np.repeat(coords, 2, axis=0)
    mixed = np.stack([8.0 * np.eye(3), np.zeros((3, 3))])
    with pytest.raises(ValueError, match="frame 1"):
        standardize_geometry(two_frames, mixed, types, 2)
    with pytest.raises(ValueError, match="frame 0"):
        standardize_geometry(np.empty((1, 0, 3)), np.zeros((1, 9)), [], 2)

    model = get_model(_water_config("dpa4c")).to(DEVICE).eval()
    box = (8.0 * np.eye(3, dtype=np.float64)).reshape(1, 9)
    with (
        DeepPot(model, device=DEVICE, auto_batch_size=False) as reference,
        DeepPot(
            model, device=DEVICE, neighbor_skin=0.5, auto_batch_size=False
        ) as session,
    ):
        expected_pbc = reference.predict(coords, box, types)
        expected_nopbc = reference.predict(coords, None, types)

        first = session.predict(coords, box, types)
        for key in ("energy", "force", "virial"):
            np.testing.assert_allclose(first[key], expected_pbc[key], atol=1e-6)

        # Repeated fixed-type evaluation retains the staged device species buffer.
        replay = session.session.graph._session
        staged_types = replay.types if replay is not None else None
        second = session.predict(coords, box, types)
        for key in ("energy", "force", "virial"):
            np.testing.assert_allclose(second[key], expected_pbc[key], atol=1e-6)
        if staged_types is not None:
            assert session.session.graph._session is replay
            assert replay.types is staged_types

        for bad in (
            np.zeros((1, 9)),
            np.diag([np.nan, 8.0, 8.0]).reshape(1, 9),
            np.diag([np.inf, 8.0, 8.0]).reshape(1, 9),
        ):
            with pytest.raises(ValueError, match="nonfinite or singular"):
                session.predict(coords, bad, types)
            with pytest.raises(ValueError, match="nonfinite or singular"):
                session.predict(np.empty((1, 0, 3)), bad, [])

        # Empty frames (periodic and non-periodic), non-periodic switch, and recovery.
        for empty_box in (box, None):
            empty = session.predict(np.empty((1, 0, 3)), empty_box, [])
            np.testing.assert_array_equal(empty["energy"], np.zeros((1, 1)))
            assert empty["force"].shape == (1, 0, 3)

        nopbc = session.predict(coords, None, types)
        for key in ("energy", "force", "virial"):
            np.testing.assert_allclose(nopbc[key], expected_nopbc[key], atol=1e-6)

        recovered = session.predict(coords, box, types)
        for key in ("energy", "force", "virial"):
            np.testing.assert_allclose(recovered[key], expected_pbc[key], atol=1e-6)
