# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare frozen graph predictions with the same weights in eager models."""

import copy
import zipfile
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.cli.main import (
    main,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.execution.neighbor.vesin.search import (
    is_vesin_torch_available,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.infer import (
    DeepPot,
)

from ...cases.models.dpa1 import (
    DPA1_CONFIG,
)
from .energy_checks import (
    _assert_energy_outputs,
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


# Two system sizes with different edge counts use the same exported artifact.
_SYSTEMS = {
    "small_8": {"natoms": 8, "seed": 20240626},
    "large_36": {"natoms": 36, "seed": 20240701},
}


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
    wrapper = ModelState(model, model_params=config)
    checkpoint = output.with_suffix(".pt")
    torch.save({"model": wrapper.state_dict()}, checkpoint)
    main(
        [
            "freeze",
            "-c",
            str(checkpoint),
            "-o",
            str(output),
            "--lower-kind",
            "graph",
        ]
    )
    return model


@pytest.mark.parametrize(("sel", "output"), [([1, 1], "model"), ([1, 0], "model.pte")])
def test_ranked_graph_pte(tmp_path: Path, sel: list[int], output: str) -> None:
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
    path = tmp_path / output
    model = _freeze_graph(config, path)
    dp = DeepPot(str(path.with_suffix(".pte")), auto_batch_size=False)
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


@pytest.mark.parametrize(("system", "pbc"), [("small_8", True), ("large_36", False)])
def test_graph_pt2_deepeval_parity(
    graph_pt2: tuple[Path, torch.nn.Module], system: str, pbc: bool
) -> None:
    """Dynamic graph sizes and flattened atomic parameters preserve all outputs."""
    path, model = graph_pt2
    coords, cells, atype = _build_system(**_SYSTEMS[system])
    box = cells if pbc else None
    if system == "large_36":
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


@pytest.mark.skipif(not is_vesin_torch_available(), reason="vesin[torch] not installed")
@pytest.mark.parametrize("pbc", [True, False])
def test_graph_pt2_deepeval_vesin_matches_dense(
    graph_pt2: tuple[Path, torch.nn.Module], pbc: bool
) -> None:
    """A cached shell matches a fresh dense graph as the positions change."""
    path, model = graph_pt2
    coords, cells, atype = _build_system(**_SYSTEMS["small_8"])
    box = cells if pbc else None
    ap = np.zeros((1, len(atype), 1)) if model.get_dim_aparam() else None
    dense = DeepPot(str(path), neighbor_graph_method="dense")
    vesin = DeepPot(str(path), neighbor_graph_method="vesin", neighbor_skin=1.0)
    for _ in range(3):
        coords[0, 0] += 0.015
        expected = dense.eval(coords, box, atype, aparam=ap)
        actual = vesin.eval(coords, box, atype, aparam=ap)
        for left, right in zip(actual, expected, strict=True):
            np.testing.assert_allclose(left, right, rtol=1e-10, atol=1e-10)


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
