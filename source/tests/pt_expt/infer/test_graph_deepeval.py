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

from deepmd.infer import (
    DeepPot,
)
from deepmd.main import (
    main,
)
from deepmd.pt_expt.model import (
    get_model,
)
from deepmd.pt_expt.model.state import (
    ModelState,
)
from deepmd.pt_expt.neighbor.vesin_neighbor_list import (
    is_vesin_torch_available,
)
from deepmd.pt_expt.runtime.env import (
    DEVICE,
)

from .test_deep_eval import (
    _assert_energy_outputs,
)

DPA1_CONFIG = {
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "se_atten",
        "sel": 30,
        "rcut_smth": 2.0,
        "rcut": 6.0,
        "neuron": [2, 4, 8],
        "axis_neuron": 4,
        "attn": 5,
        "attn_layer": 0,
        "attn_dotr": True,
        "attn_mask": False,
        "activation_function": "tanh",
        "scaling_factor": 1.0,
        "normalize": True,
        "temperature": 1.0,
        "type_one_side": True,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [5, 5, 5],
        "resnet_dt": True,
        "seed": 1,
    },
}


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
    assert dp.deep_eval.metadata["lower_input_kind"] == "graph"
    assert dp.deep_eval.metadata["bounded_neighbors"]
    assert dp.deep_eval.metadata["graph_selection_limit"] == sum(sel)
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
    assert dp.deep_eval.metadata["lower_input_kind"] == "graph"
    assert dp.deep_eval.metadata["bounded_neighbors"] is False
    assert dp.deep_eval.metadata["has_comm_artifact"] is False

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
    """Host-side padding detection reuses ``n_node`` when unpadded and counts real atoms otherwise."""
    from deepmd.pt_expt.infer.deep_eval import DeepEval as PtExptDeepEval
    from deepmd.pt_expt.infer.graph_eval import (
        GraphEvaluator,
    )

    cpu = torch.device("cpu")
    assert (
        GraphEvaluator._physical_frame_counts(
            np.array([0, 1, 2], dtype=np.int64), 2, cpu
        )
        is None
    )
    assert (
        GraphEvaluator._physical_frame_counts(
            np.array([[0, 1], [2, 0]], dtype=np.int64), 2, cpu
        )
        is None
    )
    assert (
        GraphEvaluator._physical_frame_counts(np.array([], dtype=np.int64), 1, cpu)
        is None
    )
    tiled = GraphEvaluator._physical_frame_counts(
        np.array([0, 1, -1, 2], dtype=np.int64), 3, cpu
    )
    assert tiled is not None and torch.equal(
        tiled, torch.tensor([3, 3, 3], dtype=torch.int64)
    )
    ragged_pad = GraphEvaluator._physical_frame_counts(
        np.array([[0, 1, -1, 2], [0, -1, -1, 1]], dtype=np.int64), 2, cpu
    )
    assert ragged_pad is not None and torch.equal(
        ragged_pad, torch.tensor([3, 2], dtype=torch.int64)
    )

    def make_evaluator(*, reads_global: bool) -> PtExptDeepEval:
        ev = object.__new__(PtExptDeepEval)
        ev.metadata = {
            "lower_input_kind": "graph",
            "bounded_neighbors": False,
            "graph_edge_dtype": "float64",
            "graph_reads_n_global": reads_global,
            "dim_fparam": 0,
            "dim_aparam": 0,
            "dim_chg_spin": 0,
        }
        ev._device = cpu
        ev._model = None
        ev.model_path = "graph.pte"
        ev._type_map = ["O", "H"]
        ev._rcut = 3.0
        ev._neighbor_graph_method = "dense"
        ev._single_builder = "dense"
        ev._charge_state_fold = None
        ev._is_pt2 = False
        return ev

    coords = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [5.0, 5.0, 5.0]],
            [[0.1, 0.0, 0.0], [1.1, 0.0, 0.0], [0.1, 1.0, 0.0], [5.1, 5.0, 5.0]],
        ],
        dtype=np.float64,
    )
    ev = make_evaluator(reads_global=True)

    unpadded_inputs, _ = ev._prepare_graph_inputs(
        coords[:, :3],
        None,
        np.array([0, 1, 0], dtype=np.int64),
        None,
        None,
        None,
    )
    assert unpadded_inputs[-1] is unpadded_inputs[1]
    assert torch.equal(unpadded_inputs[-1], torch.tensor([3, 3], dtype=torch.int64))

    padded_1d, _ = ev._prepare_graph_inputs(
        coords,
        None,
        np.array([0, 1, 0, -1], dtype=np.int64),
        None,
        None,
        None,
    )
    assert torch.equal(padded_1d[1], torch.tensor([4, 4], dtype=torch.int64))
    assert torch.equal(padded_1d[-1], torch.tensor([3, 3], dtype=torch.int64))

    padded_2d, _ = ev._prepare_graph_inputs(
        coords,
        None,
        np.array([[0, 1, 0, -1], [0, -1, 1, -1]], dtype=np.int64),
        None,
        None,
        None,
    )
    assert torch.equal(padded_2d[1], torch.tensor([4, 4], dtype=torch.int64))
    assert torch.equal(padded_2d[-1], torch.tensor([3, 2], dtype=torch.int64))

    ev_no_global = make_evaluator(reads_global=False)
    plain_inputs, _ = ev_no_global._prepare_graph_inputs(
        coords,
        None,
        np.array([[0, 1, 0, -1], [0, -1, 1, -1]], dtype=np.int64),
        None,
        None,
        None,
    )
    assert len(plain_inputs) == len(padded_2d) - 1
