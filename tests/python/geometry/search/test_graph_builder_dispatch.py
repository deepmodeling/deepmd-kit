# SPDX-License-Identifier: LGPL-3.0-or-later
"""Graph builders agree on energy, forces and virials and reject unsupported methods."""

from types import (
    SimpleNamespace,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.composition import (
    EnergyModel,
)
from deepmd.dpmodel.neighbor.default import (
    DefaultNeighborList,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.execution.descriptors import (
    DescrptSeA,
)
from deepmd.execution.descriptors.dpa1 import (
    DescrptDPA1,
)
from deepmd.execution.heads.invar_fitting import (
    InvarFitting,
)
from deepmd.execution.neighbor.graph_builder import (
    resolve_graph_builder,
    resolve_neighbor_graph_method,
)
from deepmd.execution.neighbor.nvalchemi.runtime import (
    is_nv_available,
)
from deepmd.execution.neighbor.ranked import (
    make_neighbor_list,
)
from deepmd.execution.neighbor.vesin.search import (
    is_vesin_torch_available,
)
from deepmd.execution.runtime import (
    env,
)

GLOBAL_SEED = 20240101


def _make_model() -> EnergyModel:
    rcut, rcut_smth, sel, nt = 6.0, 2.0, 20, 2
    ds = DescrptDPA1(
        rcut,
        rcut_smth,
        sel,
        nt,
        neuron=[3, 6],
        axis_neuron=2,
        attn=4,
        attn_layer=0,
        attn_dotr=True,
        attn_mask=False,
        activation_function="tanh",
        set_davg_zero=False,
        type_one_side=True,
        precision="float64",
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    return _energy_model(ds)


def _energy_model(ds: DescrptDPA1 | DescrptSeA) -> EnergyModel:
    ft = InvarFitting(
        "energy",
        ds.get_ntypes(),
        ds.get_dim_out(),
        1,
        mixed_types=ds.mixed_types(),
        precision="float64",
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    return EnergyModel(ds, ft, type_map=["O", "H"]).to(env.DEVICE)


def _eval(
    model: EnergyModel, method: str, nf: int = 1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(0)
    coord = torch.tensor(
        rng.random((nf, 6, 3)) * 4.0, dtype=torch.float64, device=env.DEVICE
    )
    atype = torch.tensor(
        [[0, 1, 1, 0, 1, 1]] * nf, dtype=torch.int64, device=env.DEVICE
    )
    box = (
        (torch.eye(3, dtype=torch.float64, device=env.DEVICE) * 6.0)
        .reshape(1, 3, 3)
        .expand(nf, 3, 3)
        .clone()
    )
    ret = model.call_common(coord, atype, box, neighbor_graph_method=method)
    return ret["energy_redu"], ret["energy_derv_r"], ret["energy_derv_c_redu"]


def test_runtime_graph_method() -> None:
    """Eager and compiled calls honor the configured search and an eager override."""
    from deepmd.execution.programs.executor import (
        ModelExecutor,
    )
    from deepmd.execution.programs.graph import (
        forward_graph,
    )

    model = _make_model().train()
    model.neighbor_graph_method = "invalid_search"
    compiled = ModelExecutor(model)
    coord = torch.tensor(
        [[[0.0, 0, 0], [0.8, 0, 0]]], dtype=torch.float64, device=env.DEVICE
    )
    atype = torch.zeros((1, 2), dtype=torch.int64, device=env.DEVICE)
    with pytest.raises(ValueError, match="invalid_search"):
        model.call_common(coord, atype)
    result = model.call_common(coord, atype, neighbor_graph_method="dense")
    assert torch.isfinite(result["energy_redu"]).all()
    with pytest.raises(ValueError, match="invalid_search"):
        forward_graph(model, coord, atype, executor=compiled)


def test_auto_graph_method_uses_nv_only_on_cuda() -> None:
    with patch(
        "deepmd.execution.neighbor.nvalchemi.runtime.is_nv_available", return_value=True
    ):
        assert resolve_neighbor_graph_method("auto", torch.device("cuda")) == "nv"
        assert resolve_neighbor_graph_method("auto", torch.device("cpu")) == "dense"


def test_rocm_search_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """ROCm exposes CUDA device names but cannot use NVIDIA neighbor kernels."""
    monkeypatch.setattr(
        "deepmd.execution.neighbor.graph_builder._warned_auto_no_nv", False
    )
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", "6.4")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    device = torch.device("cuda:0")
    assert resolve_neighbor_graph_method("auto", device) == "dense"
    assert resolve_graph_builder("auto", device, nf=1) == "dense"
    assert resolve_graph_builder("auto", device, nf=2) == "dense"
    assert isinstance(make_neighbor_list("auto", device), DefaultNeighborList)
    for method in ("vesin", "nv"):
        with pytest.raises(ValueError, match="NVIDIA CUDA"):
            resolve_graph_builder(method, device)
        with pytest.raises(ValueError, match="NVIDIA CUDA"):
            make_neighbor_list(method, device)


def test_nv_probe_handles_cuda_driver_mismatch(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """When PyTorch sees CUDA but Warp initializes CPU-only, auto falls back cleanly."""
    from deepmd.execution.neighbor import graph_builder as gb
    from deepmd.execution.neighbor.nvalchemi import runtime as nv_nlist

    fake_warp = SimpleNamespace(
        __version__="1.20.1",
        is_cpu_available=lambda: True,
        is_cuda_available=lambda: False,
        get_cuda_device_count=lambda: 0,
        get_cuda_toolkit_version=lambda: (13, 4),
        get_cuda_driver_version=lambda: (12, 2),
    )

    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(nv_nlist, "_NV_PROBE_CACHE", {})
    monkeypatch.setattr(nv_nlist, "_import_nv_warp", lambda: (fake_warp, None))
    monkeypatch.setattr(gb, "_warned_auto_no_nv", False)
    assert nv_nlist.is_nv_available("cpu") is True
    assert nv_nlist.is_nv_available("cuda") is False
    reason = nv_nlist.nv_unavailable_reason("cuda")
    assert reason is not None
    assert "13.4" in reason and "12.2" in reason and "warp-lang<1.18" in reason

    device = torch.device("cuda")
    with caplog.at_level("WARNING", logger="deepmd.execution.neighbor.graph_builder"):
        assert resolve_graph_builder("auto", device, nf=4) == "dense"
        assert resolve_graph_builder("auto", device, nf=4) == "dense"
        assert caplog.text.count("Falling back from neighbor_graph_method") == 1
        assert resolve_neighbor_graph_method("auto", device) == "dense"
    assert caplog.text.count("Falling back from neighbor_graph_method") == 2
    assert "warp-lang<1.18" in caplog.text
    assert "pip install nvalchemi-toolkit-ops" not in caplog.text

    with pytest.raises(RuntimeError, match=r"warp-lang<1\.18"):
        resolve_neighbor_graph_method("nv", device)


def test_explicit_nv_rejects_cpu() -> None:
    with pytest.raises(ValueError, match="requires a CUDA"):
        resolve_neighbor_graph_method("nv", torch.device("cpu"))


@pytest.mark.parametrize(
    ("device", "nv", "cell", "vesin", "nf", "expected"),
    [
        ("cpu", False, True, True, 1, "cell"),
        ("cpu", False, True, True, 4, "cell"),
        ("cpu", False, False, True, 1, "vesin"),
        ("cpu", False, False, True, 4, "dense"),
        ("cpu", True, False, False, 1, "dense"),
        ("cuda", True, True, True, 1, "vesin"),
        ("cuda", True, True, True, 4, "nv"),
        ("cuda", True, False, False, 1, "nv"),
        ("cuda", False, True, True, 1, "vesin"),
        ("cuda", False, True, True, 4, "dense"),
        ("cuda", False, False, False, 1, "dense"),
    ],
)
def test_resolve_auto_graph_builder_ladder(
    device: str,
    nv: bool,
    cell: bool,
    vesin: bool,
    nf: int,
    expected: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from deepmd.execution.neighbor import (
        cell_graph_builder,
    )
    from deepmd.execution.neighbor import graph_builder as gb
    from deepmd.execution.neighbor.nvalchemi import (
        runtime,
    )
    from deepmd.execution.neighbor.vesin import (
        search,
    )

    monkeypatch.setattr(gb, "_warned_auto_no_nv", False)
    monkeypatch.setattr(runtime, "is_nv_available", lambda device: nv)
    monkeypatch.setattr(runtime, "nv_unavailable_reason", lambda device: "unavailable")
    monkeypatch.setattr(cell_graph_builder, "is_cell_search_available", lambda: cell)
    monkeypatch.setattr(search, "is_vesin_torch_available", lambda device: vesin)
    assert resolve_graph_builder("auto", torch.device(device), nf=nf) == expected
    warned = "Falling back from neighbor_graph_method" in caplog.text
    assert warned == (device == "cuda" and expected == "dense")


@pytest.mark.parametrize("nf", [True, 1.5, 0])
def test_resolve_auto_graph_builder_rejects_invalid_nf(nf: object) -> None:
    with pytest.raises(ValueError, match="nf must"):
        resolve_graph_builder("auto", torch.device("cpu"), nf=nf)


_NV_REQUIRED = pytest.mark.skipif(
    not is_nv_available("cuda"),
    reason="nvalchemiops requires CUDA + nvalchemi-toolkit-ops",
)


@pytest.mark.parametrize(
    "method",
    [
        pytest.param(
            "vesin",
            marks=pytest.mark.skipif(
                not is_vesin_torch_available(env.DEVICE), reason="Vesin is unavailable"
            ),
        ),
        pytest.param(
            "nv",
            marks=pytest.mark.skipif(
                not is_nv_available(env.DEVICE), reason="NVALCHEMI is unavailable"
            ),
        ),
    ],
)
def test_search_matches_dense_energy_force_and_virial(method: str) -> None:
    model = _make_model()
    tol = 1e-12 if env.DEVICE.type == "cpu" else 1e-10
    # The seeded single-frame input is the first frame of the larger batch.
    expected = _eval(model, "dense", nf=4)
    assert expected[2].abs().max() > 0
    torch.testing.assert_close(_eval(model, method, nf=4), expected, rtol=tol, atol=tol)
    first = tuple(value[:1] for value in expected)
    torch.testing.assert_close(_eval(model, method, nf=1), first, rtol=tol, atol=tol)


@pytest.mark.cuda_ci
@_NV_REQUIRED
def test_nv_single_frame_preserves_periodic_cutoff() -> None:
    """Compacting a padded frame preserves the matrix search at a cutoff tie."""
    from deepmd.execution.geometry.batch import (
        build_batch_graph,
    )
    from deepmd.execution.neighbor.nvalchemi import (
        ragged,
    )
    from deepmd.execution.neighbor.nvalchemi.graph import (
        build_neighbor_graph_nv,
    )

    model = _make_model()
    # The periodic pair is at the six-unit cutoff. Moving the image shift
    # outside the position difference changes the rounded comparison.
    x = 0.36182640625
    coord = torch.tensor(
        [[[x, 0, 0], [0, 0, 0], [x + 7, 0, 0]]], dtype=torch.float64, device="cuda"
    )
    atype = torch.tensor([[0, -1, 1]], device=coord.device)
    box = torch.eye(3, dtype=coord.dtype, device=coord.device).unsqueeze(0) * 13
    if not ragged.has_ragged_kernels():
        pytest.skip("The native ragged NV decoder is required.")
    with patch.object(
        ragged, "build_single_frame_graph_nv", wraps=ragged.build_single_frame_graph_nv
    ) as single:
        batch = build_batch_graph(model, "nv", coord, atype, box, None)
    single.assert_called_once()
    expected = build_neighbor_graph_nv(
        coord[:, ::2], atype[:, ::2], box, model.get_rcut()
    )
    assert batch.node_index is not None and batch.node_index.tolist() == [0, 2]
    torch.testing.assert_close(batch.graph.edge_index, expected.edge_index)
    torch.testing.assert_close(batch.graph.edge_mask, expected.edge_mask)
    torch.testing.assert_close(batch.graph.edge_vec, expected.edge_vec, atol=0, rtol=0)


def test_dpmodel_rejects_device_builders() -> None:
    """NumPy rejects graph builders that require Torch."""
    from deepmd.dpmodel.atomic_model.geometry import build_batch_graph as build_geometry

    model = _make_model()
    coord = np.random.default_rng(0).random((1, 6, 3)) * 4.0
    atype = np.array([[0, 1, 1, 0, 1, 1]], dtype=np.int64)
    box = (np.eye(3) * 6.0).reshape(1, 3, 3)
    for method in ("vesin", "nv"):
        with pytest.raises(ValueError, match=method):
            build_geometry(
                model.atomic_model,
                coord,
                atype,
                box,
                bounded_neighbors=False,
                method=method,
            )


def test_bounded_search_methods() -> None:
    """An explicit dense search preserves the mixed prefix before species quotas."""
    ds = DescrptSeA(
        6.0,
        2.0,
        [1, 1],
        neuron=[3, 6],
        axis_neuron=2,
        precision="float64",
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    model = _energy_model(ds)
    coord = torch.zeros((1, 4, 3), dtype=torch.float64, device=env.DEVICE)
    coord[0, :, 0] = coord.new_tensor([0.0, 0.75, 1.75, 2.0])
    atype = torch.tensor([[0, 0, 0, 1]], device=env.DEVICE)
    # The two closest neighbors of atom zero are oxygen. Only the first
    # occupies a species slot, leaving the hydrogen slot vacant.
    pair = model(coord[:, :2], atype[:, :2])["atom_energy"][:, 0]
    for method in (None, "auto", "dense"):
        result = model.call_common(coord, atype, neighbor_graph_method=method)
        torch.testing.assert_close(result["energy"][:, 0], pair)
    for method in ("ase", "vesin", "nv"):
        with pytest.raises(ValueError, match=method):
            model.call_common(coord, atype, neighbor_graph_method=method)


def test_neighbor_strategy_uses_frame_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bounded strategy chooses a provider for each batch."""
    from deepmd.execution.neighbor import (
        ranked,
    )

    vesin = ranked.VesinNeighborList
    nv = ranked.NvNeighborList
    for nv_available, vesin_available, expected in (
        (True, True, (vesin, nv, vesin)),
        (False, True, (vesin,) * 3),
        (True, False, (nv,) * 3),
    ):
        monkeypatch.setattr(ranked, "is_nv_available", lambda _, v=nv_available: v)
        monkeypatch.setattr(
            ranked, "is_vesin_torch_available", lambda _, v=vesin_available: v
        )
        for device in ("cpu", "cuda"):
            coord = SimpleNamespace(device=torch.device(device))
            builder = make_neighbor_list("auto", coord.device, skin=1.0)
            for nf, provider in zip((1, 4, 1), expected, strict=True):
                types = np.zeros((nf, 2), dtype=np.int64)
                assert isinstance(builder.resolve(coord, types), provider)


def test_bounded_auto_without_optional_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """The built-in fallback can bin periodic cells while native stays dense."""
    from deepmd.dpmodel.neighbor.graph import (
        search,
    )
    from deepmd.execution.neighbor import (
        ranked,
    )

    monkeypatch.setattr(ranked, "is_nv_available", lambda _: False)
    monkeypatch.setattr(ranked, "is_vesin_torch_available", lambda _: False)
    axis = torch.arange(4, dtype=torch.float64)
    coord = torch.cartesian_prod(axis, axis, axis)[None]
    types = torch.zeros(coord.shape[:2], dtype=torch.int64)
    types[0, 1] = -1
    cell = torch.eye(3, dtype=coord.dtype)[None] * 4

    def build(method: str) -> NeighborGraph:
        return ranked.build_ranked_graph(
            coord,
            types,
            cell,
            1.05,
            [6],
            pair_excl=None,
            edge_dtype=coord.dtype,
            coord_dtype=coord.dtype,
            sort_neighbors=False,
            neighbor_list=make_neighbor_list(method, coord.device),
        )

    with patch.object(search, "cell_candidates", wraps=search.cell_candidates) as bins:
        expected = build("native")
        bins.assert_not_called()
        actual = build("auto")
        bins.assert_called_once()
    torch.testing.assert_close(actual.edge_index, expected.edge_index)
    torch.testing.assert_close(actual.edge_vec, expected.edge_vec)
    torch.testing.assert_close(actual.edge_mask, expected.edge_mask)


def test_explicit_resolution() -> None:
    """Explicit methods survive validation and auto selection waits for a batch."""
    device = torch.device("cpu")
    assert resolve_graph_builder("auto", device) == "auto"
    assert make_neighbor_list("native", device) is None
    with (
        patch("deepmd.execution.neighbor.nvalchemi.runtime.require_nv_available"),
        patch(
            "deepmd.execution.neighbor.cell_graph_builder.is_cell_search_available",
            return_value=True,
        ),
        patch("deepmd.execution.neighbor.vesin.search.require_vesin_available"),
    ):
        for method in ("dense", "ase", "cell", "vesin", "nv"):
            assert resolve_graph_builder(method, device) == method
