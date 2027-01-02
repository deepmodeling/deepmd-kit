# SPDX-License-Identifier: LGPL-3.0-or-later
from types import (
    SimpleNamespace,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.local.neighborhood import (
    BoundedGeometry,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.execution.search.dense import (
    DefaultNeighborList,
)
from deepmd.execution.search.method import (
    resolve_graph_builder,
    resolve_neighbor_graph_method,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.python.geometry.search.search_models import (
    GLOBAL_SEED,
    _energy_model,
    _make_model,
)


def test_runtime_graph_method() -> None:
    """Eager and compiled calls honor the configured search and an eager override."""
    from deepmd.execution.binding.executor import (
        ModelExecutor,
    )

    model = _make_model().train()
    model.neighbor_graph_method = "invalid_search"
    compiled = ModelExecutor(model)
    coord = torch.tensor(
        [[[0.0, 0, 0], [0.8, 0, 0]]], dtype=torch.float64, device=default_device()
    )
    atype = torch.zeros((1, 2), dtype=torch.int64, device=default_device())
    with pytest.raises(ValueError, match="invalid_search"):
        forward_graph(model, coord, atype)
    result = forward_graph(model, coord, atype, method="dense")
    assert torch.isfinite(result["energy"]).all()
    with pytest.raises(ValueError, match="invalid_search"):
        forward_graph(model, coord, atype, executor=compiled)


def test_auto_graph_method_uses_nv_only_on_cuda() -> None:
    with patch(
        "deepmd.execution.search.nvalchemi_availability.is_nv_available",
        return_value=True,
    ):
        assert resolve_neighbor_graph_method("auto", torch.device("cuda")) == "nv"
        assert resolve_neighbor_graph_method("auto", torch.device("cpu")) == "dense"


def test_target_without_cuda_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """CUDA device names alone do not establish NVIDIA kernel support."""
    monkeypatch.setattr("deepmd.execution.search.method._warned_auto_no_nv", False)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    device = torch.device("cuda:0")
    assert resolve_neighbor_graph_method("auto", device) == "dense"
    assert resolve_graph_builder("auto", device, nf=1) == "dense"
    assert resolve_graph_builder("auto", device, nf=2) == "dense"
    for method in ("vesin", "nv"):
        with pytest.raises(ValueError, match="NVIDIA CUDA"):
            resolve_graph_builder(method, device)


def test_nv_probe_handles_cuda_driver_mismatch(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """When PyTorch sees CUDA but Warp initializes CPU-only, auto falls back cleanly."""
    from deepmd.execution.search import method as gb
    from deepmd.execution.search import nvalchemi_availability as nv_nlist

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
    with caplog.at_level("WARNING", logger="deepmd.execution.search.method"):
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
    from deepmd.execution.search import cell_list as cell_graph_builder
    from deepmd.execution.search import method as gb
    from deepmd.execution.search import nvalchemi_availability as runtime
    from deepmd.execution.search import vesin as search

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


def test_dpmodel_rejects_device_builders() -> None:
    """NumPy rejects graph builders that require Torch."""
    from deepmd.execution.search.method import (
        build_neighbor_graph_for_method,
    )

    model = _make_model()
    coord = np.random.default_rng(0).random((1, 6, 3)) * 4.0
    atype = np.array([[0, 1, 1, 0, 1, 1]], dtype=np.int64)
    box = (np.eye(3) * 6.0).reshape(1, 3, 3)
    for method in ("vesin", "nv"):
        with pytest.raises(ValueError, match=method):
            build_neighbor_graph_for_method(
                method, coord, atype, box, model.get_rcut(), None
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
    ).to(default_device())
    model = _energy_model(ds)
    coord = torch.zeros((1, 4, 3), dtype=torch.float64, device=default_device())
    coord[0, :, 0] = coord.new_tensor([0.0, 0.75, 1.75, 2.0])
    atype = torch.tensor([[0, 0, 0, 1]], device=default_device())
    # The two closest neighbors of atom zero are oxygen. Only the first
    # occupies a species slot, leaving the hydrogen slot vacant.
    pair = forward_graph(model, coord[:, :2], atype[:, :2])["atom_energy"][:, 0]
    for method in (None, "auto", "dense"):
        result = forward_graph(model, coord, atype, method=method)
        torch.testing.assert_close(result["atom_energy"][:, 0], pair)
    for method in ("ase", "vesin", "nv"):
        with pytest.raises(ValueError, match=method):
            forward_graph(model, coord, atype, method=method)


def test_neighbor_strategy_uses_frame_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Automatic selection follows the current frame count, including a return to one."""
    from deepmd.execution.search import nvalchemi_availability as runtime
    from deepmd.execution.search import vesin as search

    monkeypatch.setattr(runtime, "is_nv_available", lambda device: True)
    monkeypatch.setattr(search, "is_vesin_torch_available", lambda device: True)
    device = torch.device("cuda")
    selected = [resolve_graph_builder("auto", device, nf=nf) for nf in (1, 4, 1)]
    assert selected == ["vesin", "nv", "vesin"]


def test_bounded_auto_without_optional_search() -> None:
    """The built-in fallback can bin periodic cells while native stays dense."""
    from deepmd.dpmodel.neighbor.local import bins as search
    from deepmd.execution.geometry import batch as ranked

    axis = torch.arange(4, dtype=torch.float64)
    coord = torch.cartesian_prod(axis, axis, axis)[None]
    types = torch.zeros(coord.shape[:2], dtype=torch.int64)
    types[0, 1] = -1
    cell = torch.eye(3, dtype=coord.dtype)[None] * 4

    def build(method: str) -> NeighborGraph:
        return ranked.build_ranked_graph(
            BoundedGeometry(
                1.05,
                (6,),
                True,
                edge_precision="float64",
            ),
            coord,
            types,
            cell,
            neighbor_list=DefaultNeighborList() if method == "auto" else None,
            method="auto" if method == "auto" else "dense",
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
    with (
        patch("deepmd.execution.search.nvalchemi_availability.require_nv_available"),
        patch(
            "deepmd.execution.search.cell_list.is_cell_search_available",
            return_value=True,
        ),
        patch("deepmd.execution.search.vesin.require_vesin_available"),
    ):
        for method in ("dense", "ase", "cell", "vesin", "nv"):
            assert resolve_graph_builder(method, device) == method
