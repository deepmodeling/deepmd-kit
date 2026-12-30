# SPDX-License-Identifier: LGPL-3.0-or-later
"""neighbor_graph_method dispatch: 'vesin' routes to the vesin builder and is a
perf-only equivalent of 'dense' (same energy + force); dpmodel/jax fail-fast.
"""

import sys
from types import (
    ModuleType,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.pt_expt.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.pt_expt.fitting.invar_fitting import (
    InvarFitting,
)
from deepmd.pt_expt.model.ener_model import (
    EnergyModel,
)
from deepmd.pt_expt.neighbor.graph_builder import (
    resolve_neighbor_graph_method,
)
from deepmd.pt_expt.neighbor.nv_nlist import (
    is_nv_available,
)
from deepmd.pt_expt.neighbor.vesin_neighbor_list import (
    is_vesin_torch_available,
)
from deepmd.pt_expt.runtime import (
    env,
)

GLOBAL_SEED = 20240101


def test_vesin_torch_availability(monkeypatch):
    module = ModuleType("vesin_torch")
    monkeypatch.setitem(sys.modules, "vesin.torch", None)
    monkeypatch.setitem(sys.modules, "vesin_torch", module)
    assert not is_vesin_torch_available()
    monkeypatch.setattr(module, "NeighborList", object, raising=False)
    assert is_vesin_torch_available()


def _make_model():
    rcut, rcut_smth, sel, nt = 6.0, 2.0, 20, 2
    ds = DescrptDPA1(
        rcut,
        rcut_smth,
        sel,
        nt,
        neuron=[3, 6],
        axis_neuron=2,
        attn=4,
        attn_layer=0,  # graph lower only supports attn_layer == 0
        attn_dotr=True,
        attn_mask=False,
        activation_function="tanh",
        set_davg_zero=False,
        type_one_side=True,
        precision="float64",
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    ft = InvarFitting(
        "energy",
        nt,
        ds.get_dim_out(),
        1,
        mixed_types=ds.mixed_types(),
        precision="float64",
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    return EnergyModel(ds, ft, type_map=["O", "H"]).to(env.DEVICE)


def _eval(model, method, nf: int = 1):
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
    ret = model.forward_common(coord, atype, box, neighbor_graph_method=method)
    # graph path returns the output-agnostic dict (no translated force/virial);
    # energy_redu = total energy, energy_derv_r = d energy / d coord (force parity)
    return ret["energy_redu"], ret["energy_derv_r"]


def test_runtime_default_graph_method_is_configurable():
    model = _make_model()
    model.neighbor_graph_method = "nv"
    assert model._resolve_graph_method(None) == "nv"
    assert model._resolve_graph_method("dense") == "dense"


def test_compiled_model_uses_runtime_graph_method():
    from deepmd.pt_expt.execution.model import (
        ModelExecutor,
    )

    class BuilderCalled(RuntimeError):
        pass

    model = _make_model().train()
    model.neighbor_graph_method = "nv"
    compiled = ModelExecutor(model)
    coord = torch.zeros((1, 2, 3), dtype=torch.float64, device=env.DEVICE)
    atype = torch.zeros((1, 2), dtype=torch.int64, device=env.DEVICE)
    box = torch.eye(3, dtype=torch.float64, device=env.DEVICE).reshape(1, 3, 3) * 8.0
    with (
        patch(
            "deepmd.pt_expt.execution.graph.forward_batch_graph",
            side_effect=BuilderCalled,
        ) as builder,
        patch(
            "deepmd.pt_expt.execution.model.compile_graph",
            side_effect=AssertionError("compiled lower reached before graph builder"),
        ),
        pytest.raises(BuilderCalled),
    ):
        compiled(coord, atype, box)
    assert builder.call_args.args[1] == "nv"


def test_auto_graph_method_uses_nv_only_on_cuda():
    with patch("deepmd.pt_expt.neighbor.nv_nlist.is_nv_available", return_value=True):
        assert resolve_neighbor_graph_method("auto", torch.device("cuda")) == "nv"
        assert resolve_neighbor_graph_method("auto", torch.device("cpu")) == "dense"


def test_auto_graph_method_warns_when_nv_is_unavailable(caplog):
    with (
        patch("deepmd.pt_expt.neighbor.nv_nlist.is_nv_available", return_value=False),
        patch(
            "deepmd.pt_expt.neighbor.nv_nlist.nv_unavailable_reason",
            return_value="nvalchemi-toolkit-ops is not installed. Install it with `pip install nvalchemi-toolkit-ops`.",
        ),
        caplog.at_level("WARNING", logger="deepmd.pt_expt.neighbor.graph_builder"),
    ):
        assert resolve_neighbor_graph_method("auto", torch.device("cuda")) == "dense"

    assert "pip install nvalchemi-toolkit-ops" in caplog.text


def test_nv_probe_handles_cuda_driver_mismatch(monkeypatch, caplog):
    """When PyTorch sees CUDA but Warp initializes CPU-only, auto falls back cleanly."""
    from deepmd.pt_expt.neighbor import graph_builder as gb
    from deepmd.pt_expt.neighbor import (
        nv_nlist,
    )

    fake_warp = ModuleType("warp")
    fake_warp.__version__ = "1.20.1"
    fake_warp.is_cpu_available = lambda: True
    fake_warp.is_cuda_available = lambda: False
    fake_warp.get_cuda_device_count = lambda: 0
    fake_warp.get_cuda_toolkit_version = lambda: (13, 4)
    fake_warp.get_cuda_driver_version = lambda: (12, 2)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(
        sys.modules,
        "nvalchemiops.torch.neighbors",
        ModuleType("nvalchemiops.torch.neighbors"),
    )
    monkeypatch.setitem(sys.modules, "warp", fake_warp)
    nv_nlist.clear_nv_probe_cache()
    gb._warned_auto_no_nv = False
    try:
        assert nv_nlist.is_nv_available("cpu") is True
        assert nv_nlist.is_nv_available("cuda") is False
        reason = nv_nlist.nv_unavailable_reason("cuda")
        assert reason is not None
        assert "13.4" in reason and "12.2" in reason and "warp-lang<1.18" in reason

        with (
            patch(
                "deepmd.pt_expt.neighbor.vesin_neighbor_list.is_vesin_torch_available",
                return_value=False,
            ),
            caplog.at_level("WARNING", logger="deepmd.pt_expt.neighbor.graph_builder"),
        ):
            assert gb.resolve_auto_graph_builder("cuda", nf=4) == "dense"
        assert "warp-lang<1.18" in caplog.text
        assert "pip install nvalchemi-toolkit-ops" not in caplog.text

        with pytest.raises(RuntimeError, match=r"warp-lang<1\.18"):
            resolve_neighbor_graph_method("nv", torch.device("cuda"))
    finally:
        nv_nlist.clear_nv_probe_cache()


def test_has_op_checks_device_kernels_and_monkeypatches(monkeypatch):
    from deepmd.pt_expt.runtime import (
        cxx_op,
    )

    assert cxx_op.has_op("ragged_nv_prep_and_count", "cpu") is False
    assert cxx_op.has_op("neighbor_search", "mps") is False
    monkeypatch.setattr(
        torch.ops.deepmd, "fake_py_fallback", lambda: None, raising=False
    )
    assert cxx_op.has_op("fake_py_fallback", "cpu") is False
    assert cxx_op.has_op("fake_py_fallback", "cuda") is False


def test_explicit_nv_rejects_cpu():
    with pytest.raises(ValueError, match="requires a CUDA"):
        resolve_neighbor_graph_method("nv", torch.device("cpu"))


@pytest.mark.parametrize(
    ("device", "nv", "cell", "vesin", "nf", "expected"),
    [
        ("cpu", False, True, True, 1, "cell"),
        ("cpu", False, False, True, 1, "vesin"),
        ("cpu", False, False, True, 4, "dense"),
        ("cpu", True, False, False, 1, "dense"),
        ("cuda", True, True, True, 1, "vesin"),
        ("cuda", True, True, True, 4, "nv"),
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
) -> None:
    from deepmd.pt_expt.neighbor import graph_builder as gb

    gb._warned_auto_no_nv = False
    with (
        patch("deepmd.pt_expt.neighbor.nv_nlist.is_nv_available", return_value=nv),
        patch(
            "deepmd.pt_expt.neighbor.cell_graph_builder.is_cell_search_available",
            return_value=cell,
        ),
        patch(
            "deepmd.pt_expt.neighbor.vesin_neighbor_list.is_vesin_torch_available",
            return_value=vesin,
        ),
    ):
        assert gb.resolve_auto_graph_builder(device, nf=nf) == expected


def test_resolve_auto_graph_builder_warns_once(caplog) -> None:
    """CUDA-without-nv warning is once per process, not once per batch."""
    from deepmd.pt_expt.neighbor import graph_builder as gb

    gb._warned_auto_no_nv = False
    with (
        patch("deepmd.pt_expt.neighbor.nv_nlist.is_nv_available", return_value=False),
        patch(
            "deepmd.pt_expt.neighbor.vesin_neighbor_list.is_vesin_torch_available",
            return_value=False,
        ),
        caplog.at_level("WARNING", logger="deepmd.pt_expt.neighbor.graph_builder"),
    ):
        assert gb.resolve_auto_graph_builder("cuda", nf=4) == "dense"
        assert gb.resolve_auto_graph_builder("cuda", nf=4) == "dense"
    msgs = [
        r.getMessage()
        for r in caplog.records
        if "Falling back from neighbor_graph_method='auto'" in r.getMessage()
    ]
    assert len(msgs) == 1


@pytest.mark.parametrize("nf", [None, 1.5, True, False, 0, -1])
def test_resolve_auto_graph_builder_rejects_invalid_nf(nf) -> None:
    from deepmd.pt_expt.neighbor.graph_builder import (
        resolve_auto_graph_builder,
    )

    with pytest.raises(ValueError, match="nf must"):
        resolve_auto_graph_builder("cpu", nf=nf)


@pytest.mark.skipif(not is_vesin_torch_available(), reason="vesin[torch] not installed")
@pytest.mark.parametrize("nf", [1, 4])
def test_vesin_matches_dense_energy_force(nf: int):
    torch.manual_seed(0)
    model = _make_model()
    e_d, f_d = _eval(model, "dense", nf=nf)
    e_v, f_v = _eval(model, "vesin", nf=nf)
    tol = 1e-12 if env.DEVICE.type == "cpu" else 1e-10
    torch.testing.assert_close(e_v, e_d, rtol=tol, atol=tol)
    torch.testing.assert_close(f_v, f_d, rtol=tol, atol=tol)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_nv_available()),
    reason="nvalchemiops requires CUDA + nvalchemi-toolkit-ops",
)
@pytest.mark.parametrize("nf", [1, 4])
def test_nv_matches_dense_energy_force(nf: int):
    torch.manual_seed(0)
    model = _make_model()
    e_d, f_d = _eval(model, "dense", nf=nf)
    e_n, f_n = _eval(model, "nv", nf=nf)
    tol = 1e-10  # CUDA fp64: absorbs scatter-atomic / index_add nondeterminism
    torch.testing.assert_close(e_n, e_d, rtol=tol, atol=tol)
    torch.testing.assert_close(f_n, f_d, rtol=tol, atol=tol)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_nv_available()),
    reason="nvalchemiops requires CUDA + nvalchemi-toolkit-ops",
)
def test_nv_single_frame_preserves_periodic_cutoff() -> None:
    """Compacting a padded frame preserves the matrix search at a cutoff tie."""
    from deepmd.pt_expt.model.batch_graph import (
        build_batch_graph,
    )
    from deepmd.pt_expt.neighbor.nv_graph_builder import (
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
    batch = build_batch_graph(model, "nv", coord, atype, box, None)
    expected = build_neighbor_graph_nv(
        coord[:, ::2], atype[:, ::2], box, model.get_rcut()
    )
    assert batch.node_index is not None and batch.node_index.tolist() == [0, 2]
    torch.testing.assert_close(batch.graph.edge_index, expected.edge_index)
    torch.testing.assert_close(batch.graph.edge_mask, expected.edge_mask)
    torch.testing.assert_close(batch.graph.edge_vec, expected.edge_vec, atol=0, rtol=0)


def test_dpmodel_backend_rejects_vesin():
    """dpmodel/jax fail-fast names vesin/nv as pt_expt-only."""
    from deepmd.dpmodel.descriptor.dpa1 import DescrptDPA1 as DPDescrptDPA1
    from deepmd.dpmodel.fitting.invar_fitting import InvarFitting as DPInvarFitting
    from deepmd.dpmodel.model.ener_model import EnergyModel as DPEnergyModel

    rcut, rcut_smth, sel, nt = 6.0, 2.0, 20, 2
    ds = DPDescrptDPA1(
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
    )
    ft = DPInvarFitting(
        "energy",
        nt,
        ds.get_dim_out(),
        1,
        mixed_types=ds.mixed_types(),
        precision="float64",
        seed=GLOBAL_SEED,
    )
    model = DPEnergyModel(ds, ft, type_map=["O", "H"])
    coord = np.random.default_rng(0).random((1, 6, 3)) * 4.0
    atype = np.array([[0, 1, 1, 0, 1, 1]], dtype=np.int64)
    box = (np.eye(3) * 6.0).reshape(1, 3, 3)
    with pytest.raises(ValueError, match="pt_expt backend"):
        model.call_common(coord, atype, box, neighbor_graph_method="vesin")
    with pytest.raises(ValueError, match="pt_expt backend"):
        model.call_common(coord, atype, box, neighbor_graph_method="nv")


def test_explicit_method_fails_fast_for_ineligible_descriptor():
    """An EXPLICIT neighbor_graph_method must fail fast when the descriptor
    has no graph lower (mirrors the dpmodel guard; the default-path check in
    _resolve_graph_method does not protect explicit methods).
    """
    from deepmd.pt_expt.descriptor.se_e2_a import (
        DescrptSeA,
    )

    # se_e2_a: mixed_types() is False and there is no graph lower
    ds = DescrptSeA(
        6.0,
        2.0,
        [10, 10],
        neuron=[3, 6],
        axis_neuron=2,
        precision="float64",
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    ft = InvarFitting(
        "energy",
        2,
        ds.get_dim_out(),
        1,
        mixed_types=ds.mixed_types(),
        precision="float64",
        seed=GLOBAL_SEED,
    ).to(env.DEVICE)
    model = EnergyModel(ds, ft, type_map=["O", "H"]).to(env.DEVICE)
    coord = torch.rand(1, 4, 3, dtype=torch.float64, device=env.DEVICE) * 3
    atype = torch.zeros(1, 4, dtype=torch.int64, device=env.DEVICE)
    box = (torch.eye(3, dtype=torch.float64, device=env.DEVICE) * 6).reshape(1, 9)
    for method in ("dense", "ase", "vesin", "nv"):
        with pytest.raises(NotImplementedError, match="graph lower"):
            model.call_common(coord, atype, box, neighbor_graph_method=method)
