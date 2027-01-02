# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import copy
from typing import (
    Any,
)

import pytest
import torch

from deepmd import (
    execution,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.deploy.compression import (
    compress,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.terms.linear import (
    learned_atomic_models,
)
from deepmd.dpmodel.definition.presets import (
    expand_model_preset,
)
from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.execution.binding.outputs import (
    evaluate_graph_outputs,
)
from deepmd.execution.exchange.local import (
    supports_exchange,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.geometry.csr import (
    canonicalize_neighbor_graph,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
    forward_graph,
)
from deepmd.execution.kernels.dpa4c import (
    availability,
    frames,
)
from deepmd.execution.kernels.matching import (
    registration,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
)
from deepmd.tensors import (
    device,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.compositions.long_range import (
    _compressible_config,
    _fused_config,
)
from tests.cases.model_inputs.dpa4 import (
    THREE_BLOCK_CONFIG,
    three_block_model,
)
from tests.cases.model_inputs.dpa4c import (
    _compressed_config,
    activate_blocks,
)
from tests.support.deployment.artifacts.responses import (
    assert_energy_response,
)


def _installed(
    monkeypatch: pytest.MonkeyPatch,
    kernels: set[str] | None = None,
    *,
    target: str = "cuda",
) -> None:
    """Simulate the target without changing the host reference kernels."""

    def available(name: str) -> bool:
        if backend_device_type() != target:
            return registration.operator_available(name)
        return kernels is None or name in kernels

    monkeypatch.setattr(availability, "operator_available", available)
    monkeypatch.setattr(frames, "operator_available", available)


@pytest.fixture
def target(
    nvidia_target: torch.device, monkeypatch: pytest.MonkeyPatch
) -> execution.Target:
    """Match real equations on host tensors with a simulated NVIDIA installation."""
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    monkeypatch.setattr(
        device, "resolve_device", lambda value=None: value or torch.device("cpu")
    )
    monkeypatch.setattr(
        torch.ops.deepmd, "dpa4c_shape_compiled", lambda *args: True, raising=False
    )
    _installed(monkeypatch)
    return execution.Target(nvidia_target)


_RESPONSE = execution.Request(
    ("energy", "atom_energy", "force", "virial", "atom_virial")
)


def test_compact_canonical_eligibility(
    monkeypatch: pytest.MonkeyPatch, target: execution.Target
) -> None:
    """Graph evaluation preserves the frame conditions and exchange requirements."""
    for variant in ("plain", "spin", "zbl"):
        model = three_block_model(variant, device=default_device())
        for destination in (target, execution.Target(torch.device("cpu"))):
            bound = execution.bind(model, _RESPONSE, destination, graph_method="dense")
            assert bound.plan is not None and bound.kernel is None
            assert model.atomic_model.supports_canonical_graph()
    for region, key, value in (
        ("fitting_net", "numb_fparam", 2),
        ("fitting_net", "numb_aparam", 2),
        ("descriptor", "precision", "float64"),
        (None, "pair_exclude_types", [[0, 1]]),
    ):
        config = copy.deepcopy(THREE_BLOCK_CONFIG)
        (config if region is None else config[region])[key] = value
        model = build(config).cpu().eval()
        bound = execution.bind(model, _RESPONSE, target)
        assert bound.kernel is None
        if region == "fitting_net":
            condition = bound.frame_requirements.conditions[key.removeprefix("numb_")]
            assert condition.axes[-1] == 2
        else:
            assert not model.atomic_model.supports_canonical_graph()

    message_passing = three_block_model("plain", device=default_device())
    assert message_passing.atomic_model.has_message_passing_across_ranks()
    for missing in (None, "border_exchange", "border_exchange_backward"):
        monkeypatch.setattr(
            registration, "has_op", lambda name, *args, **kwargs: name != missing
        )
        assert supports_exchange(target.device) is (missing is None)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"pair_exclude_types": [[0, 1]]}, id="pair_exclude_types"),
        pytest.param({"fitting_net": {"resnet_dt": True}}, id="energy_fitting"),
    ],
)
def test_multiblock_compression_preserves_equations(
    change: dict, target: execution.Target
) -> None:
    """An unsupported readout leaves every compressed block on the original graph."""
    config = _compressed_config(32)
    config["descriptor"]["n_blocks"] = 2
    for key, value in change.items():
        if isinstance(value, dict):
            config[key].update(value)
        else:
            config[key] = value
    model = build(config).to("cpu").eval()
    activate_blocks(model.get_descriptor())
    _check_table_fallback(model, target)


def _check_table_fallback(model: torch.nn.Module, target: execution.Target) -> None:
    positions = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.0, 1.2, 0.5]]], dtype=torch.float64
    )
    types = torch.tensor([[0, 1, 0]])
    batch = AtomicFrames(positions, types)
    cpu = execution.Target(positions.device)
    assert execution.bind(model, _RESPONSE, target).kernel is None
    expected = forward_graph(model, positions, types, do_atomic_virial=True)
    report = compress(model, mode="required")
    assert report is not None and report["tables"]
    assert execution.bind(model, _RESPONSE, target).kernel is None
    evaluate = execution.bind(model, _RESPONSE, cpu)
    result = evaluate(batch)
    assert expected["force"].abs().max() > 0
    assert_energy_response(result, expected, _RESPONSE.outputs, rtol=1e-4, atol=8e-6)

    # Vary the constant coefficient of one radial channel in each term alone.
    for term in learned_atomic_models(model.atomic_model):
        table = term.descriptor.compress_data
        saved = table[:, 0].clone()
        table[:, 0].add_(0.25)
        changed = evaluate(batch)
        assert not torch.allclose(changed["energy"], result["energy"])
        assert not torch.allclose(changed["force"], result["force"])
        table[:, 0].copy_(saved)


def test_compression_checks_each_term_of_a_linear_model(
    target: execution.Target,
) -> None:
    """Each term reads its own tables even when a joint kernel cannot serve both."""
    first = _compressed_config(32)
    second = _compressed_config(32)
    second["descriptor"].update(n_blocks=2, seed=53)
    config = {
        "type": "linear_ener",
        "type_map": first["type_map"],
        "models": [first, second],
        "weights": "mean",
    }
    model = build(config).to("cpu").eval()
    activate_blocks(model.atomic_model.models[1].descriptor)
    _check_table_fallback(model, target)
    assert all(term.descriptor.compress for term in model.atomic_model.models)


def test_compression_preflight_checks_canonical_operator_availability(
    target: execution.Target, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-block frame evaluation needs no generic single-block kernel."""
    config = _compressed_config(32)
    config["descriptor"]["n_blocks"] = 2
    model = build(config).cpu().eval()
    model.atomic_model.enable_compression(0.5)
    required = {"dpa4c_frames", "dpa4c_canonical_compress_energy_force"}
    for missing in (None, *sorted(required)):
        _installed(
            monkeypatch, required - {missing} if missing is not None else required
        )
        bound = execution.bind(model, _RESPONSE, target)
        assert isinstance(bound.kernel, frames.FrameEnergy) is (missing is None)
        assert not bound.operators


@pytest.mark.parametrize("channels", [8, 64, 128])
def test_auto_lower_kind_selects_compact_canonical(
    channels: int, monkeypatch: pytest.MonkeyPatch, target: execution.Target
) -> None:
    model = build(_compressed_config(channels)).cpu().eval()
    model.atomic_model.enable_compression(0.5)
    assert isinstance(
        execution.bind(model, _RESPONSE, target).kernel, frames.FrameEnergy
    )
    for query in (lambda *args: False, None):
        monkeypatch.setattr(torch.ops.deepmd, "dpa4c_shape_compiled", query)
        bound = execution.bind(model, _RESPONSE, target)
        assert bound.kernel is None and not bound.operators


def test_folded_charge_state_selects_compact_lower(
    monkeypatch: pytest.MonkeyPatch, target: execution.Target
) -> None:
    """Only the fixed descriptor state can enter a condition-free kernel."""
    config = _compressed_config()
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[2.0, 3.0])
    model = build(config).cpu().eval()
    assert model.get_dim_chg_spin() == 2
    assert execution.bind(model, _RESPONSE, target).kernel is None
    report = compress(model, mode="required")
    assert report is not None and tuple(report["charge_spin"]) == (2, 3)
    assert model.get_dim_chg_spin() == 0
    assert isinstance(
        execution.bind(model, _RESPONSE, target).kernel, frames.FrameEnergy
    )
    kernels = {"dpa4c_graph_compress", "dpa4c_graph_compress_backward"}
    _installed(monkeypatch, kernels)
    bound = execution.bind(model, _RESPONSE, target)
    assert bound.kernel is None and kernels <= set(bound.operators)
    kernels.clear()
    bound = execution.bind(model, _RESPONSE, target)
    assert bound.kernel is None and not bound.operators


@pytest.mark.parametrize(
    ("kernel", "channels", "charge_state"),
    [("les", 1, False), ("sog", 3, False), ("les", 1, True)],
)
def test_compressed_export_accounts_for_charge_folding(
    target: execution.Target, kernel: str, channels: int, charge_state: bool
) -> None:
    """A scalar charge projection needs every external charge constraint folded."""
    config = _fused_config(kernel, periodic=False, dual_block=True)
    config["long_range"]["channels"] = channels
    if charge_state:
        config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[1, 2])
        config["long_range"]["charge_constraint"] = {"source": "charge_spin"}
    model = build(config).cpu().eval()
    assert execution.bind(model, _RESPONSE, target).kernel is None
    report = compress(model, mode="required")
    assert report is not None and report["tables"]
    bound = execution.bind(model, _RESPONSE, target)
    if channels == 1:
        assert bound.kernel is not None and bound.kernel.charge is not None
        if charge_state:
            field = model.atomic_model.long_range
            assert not field.uses_charge_spin()
            field.charge_state = None
            assert execution.bind(model, _RESPONSE, target).kernel is None
    else:
        assert bound.kernel is None and not bound.operators


def test_compact_readout_requires_mesh(target: execution.Target) -> None:
    """A mesh operator cannot replace an explicit sum chosen by the model."""
    config = _fused_config("les", periodic=True)
    config["long_range"]["k_grid_mode"] = "ragged"
    model = build(config).cpu().eval()
    model.atomic_model.enable_compression(0.5)
    assert execution.bind(model, _RESPONSE, target).kernel is None
    assert model.atomic_model.long_range.k_grid_mode == "ragged"
    model.atomic_model.long_range.use_mesh_evaluation()
    assert execution.bind(model, _RESPONSE, target).kernel.charge is not None


@pytest.mark.parametrize("dual_block", [False, True])
def test_cpu_domain_descriptor(
    monkeypatch: pytest.MonkeyPatch, dual_block: bool
) -> None:
    """Only a single local block can share the candidate descriptor across domains."""
    config = _fused_config("les", periodic=False, dual_block=dual_block)
    model = build(config).cpu().eval()
    model.atomic_model.enable_compression(0.5)
    request = execution.Request(("energy", "force", "virial"))
    cpu = torch.device("cpu")
    domain = execution.Target(cpu, "domain")
    _installed(monkeypatch, target="cpu")
    bound = execution.bind(model, request, domain)
    candidates = execution.bind(model, request, execution.Target(cpu, "candidates"))
    assert bound.kernel is None and bound.remote_sources
    assert bound.operators == candidates.operators
    assert ("dpa4c_graph_compress_backward" in bound.operators) is not dual_block


def test_canonical_operator_requirements(
    target: execution.Target, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fused charge head and the differentiable graph have distinct dependencies."""
    config = _compressible_config("les")
    config["long_range"]["charge_net"]["precision"] = "float32"
    model = build(config).cpu().eval()
    model.atomic_model.enable_compression(0.5)
    fused = {"dpa4c_frames", "dpa4c_canonical_compress_long_range_energy_force"}
    graph = {
        "dpa4c_graph_compress",
        "dpa4c_graph_compress_backward",
        "graph_fitting_energy_gradient",
        "canonical_edge_force_virial",
        "frame_scalar_sum",
        "latent_charge_sum",
    }
    for kernels in (
        fused | graph,
        fused,
        graph,
        graph - {"graph_fitting_energy_gradient"},
        graph - {"dpa4c_graph_compress_backward"},
    ):
        _installed(monkeypatch, kernels)
        bound = execution.bind(model, _RESPONSE, target)
        assert (bound.kernel is not None) is (fused <= kernels)
        assert ("dpa4c_graph_compress" in bound.operators) is (
            "dpa4c_graph_compress_backward" in kernels
        )


def test_custom_fitting_and_hooks_in_compact_graph(
    target: execution.Target,
) -> None:
    """Custom fittings and hooks must participate in compact evaluation."""

    class DoubleEnergyFitting(EnergyFittingNet):
        def forward(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
            ret = super().forward(*args, **kwargs)
            ret["energy"] = ret["energy"] * 2.0 + 1.5
            return ret

    cfg = expand_model_preset(
        {
            "preset": "dpa4c-nano-v20261111",
            "type_map": ["O", "H"],
            "descriptor": {
                "rcut": 4.0,
                "add_chg_spin_ebd": False,
                "precision": "float32",
                "seed": 42,
            },
            "fitting_net": {"neuron": [8, 8], "precision": "float32", "seed": 42},
        }
    )
    cfg["descriptor"].pop("default_chg_spin", None)
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.2]]], dtype=torch.float64
    )
    atype = torch.tensor([[0, 1, 0]], dtype=torch.int64)

    # Custom EnergyFittingNet subclass is never bypassed by graph_fitting or fused EF.
    model = build(cfg).cpu().eval()
    base_out = forward_graph(model, coord, atype)
    model.atomic_model.fitting_net = (
        DoubleEnergyFitting.deserialize(model.atomic_model.fitting_net.serialize())
        .cpu()
        .eval()
    )
    custom_out = forward_graph(model, coord, atype)
    torch.testing.assert_close(
        custom_out["energy"], base_out["energy"] * 2.0 + 4.5, rtol=1e-4, atol=1e-4
    )

    model.enable_compression(0.5)
    batch = build_batch_graph(model, "dense", coord, atype, None, None)
    graph = canonicalize_neighbor_graph(batch.graph, batch.atype.shape[0])
    graph.edge_vec = graph.edge_vec.to(torch.float32)
    graph.n_local = graph.n_node.clone()
    comp_custom = evaluate_graph_outputs(model, GraphInputs(graph, batch.atype))
    torch.testing.assert_close(
        comp_custom["energy_redu"], custom_out["energy"], rtol=1e-3, atol=1e-3
    )

    assert execution.bind(model, _RESPONSE, target).kernel is None

    # Forward hooks on atomic_model bypass _fused_energy_force_graph cleanly.
    hooked = build(cfg).cpu().eval()
    hooked.enable_compression(0.5)
    assert execution.bind(hooked, _RESPONSE, target).kernel is not None
    ref_e = evaluate_graph_outputs(hooked, GraphInputs(graph, batch.atype))[
        "energy_redu"
    ]
    calls: list[str] = []
    handle = hooked.atomic_model.register_forward_hook(
        lambda _m, _i, out: (
            calls.append("atomic"),
            {k: v + 3.0 if k == "energy" else v for k, v in out.items()},
        )[1]
    )
    try:
        assert execution.bind(hooked, _RESPONSE, target).kernel is None
        got_e = evaluate_graph_outputs(hooked, GraphInputs(graph, batch.atype))[
            "energy_redu"
        ]
    finally:
        handle.remove()
    assert calls == ["atomic"]
    torch.testing.assert_close(got_e, ref_e + 9.0, rtol=1e-4, atol=1e-4)
