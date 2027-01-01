# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import copy
import re
from typing import (
    Any,
)

import pytest
import torch

from deepmd.dpmodel import (
    build,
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
from deepmd.execution.kernels.device.nv.readout import dpa4c as graph_compress
from deepmd.execution.kernels.dpa4c import (
    availability,
)
from deepmd.execution.kernels.dpa4c import canonical as dpa4c_canonical
from deepmd.execution.kernels.matching.compact import (
    CanonicalStatus,
    ReadoutMode,
    resolve_canonical_lower,
)
from deepmd.execution.kernels.readout import long_range as long_range_kernels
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
)


def test_compact_canonical_eligibility(
    monkeypatch: pytest.MonkeyPatch, nvidia_target: torch.device
) -> None:
    """Only unbounded FP32 models without parameters or excluded pairs are eligible."""
    from deepmd.execution.kernels.matching import compact as contract

    monkeypatch.setattr(contract, "supports_exchange", lambda device: True)
    for variant in ("plain", "spin", "zbl"):
        model = three_block_model(variant, device=default_device())
        assert resolve_canonical_lower(model, device=nvidia_target).evaluator == "graph"
        assert (
            resolve_canonical_lower(model, device=torch.device("cpu")).evaluator is None
        )
    for region, key, value in (
        ("fitting_net", "numb_fparam", 2),
        ("fitting_net", "numb_aparam", 2),
        ("descriptor", "precision", "float64"),
        (None, "pair_exclude_types", [[0, 1]]),
    ):
        config = copy.deepcopy(THREE_BLOCK_CONFIG)
        (config if region is None else config[region])[key] = value
        assert (
            resolve_canonical_lower(build(config), device=nvidia_target).evaluator
            is None
        )

    monkeypatch.setattr(contract, "supports_exchange", lambda device: False)
    message_passing = three_block_model("plain", device=default_device())
    assert message_passing.atomic_model.has_message_passing_across_ranks()
    assert (
        resolve_canonical_lower(message_passing, device=nvidia_target).evaluator is None
    )


@pytest.mark.parametrize(
    ("change", "condition"),
    [
        ({"pair_exclude_types": [[0, 1]]}, "pair_exclude_types"),
        ({"fitting_net": {"resnet_dt": True}}, "energy fitting"),
    ],
)
def test_reject_unsupported_multiblock_compression(
    change: dict,
    condition: str,
    nvidia_target: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preflight and export must reject the same unsupported multi-block configuration."""
    # Generic operators support only one block. Simulate CUDA availability on CPU.
    monkeypatch.setattr(availability, "cuda_shape_available", lambda _: True)
    monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: True)
    config = _compressed_config(32)
    config["descriptor"]["n_blocks"] = 2
    for key, value in change.items():
        if isinstance(value, dict):
            config[key].update(value)
        else:
            config[key] = value
    model = build(config).to("cpu").eval()
    pattern = f"compact canonical.*{condition}"
    route = resolve_canonical_lower(model, device=nvidia_target, as_compressed=True)
    assert route.status is CanonicalStatus.REJECTED
    assert re.search(pattern, route.reason or "")
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    actual = resolve_canonical_lower(model, device=nvidia_target)
    assert actual.status is CanonicalStatus.REJECTED and actual.reason == route.reason


def test_compression_checks_each_term_of_a_linear_model(
    nvidia_target: torch.device,
) -> None:
    """A multi-block term needs a canonical evaluator for the entire composition."""
    first = _compressed_config(32)
    second = _compressed_config(32)
    second["descriptor"]["n_blocks"] = 2
    config = {
        "type": "linear_ener",
        "type_map": first["type_map"],
        "models": [first, second],
        "weights": "mean",
    }
    model = build(config).to("cpu").eval()
    route = resolve_canonical_lower(model, device=nvidia_target, as_compressed=True)
    assert route.status is CanonicalStatus.REJECTED
    reason = route.reason
    assert reason is not None and "composition cannot be fused" in reason
    model.atomic_model.enable_compression(0.5, 1.0, 0.002, 0.002)
    actual = resolve_canonical_lower(model, device=nvidia_target)
    assert actual.status is CanonicalStatus.REJECTED and actual.reason == reason


def test_compression_preflight_checks_canonical_operator_availability(
    nvidia_target: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _compressed_config(32)
    config["descriptor"]["n_blocks"] = 2
    model = build(config).to("cpu").eval()
    # The generic single-block operator is not part of this deployment.
    monkeypatch.setattr(graph_compress, "op_available", lambda spin=False: False)
    from deepmd.execution.runtime.target import (
        kernel_target,
    )

    target = nvidia_target
    monkeypatch.setattr(availability, "cuda_shape_available", lambda _: True)
    with kernel_target(target):
        monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: True)
        assert resolve_canonical_lower(model, as_compressed=True).evaluator == "dpa4c"
        monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: False)
        reason = resolve_canonical_lower(model, as_compressed=True).reason
        assert reason is not None and "lacks the compact canonical operators" in reason
    model.get_descriptor().enable_compression(0.5)
    route = resolve_canonical_lower(model, device=target)
    assert route.status is CanonicalStatus.REJECTED and route.reason == reason

    monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: True)
    assert resolve_canonical_lower(model, device=target).evaluator == "dpa4c"


@pytest.mark.parametrize("channels", [8, 64, 128])  # compressed channel width
def test_auto_lower_kind_selects_compact_canonical(
    channels: int, monkeypatch: pytest.MonkeyPatch, nvidia_target: torch.device
) -> None:
    monkeypatch.setattr(availability, "cuda_shape_available", lambda _: True)
    monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: True)
    model = build(_compressed_config(channels)).to("cpu").eval()
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    assert resolve_canonical_lower(model, device=nvidia_target).evaluator == "dpa4c"
    monkeypatch.setattr(availability, "cuda_shape_available", lambda _: False)
    assert resolve_canonical_lower(model, device=nvidia_target).evaluator != "dpa4c"


def test_folded_charge_state_selects_compact_lower(
    monkeypatch: pytest.MonkeyPatch, nvidia_target: torch.device
) -> None:
    """Only a compressed descriptor folds the condition into its tables."""
    monkeypatch.setattr(availability, "cuda_shape_available", lambda _: True)
    monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: True)
    config = _compressed_config()
    config["descriptor"]["add_chg_spin_ebd"] = True
    config["descriptor"]["default_chg_spin"] = [2.0, 3.0]
    model = build(config).to("cpu").eval()
    assert model.get_dim_chg_spin() == 2
    assert resolve_canonical_lower(model, device=nvidia_target).evaluator != "dpa4c"
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    assert model.get_dim_chg_spin() == 0
    assert resolve_canonical_lower(model, device=nvidia_target).evaluator == "dpa4c"
    monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: False)
    monkeypatch.setattr(dpa4c_canonical, "operator_available", lambda name: True)
    route = resolve_canonical_lower(model, device=nvidia_target)
    assert route.status is CanonicalStatus.SELECTED
    assert route.fitting is ReadoutMode.COMPOSED
    monkeypatch.setattr(dpa4c_canonical, "operator_available", lambda name: False)
    route = resolve_canonical_lower(model, device=nvidia_target)
    assert route.status is CanonicalStatus.FALLBACK
    assert "dpa4c_canonical_compress" in route.reason


@pytest.mark.parametrize(
    ("kernel", "channels", "charge_state"),
    [("les", 1, False), ("sog", 3, False), ("les", 1, True)],
)
def test_compressed_export_accounts_for_charge_folding(
    nvidia_target: torch.device,
    monkeypatch: pytest.MonkeyPatch,
    kernel: str,
    channels: int,
    charge_state: bool,
) -> None:
    """The CUDA deployment check anticipates the folded charge state and readout.

    A second block requires fused force assembly. The scalar projection is
    supported, including a charge constraint folded by compression. Three
    channels require the composed readout, which only serves a single block.
    """
    monkeypatch.setattr(dpa4c_canonical, "operator_available", lambda name: True)
    monkeypatch.setattr(long_range_kernels, "op_available", lambda: True)
    config = _fused_config(kernel, periodic=False, dual_block=True)
    config["long_range"]["channels"] = channels
    if charge_state:
        config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[1, 2])
        config["long_range"]["charge_constraint"] = {"source": "charge_spin"}
    model = build(config).to("cpu").eval()
    initial = resolve_canonical_lower(model, device=nvidia_target)
    assert initial.status is not CanonicalStatus.REJECTED
    before = resolve_canonical_lower(model, device=nvidia_target, as_compressed=True)
    model.atomic_model.enable_compression(0.5)
    after = resolve_canonical_lower(model, device=nvidia_target)
    if channels == 1:
        assert before.status is not CanonicalStatus.REJECTED
        assert after.readout is ReadoutMode.FUSED
    else:
        assert before.status is CanonicalStatus.REJECTED
        assert "fused long-range operator" in before.reason
        assert (
            after.status is CanonicalStatus.REJECTED and after.reason == before.reason
        )


def test_compact_readout_requires_mesh(
    nvidia_target: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mesh operator cannot replace an explicit sum chosen by the model."""
    monkeypatch.setattr(dpa4c_canonical, "operator_available", lambda name: True)
    config = _fused_config("les", periodic=True)
    config["long_range"]["k_grid_mode"] = "ragged"
    model = build(config).cpu().eval()
    model.atomic_model.enable_compression(0.5)
    for live in (True, False):
        route = resolve_canonical_lower(model, device=nvidia_target, live=live)
        assert route.evaluator is None
        assert "Explicit reciprocal sums" in route.reason
    model.atomic_model.long_range.use_mesh_evaluation()
    route = resolve_canonical_lower(model, device=nvidia_target)
    assert route.readout is ReadoutMode.FUSED


def test_canonical_operator_requirements(
    nvidia_target: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the explicit long-range composition needs the source CSR and pullback."""
    config = _compressible_config("les")
    config["long_range"]["charge_net"]["precision"] = "float32"
    model = build(config).to("cpu").eval()
    model.atomic_model.enable_compression(0.5)
    fused = {"dpa4c_canonical_compress_long_range_energy_force"}
    composed = {
        "dpa4c_canonical_compress",
        "dpa4c_canonical_compress_backward_inplace",
        "graph_fitting_energy_gradient",
        "canonical_edge_force_virial",
        "frame_scalar_sum",
        "latent_charge_sum",
    }
    for kernels, expected in (
        (fused | composed, ReadoutMode.FUSED),
        (fused, ReadoutMode.FUSED),
        (composed, ReadoutMode.COMPOSED),
        (composed - {"graph_fitting_energy_gradient"}, ReadoutMode.COMPOSED),
        (composed - {"dpa4c_canonical_compress_backward_inplace"}, None),
    ):
        monkeypatch.setattr(
            long_range_kernels,
            "op_available",
            lambda kernels=kernels: "latent_charge_sum" in kernels,
        )
        monkeypatch.setattr(dpa4c_canonical, "operator_available", kernels.__contains__)
        route = resolve_canonical_lower(model, device=nvidia_target)
        if expected is None:
            assert route.evaluator != "dpa4c"
            assert "dpa4c_canonical_compress_backward_inplace" in route.reason
            continue
        assert route.status is CanonicalStatus.SELECTED
        assert route.evaluator == "dpa4c"
        assert route.readout is expected
        tensor_fitting = (
            expected is ReadoutMode.COMPOSED
            and "graph_fitting_energy_gradient" not in kernels
        )
        assert (route.fitting is ReadoutMode.COMPOSED) == tensor_fitting
        assert route.requires_source_csr is (expected is ReadoutMode.COMPOSED)


def test_custom_fitting_and_hooks_in_compact_graph(
    monkeypatch: pytest.MonkeyPatch,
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

    # Canonical layout never fuses a custom fitting subclass.
    monkeypatch.setattr(
        "deepmd.execution.kernels.dpa4c.canonical.op_available", lambda: True
    )
    monkeypatch.setattr(
        "deepmd.execution.kernels.dpa4c.availability.cuda_shape_available",
        lambda _d: True,
    )
    route = resolve_canonical_lower(
        model, device=torch.device("cuda:0"), as_compressed=True, live=True
    )
    assert route.engine is None or route.fitting is not ReadoutMode.FUSED

    # Forward hooks on atomic_model bypass _fused_energy_force_graph cleanly.
    hooked = build(cfg).cpu().eval()
    hooked.enable_compression(0.5)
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
        got_e = evaluate_graph_outputs(hooked, GraphInputs(graph, batch.atype))[
            "energy_redu"
        ]
    finally:
        handle.remove()
    assert calls == ["atomic"]
    torch.testing.assert_close(got_e, ref_e + 9.0, rtol=1e-4, atol=1e-4)
