# SPDX-License-Identifier: LGPL-3.0-or-later
"""Kernel eligibility and actual graph inputs for compact DPA4 calculations."""

import copy
import re

import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.execution.bindings.forward import (
    evaluate_graph_outputs,
)
from deepmd.execution.contract import (
    CanonicalStatus,
    ReadoutMode,
    resolve_canonical_lower,
)
from deepmd.execution.kernels import long_range as long_range_kernels
from deepmd.execution.kernels.dpa4c import (
    availability,
)
from deepmd.execution.kernels.dpa4c import canonical as dpa4c_canonical
from deepmd.execution.kernels.dpa4c import (
    graph_compress,
)
from deepmd.execution.programs.canonical import (
    trace_canonical_graph,
)
from deepmd.execution.programs.layout import (
    CanonicalInputs,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.communication import (
    BorderPlan,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)

from ....cases.models.canonical import (
    _CONFIG,
    _model,
)
from ....cases.models.dpa1 import (
    DPA1_CONFIG,
)
from ....cases.models.dpa4c import (
    _compressed_config,
)
from ...support.dpa4c_graph import (
    assert_graph_outputs,
    compact_sample,
)
from ...support.long_range import (
    _compressible_config,
    _fused_config,
)

_GPU = pytest.mark.skipif(
    not is_nvidia(env.DEVICE) or not torch.cuda.is_available(),
    reason="requires an NVIDIA GPU",
)


def test_compact_canonical_eligibility(
    monkeypatch: pytest.MonkeyPatch, nvidia_target: torch.device
) -> None:
    """Only unbounded FP32 models without parameters or excluded pairs are eligible."""
    from deepmd.execution import (
        contract,
    )

    monkeypatch.setattr(contract, "supports_exchange", lambda device, *, compact: True)
    for variant in ("plain", "spin", "zbl"):
        model = _model(variant)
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
        config = copy.deepcopy(_CONFIG)
        (config if region is None else config[region])[key] = value
        assert (
            resolve_canonical_lower(build(config), device=nvidia_target).evaluator
            is None
        )

    monkeypatch.setattr(contract, "supports_exchange", lambda device, *, compact: False)
    message_passing = _model("plain")
    assert message_passing.atomic_model.has_message_passing_across_ranks()
    assert (
        resolve_canonical_lower(message_passing, device=nvidia_target).evaluator is None
    )


@pytest.mark.parametrize(
    ("descriptor", "precision"),
    [("se_atten", "float32"), ("se_atten_v2", "float32"), ("se_atten_v2", "float64")],
)
def test_compressed_graph_uses_compute_precision_edge_geometry(
    descriptor: str, precision: str
) -> None:
    """Compressed full neighborhoods retain the descriptor's geometry precision."""
    config = copy.deepcopy(DPA1_CONFIG)
    config["descriptor"].update(type=descriptor, precision=precision)
    if descriptor == "se_atten":
        config["descriptor"]["tebd_input_mode"] = "strip"
    model = build(config).eval()
    model.get_descriptor().enable_compression(0.5)
    assert model.atomic_model.graph_edge_dtype() == precision
    assert not model_uses_bounded_neighbors(model)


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


@pytest.mark.cuda_ci
@_GPU
@pytest.mark.parametrize("channels", [8, 64])
def test_source_csr_placeholders(
    monkeypatch: pytest.MonkeyPatch, channels: int
) -> None:
    """Two-entry source CSR placeholders suppress only the per-atom virial."""
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    model = build(_compressed_config(channels)).to(env.DEVICE).eval()
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    sample, compact = compact_sample(model)
    inputs = CanonicalInputs.from_graph(compact, atype=sample.atype)
    route = resolve_canonical_lower(model, device=env.DEVICE)
    assert route.evaluator == "dpa4c"
    program = trace_canonical_graph(
        model,
        dict(inputs.named_tensors()),
        route=route.prepare_weights(snapshot=True),
        do_atomic_virial=True,
        tracing_mode="symbolic",
        _allow_non_fake_inputs=True,
    )
    complete = program(*inputs.tensor_args())
    short = inputs._replace(
        source_row_ptr=inputs.source_row_ptr.new_zeros(2),
        source_order=inputs.source_order.new_zeros(2),
    )
    declined = program(*short.tensor_args())
    assert complete["atom_virial"].any()
    assert not declined["atom_virial"].any()
    assert declined.keys() == complete.keys()
    for key, value in complete.items():
        if key != "atom_virial":
            assert torch.equal(declined[key], value), key


@pytest.mark.cuda_ci
@_GPU
def test_multiblock_trace_reads_border_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """The communicator and both halo tensors must reach the fused operator."""
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    config = _compressed_config(32)
    config["descriptor"]["n_blocks"] = 2
    model = build(config).to(env.DEVICE).eval()
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    sample, compact = compact_sample(model)
    plan = BorderPlan.single_domain(env.DEVICE)
    inputs = CanonicalInputs.from_graph(
        compact,
        atype=sample.atype,
        communicator=plan.communicator,
        halo_send=plan.send_nodes,
        halo_swaps=plan.swaps,
    )
    route = resolve_canonical_lower(model, device=env.DEVICE)
    traced = trace_canonical_graph(
        model,
        dict(inputs.named_tensors()),
        route=route.prepare_weights(snapshot=True),
        do_atomic_virial=True,
        tracing_mode="symbolic",
        _allow_non_fake_inputs=True,
    )
    placeholders = {
        node.name: node for node in traced.graph.nodes if node.op == "placeholder"
    }
    for name in ("communicator", "halo_send", "halo_swaps"):
        assert any(
            user.target
            is torch.ops.deepmd.dpa4c_canonical_compress_energy_force.default
            for user in placeholders[name].users
        ), name


@pytest.mark.cuda_ci
@_GPU
def test_compact_case_embedding_with_vacuum_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The compact program reproduces a shared branch with a vacuum reference."""
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    config = _compressed_config()
    config["type_map"] = ["O", "H"]
    config["fitting_net"].update({"dim_case_embd": 3, "vacuum_ref": True})
    config["preset_out_bias"] = {"energy": {"O": -3.0, "H": 0.5}}
    model = build(config).to(env.DEVICE).eval()
    model.get_fitting_net().set_case_embd(1)
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    sample, compact = compact_sample(model)
    reference = evaluate_graph_outputs(model, sample)
    selected = copy.deepcopy(model)
    selected.get_fitting_net().fold_case_embedding()
    selected.fold_vacuum_reference()
    route = resolve_canonical_lower(selected, device=env.DEVICE)
    assert route.evaluator == "dpa4c"
    inputs = CanonicalInputs.from_graph(compact, atype=sample.atype)
    program = trace_canonical_graph(
        selected,
        dict(inputs.named_tensors()),
        route=route.prepare_weights(snapshot=True),
        do_atomic_virial=False,
        tracing_mode="symbolic",
        _allow_non_fake_inputs=True,
    )
    assert model.get_fitting_net().dim_case_embd == 3
    assert_graph_outputs(program(*inputs.tensor_args()), reference, compact=True)
