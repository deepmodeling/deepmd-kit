# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4C export policy, compressed programs and graph replay."""

import re
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.kernels.dpa4c import canonical as dpa4c_canonical
from deepmd.execution.kernels.dpa4c import (
    graph_compress,
    profile,
)
from deepmd.execution.programs.contract import (
    CanonicalInputs,
    CanonicalStatus,
    ReadoutMode,
    resolve_canonical_lower,
)
from deepmd.execution.programs.metadata import (
    Communication,
    communication,
    program_metadata,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.cxx_op import (
    has_op,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.export.compress import (
    can_auto_compress,
)
from deepmd.export.snapshot import (
    compressed_export_unsupported_reason,
    prepare_model,
    resolve_export,
)
from deepmd.export.tracing import (
    trace_lower,
)

from ...cases.models.dpa4c import (
    _compressed_config,
    _config,
)
from ..support.dpa4c_graph import (
    activate_charge_projection,
    charge_states,
    compact_sample,
)
from .export_helpers import (
    check_graph_export,
    graph_example,
    graph_from_sample,
    trace_model,
)

_GPU = pytest.mark.skipif(
    not is_nvidia(env.DEVICE) or not torch.cuda.is_available(),
    reason="requires an NVIDIA GPU",
)


def test_multiblock_communication_is_specific_to_the_lower(
    monkeypatch: pytest.MonkeyPatch, nvidia_target: torch.device
) -> None:
    """The compact program performs its own halo exchange."""
    config = _compressed_config(32)
    single = get_model(config).eval()
    assert communication(single, "graph") is Communication.LOCAL
    config["descriptor"]["n_blocks"] = 2
    model = get_model(config).eval()
    assert model.atomic_model.has_message_passing_across_ranks()
    monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: True)
    monkeypatch.setattr(profile, "cuda_shape_available", lambda _: True)
    monkeypatch.setattr(
        "deepmd.execution.programs.metadata.supports_exchange",
        lambda device, *, compact: device == nvidia_target and not compact,
    )
    for kind, needs_sibling in (
        ("graph", True),
        ("dpa_canonical", False),
    ):
        assert (communication(model, kind) is Communication.SEPARATE) is needs_sibling
        if kind == "dpa_canonical":
            model.get_descriptor().enable_compression(0.5)
        data = {"model": model.serialize()}
        snapshot = resolve_export("model.pt2", data, kind, device=nvidia_target)
        metadata = program_metadata(
            snapshot.model,
            canonical_route=snapshot.route,
            device=snapshot.target_device,
        )
        assert metadata["bounded_neighbors"] is False
        assert "graph_selection_limit" not in metadata
        assert metadata["has_message_passing"] is True
        assert metadata["has_comm_artifact"] is needs_sibling
        assert metadata["graph_main_halo"] is (kind == "dpa_canonical")
        if kind == "dpa_canonical":
            assert not metadata["canonical_requires_source_csr"]
    with pytest.raises(ValueError, match="requires all neighbors"):
        resolve_export("model.pte", data, "nlist", device=torch.device("cpu"))


def _assert_exported_outputs(
    exported: dict[str, torch.Tensor],
    reference: dict[str, torch.Tensor],
    *,
    compact: bool = False,
) -> None:
    """Compare the outputs of an exported lower with those of the autograd lower."""
    for key, name in (
        ("energy", "energy_redu"),
        ("force", "energy_derv_r"),
        ("virial", "energy_derv_c_redu"),
    ):
        expected = reference[name]
        if key != "energy":
            expected = expected.squeeze(-2)
        if compact:
            # The fused operator returns FP64 forces and a 3 by 3 frame virial.
            expected = expected.double()
            if key == "virial":
                expected = expected.unflatten(-1, (3, 3))
        torch.testing.assert_close(exported[key], expected, atol=8e-6, rtol=1e-4)


def test_graph_export() -> None:
    model = get_model(_config()).to("cpu").eval()
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.1, 0.2, 0.3], [0.1, 1.3, 0.2]]],
        dtype=torch.float64,
    )
    check_graph_export(
        model,
        coord,
        torch.tensor([[0, 1, 0]]),
        output_keys=("energy", "force", "virial", "atom_virial"),
        do_atomic_virial=True,
    )


def test_compressed_graph_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A compressed program with empty optional tables retains physical derivatives."""
    from deepmd.export.serialization import (
        deserialize_to_file,
    )
    from deepmd.infer import (
        DeepPot,
    )

    monkeypatch.setenv("DP_CUDA_INFER", "1")
    model = get_model(_compressed_config()).to("cpu").eval()
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.1, 0.2, 0.3], [0.1, 1.3, 0.2]]],
        dtype=torch.float64,
    )
    atype = torch.tensor([[0, 1, 0]])
    expected = model(coord, atype, do_atomic_virial=True)
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    path = str(tmp_path / "compressed.pte")
    deserialize_to_file(path, {"model": model.serialize()}, lower_kind="graph")
    with DeepPot(path, auto_batch_size=False) as deployed:
        assert deployed.session.metadata["graph_edge_dtype"] == "float32"
        assert "charge_state_constants" not in deployed.session.metadata
        actual = deployed.eval(coord.numpy(), None, atype[0].numpy(), atomic=True)
    keys = ("energy", "force", "virial", "atom_energy", "atom_virial")
    for key, output in zip(keys, actual, strict=True):
        reference = expected[key].detach().numpy()
        assert np.abs(reference).max() > 1e-6
        np.testing.assert_allclose(output, reference, atol=8e-6, rtol=1e-4, err_msg=key)


def test_compressed_charge_state_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    """The AOTI rebuild program identifies the charge-dependent constants by name."""
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    monkeypatch.setattr(profile, "cuda_shape_available", lambda _: False)
    monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: False)
    monkeypatch.setattr(graph_compress, "op_available", lambda *args: False)
    monkeypatch.setattr(graph_compress, "ef_op_available", lambda *args: False)
    config = _compressed_config()
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[2.0, 3.0])
    model = get_model(config).to("cpu").eval()
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    lower = trace_model(
        {"model": model.serialize()},
        lower_kind="graph",
        do_atomic_virial=True,
        aoti=True,
    )
    assert lower.metadata["graph_edge_dtype"] == "float32"
    pair_film, mixing, spin, embedding = lower.metadata["charge_state_constants"]
    assert pair_film and embedding and pair_film != embedding
    assert mixing == spin == ""


def test_charge_state_with_comm_is_rejected_before_compilation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Independent compiled lowers cannot share one mutable charge state."""
    from deepmd.execution.programs import (
        metadata,
    )
    from deepmd.export import (
        serialization,
    )

    config = _compressed_config()
    config["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
    model = get_model(config).eval()
    model.get_descriptor().enable_compression(0.5)

    monkeypatch.setattr(
        metadata, "communication", lambda model, kind: Communication.SEPARATE
    )
    monkeypatch.setattr(metadata, "supports_exchange", lambda device, *, compact: True)
    monkeypatch.setattr(
        torch._inductor,
        "aoti_compile_and_package",
        lambda *args, **kwargs: pytest.fail("compilation must not start"),
    )

    with pytest.raises(ValueError, match="independent constants"):
        serialization.deserialize_to_file(
            "unused.pt2",
            {"model": model.serialize()},
            lower_kind="graph",
        )


@_GPU
@pytest.mark.parametrize("channels", [8, 64])  # compressed channel width
def test_compact_canonical_export_accepts_source_csr_placeholders(
    monkeypatch: pytest.MonkeyPatch,
    channels: int,
) -> None:
    """Two-entry source CSR placeholders suppress only the per-atom virial."""
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    model = get_model(_compressed_config(channels)).to("cpu").eval()
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    lower = trace_model(
        {"model": model.serialize()},
        lower_kind="dpa_canonical",
        do_atomic_virial=True,
    )
    assert lower.metadata["lower_input_kind"] == "dpa_canonical"
    assert lower.metadata["canonical_evaluator"] == "dpa4c"
    assert lower.metadata["graph_edge_dtype"] == "float32"
    assert lower.metadata["canonical_index_dtype"] == "auto"
    assert lower.metadata["canonical_index_storage"] == "byte_words"
    # Storage past the real edges holds guard rows, so a generous edge axis
    # keeps every edge of the synthetic system. The inputs reside on the
    # device the program was exported for.
    device = next(
        node.meta["val"].device
        for node in lower.program.graph_module.graph.nodes
        if node.op == "placeholder"
    )
    inputs = graph_example(
        model,
        capacity=4096,
        nframes=2,
        nloc=7,
        dtype=torch.float32,
        device=device,
        canonical=True,
    )
    program = lower.program.module()
    complete = program(*inputs.args)
    for name in ("source_row_ptr", "source_order"):
        inputs.add(name, inputs.named()[name].new_zeros(2))
    declined = program(*inputs.args)
    assert complete["atom_virial"].any()
    assert not declined["atom_virial"].any()
    assert declined.keys() == complete.keys()
    for key, value in complete.items():
        if key != "atom_virial":
            assert torch.equal(declined[key], value), key


@_GPU
def test_multiblock_export_reads_border_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The final three slots also serve long-range inputs in other layouts.

    The communicator and both halo tensors must reach the fused operator.
    """
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    config = _compressed_config(32)
    config["descriptor"]["n_blocks"] = 2
    model = get_model(config).to("cpu").eval()
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    lower = trace_model(
        {"model": model.serialize()},
        lower_kind="dpa_canonical",
        do_atomic_virial=True,
    )
    assert lower.metadata["graph_main_halo"]
    assert lower.metadata["has_message_passing"]
    assert lower.metadata["canonical_requires_reciprocal"]
    user_inputs = lower.program.graph_signature.user_inputs
    placeholders = {
        node.name: node
        for node in lower.program.graph_module.graph.nodes
        if node.op == "placeholder"
    }
    for name, expected in zip(
        user_inputs[-3:], ("communicator", "halo_send", "halo_swaps"), strict=True
    ):
        assert name.startswith(expected), user_inputs
        assert any(
            user.target
            is torch.ops.deepmd.dpa4c_canonical_compress_energy_force.default
            for user in placeholders[name].users
        ), name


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
    monkeypatch.setattr(profile, "cuda_shape_available", lambda _: True)
    monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: True)
    config = _compressed_config(32)
    config["descriptor"]["n_blocks"] = 2
    for key, value in change.items():
        if isinstance(value, dict):
            config[key].update(value)
        else:
            config[key] = value
    model = get_model(config).to("cpu").eval()
    pattern = f"compact canonical.*{condition}"
    assert re.search(
        pattern,
        compressed_export_unsupported_reason(model, device=nvidia_target) or "",
    )
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    with pytest.raises(ValueError, match=pattern):
        resolve_export(
            "model.pt2",
            {"model": model.serialize()},
            "auto",
            device=nvidia_target,
        )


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
    model = get_model(config).to("cpu").eval()
    reason = compressed_export_unsupported_reason(model, device=nvidia_target)
    assert reason is not None and "composition cannot be fused" in reason
    model.atomic_model.enable_compression(0.5, 1.0, 0.002, 0.002)
    data = {"model": model.serialize()}
    for kind in ("auto", "graph", "dpa_canonical"):
        with pytest.raises(ValueError, match=re.escape(reason)):
            resolve_export("model.pt2", data, kind, device=nvidia_target)
    with pytest.raises(ValueError, match="requires all neighbors"):
        resolve_export("model.pt2", data, "nlist", device=nvidia_target)
    cpu = resolve_export("model.pt2", data, "auto", device=torch.device("cpu"))
    assert cpu.lower_kind == "graph"


def test_compression_preflight_checks_canonical_operator_availability(
    tmp_path: Path,
    nvidia_target: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _compressed_config(32)
    config["descriptor"]["n_blocks"] = 2
    model = get_model(config).to("cpu").eval()
    # The generic single-block operator is not part of this deployment.
    monkeypatch.setattr(graph_compress, "op_available", lambda spin=False: False)
    from deepmd.execution.kernels.dispatch import (
        kernel_target,
    )

    target = nvidia_target
    monkeypatch.setattr(profile, "cuda_shape_available", lambda _: True)
    with kernel_target(target):
        monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: True)
        assert can_auto_compress(model)
        monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: False)
        assert not can_auto_compress(model)
        reason = compressed_export_unsupported_reason(model)
        assert reason is not None and "lacks the compact canonical operators" in reason
    plain = {"model": model.serialize()}
    model.get_descriptor().enable_compression(0.5)
    route = resolve_canonical_lower(model, device=target)
    assert route.status is CanonicalStatus.REJECTED and route.reason == reason

    monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: True)
    data = {"model": model.serialize()}
    path = str(tmp_path / "model.pt2")
    snapshot = resolve_export(path, data, "auto", device=target)
    assert snapshot.lower_kind == "dpa_canonical"
    assert snapshot.route is not None and snapshot.route.evaluator == "dpa4c"
    assert resolve_export(path, plain, "graph", device=target).lower_kind == "graph"
    with pytest.raises(ValueError, match="requires the compact canonical"):
        resolve_export(path, data, "graph", device=target)
    with pytest.raises(ValueError, match="requires the compact canonical"):
        trace_model(data, lower_kind="graph", device=target)
    with pytest.raises(ValueError, match="requires all neighbors"):
        trace_model(data, lower_kind="nlist", device=target)


def test_cpu_rejects_compressed_models_with_canonical_charge_tables() -> None:
    """A CPU export cannot update folded charge tables through the portable equations."""
    cpu = torch.device("cpu")
    config = _compressed_config(32)
    config["descriptor"].update(
        n_blocks=2, add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0]
    )
    model = get_model(config).to(cpu).eval()
    plain = {"model": model.serialize()}
    assert resolve_export("model.pt2", plain, "auto", device=cpu).lower_kind == "graph"
    reason = compressed_export_unsupported_reason(model, device=cpu)
    assert reason is not None and "run on CUDA devices" in reason
    model.get_descriptor().enable_compression(0.5)
    data = {"model": model.serialize()}
    with pytest.raises(ValueError, match=re.escape(reason)):
        resolve_export("model.pt2", data, "auto", device=cpu)


def test_preflight_folds_case_embedding_on_a_copy(
    monkeypatch: pytest.MonkeyPatch, nvidia_target: torch.device
) -> None:
    """A fixed case embedding folds into the first fitting layer without mutating the model."""
    monkeypatch.setattr(profile, "cuda_shape_available", lambda _: True)
    monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: True)
    config = _compressed_config(32)
    config["descriptor"]["n_blocks"] = 2
    config["fitting_net"]["dim_case_embd"] = 2
    model = get_model(config).to("cpu").eval()
    model.set_case_embd(1)
    assert compressed_export_unsupported_reason(model, device=nvidia_target) is None
    assert model.get_fitting_net().dim_case_embd == 2


@pytest.mark.parametrize("channels", [8, 64, 128])  # compressed channel width
def test_auto_lower_kind_selects_compact_canonical(
    channels: int, monkeypatch: pytest.MonkeyPatch, nvidia_target: torch.device
) -> None:
    monkeypatch.setattr(profile, "cuda_shape_available", lambda _: True)
    monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: True)
    model = get_model(_compressed_config(channels)).to("cpu").eval()
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    data = {"model": model.serialize()}
    assert (
        resolve_export("model.pt2", data, "auto", device=nvidia_target).lower_kind
        == "dpa_canonical"
    )
    monkeypatch.setattr(profile, "cuda_shape_available", lambda _: False)
    assert (
        resolve_export("model.pt2", data, "auto", device=nvidia_target).lower_kind
        == "graph"
    )


def test_case_embedding_selects_available_fitting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exported branch uses fused fitting when its forward and pullback exist."""
    monkeypatch.setenv("DP_CUDA_INFER", "1")
    # The fitting network of the compressed configuration is the one that the
    # fused operator evaluates; the descriptor stays uncompressed.
    config = _compressed_config()
    config["fitting_net"]["dim_case_embd"] = 3
    model = get_model(config).to(env.DEVICE).eval()
    model.get_fitting_net().set_case_embd(1)
    lower = trace_model(
        {"model": model.serialize()},
        lower_kind="graph",
        do_atomic_virial=True,
    )
    targets = {str(node.target) for node in lower.program.graph_module.graph.nodes}
    available = has_op("graph_fitting", env.DEVICE) and has_op(
        "graph_fitting_backward", env.DEVICE
    )
    assert ("deepmd.graph_fitting.default" in targets) is available
    dtype = getattr(torch, lower.metadata["graph_edge_dtype"])
    sample = graph_example(model, nframes=2, nloc=7, dtype=dtype, device=env.DEVICE)
    reference = graph_from_sample(sample).evaluate(
        model, {}, internal=True, do_atomic_virial=True
    )
    _assert_exported_outputs(lower.program.module()(*sample.args), reference)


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
    model = get_model(config).to(env.DEVICE).eval()
    model.get_fitting_net().set_case_embd(1)
    model.get_descriptor().enable_compression(min_nbor_dist=0.5)
    data = {"model": model.serialize()}
    snapshot = resolve_export("model.pt2", data, "auto")
    assert snapshot.lower_kind == "dpa_canonical"
    with snapshot.kernel_policy():
        lower = trace_lower(
            prepare_model(snapshot, do_atomic_virial=True, with_comm=False)
        )
    assert lower.metadata["canonical_evaluator"] == "dpa4c"
    assert model.get_fitting_net().dim_case_embd == 3

    sample, compact = compact_sample(model)
    reference = model.forward_common_lower_graph(sample)
    inputs = CanonicalInputs.from_graph(compact, atype=sample.atype)
    deployed = lower.program.module()(*inputs.tensor_args())
    _assert_exported_outputs(deployed, reference, compact=True)


def test_uncompressed_export_conditions_frames_independently() -> None:
    """Uncompressed graph programs accept a runtime charge state per frame."""
    config = _compressed_config()
    config["descriptor"]["add_chg_spin_ebd"] = True
    config["descriptor"]["default_chg_spin"] = [2.0, 3.0]
    device = torch.device("cpu")
    model = get_model(config).to(device).eval()
    activate_charge_projection(model)
    lower = trace_model(
        {"model": model.serialize()},
        lower_kind="graph",
        do_atomic_virial=True,
        device=device,
    )
    assert lower.metadata["dim_chg_spin"] == 2
    assert lower.metadata["default_chg_spin"] == [2.0, 3.0]
    assert lower.input_names[-1] == "charge_spin"
    sample = graph_example(
        model,
        nframes=2,
        nloc=7,
        dtype=getattr(torch, lower.metadata["graph_edge_dtype"]),
        device=device,
    )
    program = lower.program.module()
    state = sample.named()["charge_spin"]
    energies = []
    for values in charge_states(state):
        state.copy_(values)
        expected = graph_from_sample(sample).evaluate(
            model, {}, internal=True, do_atomic_virial=True
        )
        actual = program(*sample.args)
        _assert_exported_outputs(actual, expected)
        energies.append(actual["energy"].clone())
    neutral, mixed = energies
    torch.testing.assert_close(neutral[0], mixed[0], atol=0, rtol=0)
    assert not torch.equal(neutral[1], mixed[1])


def test_folded_charge_state_selects_compact_lower(
    monkeypatch: pytest.MonkeyPatch, nvidia_target: torch.device
) -> None:
    """Only a compressed descriptor folds the condition into its tables."""
    monkeypatch.setattr(profile, "cuda_shape_available", lambda _: True)
    monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: True)
    config = _compressed_config()
    config["descriptor"]["add_chg_spin_ebd"] = True
    config["descriptor"]["default_chg_spin"] = [2.0, 3.0]
    model = get_model(config).to("cpu").eval()
    assert model.get_dim_chg_spin() == 2
    snapshot = resolve_export(
        "model.pt2", {"model": model.serialize()}, "auto", device=nvidia_target
    )
    assert snapshot.lower_kind == "graph"

    descriptor = model.get_descriptor()
    descriptor.enable_compression(min_nbor_dist=0.5)
    assert model.get_dim_chg_spin() == 0
    compressed = resolve_export(
        "model.pt2", {"model": model.serialize()}, "auto", device=nvidia_target
    )
    assert compressed.lower_kind == "dpa_canonical"
    monkeypatch.setattr(dpa4c_canonical, "op_available", lambda: False)
    monkeypatch.setattr(dpa4c_canonical, "operator_available", lambda name: True)
    route = resolve_canonical_lower(model, device=nvidia_target)
    assert route.status is CanonicalStatus.SELECTED
    assert route.fitting is ReadoutMode.COMPOSED
    monkeypatch.setattr(dpa4c_canonical, "operator_available", lambda name: False)
    route = resolve_canonical_lower(model, device=nvidia_target)
    assert route.status is CanonicalStatus.FALLBACK
    assert "dpa4c_canonical_compress" in route.reason
    fallback = resolve_export(
        "model.pt2", {"model": model.serialize()}, "auto", device=nvidia_target
    )
    assert fallback.lower_kind == "graph"
