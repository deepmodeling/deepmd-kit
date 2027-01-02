# SPDX-License-Identifier: LGPL-3.0-or-later
"""Weight transfer and magnetic activation in native-spin models."""

import json
from contextlib import (
    closing,
)
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.checkpoint import (
    read,
)
from deepmd.cli.main import (
    main,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.expert_merge import (
    branch_local_parameters,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.dpmodel.composition.terms.linear import (
    learned_atomic_models,
)
from deepmd.dpmodel.definition.bridging import (
    expand_bridging_method,
)
from deepmd.dpmodel.definition.presets import (
    get_model_preset,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.prepare.inheritance import (
    get_finetune_rules,
)
from deepmd.train.prepare.spin import (
    compute_native_spin_input_stats,
    get_native_spin_finetune_state,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.compositions.native_spin import (
    _NATIVE_SPIN_DESCRIPTORS,
    _native_spin_config,
)
from tests.cases.sources.npy import (
    write_system,
)
from tests.cases.training.config import (
    native_spin_training_config,
)
from tests.python.train.finetune.inputs import (
    finetune_config,
)


@pytest.mark.parametrize("descriptor", _NATIVE_SPIN_DESCRIPTORS)
def test_archived_spin_mask_preserves_target_selection(descriptor: str) -> None:
    model = build(_native_spin_config(descriptor, [True, False]))
    archived = build(_native_spin_config(descriptor, [False, False])).state_dict()
    assert not any(key.endswith("spin_mask") for key in model.state_dict())
    masks = {
        name: value.clone()
        for name, value in model.named_buffers()
        if name.endswith("spin_mask")
    }
    assert masks and all(mask.any() for mask in masks.values())
    archived.update({name: torch.zeros_like(mask) for name, mask in masks.items()})
    model.load_state_dict(archived, strict=True)
    for name, expected in masks.items():
        torch.testing.assert_close(model.get_buffer(name), expected, rtol=0, atol=0)


def _config(descriptor: str, native: bool, bridged: bool = False) -> dict:
    config = _native_spin_config(descriptor, [True, False])
    if not native:
        config.pop("spin")
    if bridged:
        config["bridging_method"] = "zbl"
    config["data_stat_nbatch"] = 1
    return config


def _canonical_config(config: dict) -> dict:
    config = expand_bridging_method(config)
    config["models"].reverse()
    for child in config["models"]:
        child.pop("type_map", None)
    return config


def _build(config: dict) -> torch.nn.Module:
    return build(deepcopy(config)).to(default_device())


def _learned(model: torch.nn.Module) -> torch.nn.Module:
    (learned,) = learned_atomic_models(model.atomic_model)
    return learned


def _pretrained(config: dict) -> torch.nn.Module:
    """Build a geometric model whose nonzero forces make transfer observable."""
    model = _build(config)
    generator = torch.Generator(device=default_device()).manual_seed(31)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(
                0.02
                * torch.randn(
                    parameter.shape,
                    dtype=parameter.dtype,
                    device=parameter.device,
                    generator=generator,
                )
            )
        descriptor = _learned(model).descriptor
        for name, start, stop in (("mean", -0.2, 0.2), ("stddev", 0.8, 1.2)):
            array = getattr(descriptor, name)
            array.copy_(
                torch.linspace(
                    start, stop, array.numel(), dtype=array.dtype, device=array.device
                ).reshape(array.shape)
            )
    return model


def _inputs() -> dict[str, torch.Tensor]:
    return {
        "coord": torch.tensor(
            [[[0.0, 0.0, 0.0], [1.3, 0.2, 0.1], [0.3, 1.5, 0.4]]],
            dtype=torch.float64,
            device=default_device(),
        ),
        "atype": torch.tensor([[0, 1, 0]], device=default_device()),
        "box": (
            6.0 * torch.eye(3, dtype=torch.float64, device=default_device())
        ).reshape(1, 9),
        "spin": torch.tensor(
            [[[0.6, 0.2, -0.7], [0.1, 0.5, 0.1], [-0.4, 0.8, 0.3]]],
            dtype=torch.float64,
            device=default_device(),
        ),
    }


@torch.no_grad()
def _reflection_even_source(source: torch.nn.Module) -> torch.nn.Module:
    """An O(3) target retains only the real blocks of the SO(2) operators."""
    projected = deepcopy(source)
    for module in _learned(projected).descriptor.modules():
        for weight in getattr(module, "weight_m", ()):
            view = weight.reshape(weight.shape[0], module.n_focus, -1)
            view[:, :, view.shape[2] // 2 :] = 0.0
    return projected


def _check_geometric_projection(
    source: torch.nn.Module,
    target: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
    spin: torch.Tensor,
) -> dict[str, torch.Tensor]:
    expected = forward_graph(source, **inputs, do_atomic_virial=True)
    assert expected["force"].abs().max() > 1e-8
    for scale in (0.0, 1.0, 2.0):
        actual = forward_graph(
            target, **inputs, spin=scale * spin, do_atomic_virial=True
        )
        for key in ("energy", "force", "virial", "atom_virial"):
            torch.testing.assert_close(
                actual[key], expected[key], rtol=1e-11, atol=1e-11
            )
        torch.testing.assert_close(
            actual["force_mag"], torch.zeros_like(actual["force_mag"]), rtol=0, atol=0
        )
    return actual


def _check_magnetic_activation(
    target: torch.nn.Module, inputs: dict[str, torch.Tensor], spin: torch.Tensor
) -> dict[str, torch.Tensor]:
    trained = forward_graph(target, **inputs, spin=spin)
    assert trained["force_mag"].abs().max() > 1e-10
    assert torch.count_nonzero(trained["force_mag"][:, 1]) == 0
    return trained


@pytest.mark.parametrize("descriptor", _NATIVE_SPIN_DESCRIPTORS)
@pytest.mark.parametrize("bridged", [False, True])
def test_spin_free_transfer_projects_geometry_and_trains_spin(
    descriptor: str, bridged: bool
) -> None:
    source_config = _config(descriptor, False, bridged)
    target_config = _config(descriptor, True, bridged)
    if descriptor == "dpa4c" and bridged:
        # The second block also reads the expanded fitting input.
        for config in (source_config, target_config):
            config["descriptor"]["n_blocks"] = 2
    source = _pretrained(source_config)
    target = _build(target_config)
    target.load_state_dict(get_native_spin_finetune_state(target, source))
    inputs = _inputs()
    spin = inputs.pop("spin")
    if descriptor == "dpa4":
        source = _reflection_even_source(source)
    actual = _check_geometric_projection(source, target, inputs, spin)
    spin_params = [param for name, param in target.named_parameters() if "spin" in name]
    optimizer = torch.optim.SGD(spin_params, lr=1e-3)
    (actual["force_mag"] - 0.2).square().sum().backward()
    assert any(
        param.grad is not None and param.grad.abs().max() > 1e-8
        for param in spin_params
    )
    optimizer.step()
    _check_magnetic_activation(target, inputs, spin)


@pytest.mark.parametrize("descriptor", _NATIVE_SPIN_DESCRIPTORS)
@pytest.mark.parametrize("random_fitting", [False, True])
def test_spin_free_transfer_preserves_target_bias_and_bridging(
    descriptor: str, random_fitting: bool
) -> None:
    source = _pretrained(_config(descriptor, False))
    target = _build(_config(descriptor, True, bridged=True))
    initial = {key: value.clone() for key, value in target.state_dict().items()}
    with torch.no_grad():
        for key, value in source.state_dict().items():
            if key.rsplit(".", 1)[-1] in {"out_bias", "out_std", "bias_atom_e"}:
                value.fill_(1234.0)
    state = get_native_spin_finetune_state(
        target, source, random_fitting=random_fitting
    )
    target.load_state_dict(state)
    for key, value in state.items():
        if key.rsplit(".", 1)[-1] in {"out_bias", "out_std", "bias_atom_e"} or (
            random_fitting and ".fitting_net." in key
        ):
            torch.testing.assert_close(value, initial[key], rtol=0, atol=0)
    source_descriptor = _learned(source).descriptor.state_dict()
    target_descriptor = _learned(target).descriptor.state_dict()
    for key, value in source_descriptor.items():
        if value.shape == target_descriptor[key].shape:
            torch.testing.assert_close(value, target_descriptor[key], rtol=0, atol=0)
    np.testing.assert_array_equal(target.spin.use_spin, [True, False])


@pytest.mark.parametrize("descriptor, width", [("dpa4", 4), ("dpa4c", 16)])
def test_spin_free_transfer_rejects_unrelated_shape_change(
    descriptor: str, width: int
) -> None:
    source = _build(_config(descriptor, False))
    config = _config(descriptor, True)
    config["fitting_net"]["neuron"] = [width]
    target = _build(config)
    with pytest.raises(ValueError, match="Incompatible spin-free transfer"):
        get_native_spin_finetune_state(target, source)


@pytest.mark.parametrize(
    "invalid, message",
    [
        ("source_without_learned_part", "one learned atomic model"),
        ("target_without_learned_part", "one learned atomic model"),
        ("type_map", "aligned type maps"),
        ("child_type_map", "aligned learned-part type maps"),
        ("descriptor_family", "same descriptor family"),
        ("extra_block", "matching DPA4 descriptor.n_blocks"),
        ("missing_block", "matching DPA4 descriptor.n_blocks"),
        ("native_source", "spin-free source descriptor"),
        ("spin_free_target", "native-spin target descriptor"),
    ],
)
def test_spin_free_transfer_rejects_incompatible_models(
    invalid: str, message: str
) -> None:
    source = _build(_config("dpa4", invalid == "native_source"))
    target_config = _config(
        "dpa4c" if invalid == "descriptor_family" else "dpa4",
        invalid != "spin_free_target",
    )
    if invalid in ("extra_block", "missing_block"):
        target_config["descriptor"]["n_blocks"] = 2 if invalid == "extra_block" else 0
    if invalid == "type_map":
        target_config["type_map"] = ["C", "Fe"]
    if invalid == "child_type_map":
        target_config = {
            "type": "linear_ener",
            "type_map": ["Fe", "C"],
            "spin": target_config.pop("spin"),
            "models": [{**target_config, "type_map": ["C", "Fe"]}],
        }
    target = _build(target_config)
    if invalid.endswith("without_learned_part"):
        analytical = torch.nn.Module()
        analytical.add_module("atomic_model", torch.nn.Module())
        if invalid.startswith("source"):
            source = analytical
        else:
            target = analytical
    with pytest.raises(ValueError, match=message):
        get_native_spin_finetune_state(
            target, source, random_fitting=invalid == "child_type_map"
        )


@pytest.mark.parametrize("magnitude", [0.0, 2.0])
def test_native_spin_statistics_preserve_pretrained_geometry(magnitude: float) -> None:
    source = _pretrained(_config("dpa4c", False))
    target = _build(_config("dpa4c", True))
    target.load_state_dict(get_native_spin_finetune_state(target, source))
    inputs = {
        "coord": torch.tensor(
            [[[0.0, 0.0, 0.0], [1.3, 0.0, 0.0]]],
            dtype=torch.float64,
            device=default_device(),
        ),
        "atype": torch.zeros((1, 2), dtype=torch.int64, device=default_device()),
        "spin": torch.tensor(
            [[[0.0, 0.0, magnitude], [0.0, 0.0, magnitude]]],
            dtype=torch.float64,
            device=default_device(),
        ),
    }
    descriptor = _learned(target).descriptor
    initial = {key: value.clone() for key, value in descriptor.state_dict().items()}
    # Two tasks share the magnetic reference but sample different moments.
    replica = deepcopy(target)
    replica.get_descriptor().share_params(descriptor, shared_level=0, resume=True)
    large = {**inputs, "spin": 2 * inputs["spin"]}
    compute_native_spin_input_stats(
        [(target, lambda: [inputs], 0.25), (replica, lambda: [large], 0.75)]
    )
    reference = magnitude * (0.25 + 0.75 * 4.0) ** 0.5 or 1.0
    for model in (target, replica):
        torch.testing.assert_close(
            model.get_descriptor().spin.spin_reference,
            torch.tensor(
                [reference, 1.0, 1.0], dtype=torch.float64, device=default_device()
            ),
            rtol=0,
            atol=0,
        )
    for key, value in descriptor.state_dict().items():
        if key != "spin.spin_reference":
            torch.testing.assert_close(value, initial[key], rtol=0, atol=0)
    actual = forward_graph(target, **inputs)
    expected = forward_graph(source, coord=inputs["coord"], atype=inputs["atype"])
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-11, atol=1e-11)
    assert torch.count_nonzero(actual["force_mag"]) == 0


def test_fresh_dpa4c_spin_statistics_keep_closed_gate_scale() -> None:
    descriptor = _learned(_build(_config("dpa4c", True))).descriptor
    descriptor.compute_input_stats([_inputs()])
    start = descriptor.readout.get_dim_out()
    stop = start + descriptor.spin.get_dim_out()
    assert torch.count_nonzero(descriptor.spin.spin_gate) == 0
    torch.testing.assert_close(
        descriptor.mean[start:stop],
        torch.zeros_like(descriptor.mean[start:stop]),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        descriptor.stddev[start:stop],
        torch.ones_like(descriptor.stddev[start:stop]),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "fitting_type, neuron, source_form, target_form",
    [
        ("dpa4_ener", "omitted", "plain", "plain"),
        ("dpa4_ener", [8, 0], "plain", "plain"),
        ("sezm_ener", None, "concise", "canonical"),
        ("sezm_ener", [0], "canonical", "concise"),
        ("dpa4_ener", [0, 8], "canonical", "canonical"),
    ],
)
def test_dpa4c_auto_width_inherits_source_architecture(
    fitting_type: str,
    neuron: str | list[int] | None,
    source_form: str,
    target_form: str,
) -> None:
    source_config = _config("dpa4c", False, bridged=source_form != "plain")
    source_config["fitting_net"]["type"] = fitting_type
    if neuron == "omitted":
        source_config["fitting_net"].pop("neuron")
    else:
        source_config["fitting_net"]["neuron"] = neuron
    target_config = deepcopy(source_config)
    target_config["spin"] = {"scheme": "native", "use_spin": [True, False]}
    if source_form == "canonical":
        source_config = _canonical_config(source_config)
    if target_form == "canonical":
        target_config = _canonical_config(target_config)
    original_source = deepcopy(source_config)
    original = deepcopy(target_config)
    source = _pretrained(source_config)
    config, _ = get_finetune_rules(
        TrainingSource("", "finetune", source_config, {}),
        target_config,
        change_model_params=False,
    )
    learned_config = config["models"][-1] if target_form == "canonical" else config
    assert (
        learned_config["fitting_net"]["neuron"] == _learned(source).fitting_net.neuron
    )
    assert target_config == original
    assert source_config == original_source
    target = _build(config)
    target.load_state_dict(get_native_spin_finetune_state(target, source))
    inputs = _inputs()
    spin = inputs.pop("spin")
    expected = forward_graph(source, **inputs)
    actual = forward_graph(target, **inputs, spin=spin)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize(
    "explicit_width, source_auto", [(False, False), (False, True), (True, True)]
)
def test_dpa4c_width_aliases_preserve_explicit_config(
    explicit_width: bool, source_auto: bool
) -> None:
    source_config = _config("dpa4c", False)
    source_config["fitting_net"].update(
        type="dpa4_ener", neuron=[0] if source_auto else [64]
    )
    source = _build(source_config)
    source_script = deepcopy(source_config)
    source_script["descriptor"]["type"] = "DPA4C"
    source_script["fitting_net"]["n_neuron"] = source_script["fitting_net"].pop(
        "neuron"
    )
    target = deepcopy(source_script)
    target["spin"] = {"scheme": "native", "use_spin": [True, False]}
    requested = [64] if explicit_width else [0]
    target["fitting_net"]["n_neuron"] = requested
    original = deepcopy(target)
    resolved, _ = get_finetune_rules(
        TrainingSource("", "finetune", source_script, {}),
        target,
        change_model_params=False,
    )
    config = resolve_training(finetune_config("unused", resolved))[0]
    model_config = config["model"]
    expected = requested if explicit_width else _learned(source).fitting_net.neuron
    assert model_config["fitting_net"]["neuron"] == expected
    assert "n_neuron" not in model_config["fitting_net"]
    assert target == original
    model = _build(model_config)
    if expected == _learned(source).fitting_net.neuron:
        model.load_state_dict(get_native_spin_finetune_state(model, source))


@pytest.mark.parametrize(
    ("residual_side", "width_multiple", "resnet_dt"),
    [
        ("source", 1, False),
        ("source", 2, True),
        ("target", 1, True),
        ("target", 2, False),
    ],
)
def test_dpa4c_transfer_rejects_changed_input_residual(
    resnet_dt: bool, residual_side: str, width_multiple: int
) -> None:
    source_config = _config("dpa4c", False)
    target_config = _config("dpa4c", True)
    width_config = source_config if residual_side == "source" else target_config
    width = _learned(_build(width_config)).descriptor.get_dim_out()
    for config in (source_config, target_config):
        config["fitting_net"].update(
            neuron=[width_multiple * width], resnet_dt=resnet_dt
        )
    _check_incompatible_fitting(source_config, target_config, r"residual.*input")


@pytest.mark.parametrize(
    "fitting_type, neuron",
    [("ener", []), ("ener", [8, 8]), ("dpa4_ener", []), ("dpa4_ener", [8, 8])],
)
def test_dpa4c_transfer_fitting_input_projection(
    fitting_type: str, neuron: list[int]
) -> None:
    source_config = _config("dpa4c", False)
    source_config["fitting_net"].update(type=fitting_type, neuron=neuron)
    target_config = deepcopy(source_config)
    target_config["spin"] = {"scheme": "native", "use_spin": [True, False]}
    source = _pretrained(source_config)
    target = _build(target_config)
    # DPA4C's descriptor selects a shared fitting network at model construction.
    assert _learned(source).fitting_net.nets.ndim == 0
    assert _learned(target).fitting_net.nets.ndim == 0
    state = get_native_spin_finetune_state(target, source)
    assert all(not value.requires_grad for value in state.values())
    target.load_state_dict(state)
    inputs = _inputs()
    spin = inputs.pop("spin")
    actual = _check_geometric_projection(source, target, inputs, spin)
    (actual["force_mag"] - 0.2).square().sum().backward()
    gate = _learned(target).descriptor.spin.spin_gate
    assert gate.grad is not None and gate.grad.abs().max() > 1e-8
    with torch.no_grad():
        gate.add_(-1e-3 * gate.grad)
    trained = _check_magnetic_activation(target, inputs, spin)

    restored = type(target).deserialize(target.serialize()).to(default_device())
    reloaded = forward_graph(restored, **inputs, spin=spin)
    for key in ("energy", "force", "virial", "force_mag"):
        torch.testing.assert_close(reloaded[key], trained[key], rtol=1e-11, atol=1e-11)


def _check_incompatible_fitting(
    source_config: dict, target_config: dict, message: str
) -> None:
    """A failed transfer leaves the target intact and RANDOM retains its readout."""
    source = _pretrained(source_config)
    target = _build(target_config)
    initial = {key: value.clone() for key, value in target.state_dict().items()}
    with pytest.raises(ValueError, match=message):
        get_native_spin_finetune_state(target, source)
    for key, value in target.state_dict().items():
        torch.testing.assert_close(value, initial[key], rtol=0, atol=0)
    target.load_state_dict(
        get_native_spin_finetune_state(target, source, random_fitting=True)
    )
    for key, value in target.state_dict().items():
        if ".fitting_net." in key:
            torch.testing.assert_close(value, initial[key], rtol=0, atol=0)


@pytest.mark.parametrize(
    "descriptor, source_type, target_type",
    [
        ("dpa4", "property", "dpa4_ener"),
        ("dpa4", "ener", "dpa4_ener"),
        ("dpa4c", "ener", "dpa4_ener"),
        ("dpa4c", "dpa4_ener", "ener"),
    ],
)
def test_spin_free_transfer_rejects_changed_fitting_family(
    descriptor: str, source_type: str, target_type: str
) -> None:
    source_config = _config(descriptor, False)
    target_config = _config(descriptor, True)
    source_config["type"] = target_config["type"] = "standard"
    for config, fitting_type in (
        (source_config, source_type),
        (target_config, target_type),
    ):
        config["fitting_net"].update(
            type=fitting_type, neuron=[16 if fitting_type == "ener" else 8]
        )
        if fitting_type == "property":
            config["fitting_net"].update(task_dim=1, property_name="energy")
    _check_incompatible_fitting(
        source_config, target_config, "matching fitting network types"
    )


@pytest.mark.parametrize(
    "descriptor, source_neuron, target_neuron, trainable",
    [
        ("dpa4", [8], [8, 8], True),
        ("dpa4c", [8, 8], [8], True),
        ("dpa4c", [8], [8, 8], False),
    ],
)
def test_spin_free_transfer_rejects_changed_fitting_layers(
    descriptor: str,
    source_neuron: list[int],
    target_neuron: list[int],
    trainable: bool,
) -> None:
    source_config = _config(descriptor, False)
    target_config = _config(descriptor, True)
    for config, neuron in (
        (source_config, source_neuron),
        (target_config, target_neuron),
    ):
        config["fitting_net"].update(
            type="dpa4_ener", neuron=neuron, trainable=trainable
        )
    _check_incompatible_fitting(
        source_config, target_config, "matching fitting network state keys"
    )


def test_spin_free_transfer_preserves_target_default_fparam() -> None:
    source_config = _config("dpa4", False)
    source_config["fitting_net"]["numb_fparam"] = 1
    target_config = deepcopy(source_config)
    target_config["spin"] = {"scheme": "native", "use_spin": [True, False]}
    target_config["fitting_net"]["default_fparam"] = [0.25]
    source = _build(source_config)
    target = _build(target_config)
    fitting = _learned(target).fitting_net
    expected = fitting.default_fparam_tensor.clone()
    target.load_state_dict(get_native_spin_finetune_state(target, source))
    torch.testing.assert_close(fitting.default_fparam_tensor, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "fitting_type, conditioning",
    [
        ("ener", {"moe": {"n_experts": 2, "mat_prob": 0.0}}),
        ("dpa4_ener", {"dim_case_embd": 2, "case_film_embd": True}),
    ],
)
def test_dpa4c_spin_transfer_preserves_fitting_parameter_tail(
    fitting_type: str, conditioning: dict
) -> None:
    source_config = _config("dpa4c", False)
    source_config["fitting_net"].update(
        type=fitting_type, numb_fparam=2, numb_aparam=1, **conditioning
    )
    target_config = deepcopy(source_config)
    target_config["fitting_net"]["trainable"] = False
    target_config["spin"] = {"scheme": "native", "use_spin": [True, False]}
    source = _pretrained(source_config)
    if "dim_case_embd" in conditioning:
        _learned(source).set_case_embd(1)
    target = _build(target_config)
    target.load_state_dict(get_native_spin_finetune_state(target, source))
    inputs = _inputs()
    spin = inputs.pop("spin")
    inputs["fparam"] = torch.tensor(
        [[0.2, -0.1]], dtype=torch.float64, device=default_device()
    )
    inputs["aparam"] = torch.tensor(
        [[[0.3], [0.5], [0.7]]], dtype=torch.float64, device=default_device()
    )
    expected = forward_graph(source, **inputs)
    actual = forward_graph(target, **inputs, spin=spin)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-11, atol=1e-11)
    if "dim_case_embd" in conditioning:
        _learned(target).set_case_embd(0)
        assert (
            forward_graph(target, **inputs, spin=spin)["energy"] - actual["energy"]
        ).abs() > 1e-8


@pytest.mark.parametrize("grade", ["nano", "air"])
def test_dpa4c_preset_spin_free_transfer(grade: str) -> None:
    source_config = get_model_preset(f"dpa4c-{grade}-v20260911")
    source_config["descriptor"]["seed"] = 17
    source_config["fitting_net"]["seed"] = 19
    target_config = deepcopy(source_config)
    target_config["spin"] = {"scheme": "native", "use_spin": ["Fe"]}
    source = _pretrained(source_config)
    target = _build(target_config)
    target.load_state_dict(get_native_spin_finetune_state(target, source))
    inputs = _inputs()
    spin = inputs.pop("spin")
    inputs["atype"] = torch.tensor(
        [[source.get_type_map().index(name) for name in ("Fe", "C", "Fe")]],
        device=default_device(),
    )
    expected = forward_graph(source, **inputs)
    actual = forward_graph(target, **inputs, spin=spin)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(actual[key], expected[key], rtol=2e-5, atol=2e-5)
    assert torch.count_nonzero(actual["force_mag"]) == 0


def _write_spin_system(
    system: Path,
    type_map: list[str],
    inputs: dict[str, torch.Tensor],
    expected: dict[str, torch.Tensor],
) -> None:
    labels = {
        "coord": inputs["coord"],
        "spin": inputs["spin"],
        "box": inputs["box"],
        "energy": expected["energy"] + 1.75,
        "force": expected["force"],
        "force_mag": torch.full_like(inputs["spin"], 0.2),
    }
    fields = {
        key: np.repeat(value.detach().cpu().numpy().reshape(1, -1), 2, axis=0)
        for key, value in labels.items()
    }
    write_system(
        system, inputs["atype"].cpu().numpy().ravel(), [fields], type_map=type_map
    )


def _spin_loss() -> dict:
    return {
        "type": "ener_spin",
        "start_pref_e": 1.0,
        "limit_pref_e": 1.0,
        "start_pref_fr": 1.0,
        "limit_pref_fr": 1.0,
        "start_pref_fm": 1.0,
        "limit_pref_fm": 1.0,
    }


def test_shared_spin_finetune_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plain replica and two converted heads use the same weights after restart."""
    monkeypatch.chdir(tmp_path)
    plain = _config("dpa4", False)
    plain["descriptor"]["parity"] = True
    source = _pretrained(plain)
    torch.save(
        {"model": TaskModels(source, model_params=plain).state_dict()}, "source.pt"
    )
    inputs = _inputs()
    geometry = {key: value for key, value in inputs.items() if key != "spin"}
    expected = forward_graph(source, **geometry)
    assert expected["force"][0, 1].norm() > 1e-8
    _write_spin_system(Path("data"), plain["type_map"], inputs, expected)

    # Carbon has only Fe neighbors. Its force must vanish on both transfer paths.
    descriptor = {**plain["descriptor"], "exclude_types": [[0, 1]]}
    tasks = {
        "plain": plain,
        "left": _config("dpa4", True),
        "right": _config("dpa4", True),
    }
    for task in tasks.values():
        task.update(descriptor="shared", finetune_head="Default")
    config = {
        "model": {"shared_dict": {"shared": descriptor}, "model_dict": tasks},
        "learning_rate": {"type": "exp", "start_lr": 1e-3},
        "loss_dict": {
            "plain": {"type": "ener"},
            "left": _spin_loss(),
            "right": _spin_loss(),
        },
        "training": {
            "seed": 10,
            "numb_steps": 3,
            "save_freq": 2,
            "data_dict": {
                key: {"training_data": {"systems": ["data"], "batch_size": 1}}
                for key in tasks
            },
        },
    }

    Path("input.json").write_text(json.dumps(config))
    command = ["train", "input.json", "--skip-neighbor-stat"]
    main([*command, "--finetune", "source.pt"])
    config["training"]["save_dir"] = "replay"
    Path("input.json").write_text(json.dumps(config))
    main([*command, "--restart", "model.ckpt-2.pt"])
    continuous = read("model.ckpt-3.pt", include_progress=True)
    resumed = read("replay/model.ckpt-3.pt", include_progress=True)

    # Geometry is shared by all three tasks, spin weights only by the magnetic pair.
    slots = continuous.progress["optimizer_parameters"]
    previous = read("model.ckpt-2.pt")
    geometry_keys = dict(source.named_parameters())
    magnetic = []
    registered = set()
    for names, _ in slots:
        owners = {name.split(".")[1] for name in names}
        path = names[0].split(".", 2)[2]
        if ".fitting_net." in path:
            assert len(owners) == 1
            continue
        assert path not in registered
        registered.add(path)
        if path in geometry_keys:
            assert owners == set(tasks)
        else:
            assert owners == {"left", "right"}
            magnetic.append(names[0])
        assert set(names) == {f"model.{key}.{path}" for key in owners}
    assert any(
        not torch.equal(previous.state[key], continuous.state[key]) for key in magnetic
    )
    assert slots == resumed.progress["optimizer_parameters"]
    torch.testing.assert_close(
        continuous.progress["optimizer"], resumed.progress["optimizer"]
    )
    for name in tasks:
        sample = geometry if name == "plain" else inputs
        before = forward_graph(continuous.restore(name).eval(), **sample)
        after = forward_graph(resumed.restore(name).eval(), **sample)
        assert before["force"][0, 1].norm() == 0
        assert before["force"][0, 0].norm() > 1e-8
        torch.testing.assert_close(before, after)


def _prepare_spin_transfer(
    descriptor: str,
    fitting_type: str,
    *,
    auto_width: bool,
    multitask: bool,
    steps: int,
    expert_components: tuple[str, ...] = (),
) -> tuple[torch.nn.Module, dict, dict[str, torch.Tensor], torch.Tensor]:
    """Build one checkpoint, the corresponding native-spin task and its labels."""
    params = _config(descriptor, False)
    params["fitting_net"]["type"] = fitting_type
    if auto_width:
        params["fitting_net"].pop("neuron")
    for section in expert_components:
        params[section]["moe"] = {"n_experts": 2}
    source = _pretrained(params)
    wrapper = TaskModels(
        {"magnetic": source} if multitask else source,
        model_params={"model_dict": {"magnetic": params}} if multitask else params,
    )
    checkpoint = {"model": wrapper.state_dict()}
    checkpoint["model"]["_extra_state"]["train_infos"] = {"lr": 0, "step": 100}
    if steps:
        checkpoint.update(optimizer={"source_only": True}, ema={"source_only": True})
    torch.save(checkpoint, "pretrained.pt")
    inputs = _inputs()
    geometry = {key: value for key, value in inputs.items() if key != "spin"}
    expected = forward_graph(source, **geometry)
    system = Path("data") / "data_0"
    _write_spin_system(system, params["type_map"], inputs, expected)

    target = deepcopy(params)
    target["spin"] = {"scheme": "native", "use_spin": [True, False]}
    config = finetune_config(str(system), target, numb_steps=steps)
    config["loss"] = _spin_loss()
    if steps:
        config["training"].update(enable_ema=True, ema_decay=0.9)
    if multitask:
        config["model"] = {"model_dict": {"magnetic": config["model"]}}
        config["loss_dict"] = {"magnetic": config.pop("loss")}
        config["training"]["data_dict"] = {
            "magnetic": {
                key: config["training"].pop(key)
                for key in ("training_data", "validation_data")
            }
        }
    return source, config, inputs, expected["energy"].detach().reshape(())


def _run_spin_transfer(config: dict, options: list[str]) -> None:
    Path("input.json").write_text(json.dumps(config))
    main(
        [
            "train",
            "input.json",
            "--finetune",
            "pretrained.pt",
            "--skip-neighbor-stat",
            *options,
        ]
    )


@pytest.mark.parametrize(
    "descriptor,multitask,expert_components",
    [
        ("dpa4c", False, ()),
        ("dpa4c", True, ("fitting_net",)),
        ("dpa4", True, ("descriptor", "fitting_net")),
        ("dpa4", False, ("descriptor", "fitting_net")),
    ],
)
def test_random_spin_head_initialization(
    descriptor: str,
    multitask: bool,
    expert_components: tuple[str, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inspect RANDOM before an optimizer update can change the transferred head."""
    monkeypatch.chdir(tmp_path)
    source, config, inputs, _ = _prepare_spin_transfer(
        descriptor,
        "dpa4_ener",
        auto_width=descriptor == "dpa4c",
        multitask=multitask,
        steps=0,
        expert_components=expert_components,
    )
    if multitask:
        config["model"]["model_dict"]["magnetic"]["finetune_head"] = "RANDOM"
    checkpoint = TrainingSource.load(finetune_model="pretrained.pt")
    resolved = resolve_training(
        config, checkpoint, source_task=None if multitask else "RANDOM"
    )
    with closing(Trainer(*resolved, compute_neighbor_stats=False)) as trainer:
        trained = trainer.tasks["magnetic" if multitask else "Default"].model
        fitting = dict(_learned(trained).fitting_net.named_parameters())
        assert fitting
        if expert_components:
            task = branch_local_parameters(trained)
            assert task and all(not bool(value.any()) for value in task)
            task_ids = {id(value) for value in task}
            shared = {
                key: value
                for key, value in fitting.items()
                if id(value) not in task_ids
            }
            assert any("expert_weight" in key for key in shared)
            pretrained = dict(_learned(source).fitting_net.named_parameters())
            for key, value in shared.items():
                if value.shape != pretrained[key].shape:
                    block = trained.get_descriptor().spin_output_slice()
                    value = torch.cat(
                        (value[..., : block.start, :], value[..., block.stop :, :]),
                        dim=-2,
                    )
                torch.testing.assert_close(value, pretrained[key], rtol=0, atol=0)
        else:
            initial = _learned(_build(config["model"])).fitting_net
            fresh = dict(initial.named_parameters())
            torch.testing.assert_close(fitting, fresh, rtol=0, atol=0)
            assert (
                torch.count_nonzero(forward_graph(trained, **inputs)["force_mag"]) == 0
            )


@pytest.mark.parametrize(
    "descriptor,fitting_type,bridge,multitask,inherit,auto_width",
    [
        ("dpa4", "dpa4_ener", "none", True, True, False),
        ("dpa4", "dpa4_ener", "zbl", True, False, False),
        ("dpa4c", "ener", "zbl", False, False, False),
        ("dpa4c", "dpa4_ener", "canonical", False, False, True),
        ("dpa4c", "dpa4_ener", "none", True, True, True),
    ],
)
def test_spin_free_native_finetune_cli(
    descriptor: str,
    fitting_type: str,
    bridge: str,
    multitask: bool,
    inherit: bool,
    auto_width: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    source, config, inputs, source_energy = _prepare_spin_transfer(
        descriptor, fitting_type, auto_width=auto_width, multitask=multitask, steps=2
    )
    spin = inputs.pop("spin")
    target = config["model"]["model_dict"]["magnetic"] if multitask else config["model"]
    source_channels = target["descriptor"]["channels"]
    bridged = bridge != "none"
    canonical = bridge == "canonical"
    expected_bias_sum = source_energy.new_tensor(1.75)
    if descriptor == "dpa4" and not bridged:
        projected = _reflection_even_source(source)
        projected_energy = (
            forward_graph(projected, **inputs)["energy"].detach().reshape(())
        )
        expected_bias_sum = expected_bias_sum + (source_energy - projected_energy)
    if inherit:
        target["descriptor"]["channels"] *= 2
    if bridged:
        target["bridging_method"] = "zbl"
        target["preset_out_bias"] = {"energy": {"Fe": 1.25, "C": -0.75}}
    if canonical:
        config["model"] = _canonical_config(target)
    _run_spin_transfer(config, ["--use-pretrain-script"] if inherit else [])
    saved = torch.load(
        tmp_path / "model.ckpt.pt", map_location=default_device(), weights_only=True
    )
    params = saved["model"]["_extra_state"]["model_params"]
    model_params = params["model_dict"]["magnetic"] if multitask else params
    learned_params = model_params["models"][-1] if canonical else model_params
    if auto_width:
        assert (
            learned_params["fitting_net"]["neuron"]
            == _learned(source).fitting_net.neuron
        )
    assert model_params["spin"]["scheme"] == "native:soc"
    assert model_params["spin"]["use_spin"] == [True, False]
    assert learned_params["descriptor"]["channels"] == source_channels
    assert saved["model"]["_extra_state"]["train_infos"]["step"] == 2
    assert "source_only" not in saved["optimizer"]
    assert "source_only" not in saved["ema"]
    trained = _build(model_params)
    loaded = TaskModels(
        {"magnetic": trained} if multitask else trained, model_params=params
    )
    loaded.load_state_dict(saved["model"])
    if descriptor == "dpa4c":
        reference = _learned(trained).descriptor.spin.spin_reference
        expected_reference = spin[:, [0, 2]].square().sum(dim=-1).mean().sqrt()
        torch.testing.assert_close(reference[0], expected_reference, rtol=1e-12, atol=0)
    bias = trained.get_out_bias().reshape(-1)
    if bridged:
        torch.testing.assert_close(
            bias,
            torch.tensor([1.25, -0.75], dtype=torch.float64, device=default_device()),
            rtol=0,
            atol=0,
        )
    else:
        torch.testing.assert_close(
            2.0 * bias[0] + bias[1],
            expected_bias_sum,
            rtol=1e-11,
            atol=1e-11,
        )
    assert forward_graph(trained, **inputs, spin=spin)["force_mag"].abs().max() > 1e-10


@pytest.mark.parametrize("descriptor", _NATIVE_SPIN_DESCRIPTORS)
@pytest.mark.parametrize("spin_mode", ["exchange", "orbit"])
def test_pretrain_script_keeps_target_spin_symmetry(
    descriptor: str, spin_mode: str
) -> None:
    """Spin-free architecture inheritance preserves the target magnetic symmetry."""
    source = _config(descriptor, False)
    target = _config(descriptor, True)
    target["spin"]["scheme"] = f"native:{spin_mode}"
    result, rules = get_finetune_rules(
        TrainingSource("", "finetune", source, {}),
        target,
        change_model_params=True,
    )
    assert rules["Default"].convert_to_native_spin
    assert result["spin"]["scheme"] == f"native:{spin_mode}"
    assert "spin_mode" not in result["descriptor"]


@pytest.mark.parametrize("edge_cartesian", [False, True])
def test_dpa4_transfer_uses_target_parity_constants(edge_cartesian: bool) -> None:
    """Native conversion retains the target's spatially even geometry operators."""
    source_config = _config("dpa4", False)
    target_config = _config("dpa4", True)
    for config in (source_config, target_config):
        config["descriptor"].update(
            edge_cartesian=edge_cartesian, lebedev_quadrature=False
        )
    source = _pretrained(source_config)
    target = _build(target_config)
    before = {
        key: value.clone()
        for key, value in target.state_dict().items()
        if key.endswith(("to_grid_mat", "from_grid_mat", "right_mult_proj"))
    }
    assert before
    target.load_state_dict(get_native_spin_finetune_state(target, source))
    after = target.state_dict()
    for key, value in before.items():
        torch.testing.assert_close(after[key], value, atol=0, rtol=0)


def test_magnetic_force_is_live_after_finetune(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fine-tuning a nonmagnetic checkpoint activates only the nickel sites."""
    monkeypatch.chdir(tmp_path)
    initial = native_spin_training_config(numb_steps=1)
    initial["model"]["spin"]["use_spin"] = [False, False]
    Trainer(*resolve_training(initial)).run()
    source = TrainingSource.load(finetune_model="model.ckpt.pt")
    target = native_spin_training_config(numb_steps=1)
    target["training"]["save_ckpt"] = "magnetic/model.ckpt"
    trainer = Trainer(*resolve_training(target, source))
    try:
        task = trainer.tasks["Default"]
        inputs, _ = trainer.next_batch()
        nickel = inputs["atype"] == 0
        before = forward_graph(task.model, **inputs)
        torch.testing.assert_close(before["mask_mag"], nickel.unsqueeze(-1))
        assert not before["force_mag"].count_nonzero()
        result = trainer.train_step(task, 0)
        assert result.step_applied
        magnetic = forward_graph(task.model, **inputs)["force_mag"]
        assert magnetic[nickel].abs().max() > 0
        assert not magnetic[~nickel].count_nonzero()
    finally:
        trainer.close()
