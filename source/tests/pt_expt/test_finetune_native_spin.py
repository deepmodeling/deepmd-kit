# SPDX-License-Identifier: LGPL-3.0-or-later
"""Spin-free checkpoint transfer through the native-spin pt_expt backend."""

import json
from copy import (
    deepcopy,
)
from importlib import (
    import_module,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.config.bridging import (
    expand_bridging_method,
)
from deepmd.config.compat import (
    update_deepmd_input,
)
from deepmd.config.presets import (
    get_model_preset,
)
from deepmd.dpmodel.model.expert_merge import (
    branch_local_parameters,
)
from deepmd.dpmodel.train.finetune import (
    FinetuneRuleBuilder,
)
from deepmd.main import (
    main,
)
from deepmd.pt_expt.entrypoints.main import (
    get_trainer,
)
from deepmd.pt_expt.model import (
    get_model,
)
from deepmd.pt_expt.model.checkpoint import (
    restore_checkpoint,
)
from deepmd.pt_expt.model.state import (
    ModelState,
)
from deepmd.pt_expt.runtime.env import (
    DEVICE,
)
from deepmd.pt_expt.train.spin_finetune import (
    _learned_part_path,
    compute_native_spin_input_stats,
    get_native_spin_finetune_state,
)
from deepmd.utils.argcheck import (
    normalize,
)

from .test_finetune import (
    _make_config,
    _native_spin_config,
)

_DESCRIPTORS = ("dpa4", "dpa4c")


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
    return get_model(deepcopy(config)).to(DEVICE)


def _learned(model: torch.nn.Module) -> torch.nn.Module:
    return model.get_submodule(_learned_part_path(model).removesuffix("."))


def _pretrained(config: dict) -> torch.nn.Module:
    """Build a geometric model whose nonzero forces make transfer observable."""
    model = _build(config)
    generator = torch.Generator(device=DEVICE).manual_seed(31)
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
            device=DEVICE,
        ),
        "atype": torch.tensor([[0, 1, 0]], device=DEVICE),
        "box": (6.0 * torch.eye(3, dtype=torch.float64, device=DEVICE)).reshape(1, 9),
        "spin": torch.tensor(
            [[[0.6, 0.2, -0.7], [0.1, 0.5, 0.1], [-0.4, 0.8, 0.3]]],
            dtype=torch.float64,
            device=DEVICE,
        ),
    }


@pytest.mark.parametrize("descriptor", _DESCRIPTORS)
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
        # Compare to the source's reflection-even operators. The discarded
        # imaginary SO(2) blocks cannot be retained by an O(3) target.
        with torch.no_grad():
            for module in _learned(source).descriptor.modules():
                if not hasattr(module, "weight_m"):
                    continue
                for weight in module.weight_m:
                    view = weight.reshape(weight.shape[0], module.n_focus, -1)
                    view[:, :, view.shape[2] // 2 :] = 0.0
    expected = source(**inputs, do_atomic_virial=True)
    assert expected["force"].abs().max() > 1e-8
    for scale in (0.0, 1.0, 2.0):
        actual = target(**inputs, spin=scale * spin, do_atomic_virial=True)
        for key in ("energy", "force", "virial", "atom_virial"):
            torch.testing.assert_close(
                actual[key], expected[key], rtol=1e-11, atol=1e-11
            )
        torch.testing.assert_close(
            actual["force_mag"], torch.zeros_like(actual["force_mag"]), rtol=0, atol=0
        )

    spin_params = [param for name, param in target.named_parameters() if "spin" in name]
    optimizer = torch.optim.SGD(spin_params, lr=1e-3)
    (actual["force_mag"] - 0.2).square().sum().backward()
    assert any(
        param.grad is not None and param.grad.abs().max() > 1e-8
        for param in spin_params
    )
    optimizer.step()
    trained = target(**inputs, spin=spin)
    assert trained["force_mag"].abs().max() > 1e-10
    assert torch.count_nonzero(trained["force_mag"][:, 1]) == 0


@pytest.mark.parametrize("descriptor", _DESCRIPTORS)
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


@pytest.mark.parametrize("descriptor", _DESCRIPTORS)
@pytest.mark.parametrize("width", [4, 16])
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
        ("descriptor_family", "same descriptor family"),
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
    if invalid == "type_map":
        target_config["type_map"] = ["C", "Fe"]
    target = _build(target_config)
    if invalid.endswith("without_learned_part"):
        analytical = torch.nn.Module()
        analytical.add_module("atomic_model", torch.nn.Module())
        if invalid.startswith("source"):
            source = analytical
        else:
            target = analytical
    with pytest.raises(ValueError, match=message):
        get_native_spin_finetune_state(target, source)


@pytest.mark.parametrize("magnitude", [0.0, 2.0])
def test_native_spin_statistics_preserve_pretrained_geometry(magnitude: float) -> None:
    source = _pretrained(_config("dpa4c", False))
    target = _build(_config("dpa4c", True))
    target.load_state_dict(get_native_spin_finetune_state(target, source))
    inputs = {
        "coord": torch.tensor(
            [[[0.0, 0.0, 0.0], [1.3, 0.0, 0.0]]], dtype=torch.float64, device=DEVICE
        ),
        "atype": torch.zeros((1, 2), dtype=torch.int64, device=DEVICE),
        "spin": torch.tensor(
            [[[0.0, 0.0, magnitude], [0.0, 0.0, magnitude]]],
            dtype=torch.float64,
            device=DEVICE,
        ),
    }
    descriptor = _learned(target).descriptor
    initial = {key: value.clone() for key, value in descriptor.state_dict().items()}
    # Two tasks share the geometric calibration but sample different moments.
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
            torch.tensor([reference, 1.0, 1.0], dtype=torch.float64, device=DEVICE),
            rtol=0,
            atol=0,
        )
    for key, value in descriptor.state_dict().items():
        if key != "spin.spin_reference":
            torch.testing.assert_close(value, initial[key], rtol=0, atol=0)
    actual = target(**inputs)
    expected = source(coord=inputs["coord"], atype=inputs["atype"])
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
        ("sezm_ener", None, "plain", "plain"),
        ("dpa4_ener", [0], "plain", "plain"),
        ("sezm_ener", [0, 8], "plain", "plain"),
        ("dpa4_ener", [8, 0], "plain", "plain"),
        ("dpa4_ener", "omitted", "concise", "canonical"),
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
    config, _ = FinetuneRuleBuilder(
        source_config, target_config, change_model_params=False
    ).build()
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
    expected = source(**inputs)
    actual = target(**inputs, spin=spin)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("explicit_width", [False, True])
@pytest.mark.parametrize("source_auto", [False, True])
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
    resolved, _ = FinetuneRuleBuilder(
        source_script, target, change_model_params=False
    ).build()
    config = normalize(
        update_deepmd_input(_make_config("unused", resolved), warning=False)
    )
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
    source = _pretrained(source_config)
    target = _build(target_config)
    initial = {key: value.clone() for key, value in target.state_dict().items()}
    with pytest.raises(ValueError, match=r"residual.*input"):
        get_native_spin_finetune_state(target, source)
    for key, value in target.state_dict().items():
        torch.testing.assert_close(value, initial[key], rtol=0, atol=0)

    # A random fitting net does not inherit the source function or its residual.
    state = get_native_spin_finetune_state(target, source, random_fitting=True)
    target.load_state_dict(state)
    for key, value in state.items():
        if ".fitting_net." in key:
            torch.testing.assert_close(value, initial[key], rtol=0, atol=0)


@pytest.mark.parametrize("fitting_type", ["ener", "dpa4_ener"])
@pytest.mark.parametrize("neuron", [[], [8], [8, 8]])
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
    expected = source(**inputs, do_atomic_virial=True)
    assert expected["force"].abs().max() > 1e-8
    for scale in (0.0, 1.0, 2.0):
        actual = target(**inputs, spin=scale * spin, do_atomic_virial=True)
        for key in ("energy", "force", "virial", "atom_virial"):
            torch.testing.assert_close(
                actual[key], expected[key], rtol=1e-11, atol=1e-11
            )
        assert torch.count_nonzero(actual["force_mag"]) == 0

    (actual["force_mag"] - 0.2).square().sum().backward()
    gate = _learned(target).descriptor.spin.spin_gate
    assert gate.grad is not None and gate.grad.abs().max() > 1e-8
    with torch.no_grad():
        gate.add_(-1e-3 * gate.grad)
    trained = target(**inputs, spin=spin)
    assert trained["force_mag"].abs().max() > 1e-10
    assert torch.count_nonzero(trained["force_mag"][:, 1]) == 0

    restored = type(target).deserialize(target.serialize()).to(DEVICE)
    reloaded = restored(**inputs, spin=spin)
    for key in ("energy", "force", "virial", "force_mag"):
        torch.testing.assert_close(reloaded[key], trained[key], rtol=1e-11, atol=1e-11)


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
    source = _build(source_config)
    target = _build(target_config)
    initial = {key: value.clone() for key, value in target.state_dict().items()}
    with pytest.raises(ValueError, match="matching fitting network types"):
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
    "descriptor, source_neuron, target_neuron, trainable",
    [
        ("dpa4", [8], [8, 8], True),
        ("dpa4", [8, 8], [8], True),
        ("dpa4c", [8], [8, 8], True),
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
    source = _build(source_config)
    target = _build(target_config)
    initial = {key: value.clone() for key, value in target.state_dict().items()}
    with pytest.raises(ValueError, match="matching fitting network state keys"):
        get_native_spin_finetune_state(target, source)
    for key, value in target.state_dict().items():
        torch.testing.assert_close(value, initial[key], rtol=0, atol=0)
    target.load_state_dict(
        get_native_spin_finetune_state(target, source, random_fitting=True)
    )
    for key, value in target.state_dict().items():
        if ".fitting_net." in key:
            torch.testing.assert_close(value, initial[key], rtol=0, atol=0)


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


@pytest.mark.parametrize("fitting_type", ["ener", "dpa4_ener"])
def test_dpa4c_spin_transfer_preserves_fitting_parameter_tail(
    fitting_type: str,
) -> None:
    source_config = _config("dpa4c", False)
    source_config["fitting_net"].update(type=fitting_type, numb_fparam=2, numb_aparam=1)
    target_config = deepcopy(source_config)
    target_config["spin"] = {"scheme": "native", "use_spin": [True, False]}
    source = _pretrained(source_config)
    target = _build(target_config)
    target.load_state_dict(get_native_spin_finetune_state(target, source))
    inputs = _inputs()
    spin = inputs.pop("spin")
    inputs["fparam"] = torch.tensor([[0.2, -0.1]], dtype=torch.float64, device=DEVICE)
    inputs["aparam"] = torch.tensor(
        [[[0.3], [0.5], [0.7]]], dtype=torch.float64, device=DEVICE
    )
    expected = source(**inputs)
    actual = target(**inputs, spin=spin)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-11, atol=1e-11)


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
        device=DEVICE,
    )
    expected = source(**inputs)
    actual = target(**inputs, spin=spin)
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(actual[key], expected[key], rtol=2e-5, atol=2e-5)
    assert torch.count_nonzero(actual["force_mag"]) == 0


@pytest.mark.parametrize(
    ("descriptor", "fitting_type", "bridged", "multitask"),
    [
        ("dpa4", "dpa4_ener", False, False),
        ("dpa4", "dpa4_ener", True, True),
        ("dpa4c", "ener", True, False),
        ("dpa4c", "ener", False, True),
        ("dpa4c", "dpa4_ener", False, False),
        ("dpa4c", "dpa4_ener", True, True),
    ],
)
def test_spin_free_native_finetune_cli(
    descriptor: str,
    fitting_type: str,
    bridged: bool,
    multitask: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _run_spin_free_native_finetune_cli(
        descriptor,
        fitting_type,
        bridged,
        multitask,
        "transfer",
        tmp_path,
        monkeypatch,
    )


@pytest.mark.parametrize(
    ("descriptor", "mode", "multitask"),
    [
        ("dpa4", "random", False),
        ("dpa4", "pretrain_script", True),
        ("dpa4c", "random", True),
        ("dpa4c", "pretrain_script", False),
    ],
)
def test_spin_free_native_finetune_cli_options(
    descriptor: str,
    mode: str,
    multitask: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _run_spin_free_native_finetune_cli(
        descriptor, "dpa4_ener", False, multitask, mode, tmp_path, monkeypatch
    )


@pytest.mark.parametrize("multitask", [False, True])
def test_native_spin_new_task_with_moe(
    multitask: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_spin_free_native_finetune_cli(
        "dpa4",
        "dpa4_ener",
        False,
        multitask,
        "random",
        tmp_path,
        monkeypatch,
        with_moe=True,
    )


@pytest.mark.parametrize(
    ("mode", "multitask"),
    [("transfer", True), ("random", False), ("pretrain_script", True)],
)
def test_dpa4c_auto_width_finetune_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, multitask: bool
) -> None:
    _run_spin_free_native_finetune_cli(
        "dpa4c",
        "dpa4_ener",
        False,
        multitask,
        mode,
        tmp_path,
        monkeypatch,
        auto_width=True,
    )


def test_dpa4c_canonical_auto_width_finetune_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_spin_free_native_finetune_cli(
        "dpa4c",
        "dpa4_ener",
        True,
        False,
        "transfer",
        tmp_path,
        monkeypatch,
        auto_width=True,
        canonical=True,
    )


def _write_spin_system(
    system: Path,
    type_map: list[str],
    inputs: dict[str, torch.Tensor],
    expected: dict[str, torch.Tensor],
) -> None:
    arrays = system / "set.000"
    arrays.mkdir(parents=True)
    np.savetxt(system / "type.raw", inputs["atype"].cpu().numpy().ravel(), fmt="%d")
    (system / "type_map.raw").write_text("\n".join(type_map) + "\n")
    labels = {
        "coord": inputs["coord"],
        "spin": inputs["spin"],
        "energy": expected["energy"] + 1.75,
        "force": expected["force"],
        "force_mag": torch.full_like(inputs["spin"], 0.2),
    }
    if "box" in inputs:
        labels["box"] = inputs["box"]
    else:
        (system / "nopbc").touch()
    for key, value in labels.items():
        data = value.detach().cpu().numpy().reshape(1, -1)
        np.save(arrays / f"{key}.npy", np.repeat(data, 2, axis=0))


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
        {"model": ModelState(source, model_params=plain).state_dict()}, "source.pt"
    )
    inputs = _inputs()
    geometry = {key: value for key, value in inputs.items() if key != "spin"}
    expected = source(**geometry)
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
    uninterrupted = Path("model.ckpt-3.pt").rename("continuous.pt")
    main([*command, "--restart", "model.ckpt-2.pt"])
    continuous = torch.load(uninterrupted, map_location=DEVICE, weights_only=True)
    resumed = torch.load("model.ckpt-3.pt", map_location=DEVICE, weights_only=True)

    # Geometry is shared by all three tasks, spin weights only by the magnetic pair.
    slots = continuous["optimizer_parameters"]
    owners = [{key.split(".")[1] for key in names} for names, _ in slots]
    assert set(tasks) in owners and {"left", "right"} in owners
    assert slots == resumed["optimizer_parameters"]
    torch.testing.assert_close(continuous["optimizer"], resumed["optimizer"])
    for name in tasks:
        sample = geometry if name == "plain" else inputs
        before = restore_checkpoint(continuous["model"], name).model.eval()(**sample)
        after = restore_checkpoint(resumed["model"], name).model.eval()(**sample)
        assert before["force"][0, 1].norm() == 0
        assert before["force"][0, 0].norm() > 1e-8
        torch.testing.assert_close(before, after)


def _run_spin_free_native_finetune_cli(
    descriptor: str,
    fitting_type: str,
    bridged: bool,
    multitask: bool,
    mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    auto_width: bool = False,
    canonical: bool = False,
    with_moe: bool = False,
) -> None:
    source_config = _config(descriptor, False)
    source_config["fitting_net"]["type"] = fitting_type
    if auto_width:
        source_config["fitting_net"].pop("neuron")
    if with_moe:
        for section in ("descriptor", "fitting_net"):
            source_config[section]["moe"] = {"n_experts": 2}
    source = _pretrained(source_config)
    wrapper = ModelState(
        {"magnetic": source} if multitask else source,
        model_params={"model_dict": {"magnetic": source_config}}
        if multitask
        else source_config,
    )
    wrapper.train_infos["step"] = 100
    checkpoint = tmp_path / "pretrained.pt"
    torch.save(
        {
            "model": wrapper.state_dict(),
            "optimizer": {"source_only": True},
            "ema": {"source_only": True},
        },
        checkpoint,
    )

    inputs = _inputs()
    spin = inputs.pop("spin")
    expected = source(**inputs)
    system = tmp_path / "data" / "data_0"
    _write_spin_system(
        system, source_config["type_map"], inputs | {"spin": spin}, expected
    )

    target_config = _config(descriptor, True, bridged)
    target_config["fitting_net"]["type"] = fitting_type
    if auto_width:
        target_config["fitting_net"].pop("neuron")
    if with_moe:
        for section in ("descriptor", "fitting_net"):
            target_config[section]["moe"] = {"n_experts": 2}
    expected_bias_sum = torch.tensor(1.75, dtype=torch.float64, device=DEVICE)
    if descriptor == "dpa4" and not bridged and mode != "random":
        projected = _build(target_config)
        projected.load_state_dict(get_native_spin_finetune_state(projected, source))
        projected_energy = projected(**inputs, spin=spin)["energy"]
        expected_bias_sum = expected_bias_sum + (
            expected["energy"] - projected_energy
        ).detach().reshape(())
    options = []
    if mode == "random":
        initial_fitting = dict(
            _learned(_build(target_config)).fitting_net.named_parameters()
        )
        if multitask:
            target_config["finetune_head"] = "RANDOM"
        else:
            options = ["--model-branch", "RANDOM"]
    elif mode == "pretrain_script":
        target_config["descriptor"]["channels"] *= 2
        options = ["--use-pretrain-script"]
    if bridged:
        target_config["preset_out_bias"] = {"energy": {"Fe": 1.25, "C": -0.75}}
    if canonical:
        target_config = _canonical_config(target_config)
    # A zero-step run exposes RANDOM initialization before optimization.
    steps = 0 if mode == "random" else 2
    config = _make_config(str(system.parent), target_config, numb_steps=steps)
    config["loss"] = _spin_loss()
    config["training"].update(enable_ema=True, ema_decay=0.9)
    if multitask:
        config["model"] = {"model_dict": {"magnetic": target_config}}
        config["loss_dict"] = {"magnetic": config.pop("loss")}
        config["training"]["data_dict"] = {
            "magnetic": {
                key: config["training"].pop(key)
                for key in ("training_data", "validation_data")
            }
        }
    input_path = tmp_path / "input.json"
    input_path.write_text(json.dumps(config))
    monkeypatch.chdir(tmp_path)
    trainers = []
    if mode == "random":
        entrypoints = import_module("deepmd.pt_expt.entrypoints.main")

        def capture_trainer(*args: Any, **kwargs: Any) -> Any:
            trainer = get_trainer(*args, **kwargs)
            trainers.append(trainer)
            return trainer

        monkeypatch.setattr(entrypoints, "get_trainer", capture_trainer)
    main(
        [
            "train",
            str(input_path),
            "--finetune",
            str(checkpoint),
            "--skip-neighbor-stat",
            *options,
        ]
    )
    if mode == "random":
        assert len(trainers) == 1
        model = trainers[0].model
        trained = model["magnetic"] if multitask else model
        fitting = dict(_learned(trained).fitting_net.named_parameters())
        if with_moe:
            # A new task keeps the parameters of its own at zero and takes
            # the fitting network that the tasks share.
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
                torch.testing.assert_close(value, pretrained[key], rtol=0, atol=0)
            return
        for key, value in fitting.items():
            torch.testing.assert_close(value, initial_fitting[key], rtol=0, atol=0)
        assert torch.count_nonzero(trained(**inputs, spin=spin)["force_mag"]) == 0
        return
    saved = torch.load(
        tmp_path / "model.ckpt.pt", map_location=DEVICE, weights_only=True
    )
    params = saved["model"]["_extra_state"]["model_params"]
    model_params = params["model_dict"]["magnetic"] if multitask else params
    learned_params = model_params["models"][-1] if canonical else model_params
    if auto_width:
        assert (
            learned_params["fitting_net"]["neuron"]
            == _learned(source).fitting_net.neuron
        )
    assert model_params["spin"]["scheme"] == "native"
    assert model_params["spin"]["use_spin"] == [True, False]
    assert (
        learned_params["descriptor"]["channels"]
        == source_config["descriptor"]["channels"]
    )
    assert saved["model"]["_extra_state"]["train_infos"]["step"] == steps
    assert "source_only" not in saved["optimizer"]
    assert "source_only" not in saved["ema"]
    trained = _build(model_params)
    loaded = ModelState(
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
            torch.tensor([1.25, -0.75], dtype=torch.float64, device=DEVICE),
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
    assert trained(**inputs, spin=spin)["force_mag"].abs().max() > 1e-10


@pytest.mark.parametrize("descriptor", _DESCRIPTORS)
@pytest.mark.parametrize("spin_mode", ["exchange", "orbit"])
def test_pretrain_script_keeps_target_spin_symmetry(
    descriptor: str, spin_mode: str
) -> None:
    """Spin-free architecture inheritance preserves the target magnetic symmetry."""
    source = _config(descriptor, False)
    target = _config(descriptor, True)
    target["spin"]["scheme"] = f"native:{spin_mode}"
    result, rules = FinetuneRuleBuilder(
        source, target, change_model_params=True
    ).build()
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
