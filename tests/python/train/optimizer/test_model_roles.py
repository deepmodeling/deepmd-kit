# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import copy

import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.train.optimizer.hybrid_muon import (
    HybridMuonOptimizer,
    parameter_roles,
)
from tests.cases.model_inputs.dpa4 import (
    expert_tasks,
    single_block_config,
)


def _explicit_config() -> dict:
    config = single_block_config()
    config["descriptor"]["type"] = "dpa4"
    config["fitting_net"].update(type="dpa4_ener", neuron=[8])
    return config


@pytest.mark.parametrize(
    "layout", ["plain", "hybrid", "linear", "zbl", "spin", "default"]
)  # descriptor and model composition
def test_adam_routing(layout: str) -> None:
    """Composite models preserve radial AdamW updates and other Muon updates."""
    config = _explicit_config()
    config["descriptor"].update(n_focus=1, use_env_seed=True)
    hybrid = {
        "type": "standard",
        "type_map": config["type_map"],
        "descriptor": {
            "type": "hybrid",
            "list": [
                {
                    "type": "dpa4c",
                    "rcut": 4.0,
                    "channels": 8,
                    "n_radial": 4,
                    "precision": "float64",
                    "seed": 1,
                },
                copy.deepcopy(config["descriptor"]),
            ],
        },
        "fitting_net": {"type": "ener", "neuron": [8], "seed": 1},
    }
    if layout == "hybrid":
        config = hybrid
    elif layout == "linear":
        config = {
            "type": "linear_ener",
            "type_map": config["type_map"],
            "models": [config, hybrid],
        }
    elif layout == "zbl":
        config.update(bridging_method="ZBL")
    elif layout == "spin":
        config["spin"] = {"use_spin": [True, False], "scheme": "native"}
    elif layout == "default":
        config = hybrid
        config["descriptor"] = {
            "type": "se_e2_a",
            "rcut": 4.0,
            "rcut_smth": 3.5,
            "sel": [4, 4],
            "neuron": [4, 8],
            "axis_neuron": 2,
            "seed": 1,
        }
    model = build(config).to("cpu")
    roles = parameter_roles(model)
    parameters = dict(model.named_parameters())
    routed_inputs = (
        "radial_embedding.net.0.",
        "env_seed_embedding.rbf_proj_layer1.",
    )
    if layout in ("hybrid", "linear"):
        routed_inputs += ("radial_embedding.layers.0.",)
    if layout == "spin":
        routed_inputs += (
            "env_seed_embedding.spin_output_proj.",
            "spin_embedding.mag_layer2.",
            "spin_embedding.pair_layer.",
        )
    matrices = {
        name: parameter
        for name, parameter in parameters.items()
        if parameter.ndim == 2 and min(parameter.shape) > 1
    }
    expected = {
        name for name in matrices if any(path in name for path in routed_inputs)
    }
    assert len(expected) == {"default": 0, "linear": 5}.get(layout, len(routed_inputs))
    routes = dict(zip(parameters, roles, strict=True))
    assert {name for name in matrices if routes[name] == "adamw"} == expected
    control = next(name for name in matrices if routes[name] == "muon")
    selected = [matrices[name] for name in sorted(expected | {control})]
    optimizer = HybridMuonOptimizer(
        selected,
        lr=0.01,
        weight_decay=0.1,
        enable_gram=False,
        flash_muon=False,
    )
    # The first occurrence of each selected weight has an unrelated
    # task-local name. The original module still declares its role.
    owners = torch.nn.ModuleDict(
        {"parameter_roles": torch.nn.ParameterList(selected), "network": model}
    )
    optimizer.bind_parameters(owners.parameters(), parameter_roles(owners))
    for parameter in selected:
        parameter.grad = torch.ones_like(parameter)
    references = [parameters[name].detach().clone() for name in sorted(expected)]
    if references:
        adamw = torch.optim.AdamW(
            references, lr=0.01, weight_decay=0.1, betas=(0.9, 0.95)
        )
        for parameter in references:
            parameter.grad = torch.ones_like(parameter)
        adamw.step()
    optimizer.step()
    for name, reference in zip(sorted(expected), references, strict=True):
        torch.testing.assert_close(parameters[name], reference)
        assert "exp_avg" in optimizer.state[parameters[name]]
        assert "momentum_buffer" not in optimizer.state[parameters[name]]
    assert "momentum_buffer" in optimizer.state[parameters[control]]


def test_task_increments_take_the_adam_path() -> None:
    """HybridMuon assigns task weights to AdamW, task biases and embeddings to Adam,
    and element and expert weight matrices to Muon.
    """
    models, _ = expert_tasks()
    model = models["gas"]
    roles = dict(zip(model.parameters(), parameter_roles(model), strict=True))
    for component in (model.get_descriptor(), model.get_fitting_net()):
        assert len(component.task_weight) > 0
        assert all(roles[weight] == "adamw" for weight in component.task_weight)
        assert all(roles[bias] == "adam" for bias in component.task_bias)
        assert roles[component.adam_task_embedding] == "adam"
    for name, parameter in model.named_parameters():
        if {"element_weight", "expert_weight"}.intersection(name.split(".")):
            assert roles[parameter] == "muon", name
