# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 optimizer routing, spin configuration and model serialization."""

from __future__ import (
    annotations,
)

import copy

import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition import (
    BaseModel,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.train.update.hybrid_muon import (
    HybridMuonOptimizer,
    parameter_roles,
)

from ...cases.data.periodic import (
    periodic_geometry,
)
from ...cases.models.dpa4 import (
    single_block_config,
)
from ...cases.training.config import (
    normalize_model,
)


def _explicit_config() -> dict:
    config = single_block_config()
    config["descriptor"]["type"] = "dpa4"
    config["fitting_net"].update(type="dpa4_ener", neuron=[8])
    return config


class TestDPA4Interop:
    @pytest.mark.parametrize(
        "layout", ["plain", "hybrid", "linear", "zbl", "spin", "default"]
    )  # descriptor and model composition
    def test_adam_routing(self, layout: str) -> None:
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
        assert len(expected) == {"default": 0, "linear": 5}.get(
            layout, len(routed_inputs)
        )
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

    @pytest.mark.parametrize("basis_type", ["bessel", "gaussian"])
    def test_single_envelope_normalization_and_roundtrip(self, basis_type: str) -> None:
        """Preserve the integer envelope configuration and its energy/force function."""
        config = _explicit_config()
        config["descriptor"].update(env_exp=5, basis_type=basis_type)
        model_params = normalize_model(config)
        assert model_params["descriptor"]["env_exp"] == 5
        model = build(model_params).to(env.DEVICE).eval()
        generator = torch.Generator(device=env.DEVICE).manual_seed(29)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(
                    0.01
                    * torch.randn(
                        parameter.shape,
                        dtype=parameter.dtype,
                        device=parameter.device,
                        generator=generator,
                    )
                )
        restored = BaseModel.deserialize(model.serialize()).to(env.DEVICE).eval()
        for candidate in (model, restored):
            descriptor = candidate.atomic_model.descriptor
            assert descriptor.env_exp == 5
            assert descriptor.radial_basis.exponent == 0
            assert descriptor.radial_basis.envelope is None
        coord, atype, cell = periodic_geometry([0, 0, 0, 1, 1], env.DEVICE)
        coord.requires_grad_(True)
        expected = forward_graph(model, coord, atype, cell.reshape(1, 9))
        actual = forward_graph(restored, coord, atype, cell.reshape(1, 9))
        assert expected["force"].abs().max().item() > 1e-10
        for key in ("energy", "force", "virial"):
            torch.testing.assert_close(
                actual[key], expected[key], rtol=1e-12, atol=1e-12
            )
