# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 model definitions and seeded parameter initialization."""

from __future__ import (
    annotations,
)

import copy
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.definition.presets import (
    get_model_preset,
)
from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from tests.cases.model_inputs.parameters import (
    resample_zero_parameters,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
    )

    from deepmd.dpmodel.composition.evaluation.selection import (
        BaseModel,
    )


def expert_geometry() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return two periodic frames with different H, C and O populations."""
    coord = np.random.default_rng(0).uniform(0.0, 7.0, (2, 6, 3))
    atype = np.array([[0, 1, 2, 0, 1, 0], [1, 1, 0, 0, 2, 2]])
    box = np.tile((np.eye(3) * 7.0).reshape(1, 9), (2, 1))
    return coord, atype, box


def dpa4_model_config() -> dict:
    """Return the small float64 DPA4 energy model configuration shared by tests.

    Returns
    -------
    dict
        A fresh model section with the DPA4 descriptor and the ``dpa4_ener``
        fitting, small enough to keep export compiles bounded.
    """
    return {
        "type": "dpa4",
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "dpa4",
            "sel": 20,
            "rcut": 4.0,
            "channels": 16,
            "n_radial": 8,
            "lmax": 2,
            "mmax": 1,
            "n_blocks": 2,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {
            "type": "dpa4_ener",
            "neuron": [16],
            "precision": "float64",
            "seed": 1,
        },
    }


def nio_model_config() -> dict:
    """Return the two-block DPA4 definition for NiO bridging and spin tests."""
    return {
        "type_map": ["Ni", "O"],
        "descriptor": {
            "type": "dpa4",
            "rcut": 4.0,
            "sel": 8,
            "channels": 16,
            "n_radial": 8,
            "lmax": 2,
            "mmax": 1,
            "n_blocks": 2,
            "precision": "float64",
            "seed": 7,
            "random_gamma": False,
        },
        "fitting_net": {
            "type": "dpa4_ener",
            "neuron": [8, 8],
            "precision": "float64",
            "seed": 7,
        },
    }


def native_spin_config() -> dict:
    """Only nickel carries a moment, so oxygen rows exercise the type mask."""
    return {
        **nio_model_config(),
        "spin": {"use_spin": [True, False], "scheme": "native"},
    }


# DPA4 and DPA4C use flat and nested parameter records, respectively.
_RESPONSE_PARAMETERS = {
    "w",
    "matrix",
    "weight",
    "bias",
    "spin_gate",
    "adam_field_gain",
    "adamw_element_prior",
}


def jitter_zero_arrays(node: Any, rng: np.random.Generator) -> Any:
    """Activate zero-initialized DPA4 projections, normalization shifts and gates.

    A fresh residual network can predict solely from atom types. Sampling
    named parameters leaves calibration statistics and output biases intact.
    """
    if isinstance(node, list):
        return [jitter_zero_arrays(value, rng) for value in node]
    if not isinstance(node, dict):
        return node
    result = {key: jitter_zero_arrays(value, rng) for key, value in node.items()}
    variables = result.get("@variables", {})
    for name, value in variables.items():
        if (
            name.rpartition(".")[2] in _RESPONSE_PARAMETERS
            and isinstance(value, np.ndarray)
            and value.size
            and not value.any()
        ):
            variables[name] = rng.normal(0.0, 0.05, size=value.shape).astype(
                value.dtype
            )
    return result


def single_block_config(**model_overrides: Any) -> dict:
    """Build a single DPA4 block with component types inferred from the model."""
    model = {
        "type": "dpa4",
        "type_map": ["O", "H"],
        "descriptor": {
            "sel": 20,
            "rcut": 4.0,
            "channels": 8,
            "n_radial": 4,
            "lmax": 1,
            "mmax": 1,
            "n_blocks": 1,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {
            "precision": "float64",
            "seed": 1,
        },
    }
    model.update(model_overrides)
    return model


def expert_model_config(
    descriptor_moe: dict | None = None,
    fitting_moe: dict | None = None,
    *,
    vacuum_ref: bool = False,
) -> dict:
    """Return a fresh H/C/O model with optional expert maps and atomic references."""
    from deepmd.dpmodel.definition.presets import (
        expand_model_preset,
    )

    model = expand_model_preset(
        {"preset": "dpa4.5-nano-v20261111", "type_map": ["H", "C", "O"]}
    )
    model["descriptor"].update(
        sel=40,
        seed=1,
        precision="float64",
        add_chg_spin_ebd=True,
        default_chg_spin=[0.0, 1.0],
    )
    model["fitting_net"].update(seed=1, precision="float64", vacuum_ref=vacuum_ref)
    if vacuum_ref:
        model["preset_out_bias"] = {"energy": {"H": -13.6, "C": -150.0, "O": -430.1}}
    if descriptor_moe is not None:
        model["descriptor"]["moe"] = copy.deepcopy(descriptor_moe)
    if fitting_moe is not None:
        model["fitting_net"]["moe"] = copy.deepcopy(fitting_moe)
    return model


def preset_descriptor_options(preset: str, **overrides: object) -> dict:
    """Use a preset without model-level contact scaling or frame conditions."""
    options = get_model_preset(preset)["descriptor"]
    for key in (
        "type",
        "add_chg_spin_ebd",
        "default_chg_spin",
        "use_element_prior",
    ):
        options.pop(key, None)
    return {**options, "basis_type": "gaussian/fix", "n_radial": 8, **overrides}


#: A small DPA4.5-like model of three blocks: rising degrees, mixing layers,
#: the environment seed and a charge/spin condition read as an input.
THREE_BLOCK_CONFIG = {
    "type_map": ["C", "N", "O"],
    "descriptor": {
        "type": "dpa4",
        "rcut": 3.0,
        "sel": 40,
        "channels": 16,
        "n_radial": 8,
        "l_schedule": [1, 2, 2],
        "mixing_layers": [2, 2, 2],
        "focus_dim": 16,
        "precision": "float32",
        "add_chg_spin_ebd": True,
        "default_chg_spin": [0.0, 1.0],
        "random_gamma": False,
        "seed": 3,
    },
    "fitting_net": {
        "type": "dpa4_ener",
        "neuron": [16],
        "precision": "float32",
        "seed": 3,
    },
}


def three_block_model(
    variant: str, config: dict | None = None, *, device: torch.device
) -> torch.nn.Module:
    """Build an evaluation model and resample all-zero parameters with a fixed seed.

    This lets neighbor features affect the prediction through the residual projections.
    """
    config = copy.deepcopy(THREE_BLOCK_CONFIG if config is None else config)
    if variant == "spin":
        config["spin"] = {"scheme": "native", "use_spin": [True, True, False]}
    elif variant == "zbl":
        config["bridging_method"] = "zbl"
    elif variant != "plain":
        raise ValueError(f"Unknown three-block model variant {variant!r}")
    model = build(config).to(device).eval()
    resample_zero_parameters(
        model, seed=11, scale=0.1, sample_dtype=torch.float64, scale_after_cast=True
    )
    return model


def message_sensitive_descriptor(
    descriptor: DescrptDPA4, seed: int = 99
) -> DescrptDPA4:
    """Perturb zero-initialized residuals so predictions respond to neighbor edges."""
    device = next(descriptor.parameters()).device
    data = jitter_zero_arrays(descriptor.serialize(), np.random.default_rng(seed))
    result = DescrptDPA4.deserialize(data).to(device).train(descriptor.training)
    return result


EXPERTS = {"n_experts": 3}


def expert_model_params(
    descriptor_moe: dict | None = None, fitting_moe: dict | None = None
) -> dict:
    from deepmd.train.session.input import (
        normalize,
    )
    from tests.cases.training.config import (
        minimal_input,
    )

    model = expert_model_config(descriptor_moe, fitting_moe, vacuum_ref=True)
    return normalize(minimal_input(model))["model"]


def expert_tasks(
    bridging_method: str | None = None, spin: dict | None = None
) -> tuple[dict[str, BaseModel], dict]:
    """Share expert maps between two tasks with optional native spin on gas."""
    from deepmd.dpmodel.definition.presets import (
        expand_model_preset,
    )

    branch = {
        "type_map": "type_map",
        "descriptor": "descriptor",
        "fitting_net": "fitting",
    }
    if bridging_method is not None:
        branch["bridging_method"] = bridging_method
    gas = copy.deepcopy(branch)
    if spin is not None:
        gas["spin"] = spin
    model = expand_model_preset(
        {
            "preset": "dpa4.5-nano-v20261111",
            "shared_dict": {
                "type_map": ["H", "C", "O"],
                "descriptor": {
                    "sel": 40,
                    "seed": 1,
                    "add_chg_spin_ebd": True,
                    "default_chg_spin": [0.0, 1.0],
                    "moe": EXPERTS,
                },
                "fitting": {"seed": 1, "moe": EXPERTS},
            },
            "model_dict": {"gas": gas, "bulk": branch},
        }
    )
    return shared_expert_models(model)


def shared_expert_models(model: dict) -> tuple[dict[str, BaseModel], dict]:
    from deepmd.dpmodel.assembly.sharing import (
        preprocess_shared_params,
    )
    from deepmd.dpmodel.assembly.tasks import (
        TaskModels,
    )
    from deepmd.execution.runtime.env import (
        DEVICE,
    )
    from deepmd.train.session.input import (
        normalize,
    )

    model, shared_links = preprocess_shared_params(model)
    config = normalize(
        {
            "model": model,
            "learning_rate": {"start_lr": 1e-3},
            "loss_dict": {key: {} for key in model["model_dict"]},
            "training": {
                "data_dict": {
                    key: {"training_data": {"systems": ["x"]}}
                    for key in model["model_dict"]
                },
                "model_prob": dict.fromkeys(model["model_dict"], 0.5),
                "numb_steps": 1,
            },
        },
    )
    models = {
        key: build(copy.deepcopy(params)).to(DEVICE)
        for key, params in config["model"]["model_dict"].items()
    }
    wrapper = TaskModels(models)
    wrapper.share_params(
        shared_links, model_key_prob_map=dict.fromkeys(models, 0.5), resume=True
    )
    return models, config["model"]["model_dict"]


def expert_parameters(model: BaseModel) -> dict[str, torch.nn.Parameter]:
    from deepmd.dpmodel.nn.experts.linear import (
        is_expert_parameter,
    )

    return {
        name: parameter
        for name, parameter in model.named_parameters()
        if is_expert_parameter(name)
    }


def randomize_expert_parameters(
    parameters: Iterable[torch.nn.Parameter], seed: int
) -> None:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for parameter in parameters:
            parameter.copy_(0.05 * torch.randn(parameter.shape, generator=generator))


def activate_experts(model: BaseModel, seed: int = 2) -> BaseModel:
    """Give the task and expert parameters nonzero values."""
    randomize_expert_parameters(expert_parameters(model).values(), seed)
    return model


def expert_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from deepmd.execution.runtime.env import (
        DEVICE,
    )

    COORD, ATYPE, BOX = expert_geometry()
    return (
        torch.tensor(COORD.reshape(len(COORD), -1), device=DEVICE),
        torch.tensor(ATYPE, device=DEVICE),
        torch.tensor(BOX, device=DEVICE),
    )


def hybrid_expert_params(
    descriptor_moe: dict | None = None,
    fitting_moe: dict | None = None,
    *,
    extra_descriptors: list[dict] | None = None,
) -> dict:
    from deepmd.train.session.input import (
        normalize,
    )
    from tests.cases.training.config import (
        minimal_input,
    )

    model = expert_model_config(descriptor_moe, fitting_moe, vacuum_ref=True)
    model["type"] = "standard"
    children = [model["descriptor"], *(extra_descriptors or [])]
    model["descriptor"] = {"type": "hybrid", "list": children}
    params = normalize(minimal_input(model))["model"]
    params["type"] = "standard"
    return params
