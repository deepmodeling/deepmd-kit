# SPDX-License-Identifier: LGPL-3.0-or-later
import copy

import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    EnergyModel,
)
from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.execution.descriptors import (
    DescrptSeA,
)
from deepmd.execution.heads import (
    EnergyFittingNet,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)

from ..seed import (
    GLOBAL_SEED,
)


def _build_model_and_params(
    rcut: float = 4.0, seed: int = GLOBAL_SEED
) -> tuple[EnergyModel, dict]:
    """Build a small EnergyModel and the matching ``model_params`` dict.

    The ``seed`` parameter lets callers build distinguishable models when
    they need head-selection tests to produce different outputs per head.
    """
    type_map = ["foo", "bar"]
    sel = [8, 6]
    descriptor_args = {
        "type": "se_e2_a",
        "rcut": rcut,
        "rcut_smth": 0.5,
        "sel": sel,
        "neuron": [4, 8],
        "axis_neuron": 4,
        "type_one_side": True,
        "seed": seed,
    }
    fitting_args = {
        "type": "ener",
        "neuron": [8, 8],
        "resnet_dt": True,
        "seed": seed,
    }

    ds = DescrptSeA(
        rcut=rcut,
        rcut_smth=0.5,
        sel=sel,
        neuron=[4, 8],
        axis_neuron=4,
        type_one_side=True,
        seed=seed,
    )
    ft = EnergyFittingNet(
        len(type_map),
        ds.get_dim_out(),
        neuron=[8, 8],
        resnet_dt=True,
        mixed_types=ds.mixed_types(),
        seed=seed,
    )
    # Move to DEVICE so tests that build eager-reference tensors at
    # `device=DEVICE` and call `model.forward(...)` don't device-mismatch
    # on CUDA/MPS runners.
    model = EnergyModel(ds, ft, type_map=type_map).to(torch.float64).to(DEVICE).eval()

    model_params = {
        "type_map": type_map,
        "descriptor": descriptor_args,
        "fitting_net": fitting_args,
    }
    return model, model_params


def _build_graph_dpa1_model_and_params() -> tuple[EnergyModel, dict]:
    """Build a full-neighborhood DPA1 model with nonzero descriptor statistics."""
    model_params = {
        "type_map": ["H", "O"],
        "descriptor": {
            "type": "dpa1",
            "sel": 20,
            "rcut_smth": 0.5,
            "rcut": 4.0,
            "neuron": [3, 6],
            "axis_neuron": 2,
            "attn": 4,
            "attn_layer": 0,
            "smooth_type_embedding": True,
            "set_davg_zero": False,
            "type_one_side": True,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {
            "type": "ener",
            "neuron": [8, 8],
            "precision": "float64",
            "seed": 1,
        },
    }
    model = get_model(copy.deepcopy(model_params)).to(torch.float64).to(DEVICE).eval()
    with torch.no_grad():
        model.atomic_model.descriptor.se_atten.mean.fill_(0.01)
        model.atomic_model.descriptor.se_atten.stddev.fill_(0.1)
    return model, model_params


def _save_pt_checkpoint(
    model: torch.nn.Module,
    model_params: dict,
    path: str,
) -> None:
    """Save a training checkpoint with its model definition."""
    wrapper = ModelState(model, model_params=model_params)
    state = {"model": wrapper.state_dict()}
    torch.save(state, path)


def _compiled_layout(state: dict) -> dict:
    """Represent the original model under its historical checkpoint prefix."""
    compiled = {}
    for key, value in state.items():
        if key.startswith("model."):
            _, task, field = key.split(".", 2)
            key = f"model.{task}.original_model.{field}"
        compiled[key] = value
    return compiled


def _save_pt_checkpoint_compiled(
    model: EnergyModel,
    model_params: dict,
    path: str,
) -> None:
    """Build a checkpoint with wrapped weights and cached graph constants.

    Each head stores the real weights under ``original_model`` and the
    graph-specific constants under ``compiled_forward_lower._orig_mod``.
    """
    state = _compiled_layout(ModelState(model, model_params=model_params).state_dict())
    prefix = "model.Default.compiled_forward_lower._orig_mod."
    state[prefix + "_param_constant0"] = torch.zeros(1)
    state[prefix + "_tensor_constant0"] = torch.zeros(1)
    torch.save({"model": state}, path)


def _save_multitask_checkpoint(
    models: dict,
    model_params: dict,
    path: str,
    *,
    compiled: bool = False,
) -> None:
    """Save a multi-task `.pt` checkpoint, optionally with the compiled wrap."""
    state = ModelState(models, model_params=model_params).state_dict()
    if compiled:
        state = _compiled_layout(state)
        # Historical compiled wrappers stored graph constants and task-local
        # copies of the buffers owned by the original fitting network.
        for head in models:
            prefix = f"model.{head}."
            state[prefix + "compiled_forward_lower._orig_mod._param_constant0"] = (
                torch.zeros(1)
            )
            state[prefix + "_task_bias_atom_e"] = torch.zeros(1)
    torch.save({"model": state}, path)
