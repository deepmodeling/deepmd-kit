# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
from pathlib import (
    Path,
)

import torch

from deepmd import (
    checkpoint,
)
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


def model_params(rcut: float = 4.0, seed: int = GLOBAL_SEED) -> dict:
    """Return a small SE-A network definition with a distinct seed per task."""
    return {
        "type_map": ["foo", "bar"],
        "descriptor": {
            "type": "se_e2_a",
            "rcut": rcut,
            "rcut_smth": 0.5,
            "sel": [8, 6],
            "neuron": [4, 8],
            "axis_neuron": 4,
            "type_one_side": True,
            "seed": seed,
        },
        "fitting_net": {
            "type": "ener",
            "neuron": [8, 8],
            "resnet_dt": True,
            "seed": seed,
        },
    }


def _build_model_and_params(
    rcut: float = 4.0, seed: int = GLOBAL_SEED
) -> tuple[EnergyModel, dict]:
    """Build an eager reference independently of the checkpoint loader's factory."""
    params = model_params(rcut, seed)
    descriptor = params["descriptor"].copy()
    fitting = params["fitting_net"].copy()
    del descriptor["type"], fitting["type"]
    ds = DescrptSeA(**descriptor)
    ft = EnergyFittingNet(
        len(params["type_map"]),
        ds.get_dim_out(),
        mixed_types=ds.mixed_types(),
        **fitting,
    )
    model = EnergyModel(ds, ft, type_map=params["type_map"])
    return model.to(torch.float64).to(DEVICE).eval(), params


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


def _compiled_layout(state: dict) -> dict:
    """Represent the original model under its historical checkpoint prefix."""
    compiled = {}
    for key, value in state.items():
        if key.startswith("model."):
            _, task, field = key.split(".", 2)
            key = f"model.{task}.original_model.{field}"
        compiled[key] = value
    return compiled


def _save_pt_checkpoint(
    model: torch.nn.Module | dict[str, torch.nn.Module],
    model_params: dict,
    path: str | Path,
    *,
    compiled: bool = False,
) -> None:
    """Save a model and its definition without the state needed for full restart."""
    wrapper = ModelState(model, model_params=model_params)
    if not compiled:
        checkpoint.write(path, wrapper)
        return

    # Compiler wrapper paths belong to unversioned pt_expt snapshots.
    state = wrapper.state_dict()
    state["_extra_state"].pop("model_version")
    state["_extra_state"].pop("references", None)
    state = _compiled_layout(state)
    for head in wrapper.model:
        prefix = f"model.{head}."
        graph = prefix + "compiled_forward_lower._orig_mod."
        state[graph + "_param_constant0"] = torch.zeros(1)
        if wrapper.multi_task:
            state[prefix + "_task_bias_atom_e"] = torch.zeros(1)
        else:
            state[graph + "_tensor_constant0"] = torch.zeros(1)
    torch.save({"model": state}, path)
