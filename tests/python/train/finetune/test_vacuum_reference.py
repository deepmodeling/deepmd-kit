# SPDX-License-Identifier: LGPL-3.0-or-later
"""The reference condition of a fine-tuned model comes from the target task."""

from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.prepare.finetune import (
    prepare_finetune_layout,
    transfer_finetune_weights,
)
from deepmd.train.prepare.inheritance import (
    get_finetune_rules,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.session.input import (
    normalize,
)
from tests.cases.model_inputs.dpa2 import (
    DPA2_CONFIG,
)

TYPE_MAP = ["O", "H"]


def model_config(preset: dict | None, default: tuple[int, int] | None = (0, 1)) -> dict:
    descriptor = {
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
        "add_chg_spin_ebd": True,
    }
    if default is not None:
        descriptor["default_chg_spin"] = list(default)
    model = {
        "type": "dpa4",
        "type_map": TYPE_MAP,
        "descriptor": descriptor,
        "fitting_net": {
            "type": "dpa4_ener",
            "neuron": [16],
            "precision": "float64",
            "seed": 1,
            "vacuum_ref": True,
        },
    }
    if preset is not None:
        model["preset_out_bias"] = preset
    return normalize(
        {
            "model": model,
            "learning_rate": {"start_lr": 1e-3},
            "loss": {},
            "training": {"training_data": {"systems": ["x"]}, "numb_steps": 1},
        }
    )["model"]


def test_finetune_vacuum_bias(tmp_path: Path) -> None:
    """Preserve the learned fitting offset independently of the target preset."""
    params = deepcopy(DPA2_CONFIG)
    params["descriptor"].update(precision="float64", seed=1)
    params["descriptor"]["repinit"]["tebd_input_mode"] = "strip"
    params["fitting_net"].update(precision="float64", vacuum_ref=True)
    params["preset_out_bias"] = {"energy": {"O": -3.0, "H": 0.5}}
    model = build(deepcopy(params)).to(default_device()).eval()
    fitting = model.atomic_model.fitting_net
    bias = fitting.bias_atom_e.new_tensor([[0.01], [-0.025]])
    fitting.bias_atom_e.copy_(bias)
    path = tmp_path / "pretrained.pt"
    torch.save({"model": TaskModels(model, params).state_dict()}, path)
    source = TrainingSource.load(finetune_model=path)

    for preset in ({"energy": {"O": 2.0, "H": -1.0}}, None):
        target = deepcopy(params)
        target["preset_out_bias"] = preset
        config, rules = get_finetune_rules(source, target)
        tuned = build(deepcopy(config)).to(default_device())
        rule = rules["Default"]
        prepare_finetune_layout(source, tuned, rule)
        transfer_finetune_weights(source, tuned, config, rule)
        fitting = tuned.atomic_model.fitting_net
        torch.testing.assert_close(fitting.bias_atom_e, bias, rtol=0, atol=0)
        assert fitting.vacuum_ref == (preset is not None)
        if preset is None:
            continue
        coord = torch.zeros((2, 1, 3), device=default_device(), dtype=torch.float64)
        atype = torch.arange(2, device=default_device()).reshape(2, 1)
        tuned.change_out_bias([{"atype": atype}])
        energy = forward_graph(tuned, coord, atype)["energy"].reshape(-1)
        expected = bias.flatten() + bias.new_tensor([2.0, -1.0])
        torch.testing.assert_close(energy, expected.to(energy), rtol=1e-12, atol=1e-12)


def test_finetune_reference_conditions(tmp_path: Path) -> None:
    """Resolve the reference from the target table, then task and source defaults."""
    preset = {"energy": {"O": -3.0, "H": 0.5}}
    params = model_config(preset)
    model = build(params).to(default_device())
    path = tmp_path / "pretrained.pt"
    torch.save({"model": TaskModels(model, params).state_dict()}, path)
    source = TrainingSource.load(finetune_model=str(path))
    explicit = {
        "energy": {
            "O": {"value": -3.0, "charge": 0, "multiplicity": 3},
            "H": {"value": 0.5, "charge": 0, "multiplicity": 2},
        }
    }
    for table, default, expected in (
        (explicit, (1, 2), [[0.0, 2.0], [0.0, 3.0]]),
        (preset, (1, 2), [[1.0, 2.0]] * 2),
        (preset, None, [[0.0, 1.0]] * 2),
        (None, (0, 1), None),
    ):
        target = model_config(table, default)
        target["type_map"] = ["H", "O"]
        config, rules = get_finetune_rules(source, target)
        tuned = build(config).to(default_device())
        transfer_finetune_weights(source, tuned, config, rules["Default"])
        atomic = tuned.atomic_model
        if expected is None:
            assert atomic.vacuum_charge_spin is None
            assert not atomic.fitting_net.vacuum_ref
        else:
            np.testing.assert_array_equal(atomic.vacuum_charge_spin.cpu(), expected)
            assert atomic.preset_out_bias["@charge_spin"] == expected
