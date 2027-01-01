# SPDX-License-Identifier: LGPL-3.0-or-later
import os
import shutil
import tempfile
import unittest
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.tensors.device import (
    default_device,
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
from tests.cases.data.paths import (
    WATER_TRAIN,
)
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)
from tests.python.train.finetune.inputs import (
    finetune_config,
)


@pytest.fixture(autouse=True)
def _training_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def _network_parameters(model: torch.nn.Module) -> dict[str, str]:
    """Map each trainable network path to its checkpoint key across compositions."""
    return {
        name.replace(".atomic_model.models.0.", ".atomic_model."): name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and (".descriptor." in name or ".fitting_net." in name)
    }


def _check_transfer(
    model: torch.nn.Module,
    source: dict,
    source_names: dict[str, str],
    *,
    random_target: dict | None = None,
) -> None:
    """Compare complete named parameter sets independently of calibrated buffers."""
    names = _network_parameters(model)
    assert names.keys() == source_names.keys()
    assert any(".descriptor." in name for name in names)
    assert any(".fitting_net." in name for name in names)
    if random_target is not None:
        fresh = TaskModels(build(deepcopy(random_target))).to(default_device())
        assert _network_parameters(fresh) == names
    distinct = False
    for name, target_key in names.items():
        actual = model.get_parameter(target_key)
        expected = source[source_names[name]].to(actual.device)
        if random_target is not None and ".fitting_net." in name:
            expected_initial = fresh.get_parameter(target_key)
            distinct |= not torch.equal(expected, expected_initial)
            expected = expected_initial
        torch.testing.assert_close(actual, expected, msg=target_key)
    if random_target is not None:
        assert distinct, (
            "The freshly initialized head must differ from the trained source."
        )


def _subsample_data(src_dir: str, dst_dir: str, nframes: int = 2) -> None:
    """Copy a data system, keeping only the first *nframes* frames."""
    shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)
    set_dir = os.path.join(dst_dir, "set.000")
    for name in os.listdir(set_dir):
        if name.endswith(".npy"):
            arr = np.load(os.path.join(set_dir, name))
            np.save(os.path.join(set_dir, name), arr[:nframes])


class EnergyTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        data = cls.enterClassContext(tempfile.TemporaryDirectory())
        _subsample_data(WATER_TRAIN, data)
        cls.config = finetune_config(data, se_a_water_model())
        cls.config["model"]["descriptor"] = {
            "type": "dpa1",
            "sel": 18,
            "rcut_smth": 0.5,
            "rcut": 3.0,
            "neuron": [8, 16],
            "axis_neuron": 4,
            "attn": 4,
            "attn_layer": 2,
            "attn_dotr": True,
            "seed": 1,
        }


class CompositionTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data_dir = WATER_TRAIN

    def _transfer(
        self, original: dict, target: dict, branch: str | None = None
    ) -> Trainer:
        """Train one source and initialize a target with the requested composition."""
        initial = finetune_config(self.data_dir, original)
        initial["training"]["save_ckpt"] = "source/model.ckpt"
        trainer = Trainer(*resolve_training(initial))
        trainer.run()
        source = TrainingSource.load(finetune_model="source/model.ckpt.pt")
        inputs = finetune_config(self.data_dir, target)
        if branch == "RANDOM":
            # A force-only fit has no energy labels to remove a transferred offset.
            source.model_state["model.Default.atomic_model.out_bias"].fill_(7.0)
            inputs["loss"].update(start_pref_e=0.0, limit_pref_e=0.0)
        config, bindings = resolve_training(inputs, source, source_task=branch)
        tuned = Trainer(config, bindings)
        self.addCleanup(tuned.close)
        _check_transfer(
            tuned.wrapper,
            source.model_state,
            _network_parameters(trainer.wrapper),
            random_target=config["model"] if branch == "RANDOM" else None,
        )
        return tuned
