# SPDX-License-Identifier: LGPL-3.0-or-later
import json
import os
import shutil
import unittest
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np

from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.pd.entrypoints.main import (
    get_trainer,
)
from deepmd.pd.utils.dataloader import (
    DpLoaderSet,
)
from deepmd.pd.utils.finetune import (
    get_finetune_rules,
)
from deepmd.pd.utils.stat import (
    make_stat_input,
)
from deepmd.pd.utils.utils import (
    to_paddle_tensor,
)

from .model.test_permutation import (
    model_dpa1,
    model_dpa2,
)

energy_data_requirement = [
    DataRequirementItem(
        "energy",
        ndof=1,
        atomic=False,
        must=False,
        high_prec=True,
    ),
    DataRequirementItem(
        "force",
        ndof=3,
        atomic=True,
        must=False,
        high_prec=False,
    ),
    DataRequirementItem(
        "virial",
        ndof=9,
        atomic=False,
        must=False,
        high_prec=False,
    ),
    DataRequirementItem(
        "dos",
        ndof=250,
        atomic=False,
        must=False,
        high_prec=True,
    ),
    DataRequirementItem(
        "atom_ener",
        ndof=1,
        atomic=True,
        must=False,
        high_prec=False,
    ),
    DataRequirementItem(
        "atom_pref",
        ndof=1,
        atomic=True,
        must=False,
        high_prec=False,
        repeat=3,
    ),
]


class FinetuneTest:
    def test_finetune_change_type(self) -> None:
        # get data
        data = DpLoaderSet(
            self.data_file,
            batch_size=1,
            type_map=self.config["model"]["type_map"],
        )
        data.add_data_requirement(energy_data_requirement)
        sampled = make_stat_input(
            data.systems,
            data.dataloaders,
            nbatches=1,
        )
        data_type_map = self.config["model"]["type_map"]
        for [old_type_map, new_type_map] in [
            [["H", "X1", "X2", "O", "B"], ["O", "H", "B"]],
            [["O", "H", "B"], ["H", "X1", "X2", "O", "B"]],
        ]:
            old_type_map_index = np.array(
                [old_type_map.index(i) for i in data_type_map], dtype=np.int32
            )
            new_type_map_index = np.array(
                [new_type_map.index(i) for i in data_type_map], dtype=np.int32
            )

            # get pretrained model with old type map
            config_old_type_map = deepcopy(self.config)
            config_old_type_map["model"]["type_map"] = old_type_map
            trainer = get_trainer(config_old_type_map)
            trainer.run()
            finetune_model = (
                config_old_type_map["training"].get("save_ckpt", "model.ckpt") + ".pd"
            )

            # finetune load the same type_map
            config_old_type_map_finetune = deepcopy(self.config)
            config_old_type_map_finetune["model"]["type_map"] = old_type_map
            config_old_type_map_finetune["model"], finetune_links = get_finetune_rules(
                finetune_model,
                config_old_type_map_finetune["model"],
            )
            trainer_finetune_old = get_trainer(
                config_old_type_map_finetune,
                finetune_model=finetune_model,
                finetune_links=finetune_links,
            )

            # finetune load the slim type_map
            config_new_type_map_finetune = deepcopy(self.config)
            config_new_type_map_finetune["model"]["type_map"] = new_type_map
            config_new_type_map_finetune["model"], finetune_links = get_finetune_rules(
                finetune_model,
                config_new_type_map_finetune["model"],
            )
            trainer_finetune_new = get_trainer(
                config_new_type_map_finetune,
                finetune_model=finetune_model,
                finetune_links=finetune_links,
            )

            # test consistency
            ntest = 1
            prec = 1e-10
            model_old_result = trainer_finetune_old.model(
                sampled[0]["coord"][:ntest],
                to_paddle_tensor(old_type_map_index)[sampled[0]["atype"][:ntest]],
                box=sampled[0]["box"][:ntest],
            )
            model_new_result = trainer_finetune_new.model(
                sampled[0]["coord"][:ntest],
                to_paddle_tensor(new_type_map_index)[sampled[0]["atype"][:ntest]],
                box=sampled[0]["box"][:ntest],
            )
            test_keys = ["energy", "force", "virial"]
            for key in test_keys:
                np.testing.assert_allclose(
                    model_old_result[key].numpy(),
                    model_new_result[key].numpy(),
                    rtol=prec,
                    atol=prec,
                )

            self.tearDown()

    def tearDown(self) -> None:
        for f in os.listdir("."):
            if f.startswith("model") and f.endswith(".pd"):
                os.remove(f)
            if f in ["lcurve.out"]:
                os.remove(f)
            if f in ["stat_files"]:
                shutil.rmtree(f)


class TestEnergyModelDPA1(FinetuneTest, unittest.TestCase):
    def setUp(self) -> None:
        input_json = str(Path(__file__).parent / "water/se_atten.json")
        with open(input_json) as f:
            self.config = json.load(f)
        self.data_file = [str(Path(__file__).parent / "water/data/single")]
        self.config["training"]["training_data"]["systems"] = self.data_file
        self.config["training"]["validation_data"]["systems"] = self.data_file
        self.config["model"] = deepcopy(model_dpa1)
        self.config["training"]["numb_steps"] = 1
        self.config["training"]["save_freq"] = 1


class TestEnergyModelDPA2(FinetuneTest, unittest.TestCase):
    def setUp(self) -> None:
        input_json = str(Path(__file__).parent / "water/se_atten.json")
        with open(input_json) as f:
            self.config = json.load(f)
        self.data_file = [str(Path(__file__).parent / "water/data/single")]
        self.config["training"]["training_data"]["systems"] = self.data_file
        self.config["training"]["validation_data"]["systems"] = self.data_file
        self.config["model"] = deepcopy(model_dpa2)
        self.config["model"]["descriptor"]["repformer"]["nlayers"] = 2

        self.config["training"]["numb_steps"] = 1
        self.config["training"]["save_freq"] = 1


if __name__ == "__main__":
    unittest.main()
