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
import paddle

from deepmd.config.compat import (
    update_deepmd_input,
)
from deepmd.pd.entrypoints.main import (
    get_trainer,
)
from deepmd.pd.utils.finetune import (
    get_finetune_rules,
)
from deepmd.pd.utils.multi_task import (
    preprocess_shared_params,
)
from deepmd.utils.argcheck import (
    normalize,
)

from .model.test_permutation import (
    model_dpa1,
    model_dpa2,
    model_dpa2tebd,
    model_se_e2_a,
)


def setUpModule() -> None:
    global multitask_template
    multitask_template_json = str(Path(__file__).parent / "water/multitask.json")
    with open(multitask_template_json) as f:
        multitask_template = json.load(f)

    global multitask_sharefit_template
    multitask_sharefit_template_json = str(
        Path(__file__).parent / "water/multitask_sharefit.json"
    )
    with open(multitask_sharefit_template_json) as f:
        multitask_sharefit_template = json.load(f)


class MultiTaskTrainTest:
    share_fitting = False

    def setUp(self) -> None:
        template = (
            multitask_sharefit_template if self.share_fitting else multitask_template
        )
        self.config = deepcopy(template)
        self.config["model"]["shared_dict"]["my_descriptor"] = deepcopy(
            self.model_params["descriptor"]
        )
        data_file = [str(Path(__file__).parent / "water/data/data_0")]
        os.makedirs(self.stat_files, exist_ok=True)
        training = self.config["training"]
        for name in ("model_1", "model_2"):
            data = training["data_dict"][name]
            data["training_data"]["systems"] = data_file
            data["validation_data"]["systems"] = data_file
            data["stat_file"] = f"{self.stat_files}/{name}"
        training["numb_steps"] = 1
        training["save_freq"] = 1
        self.origin_config = deepcopy(self.config)
        self.config["model"], self.shared_links = preprocess_shared_params(
            self.config["model"]
        )
        if self.share_fitting:
            self.config["learning_rate"]["start_lr"] = 1e-5

    def test_multitask_train(self) -> None:
        # test multitask training
        self.config = update_deepmd_input(self.config, warning=True)
        self.config = normalize(self.config, multi_task=True)
        trainer = get_trainer(deepcopy(self.config), shared_links=self.shared_links)
        trainer.run()
        # check model keys
        self.assertEqual(len(trainer.wrapper.model), 2)
        self.assertIn("model_1", trainer.wrapper.model)
        self.assertIn("model_2", trainer.wrapper.model)

        # check shared parameters
        multi_state_dict = trainer.wrapper.model.state_dict()
        for state_key in multi_state_dict:
            if "model_1" in state_key:
                self.assertIn(state_key.replace("model_1", "model_2"), multi_state_dict)
            if "model_2" in state_key:
                self.assertIn(state_key.replace("model_2", "model_1"), multi_state_dict)
            if ("model_1.atomic_model.descriptor" in state_key) or (
                self.share_fitting
                and "model_1.atomic_model.fitting_net" in state_key
                and "fitting_net.bias_atom_e" not in state_key
                and "fitting_net.case_embd" not in state_key
            ):
                np.testing.assert_allclose(
                    multi_state_dict[state_key].numpy(),
                    multi_state_dict[state_key.replace("model_1", "model_2")].numpy(),
                )

        # Model 1 resumes its own head, models 2 and 3 fine-tune from head 2,
        # and model 4 starts with a randomly initialized fitting network.
        models = self.origin_config["model"]["model_dict"]
        training = self.origin_config["training"]
        for name in ("model_3", "model_4"):
            for branches in (
                models,
                self.origin_config["loss_dict"],
                training["model_prob"],
                training["data_dict"],
            ):
                branches[name] = deepcopy(branches["model_2"])
            training["data_dict"][name]["stat_file"] = f"{self.stat_files}/{name}"
        for name in ("model_2", "model_3"):
            models[name]["finetune_head"] = "model_2"

        self.origin_config["model"], shared_links_finetune = preprocess_shared_params(
            self.origin_config["model"]
        )

        finetune_model = self.config["training"].get("save_ckpt", "model.ckpt") + ".pd"
        self.origin_config["model"], finetune_links = get_finetune_rules(
            finetune_model,
            self.origin_config["model"],
        )
        self.origin_config = update_deepmd_input(self.origin_config, warning=True)
        self.origin_config = normalize(self.origin_config, multi_task=True)
        trainer_finetune = get_trainer(
            deepcopy(self.origin_config),
            finetune_model=finetune_model,
            shared_links=shared_links_finetune,
            finetune_links=finetune_links,
        )

        # check parameters
        multi_state_dict_finetuned = trainer_finetune.wrapper.model.state_dict()
        for state_key in multi_state_dict_finetuned:
            if "model_1" in state_key:
                np.testing.assert_allclose(
                    multi_state_dict[state_key].numpy(),
                    multi_state_dict_finetuned[state_key].numpy(),
                )
            elif "model_2" in state_key and "out_bias" not in state_key:
                np.testing.assert_allclose(
                    multi_state_dict[state_key].numpy(),
                    multi_state_dict_finetuned[state_key].numpy(),
                )
            elif "model_3" in state_key and "out_bias" not in state_key:
                np.testing.assert_allclose(
                    multi_state_dict[state_key.replace("model_3", "model_2")].numpy(),
                    multi_state_dict_finetuned[state_key].numpy(),
                )
            elif (
                "model_4" in state_key
                and "fitting_net" not in state_key
                and "out_bias" not in state_key
            ):
                np.testing.assert_allclose(
                    multi_state_dict[state_key.replace("model_4", "model_2")].numpy(),
                    multi_state_dict_finetuned[state_key].numpy(),
                )

        # check running
        trainer_finetune.run()

    def tearDown(self) -> None:
        for f in os.listdir("."):
            if f.startswith("model") and f.endswith(".pd"):
                os.remove(f)
            if f in ["lcurve.out"]:
                os.remove(f)
            if f in [self.stat_files]:
                shutil.rmtree(f)


class TestMultiTaskSeA(MultiTaskTrainTest, unittest.TestCase):
    model_params = model_se_e2_a
    stat_files = "se_e2_a"

    def setUp(self) -> None:
        super().setUp()
        if not paddle.device.is_compiled_with_cuda():
            self.FLAGS_use_stride_kernel = paddle.get_flags("FLAGS_use_stride_kernel")[
                "FLAGS_use_stride_kernel"
            ]
            paddle.set_flags({"FLAGS_use_stride_kernel": False})

    def tearDown(self) -> None:
        if not paddle.device.is_compiled_with_cuda():
            paddle.set_flags({"FLAGS_use_stride_kernel": self.FLAGS_use_stride_kernel})
        super().tearDown()


class TestMultiTaskSeASharefit(TestMultiTaskSeA):
    share_fitting = True
    stat_files = "se_e2_a_share_fit"


class TestMultiTaskDPA1(MultiTaskTrainTest, unittest.TestCase):
    model_params = model_dpa1
    stat_files = "DPA1"


class TestMultiTaskDPA2(MultiTaskTrainTest, unittest.TestCase):
    model_params = model_dpa2
    stat_files = "DPA2"


class TestMultiTaskDPA2Tebd(MultiTaskTrainTest, unittest.TestCase):
    model_params = model_dpa2tebd
    stat_files = "DPA2Tebd"


if __name__ == "__main__":
    unittest.main()
