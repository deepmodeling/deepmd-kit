# SPDX-License-Identifier: LGPL-3.0-or-later

from tests.cases.training.config import _make_config as training_config


def finetune_config(
    system: str, model_params: dict | None = None, numb_steps: int = 1
) -> dict:
    """Use one system for both finetuning and validation."""
    config = training_config(system, system, numb_steps=numb_steps, model=model_params)
    training = config["training"]
    training["training_data"]["batch_size"] = 2
    training["validation_data"]["batch_size"] = 2
    training["disp_freq"] = 1
    return config
