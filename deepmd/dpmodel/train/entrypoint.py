# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training configuration and execution lifecycle."""

from __future__ import (
    annotations,
)

import json
import logging
from abc import (
    ABC,
    abstractmethod,
)
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.common import (
    j_loader,
)
from deepmd.config.compat import (
    update_deepmd_input,
)
from deepmd.config.presets import (
    expand_model_preset,
)
from deepmd.data.system import (
    get_neighbor_stat_data,
)

from .data import (
    iter_training_task_configs,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

log = logging.getLogger(__name__)


def update_neighbor_stat(
    config: dict[str, Any],
    update_sel: Callable[
        [Any, list[str] | None, dict[str, Any]], tuple[dict[str, Any], float | None]
    ],
    *,
    multi_task: bool | None = None,
) -> tuple[dict[str, Any], float | dict[str, float | None] | None]:
    """Update neighbor selections and retain each task's minimum distance."""
    log.info(
        "Calculate neighbor statistics... (add --skip-neighbor-stat to skip this step)"
    )
    if multi_task is None:
        multi_task = "model_dict" in config["model"]
    models = {}
    distances = {}
    for task in iter_training_task_configs(config):
        type_map = task.model_params.get("type_map")
        train_data = get_neighbor_stat_data(task.training_data_params, type_map)
        model, distance = update_sel(train_data, type_map, dict(task.model_params))
        if not multi_task:
            return {**config, "model": model}, distance
        models[task.key] = model
        distances[task.key] = distance
    model_config = {**config["model"], "model_dict": models}
    return {**config, "model": model_config}, distances


@dataclass
class TrainEntrypointOptions:
    """Options for the training command."""

    input_file: str
    output: str = "out.json"
    init_model: str | None = None
    restart: str | None = None
    finetune: str | None = None
    model_branch: str = ""
    use_pretrain_script: bool = False
    skip_neighbor_stat: bool = False


class AbstractTrainEntrypoint(ABC):
    """Prepare the training configuration and manage the runtime lifecycle."""

    def run(self, options: TrainEntrypointOptions) -> None:
        """Run the training entrypoint."""
        log.info("Configuration path: %s", options.input_file)
        self.validate_options(options)
        options = self.prepare_options(options)
        config = self.load_config(options.input_file)
        if "model" in config:
            # Version-0 inputs gain their model section only in update_input.
            config["model"] = expand_model_preset(config["model"])

        config = self.preprocess_config(config, options)
        multi_task = self.is_multi_task(config)
        config = self.update_input(config)
        config = self.normalize_config(config, multi_task=multi_task)

        neighbor_stat = None
        if not options.skip_neighbor_stat:
            config, neighbor_stat = self.update_neighbor_stat(
                config,
                options,
                multi_task=multi_task,
            )

        self.dump_config(config, options.output)
        self.print_summary()

        try:
            self.setup_run(options, config)
            self.run_training(config, options, neighbor_stat)
        finally:
            self.teardown_run(options, config)

    def prepare_options(
        self,
        options: TrainEntrypointOptions,
    ) -> TrainEntrypointOptions:
        """Normalize command options before reading or preprocessing config."""
        return options

    def load_config(self, input_file: str) -> dict[str, Any]:
        """Load the JSON/YAML training config."""
        return j_loader(input_file)

    def validate_options(self, options: TrainEntrypointOptions) -> None:
        """Reject unsupported or ineffective requests before any input is read."""
        sources = (options.init_model, options.restart, options.finetune)
        if sum(path is not None for path in sources) > 1:
            raise ValueError(
                "Choose only one of --init-model, --restart and --finetune."
            )
        if options.model_branch and options.finetune is None:
            raise ValueError("--task requires --finetune for training.")
        if (
            options.use_pretrain_script
            and options.init_model is None
            and options.finetune is None
        ):
            raise ValueError(
                "--use-pretrain-script requires --init-model or --finetune."
            )

    def preprocess_config(
        self,
        config: dict[str, Any],
        options: TrainEntrypointOptions,
    ) -> dict[str, Any]:
        """Resolve model and training options before input normalization."""
        return config

    def is_multi_task(self, config: dict[str, Any]) -> bool:
        """Return whether the config is in multi-task layout."""
        return "model_dict" in config.get("model", {})

    def update_input(self, config: dict[str, Any]) -> dict[str, Any]:
        """Apply DeePMD input-version compatibility conversion."""
        return update_deepmd_input(config, warning=True, dump="input_v2_compat.json")

    def normalize_config(
        self,
        config: dict[str, Any],
        *,
        multi_task: bool,
    ) -> dict[str, Any]:
        """Run DeePMD argcheck normalization."""
        from deepmd.utils.argcheck import (
            normalize,
        )

        return normalize(config, multi_task=multi_task)

    def update_neighbor_stat(
        self,
        config: dict[str, Any],
        options: TrainEntrypointOptions,
        *,
        multi_task: bool,
    ) -> tuple[dict[str, Any], Any]:
        """Update descriptor selections from neighbor statistics."""
        return config, None

    def dump_config(self, config: dict[str, Any], output: str) -> None:
        """Dump the normalized config used for training."""
        with open(output, "w") as fp:
            json.dump(config, fp, indent=4)

    def print_summary(self) -> None:
        """Print the training environment summary."""
        return None

    def setup_run(
        self,
        options: TrainEntrypointOptions,
        config: dict[str, Any],
    ) -> None:
        """Set up runtime state before trainer execution."""
        return None

    def teardown_run(
        self,
        options: TrainEntrypointOptions,
        config: dict[str, Any],
    ) -> None:
        """Tear down runtime state after trainer execution."""
        return None

    @abstractmethod
    def run_training(
        self,
        config: dict[str, Any],
        options: TrainEntrypointOptions,
        neighbor_stat: Any,
    ) -> None:
        """Construct the data sources and trainer, then run training."""
        raise NotImplementedError
