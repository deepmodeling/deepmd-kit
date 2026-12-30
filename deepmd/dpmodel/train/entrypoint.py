# SPDX-License-Identifier: LGPL-3.0-or-later
"""Backend-independent training entrypoint pipeline."""

from __future__ import (
    annotations,
)

import json
import logging
from abc import (
    ABC,
    abstractmethod,
)
from collections.abc import (
    Mapping,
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

from .amp import (
    AmpSchedule,
)
from .data import (
    iter_training_task_configs,
)
from .task_sampling import (
    validate_task_sampling_backend,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

log = logging.getLogger(__name__)


def validate_training_backend(
    training: Mapping[str, Any],
    backend: str,
    *,
    optimizer: Mapping[str, Any] | None = None,
) -> None:
    """Reject unsupported training options before setting up the runtime."""
    validate_task_sampling_backend(training, backend)
    AmpSchedule.parse(training.get("enable_amp"), backend=backend)
    if backend != "pd" and training.get("acc_freq", 1) != 1:
        raise NotImplementedError(
            f"The {backend} backend requires training.acc_freq=1."
        )
    if backend != "tf" and training.get("mixed_precision") is not None:
        raise NotImplementedError(
            f"The {backend} backend does not support training.mixed_precision."
        )
    if optimizer is not None or "opt_type" in training:
        from deepmd.config.arguments.optimization import (
            validate_optimizer_backend,
        )

        if optimizer is not None and not isinstance(optimizer, Mapping):
            raise ValueError(f"optimizer must be a mapping, got {optimizer!r}.")
        optimizer = optimizer or {}
        # Legacy training.opt_type takes precedence during input conversion.
        kind = training.get("opt_type", optimizer.get("type", "Adam"))
        validate_optimizer_backend(kind, backend)
        if (
            backend == "jax"
            and optimizer.get("flash_muon")
            and not optimizer.get("enable_gram", True)
        ):
            raise NotImplementedError(
                "JAX training does not support optimizer.flash_muon."
            )
        if backend == "tf2" and "adam_eps" in optimizer:
            raise NotImplementedError(
                "TF2 training does not support optimizer.adam_eps."
            )


def update_neighbor_stat(
    config: dict[str, Any],
    update_sel: Callable[
        [Any, list[str] | None, dict[str, Any]], tuple[dict[str, Any], float | None]
    ],
    *,
    multi_task: bool | None = None,
) -> tuple[dict[str, Any], float | dict[str, float | None] | None]:
    """Apply the backend's selection rule and retain each task's minimum distance."""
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
    """Common command options for backend train entrypoints."""

    input_file: str
    output: str = "out.json"
    init_model: str | None = None
    restart: str | None = None
    init_frz_model: str | None = None
    finetune: str | None = None
    model_branch: str = ""
    use_pretrain_script: bool = False
    skip_neighbor_stat: bool = False
    force_load: bool = False

    @classmethod
    def from_cli(cls, *, INPUT: str, **kwargs: Any) -> TrainEntrypointOptions:
        """Forward training arguments after removing dispatch and logging fields."""
        for name in ("backend", "command", "log_level", "log_path", "mpi_log"):
            kwargs.pop(name, None)
        return cls(input_file=INPUT, **kwargs)


class AbstractTrainEntrypoint(ABC):
    """Shared pipeline for backend train entrypoints.

    Backend subclasses keep ownership of backend-specific feature handling,
    neighbor-stat updates, distributed setup, data construction, and trainer
    construction.  This pipeline only coordinates the common command flow.
    """

    backend: str | None = None

    def run(self, options: TrainEntrypointOptions) -> None:
        """Run the training entrypoint."""
        log.info("Configuration path: %s", options.input_file)
        self.validate_options(options)
        options = self.prepare_options(options)
        config = self.load_config(options.input_file)
        if self.backend is not None:
            validate_training_backend(
                config.get("training", {}),
                self.backend,
                optimizer=config.get("optimizer"),
            )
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
        if options.init_frz_model is not None:
            raise NotImplementedError(
                f"{self.backend} training does not support --init-frz-model "
                "(init_frz_model)."
            )
        if options.force_load:
            raise NotImplementedError(
                f"{self.backend} training does not support --force-load."
            )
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
        """Apply backend-specific config preprocessing before argcheck."""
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

        return normalize(config, multi_task=multi_task, backend=self.backend)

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
        """Print backend summary information."""
        return None

    def setup_run(
        self,
        options: TrainEntrypointOptions,
        config: dict[str, Any],
    ) -> None:
        """Set up backend runtime state before trainer execution."""
        return None

    def teardown_run(
        self,
        options: TrainEntrypointOptions,
        config: dict[str, Any],
    ) -> None:
        """Tear down backend runtime state after trainer execution."""
        return None

    @abstractmethod
    def run_training(
        self,
        config: dict[str, Any],
        options: TrainEntrypointOptions,
        neighbor_stat: Any,
    ) -> None:
        """Build backend data/trainer objects and run training."""
        raise NotImplementedError
