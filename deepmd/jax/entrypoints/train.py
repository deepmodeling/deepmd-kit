# SPDX-License-Identifier: LGPL-3.0-or-later
"""DeePMD training entrypoint script.

Can handle local training.
"""

import logging
import time
from typing import (
    Any,
)

from deepmd.data.config import (
    DataConfig,
)
from deepmd.data.lmdb.system import (
    LmdbDataSystem,
)
from deepmd.data.system import (
    get_data,
)
from deepmd.dpmodel.train import (
    AbstractTrainEntrypoint,
    TrainEntrypointOptions,
    TrainingTaskConfig,
    make_task_maps,
    print_data_summaries,
)
from deepmd.dpmodel.train.entrypoint import (
    update_neighbor_stat,
)
from deepmd.jax.env import (
    jax,
    jax_export,
)
from deepmd.jax.model.base_model import (
    BaseModel,
)
from deepmd.jax.train.trainer import (
    DPTrainer,
    validate_jax_config,
)
from deepmd.jax.utils.serialization import (
    read_checkpoint_shared_links,
    resolve_checkpoint_path,
    serialize_from_file,
)
from deepmd.loggers.summary import SummaryPrinter as BaseSummaryPrinter
from deepmd.utils import random as dp_random

__all__ = ["train"]

log = logging.getLogger(__name__)


def _pretrained_model_config(script: dict[str, Any]) -> dict[str, Any]:
    """Extract model options from a saved script for a fresh training run.

    The step and rankings belong to the old run. Hessian output is selected
    by each target task's loss during trainer construction.
    """
    config = {
        key: value
        for key, value in script.items()
        if key not in {"current_step", "hessian_mode"}
        and not key.startswith("full_validation_")
    }
    if "model_dict" in config:
        config["model_dict"] = {
            key: _pretrained_model_config(value)
            for key, value in config["model_dict"].items()
        }
    return config


def _build_data_system(
    params: DataConfig,
    rcut: float,
    type_map: list[str] | None,
    seed: int | None = None,
    batch_multiple: int = 1,
) -> Any:
    """Build grouped NumPy readers with the common recursive data configuration."""

    def make_lmdb(
        path: str, batch_size: int | str, auto_prob: str | None
    ) -> LmdbDataSystem:
        if type_map is None:
            raise ValueError("LMDB training requires a model type_map.")
        return LmdbDataSystem(
            path,
            type_map=type_map,
            batch_size=batch_size,
            auto_prob_style=auto_prob,
            seed=seed,
            rank=jax.process_index(),
            world_size=jax.process_count(),
            batch_multiple=batch_multiple,
        )

    return get_data(params, rcut, type_map, None, lmdb_factory=make_lmdb, seed=seed)


class SummaryPrinter(BaseSummaryPrinter):
    """Summary printer for JAX."""

    def is_built_with_cuda(self) -> bool:
        """Check if the backend is built with CUDA."""
        return jax_export.default_export_platform() == "cuda"

    def is_built_with_rocm(self) -> bool:
        """Check if the backend is built with ROCm."""
        return jax_export.default_export_platform() == "rocm"

    def get_compute_device(self) -> str:
        """Get Compute device."""
        return jax.default_backend()

    def get_ngpus(self) -> int:
        """Get the number of GPUs."""
        return jax.device_count()

    def get_backend_info(self) -> dict:
        """Get backend information."""
        return {
            "Backend": "JAX",
            "JAX ver": jax.__version__,
        }

    def get_device_name(self) -> str:
        """Get the name of the device."""
        devices = jax.devices()
        if devices:
            return devices[0].device_kind
        else:
            return "Unknown"


class JAXTrainEntrypoint(AbstractTrainEntrypoint):
    """JAX implementation of the common training entrypoint pipeline."""

    backend = "jax"

    def __init__(self) -> None:
        self.init_data: dict[str, Any] | None = None
        self.finetune_data: dict[str, Any] | None = None
        self.finetune_links: dict[str, Any] | None = None
        self.shared_links: dict[str, Any] | None = None

    def preprocess_config(
        self,
        config: dict[str, Any],
        options: TrainEntrypointOptions,
    ) -> dict[str, Any]:
        """Apply JAX fine-tuning and pretrained-script preprocessing."""
        validate_jax_config(config)
        self.init_data = None
        self.finetune_data = None
        self.finetune_links = None
        self.shared_links = None
        if options.finetune is not None:
            from deepmd.dpmodel.train.finetune import (
                get_finetune_rules_from_model_params,
            )

            self.finetune_data = serialize_from_file(options.finetune, training=False)
            config["model"], self.finetune_links = get_finetune_rules_from_model_params(
                self.finetune_data["model_def_script"],
                config["model"],
                model_branch=options.model_branch,
                change_model_params=options.use_pretrain_script,
            )
        elif options.init_model is not None and options.use_pretrain_script:
            path = resolve_checkpoint_path(options.init_model)
            self.init_data = serialize_from_file(str(path), training=False)
            config["model"] = _pretrained_model_config(
                self.init_data["model_def_script"]
            )
            if self.is_multi_task(config):
                self.shared_links = (
                    read_checkpoint_shared_links(path)
                    if path.suffix == ".jax"
                    else self.init_data.get("shared_links")
                )
        if self.is_multi_task(config):
            if config["model"].get("shared_dict"):
                from deepmd.jax.utils.multi_task import (
                    preprocess_shared_params,
                )

                config["model"], links = preprocess_shared_params(config["model"])
                if self.shared_links is None:
                    self.shared_links = links
            if "RANDOM" in config["model"]["model_dict"]:
                raise ValueError("Model name can not be 'RANDOM' in multi-task mode!")
        return config

    def update_neighbor_stat(
        self,
        config: dict[str, Any],
        options: TrainEntrypointOptions,
        *,
        multi_task: bool,
    ) -> tuple[dict[str, Any], float | dict[str, float | None] | None]:
        """Update JAX descriptor selections from neighbor statistics."""
        return update_neighbor_stat(config, BaseModel.update_sel, multi_task=multi_task)

    def print_summary(self) -> None:
        """Print JAX backend summary."""
        SummaryPrinter()()

    def run_training(
        self,
        config: dict[str, Any],
        options: TrainEntrypointOptions,
        neighbor_stat: float | dict[str, float | None] | None,
    ) -> None:
        """Build JAX data/trainer objects and run training."""
        # make necessary checks
        assert "training" in config

        model = DPTrainer(
            config,
            init_model=self.init_data or options.init_model,
            restart=options.restart,
            finetune_model=self.finetune_data or options.finetune,
            finetune_links=self.finetune_links,
            shared_links=self.shared_links,
        )
        self.init_data = None
        self.finetune_data = None
        if neighbor_stat is not None and options.restart is None:
            model.set_min_nbor_dist(neighbor_stat)

        # init random seed of data systems
        seed = config["training"].get("seed", None)
        if seed is not None:
            seed += jax.process_index()
            seed = seed % (2**32)
        dp_random.seed(seed)

        def factory(
            task_config: TrainingTaskConfig,
        ) -> tuple[Any, Any | None, None]:
            task_model = model.models[task_config.key]
            type_map = task_model.get_type_map()
            ipt_type_map = type_map if len(type_map) > 0 else None
            train_data = _build_data_system(
                task_config.training_data_params,
                task_model.get_rcut(),
                ipt_type_map,
                seed,
                batch_multiple=model.distributed.device_count,
            )
            valid_data = None
            if task_config.validation_data_params is not None:
                valid_data = _build_data_system(
                    task_config.validation_data_params,
                    task_model.get_rcut(),
                    train_data.type_map,
                    seed,
                    batch_multiple=model.distributed.device_count,
                )
            for data in (train_data, valid_data):
                configure = getattr(data, "use_ragged_batches", None)
                if configure is not None:
                    configure(task_model.uses_full_neighbor_list())
            return train_data, valid_data, None

        train_data_map, valid_data_map, _ = make_task_maps(config, factory)
        print_data_summaries(train_data_map, valid_data_map)

        start_time = time.time()
        try:
            model.train(train_data_map, valid_data_map)
        finally:
            for data in (*train_data_map.values(), *valid_data_map.values()):
                close = getattr(data, "close", None)
                if close is not None:
                    close()
        end_time = time.time()
        log.info("finished training")
        log.info(f"wall time: {(end_time - start_time):.3f} s")


def train(*, INPUT: str, **kwargs: Any) -> None:
    """Run JAX training with the common command-line options."""
    JAXTrainEntrypoint().run(TrainEntrypointOptions.from_cli(INPUT=INPUT, **kwargs))
