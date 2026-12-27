# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training entrypoint for the TensorFlow 2 eager backend."""

from __future__ import (
    annotations,
)

import logging
import time
from copy import (
    deepcopy,
)
from typing import (
    TYPE_CHECKING,
    Any,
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
from deepmd.loggers.summary import SummaryPrinter as BaseSummaryPrinter
from deepmd.tf2.env import (
    tf,
)
from deepmd.tf2.model.base_model import (
    BaseModel,
)
from deepmd.tf2.train.trainer import (
    DPTrainer,
    validate_tf2_config,
)
from deepmd.tf2.utils.checkpoint import (
    CheckpointSource,
)
from deepmd.utils import random as dp_random

if TYPE_CHECKING:
    from deepmd.data.stat_file import (
        StatFileSpec,
    )

__all__ = ["train", "update_sel"]

log = logging.getLogger(__name__)


class SummaryPrinter(BaseSummaryPrinter):
    """Summary printer for TensorFlow 2."""

    def is_built_with_cuda(self) -> bool:
        return bool(tf.test.is_built_with_cuda())

    def is_built_with_rocm(self) -> bool:
        return False

    def get_compute_device(self) -> str:
        return "gpu" if tf.config.list_physical_devices("GPU") else "cpu"

    def get_ngpus(self) -> int:
        return len(tf.config.list_physical_devices("GPU"))

    def get_backend_info(self) -> dict:
        return {
            "Backend": "TensorFlow2",
            "TensorFlow ver": tf.__version__,
            "Eager mode": str(tf.executing_eagerly()),
        }

    def get_device_name(self) -> str | None:
        devices = tf.config.list_physical_devices("GPU")
        return devices[0].name if devices else None


class TF2TrainEntrypoint(AbstractTrainEntrypoint):
    """TensorFlow 2 implementation of the common training entrypoint pipeline."""

    backend = "tf2"

    def __init__(self) -> None:
        self.finetune_links: dict[str, Any] | None = None
        self.shared_links: dict[str, Any] | None = None
        self.source: CheckpointSource | None = None

    def normalize_config(
        self, config: dict[str, Any], *, multi_task: bool
    ) -> dict[str, Any]:
        config = super().normalize_config(config, multi_task=multi_task)
        validate_tf2_config(
            config,
            restore=self.source is not None and self.finetune_links is None,
            finetune_links=self.finetune_links,
            shared_links=self.shared_links,
        )
        return config

    def preprocess_config(
        self,
        config: dict[str, Any],
        options: TrainEntrypointOptions,
    ) -> dict[str, Any]:
        """Apply TF2 fine-tuning and pretrained-script preprocessing."""
        self.finetune_links = None
        self.shared_links = None
        source_path = next(
            (
                path
                for path in (options.init_model, options.finetune, options.restart)
                if path is not None
            ),
            None,
        )
        self.source = (
            CheckpointSource.resolve(source_path) if source_path is not None else None
        )
        if self.source is not None and options.finetune is None:
            self.shared_links = self.source.metadata.get("shared_links")
            if options.use_pretrain_script:
                config["model"] = deepcopy(self.source.model_def_script)
                return config
        if self.is_multi_task(config):
            if "RANDOM" in config["model"]["model_dict"]:
                raise ValueError("Model name can not be 'RANDOM' in multi-task mode!")
            if config["model"].get("shared_dict"):
                from deepmd.tf2.utils.multi_task import (
                    preprocess_shared_params,
                )

                config["model"], self.shared_links = preprocess_shared_params(
                    config["model"], saved_links=self.shared_links
                )
        if self.source is None:
            return config
        if options.finetune is not None:
            from deepmd.tf2.utils.finetune import (
                get_finetune_rules,
            )

            config["model"], self.finetune_links = get_finetune_rules(
                self.source,
                config["model"],
                model_branch=options.model_branch,
                change_model_params=options.use_pretrain_script,
            )
        return config

    def update_neighbor_stat(
        self,
        config: dict[str, Any],
        options: TrainEntrypointOptions,
        *,
        multi_task: bool,
    ) -> tuple[dict[str, Any], float | dict[str, float | None] | None]:
        return update_sel(config, multi_task=multi_task)

    def print_summary(self) -> None:
        SummaryPrinter()()

    def run_training(
        self,
        config: dict[str, Any],
        options: TrainEntrypointOptions,
        neighbor_stat: Any,
    ) -> None:
        seed = config["training"].get("seed")
        dp_random.seed(None if seed is None else int(seed) % (2**32))

        def factory(
            task_config: TrainingTaskConfig,
        ) -> tuple[Any, Any | None, StatFileSpec]:
            type_map = list(task_config.model_params.get("type_map", []))
            ipt_type_map = type_map if type_map else None
            train_data = get_data(
                task_config.training_data_params,
                None,
                ipt_type_map,
                None,
            )
            valid_data = None
            if task_config.validation_data_params is not None:
                valid_data = get_data(
                    dict(task_config.validation_data_params),
                    None,
                    train_data.type_map,
                    None,
                )
            return train_data, valid_data, task_config.stat_file_spec

        train_data_map, valid_data_map, stat_file_spec_map = make_task_maps(
            config,
            factory,
        )
        print_data_summaries(train_data_map, valid_data_map)

        trainer = DPTrainer(
            config,
            train_data_map,
            stat_file_spec=stat_file_spec_map,
            validation_data=valid_data_map,
            init_model=self.source if options.init_model is not None else None,
            restart_model=self.source if options.restart is not None else None,
            finetune_model=self.source if options.finetune is not None else None,
            finetune_links=self.finetune_links,
            shared_links=self.shared_links,
            min_nbor_dist=neighbor_stat,
        )
        start_time = time.time()
        trainer.run()
        end_time = time.time()
        log.info("finished training")
        log.info("wall time: %.3f s", end_time - start_time)


def train(*, INPUT: str, **kwargs: Any) -> None:
    """Run DeePMD model training with TensorFlow 2 eager execution."""
    TF2TrainEntrypoint().run(TrainEntrypointOptions.from_cli(INPUT=INPUT, **kwargs))


def update_sel(
    jdata: dict[str, Any],
    *,
    multi_task: bool | None = None,
) -> tuple[dict[str, Any], float | dict[str, float | None] | None]:
    """Update descriptor selections from neighbor statistics when available."""
    return update_neighbor_stat(jdata, BaseModel.update_sel, multi_task=multi_task)
