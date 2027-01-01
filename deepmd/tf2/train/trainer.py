# SPDX-License-Identifier: LGPL-3.0-or-later
"""TensorFlow 2 eager training loop."""

from __future__ import (
    annotations,
)

import json
import logging
import time
from collections.abc import (
    Mapping,
)
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
    TypeAlias,
)

import numpy as np

from deepmd.config.loss import (
    validate_loss_backend,
)
from deepmd.config.multi_task import (
    get_case_embd_config,
)
from deepmd.data.config import (
    data_group_configs,
)
from deepmd.data.stat_file import (
    StatFileSpec,
    open_stat_file,
    stat_file_specs_by_task,
)
from deepmd.dpmodel.batch import (
    normalize_batch,
    split_batch,
)
from deepmd.dpmodel.loss import (
    EnergyLoss,
)
from deepmd.dpmodel.loss.factory import (
    build_losses,
)
from deepmd.dpmodel.model.base_model import (
    model_output_kind,
)
from deepmd.dpmodel.output_def import (
    translate_output,
)
from deepmd.dpmodel.sharing import (
    sanitize_shared_links,
)
from deepmd.dpmodel.stats.samples import (
    make_stat_sampler,
)
from deepmd.dpmodel.train import (
    DEFAULT_TASK_KEY,
    AbstractTrainer,
    RankContext,
    TrainerConfig,
    TrainingTask,
    TrainingTaskCollection,
    TrainStepResult,
    ValidationMetricAccumulator,
    change_model_out_bias_by_task,
    collect_training_data_progress,
    restore_training_data_progress,
)
from deepmd.dpmodel.train.data import (
    register_task_data,
    validation_batch_counts,
)
from deepmd.dpmodel.train.entrypoint import (
    validate_training_backend,
)
from deepmd.dpmodel.train.finetune import (
    finetune_sharing,
    warn_configuration_mismatch_during_finetune,
)
from deepmd.dpmodel.train.learning_rate import (
    make_learning_rate_schedule,
)
from deepmd.dpmodel.train.probability import (
    resolve_model_prob,
)
from deepmd.dpmodel.train.validation import (
    resolve_best_checkpoint_dir,
    validation_requested,
)
from deepmd.tf2.common import (
    to_tensorflow_array,
    to_tf_tensor,
    unwrap_value,
    wrap_value,
)
from deepmd.tf2.env import (
    tf,
)
from deepmd.tf2.model.make_model import (
    prepare_lower_inputs,
)
from deepmd.tf2.transform_output import (
    communicate_extended_output,
)
from deepmd.tf2.utils.checkpoint import (
    TF2_TRAINING_STATE_FILE,
    CheckpointSource,
    TaskModelContainer,
    build_models,
    set_min_nbor_dist,
    task_models,
)
from deepmd.tf2.utils.finetune import (
    transfer_model,
)
from deepmd.tf2.utils.multi_task import (
    apply_shared_links,
    shared_owners,
    validate_shared_levels,
)

if TYPE_CHECKING:
    from deepmd.data.system import (
        DeepmdDataSystem,
    )

log = logging.getLogger(__name__)

_TrainingInputs: TypeAlias = dict[str, Any] | tuple[Any, ...]


def validate_tf2_config(
    config: Mapping[str, Any],
    *,
    restore: bool = False,
    finetune_links: Mapping[str, Any] | None = None,
    shared_links: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    """Validate training options and resolve task case indices before data setup."""
    training = config.get("training", {})
    validate_training_backend(training, "tf2", optimizer=config.get("optimizer"))
    validating = config.get("validating") or {}
    for name in (
        "profiling",
        "enable_profiler",
        "enable_tf32",
        "enable_ema",
        "disp_avg",
        "zero_stage",
        "num_epoch_dict",
        "reset_data_progress",
    ):
        if training.get(name):
            raise NotImplementedError(f"TF2 training does not support training.{name}.")
    for name in (
        "mixed_precision",
        "numb_epoch",
        "ckpt_keep_ratio",
        "ema_ckpt_keep",
        "save_dir",
    ):
        if training.get(name) is not None:
            raise NotImplementedError(f"TF2 training does not support training.{name}.")
    if training.get("acc_freq", 1) != 1:
        raise NotImplementedError(
            "TF2 training does not support gradient accumulation."
        )
    if training.get("neighbor_graph_method", "auto") != "auto":
        raise NotImplementedError(
            "TF2 training does not support neighbor_graph_method."
        )
    if (config.get("nvnmd") or {}).get("enable"):
        raise NotImplementedError("TF2 training does not support NVNMD.")
    for name in ("ema_full_validation", "tf32_infer", "amp_infer", "compiled_infer"):
        if validating.get(name):
            raise NotImplementedError(
                f"TF2 training does not support validating.{name}."
            )
    optimizer = config.get("optimizer", {})
    optimizer_type = optimizer.get("type", "Adam")
    if optimizer_type not in ("Adam", "AdamW"):
        raise ValueError(f"Unsupported optimizer type for tf2: {optimizer_type}")
    if optimizer_type == "Adam" and optimizer.get("weight_decay", 0.0):
        raise RuntimeError(
            "TF2 Adam optimizer does not support weight_decay. "
            "Set optimizer/weight_decay to 0 or use AdamW."
        )
    if optimizer_type == "AdamW" and not hasattr(tf.keras.optimizers, "AdamW"):
        raise RuntimeError("This TensorFlow version does not provide AdamW.")
    for key, model in task_models(config["model"]).items():
        if model.get("modifier") is not None:
            raise NotImplementedError("TF2 training does not support model.modifier.")
        if model.get("enable_tf32"):
            raise NotImplementedError(
                "TF2 training does not support model.enable_tf32."
            )
        loss = (
            config["loss_dict"][key]
            if "loss_dict" in config
            else config.get("loss", {})
        )
        validate_loss_backend(loss, "tf2")
        if model.get("hessian_mode"):
            raise NotImplementedError(
                "TF2 training does not support Hessian or HVP loss."
            )
        data = training["data_dict"][key] if "data_dict" in training else training
        for group in data_group_configs(data.get("training_data", {})):
            if group.get("min_pair_dist", 0.0):
                raise NotImplementedError(
                    "TF2 training does not support training_data.min_pair_dist."
                )
    if not restore and "model_dict" in config["model"]:
        _, case_indices = get_case_embd_config(
            config["model"], finetune_links=finetune_links, shared_links=shared_links
        )
        return case_indices
    return {}


def _as_task_map(
    value: Any,
    *,
    multi_task: bool,
    model_keys: list[str],
) -> dict[str, Any]:
    if value is None:
        return dict.fromkeys(model_keys)
    if multi_task or (isinstance(value, Mapping) and DEFAULT_TASK_KEY in value):
        return {key: value[key] for key in model_keys}
    return {DEFAULT_TASK_KEY: value}


class Trainer(AbstractTrainer):
    """Training driver for TensorFlow 2 eager models."""

    def __init__(
        self,
        config: dict[str, Any],
        training_data: DeepmdDataSystem | Mapping[str, DeepmdDataSystem],
        stat_file_spec: StatFileSpec | Mapping[str, StatFileSpec] | None = None,
        validation_data: DeepmdDataSystem
        | Mapping[str, DeepmdDataSystem | None]
        | None = None,
        init_model: str | CheckpointSource | None = None,
        restart_model: str | CheckpointSource | None = None,
        finetune_model: str | CheckpointSource | None = None,
        finetune_links: dict[str, Any] | None = None,
        shared_links: dict[str, Any] | None = None,
        min_nbor_dist: float | Mapping[str, float | None] | None = None,
    ) -> None:
        if finetune_model is not None and (
            init_model is not None or restart_model is not None
        ):
            raise ValueError(
                "finetune_model cannot be combined with init_model or restart_model."
            )
        if init_model is not None and restart_model is not None:
            raise ValueError("init_model cannot be combined with restart_model.")

        if finetune_model is not None and finetune_links is None:
            raise ValueError("TF2 finetune_model requires finetune_links.")
        self.config = config
        self.init_model = init_model
        self.restart_model = restart_model
        self.finetune_model = finetune_model
        self.finetune_links = finetune_links
        self.shared_links = shared_links
        self.restart_training = restart_model is not None
        training_params = config["training"]
        model_params = config["model"]
        self.validating_params = config.get("validating", {}) or {}
        restore_from = restart_model if restart_model is not None else init_model
        case_indices = validate_tf2_config(
            config,
            restore=restore_from is not None,
            finetune_links=self.finetune_links,
            shared_links=self.shared_links,
        )
        source = (
            CheckpointSource.resolve(restore_from) if restore_from is not None else None
        )

        self.multi_task = "model_dict" in model_params
        self.model_def_script = deepcopy(model_params)
        self.full_validation_state: dict[str, Any] = {}
        self.model_params_by_task = task_models(self.model_def_script)
        self.model_keys = list(self.model_params_by_task)
        if source is not None and source.metadata:
            self._validate_restore_tasks(source)
            if self.shared_links is None:
                self.shared_links = source.metadata.get("shared_links")
            if min_nbor_dist is None:
                min_nbor_dist = source.metadata.get("min_nbor_dist")
        self.training_data_by_task = _as_task_map(
            training_data,
            multi_task=self.multi_task,
            model_keys=self.model_keys,
        )
        self.validation_data_by_task = _as_task_map(
            validation_data,
            multi_task=self.multi_task,
            model_keys=self.model_keys,
        )
        self.stat_file_specs = stat_file_specs_by_task(
            stat_file_spec,
            self.model_keys,
        )

        self.num_steps = int(training_params["numb_steps"])
        self.save_ckpt = str(training_params.get("save_ckpt", "model.ckpt"))
        self.max_ckpt_keep = int(training_params.get("max_ckpt_keep", 5))
        self.gradient_max_norm = float(training_params.get("gradient_max_norm", 0.0))
        self.tensorboard = bool(training_params.get("tensorboard", False))
        self.tensorboard_log_dir = str(
            training_params.get("tensorboard_log_dir", "log")
        )
        self.tensorboard_freq = int(training_params.get("tensorboard_freq", 1))
        self.enable_compile = bool(training_params.get("enable_compile", False))
        self.change_bias_after_training = bool(
            training_params.get("change_bias_after_training", False)
        )
        self.start_step = 0

        self.models = build_models(self.model_def_script)
        if source is None:
            validate_shared_levels(self.shared_links, self.models)
        # Case codes follow sorted task names. Checkpoints preserve insertion
        # order and supply the fitted model's own codes.
        for key, index in case_indices.items():
            self.models[key].set_case_embd(index)
        self.losses = build_losses(config, self.models, backend="tf2")
        self.loss = self.losses if self.multi_task else self.losses[DEFAULT_TASK_KEY]

        self.valid_numb_batch_by_task = validation_batch_counts(
            training_params, self.model_keys
        )
        filters = register_task_data(
            training_params,
            self.models,
            self.losses,
            self.training_data_by_task,
            self.validation_data_by_task,
        )

        self._sample_funcs = {}
        for model_key in self.model_keys:
            nbatch = int(
                self.model_params_by_task[model_key].get("data_stat_nbatch", 10)
            )
            train_data = self.training_data_by_task[model_key]

            self._sample_funcs[model_key] = make_stat_sampler(
                train_data, nbatch, filters[model_key]
            )

        if init_model is None and restart_model is None:
            for model_key in self.model_keys:
                finetune_has_new_type = (
                    self.finetune_model is not None
                    and self.finetune_links is not None
                    and model_key in self.finetune_links
                    and self.finetune_links[model_key].get_has_new_type()
                )
                if self.finetune_model is not None and not finetune_has_new_type:
                    continue
                log.info(
                    "data stating for task %s... (this step may take long time)",
                    model_key,
                )
                with open_stat_file(self.stat_file_specs[model_key]) as stat_file_path:
                    self.models[model_key].compute_or_load_stat(
                        self._sample_funcs[model_key],
                        stat_file_path=stat_file_path,
                    )

        if self.finetune_model is not None:
            self._apply_finetune()
        self._configure_model_compile()
        set_min_nbor_dist(self.models, min_nbor_dist)
        self.model = self.models if self.multi_task else self.models[DEFAULT_TASK_KEY]

        self.model_prob = (
            resolve_model_prob(
                self.model_keys,
                training_params.get("model_prob"),
                self.training_data_by_task,
            )
            if self.multi_task
            else None
        )
        self._apply_shared_links(
            resume=init_model is not None or restart_model is not None
        )

        self.lr_schedule = make_learning_rate_schedule(
            config["learning_rate"], self.num_steps
        )
        self.optimizer = self._build_optimizer(config.get("optimizer", {}))
        self.model_container = TaskModelContainer(self.models)
        self.step = tf.Variable(0, dtype=tf.int64, trainable=False, name="step")
        self.checkpoint = tf.train.Checkpoint(
            step=self.step,
            optimizer=self.optimizer,
            model=self.model_container,
        )
        self.checkpoint_manager = tf.train.CheckpointManager(
            self.checkpoint,
            directory=f"{self.save_ckpt}.tf2",
            max_to_keep=self.max_ckpt_keep if self.max_ckpt_keep > 0 else None,
            checkpoint_name=Path(self.save_ckpt).name,
        )

        self._build_optimizer_slots()
        if source is not None:
            checkpoint = (
                self.checkpoint
                if self.restart_training
                else tf.train.Checkpoint(model=self.model_container)
            )
            source.restore(checkpoint)
            self.start_step = int(self.step.numpy())
            log.info(
                "Restored TF2 checkpoint %s at step %d", source.prefix, self.start_step
            )
        else:
            self.model_container.track_statistics()
        self._attach_training_state(
            self.checkpoint, source if self.restart_training else None
        )
        self._compiled_train_steps: dict[str, Any] = {}
        self._compiled_prepare_steps: dict[str, Any] = {}
        self._compiled_eval_steps: dict[str, Any] = {}
        self.training_tasks = self._make_training_tasks()
        self.summary_writer: Any | None = None
        self.full_validator: Any | None = None
        super().__init__(
            TrainerConfig.from_training_params(
                training_params,
                num_steps=self.num_steps,
                start_step=self.start_step,
                restart_training=self.restart_training,
            ),
            rank_context=RankContext(rank=0, world_size=1),
        )
        self.full_validator = self._create_full_validator()

    def _validate_restore_tasks(self, source: CheckpointSource) -> None:
        """Prevent positional task keys from silently binding the wrong weights."""
        saved = task_models(source.model_def_script)
        if list(saved) != self.model_keys:
            raise ValueError(
                f"TF2 checkpoint tasks {list(saved)} do not match the requested "
                f"task order {self.model_keys}. Use fine-tuning to map branches."
            )
        if (
            self.shared_links is not None
            and "shared_links" in source.metadata
            and shared_owners(self.shared_links)
            != shared_owners(source.metadata["shared_links"])
        ):
            raise ValueError(
                "TF2 checkpoint parameter sharing differs from the requested "
                "task configuration. Use fine-tuning to change shared components."
            )
        for key, model in self.model_params_by_task.items():
            if saved[key].get("type_map") != model.get("type_map"):
                raise ValueError(
                    f"TF2 checkpoint type_map differs for task {key!r}. "
                    "Use fine-tuning to remap types."
                )

    def _configure_model_compile(self) -> None:
        """Apply training.enable_compile to TF2 models that support lower XLA."""
        if not self.enable_compile:
            return
        log.info("Enabling TF2 lower-forward XLA compilation.")
        for model_key, model in self.models.items():
            set_enable_compile = getattr(model, "set_enable_compile", None)
            if not callable(set_enable_compile):
                raise NotImplementedError(
                    f"TF2 model {model_key!r} does not support training.enable_compile."
                )
            set_enable_compile(True)

    def _create_full_validator(self) -> Any | None:
        if not validation_requested(self.validating_params, self.num_steps):
            return None
        self._raise_if_full_validation_unsupported()
        from deepmd.tf2.train.validation import (
            TF2FullValidator,
        )

        return TF2FullValidator(
            loss=self.loss,
            validating_params=self.validating_params,
            validation_data=self.validation_data_by_task[DEFAULT_TASK_KEY],
            model=self.models[DEFAULT_TASK_KEY],
            state_store=self.full_validation_state,
            num_steps=self.num_steps,
            rank=0,
            restart_training=self.restart_training,
            checkpoint_dir=resolve_best_checkpoint_dir(
                self.validating_params, self.save_ckpt
            ),
        )

    def _raise_if_full_validation_unsupported(self) -> None:
        if self.multi_task:
            raise ValueError(
                "validating.full_validation only supports single-task energy "
                "training; multi-task training is not supported."
            )
        if not isinstance(self.loss, EnergyLoss):
            raise ValueError(
                "validating.full_validation only supports single-task energy training."
            )
        if self.validation_data_by_task[DEFAULT_TASK_KEY] is None:
            raise ValueError(
                "validating.full_validation requires `training.validation_data` "
                "to be configured."
            )

    def _build_optimizer(self, optimizer_params: Mapping[str, Any]) -> Any:
        optimizer_type = optimizer_params.get("type", "Adam")
        kwargs = {
            "learning_rate": float(self.lr_schedule.value(self.start_step)),
            "beta_1": float(optimizer_params.get("adam_beta1", 0.9)),
            "beta_2": float(optimizer_params.get("adam_beta2", 0.999)),
        }
        if optimizer_type == "AdamW":
            return tf.keras.optimizers.AdamW(
                weight_decay=float(optimizer_params.get("weight_decay", 0.0)), **kwargs
            )
        return tf.keras.optimizers.Adam(**kwargs)

    def _build_optimizer_slots(self) -> None:
        variables = self.model_container.trainable_variables
        build = getattr(self.optimizer, "build", None)
        if callable(build):
            build(variables)

    def _attach_training_state(
        self, checkpoint: tf.train.Checkpoint, source: CheckpointSource | None = None
    ) -> None:
        """Restore optional fields after TensorFlow matches all required variables."""
        checkpoint.training_state = tf.Variable("", dtype=tf.string, trainable=False)
        checkpoint.full_validation = tf.Variable("", dtype=tf.string, trainable=False)
        checkpoint.data_progress = tf.Variable("", dtype=tf.string, trainable=False)
        if source is None:
            return
        self.full_validation_state = source.validation_history(
            checkpoint,
            required=validation_requested(self.validating_params, self.num_steps),
        )
        encoded = checkpoint.data_progress.numpy()
        if encoded:
            restore_training_data_progress(
                self.training_data_by_task, json.loads(encoded)
            )

    def _apply_finetune(self) -> None:
        if self.finetune_model is None or self.finetune_links is None:
            return
        from deepmd.tf2.utils.serialization import (
            serialize_from_file,
        )

        pretrained_data = serialize_from_file(self.finetune_model)
        pretrained_params = pretrained_data["model_def_script"]
        pretrained_models = task_models(pretrained_data["model"])
        for model_key in self.model_keys:
            finetune_rule = self.finetune_links[model_key]
            source_key = finetune_rule.get_model_branch()
            if source_key not in pretrained_models:
                raise ValueError(
                    f"Pretrained model branch {source_key!r} is not available."
                )
            self._warn_finetune_config_mismatch(
                model_key, source_key, pretrained_params
            )
            self.models[model_key] = transfer_model(
                self.models[model_key], pretrained_models[source_key], finetune_rule
            )
            if finetune_rule.get_resuming():
                log.info("Model branch %s will resume training.", model_key)
                continue
            bias_mode = (
                "change-by-statistic"
                if not finetune_rule.get_random_fitting()
                else "set-by-statistic"
            )
            self.models[model_key].change_out_bias(
                self._sample_funcs[model_key],
                bias_adjust_mode=bias_mode,
            )

    def _apply_shared_links(self, *, resume: bool) -> None:
        if self.shared_links is None:
            return
        model_key_prob_map = (
            {
                model_key: float(prob)
                for model_key, prob in zip(
                    self.model_keys,
                    self.model_prob,
                    strict=True,
                )
            }
            if self.model_prob is not None
            else dict.fromkeys(self.model_keys, 1.0)
        )
        apply_shared_links(
            self.models,
            finetune_sharing(self.models, self.finetune_links, self.shared_links),
            model_key_prob_map=model_key_prob_map,
            resume=resume,
        )

    def _warn_finetune_config_mismatch(
        self,
        model_key: str,
        source_key: str,
        pretrained_params: dict[str, Any],
    ) -> None:
        input_model_params = self.model_params_by_task[model_key]
        branch_pretrained_params = (
            pretrained_params["model_dict"][source_key]
            if "model_dict" in pretrained_params
            else pretrained_params
        )
        if (
            "descriptor" in input_model_params
            and "descriptor" in branch_pretrained_params
        ):
            warn_configuration_mismatch_during_finetune(
                input_model_params["descriptor"],
                branch_pretrained_params["descriptor"],
                source_key,
            )

    def _make_training_tasks(self) -> TrainingTaskCollection:
        return TrainingTaskCollection(
            [
                TrainingTask(
                    key=model_key,
                    training_data=self.training_data_by_task[model_key],
                    validation_data=self.validation_data_by_task[model_key],
                    valid_numb_batch=self.valid_numb_batch_by_task[model_key],
                )
                for model_key in self.model_keys
            ],
            probabilities=self.model_prob,
        )

    def run(self, tasks: TrainingTaskCollection | None = None) -> None:
        """Run TF2 training through the backend-independent trainer loop."""
        if tasks is None:
            tasks = self.training_tasks
        log.info("Start to train %d steps.", self.num_steps)
        wall_start = time.time()
        super().run(tasks)
        if self.change_bias_after_training:
            self._change_bias_after_training()
            if self.rank_context.is_chief:
                self.save_checkpoint(self.num_steps)
        log.info("Training finished. Total wall time: %.2fs", time.time() - wall_start)

    def on_train_begin(self, tasks: TrainingTaskCollection) -> None:
        del tasks
        if self.tensorboard and self.rank_context.is_chief:
            self.summary_writer = tf.summary.create_file_writer(
                self.tensorboard_log_dir
            )

    def on_train_end(self, tasks: TrainingTaskCollection) -> None:
        del tasks
        if self.summary_writer is not None:
            self.summary_writer.close()
            self.summary_writer = None

    def train_step(self, task: TrainingTask, step: int) -> TrainStepResult:
        """Run one TensorFlow optimizer step."""
        task_key = task.key
        cur_lr = self.learning_rate(step)
        input_dict, label_dict, natoms = self.get_data(is_train=True, task_key=task_key)
        do_virial = bool(label_dict.pop("_do_virial", True))
        inputs = (
            self._prepare_lower_batch(task_key, input_dict)
            if self._use_prepared_step(task_key)
            else input_dict
        )
        more_loss = self._compiled_train_step(
            task_key,
            inputs,
            label_dict,
            tf.constant(float(natoms), dtype=tf.float64),
            tf.constant(cur_lr, dtype=tf.float64),
            tf.constant(step + 1, dtype=tf.int64),
            do_virial,
        )
        self._write_tensorboard_step(
            task_key,
            display_step=step + 1,
            learning_rate=cur_lr,
            more_loss=more_loss,
        )
        return TrainStepResult(
            task_key=task_key,
            step=step,
            train_results={
                key: value for key, value in more_loss.items() if "l2_" not in key
            },
        )

    def _use_prepared_step(self, task_key: str) -> bool:
        if not bool(getattr(self, "enable_compile", False)):
            return False
        model = self.models[task_key]
        return callable(getattr(model, "call_common_lower", None)) or callable(
            getattr(model, "_call_common_lower_formatted", None)
        )

    def _prepare_lower_batch(
        self,
        task_key: str,
        input_dict: dict[str, Any],
    ) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any]:
        if task_key not in self._compiled_prepare_steps:
            self._compiled_prepare_steps[task_key] = (
                self._make_compiled_prepare_lower_batch(task_key)
            )
        prepared = self._compiled_prepare_steps[task_key](
            input_dict["coord"],
            input_dict["atype"],
            input_dict.get("box"),
            input_dict.get("fparam"),
            input_dict.get("aparam"),
            input_dict.get("charge_spin"),
        )
        return prepared[:-1]

    def _make_compiled_prepare_lower_batch(self, task_key: str) -> Any:
        model = self.models[task_key]

        @tf.function(reduce_retracing=True)
        def compiled_prepare_lower_batch(
            coord: Any,
            atype: Any,
            box: Any,
            fparam: Any,
            aparam: Any,
            charge_spin: Any,
        ) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any, bool]:
            # ``_input_type_cast`` returns a ``spin`` slot (native-spin graph
            # route); tf2 has no spin lower, so it is discarded.
            cc, bb, fp, ap, cs, _, _input_prec = model._input_type_cast(
                to_tensorflow_array(coord),
                box=to_tensorflow_array(box),
                fparam=to_tensorflow_array(fparam),
                aparam=to_tensorflow_array(aparam),
                charge_spin=to_tensorflow_array(charge_spin),
            )
            am = getattr(model, "atomic_model", None)
            return prepare_lower_inputs(
                rcut=model.get_rcut(),
                sel=model.get_sel(),
                mixed_types=model.mixed_types(),
                coord=cc,
                atype=to_tensorflow_array(atype),
                box=bb,
                fparam=fp,
                aparam=ap,
                charge_spin=cs,
                # Apply exclusions once while constructing the neighbor list.
                pair_excl=am.pair_excl if am is not None else None,
            )

        return compiled_prepare_lower_batch

    def _compiled_train_step(
        self,
        task_key: str,
        inputs: _TrainingInputs,
        label_dict: dict[str, Any],
        natoms: Any,
        cur_lr: Any,
        next_step: Any,
        do_virial: bool,
    ) -> dict[str, Any]:
        if task_key not in self._compiled_train_steps:
            self._compiled_train_steps[task_key] = self._make_compiled_train_step(
                task_key
            )
        return self._compiled_train_steps[task_key](
            inputs,
            label_dict,
            natoms,
            cur_lr,
            next_step,
            do_virial,
        )

    def _make_compiled_train_step(self, task_key: str) -> Any:
        variables = self.models[task_key].trainable_variables

        prepared = self._use_prepared_step(task_key)
        # XLA sees the prepared lower inputs. Dynamic neighbor construction
        # runs outside the compiled optimizer step.
        compile_step = (
            tf.function(reduce_retracing=True, jit_compile=True)
            if prepared
            else tf.function(reduce_retracing=True)
        )

        @compile_step
        def compiled_train_step(
            inputs: _TrainingInputs,
            label_dict: dict[str, Any],
            natoms: Any,
            cur_lr: Any,
            next_step: Any,
            do_virial: bool,
        ) -> dict[str, Any]:
            self._assign_learning_rate(cur_lr)
            with tf.GradientTape() as tape:
                if prepared:
                    model_pred = self._call_prepared_model(
                        task_key,
                        *inputs,
                        label_dict=label_dict,
                        do_virial=do_virial,
                        training=True,
                    )
                else:
                    model_pred = self._call_model(
                        task_key,
                        inputs,
                        label_dict=label_dict,
                        do_virial=do_virial,
                        training=True,
                    )
                loss, more_loss = self.losses[task_key](
                    learning_rate=cur_lr,
                    natoms=natoms,
                    model_dict=model_pred,
                    label_dict=label_dict,
                )
                loss_tensor = to_tf_tensor(loss)
            gradients = tape.gradient(loss_tensor, variables)
            gradients_and_variables = [
                (grad, var)
                for grad, var in zip(gradients, variables, strict=True)
                if grad is not None
            ]
            if self.gradient_max_norm > 0.0 and gradients_and_variables:
                grads, vars_ = zip(*gradients_and_variables, strict=True)
                grads, _ = tf.clip_by_global_norm(grads, self.gradient_max_norm)
                gradients_and_variables = list(zip(grads, vars_, strict=True))
            self.optimizer.apply_gradients(gradients_and_variables)
            self.step.assign(next_step)
            return unwrap_value(more_loss)

        return compiled_train_step

    def evaluate_validation(
        self,
        task: TrainingTask,
        step: int,
        step_result: TrainStepResult | None,
    ) -> dict[str, float] | None:
        if task.validation_data is None:
            return None
        metrics = ValidationMetricAccumulator(self.losses[task.key].metric_labels)
        for _ in range(task.valid_numb_batch):
            inputs, labels = split_batch(
                normalize_batch(task.validation_data.get_batch())
            )
            input_tf, label_tf, natoms = self._prepare_batch(task.key, inputs, labels)
            results = self._evaluate_batch(
                task.key,
                step,
                input_tf,
                label_tf,
                natoms,
                do_virial=label_tf.pop("_do_virial"),
            )
            metrics.add(results, inputs, labels=labels)
        return metrics.average()

    def _evaluate_batch(
        self,
        task_key: str,
        step: int,
        input_dict: dict[str, Any],
        label_dict: dict[str, Any],
        natoms: int,
        do_virial: bool = True,
    ) -> dict[str, float]:
        cur_lr = self.learning_rate(step)
        return self._compiled_eval_step(
            task_key,
            input_dict,
            label_dict,
            tf.constant(float(natoms), dtype=tf.float64),
            tf.constant(cur_lr, dtype=tf.float64),
            do_virial,
        )

    def _compiled_eval_step(
        self,
        task_key: str,
        input_dict: dict[str, Any],
        label_dict: dict[str, Any],
        natoms: Any,
        cur_lr: Any,
        do_virial: bool,
    ) -> dict[str, float]:
        if task_key not in self._compiled_eval_steps:
            self._compiled_eval_steps[task_key] = self._make_compiled_eval_step(
                task_key
            )
        more_loss = self._compiled_eval_steps[task_key](
            input_dict,
            label_dict,
            natoms,
            cur_lr,
            do_virial,
        )
        return self._more_loss_to_float(more_loss)

    def _make_compiled_eval_step(self, task_key: str) -> Any:
        @tf.function(reduce_retracing=True)
        def compiled_eval_step(
            input_dict: dict[str, Any],
            label_dict: dict[str, Any],
            natoms: Any,
            cur_lr: Any,
            do_virial: bool,
        ) -> dict[str, Any]:
            model_pred = self._call_model(
                task_key,
                input_dict,
                label_dict=label_dict,
                do_virial=do_virial,
                training=False,
            )
            _, more_loss = self.losses[task_key](
                learning_rate=cur_lr,
                natoms=natoms,
                model_dict=model_pred,
                label_dict=label_dict,
            )
            return unwrap_value(more_loss)

        return compiled_eval_step

    def learning_rate(self, step: int) -> float:
        return float(self.lr_schedule.value(step))

    def save_checkpoint(self, step: int) -> None:
        save_path = self._save_checkpoint(
            self.checkpoint_manager, step=step, history=self.full_validation_state
        )
        log.info("Saved TF2 checkpoint to %s", save_path)

    def run_full_validation(
        self,
        *,
        step: int,
        display_step: int,
        learning_rate: float,
    ) -> None:
        if self.full_validator is None:
            return None
        self.full_validator.run(
            step_id=display_step,
            display_step=display_step,
            lr=learning_rate,
            save_checkpoint=self._save_full_validation_checkpoint,
        )
        return None

    def _save_full_validation_checkpoint(
        self,
        save_path: Path,
        *,
        lr: float,
        step: int,
        validation_state: dict[str, Any],
    ) -> None:
        del lr
        history = {**self.full_validation_state, **validation_state}
        checkpoint = tf.train.Checkpoint(
            step=tf.Variable(0, dtype=tf.int64, trainable=False, name="step"),
            optimizer=self.optimizer,
            model=self.model_container,
        )
        self._attach_training_state(checkpoint)
        manager = tf.train.CheckpointManager(
            checkpoint,
            directory=str(save_path),
            max_to_keep=1,
            checkpoint_name=save_path.stem,
        )
        self._save_checkpoint(manager, step=step, history=history)

    def _save_checkpoint(
        self,
        manager: tf.train.CheckpointManager,
        *,
        step: int,
        history: dict[str, Any],
    ) -> str:
        """Store each prefix's reconstruction metadata alongside its weights."""
        state = {
            "backend": "TensorFlow2",
            "format_version": 1,
            "current_step": int(step),
            "model_def_script": self.model_def_script,
            "shared_links": sanitize_shared_links(self.shared_links),
            "multi_task": self.multi_task,
            "model_keys": self.model_keys,
            "min_nbor_dist": self._current_min_nbor_dist(),
            "full_validation": history,
        }
        encoded = json.dumps(state, indent=2)
        checkpoint = manager.checkpoint
        checkpoint.step.assign(step)
        checkpoint.training_state.assign(encoded)
        checkpoint.full_validation.assign(json.dumps(history))
        checkpoint.data_progress.assign(
            json.dumps(collect_training_data_progress(self.training_data_by_task))
        )
        prefix = manager.save(checkpoint_number=step)
        (Path(manager.directory) / TF2_TRAINING_STATE_FILE).write_text(encoded)
        return prefix

    def _current_min_nbor_dist(self) -> Any:
        values = {}
        for model_key in self.model_keys:
            value = self.models[model_key].get_min_nbor_dist()
            values[model_key] = None if value is None else float(value)
        if self.multi_task:
            return values
        return values[DEFAULT_TASK_KEY]

    def _write_tensorboard_step(
        self,
        task_key: str,
        *,
        display_step: int,
        learning_rate: float,
        more_loss: dict[str, Any],
    ) -> None:
        if (
            self.summary_writer is None
            or self.tensorboard_freq <= 0
            or display_step % self.tensorboard_freq != 0
        ):
            return
        prefix = f"train/{task_key}" if self.multi_task else "train"
        with self.summary_writer.as_default():
            tf.summary.scalar(
                "learning_rate",
                tf.convert_to_tensor(learning_rate, dtype=tf.float64),
                step=display_step,
            )
            for key, value in more_loss.items():
                if "l2_" in key:
                    continue
                tf.summary.scalar(
                    f"{prefix}/{key}", to_tf_tensor(value), step=display_step
                )
            self.summary_writer.flush()

    def _change_bias_after_training(self) -> None:
        change_model_out_bias_by_task(
            self.models,
            self._sample_funcs,
            self.model_keys,
            bias_adjust_mode="change-by-statistic",
        )

    def get_data(
        self,
        *,
        is_train: bool,
        task_key: str,
    ) -> tuple[dict[str, Any], dict[str, Any], int]:
        task_key = task_key if self.multi_task else DEFAULT_TASK_KEY
        data_sys = (
            self.training_data_by_task[task_key]
            if is_train
            else self.validation_data_by_task[task_key]
        )
        if data_sys is None:
            return {}, {}, 0
        inputs, labels = split_batch(normalize_batch(data_sys.get_batch()))
        return self._prepare_batch(task_key, inputs, labels)

    def _prepare_batch(
        self,
        task_key: str,
        input_dict: dict[str, Any],
        label_dict: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], int]:
        if "n_node" in input_dict:
            raise NotImplementedError("TF2 training does not support ragged batches.")
        natoms = int(input_dict["atype"].shape[1])
        label_dict["type"] = input_dict["atype"]
        do_virial = self._batch_needs_virial(task_key, label_dict)
        input_tf = {
            key: self._to_input_tensor(key, value) for key, value in input_dict.items()
        }
        label_tf = {
            key: self._to_label_array(key, value) for key, value in label_dict.items()
        }
        label_tf["_do_virial"] = do_virial
        return input_tf, label_tf, natoms

    def _call_model(
        self,
        task_key: str,
        input_dict: dict[str, Any],
        *,
        label_dict: dict[str, Any] | None = None,
        do_virial: bool = True,
        training: bool,
    ) -> dict[str, Any]:
        model = self.models[task_key]
        self._set_model_training_mode(model, training)
        call_common = getattr(model, "call_common", None)
        if callable(call_common):
            model_ret = call_common(
                input_dict["coord"],
                input_dict["atype"],
                box=input_dict.get("box"),
                fparam=input_dict.get("fparam"),
                aparam=input_dict.get("aparam"),
                charge_spin=input_dict.get("charge_spin"),
                do_atomic_virial=False,
                do_deriv_c=do_virial,
            )
            return self._translate_model_ret_to_loss_dict(
                task_key,
                model_ret,
                label_dict=label_dict,
                do_virial=do_virial,
            )
        return model.call(
            input_dict["coord"],
            input_dict["atype"],
            box=input_dict.get("box"),
            fparam=input_dict.get("fparam"),
            aparam=input_dict.get("aparam"),
            charge_spin=input_dict.get("charge_spin"),
        )

    def _call_prepared_model(
        self,
        task_key: str,
        extended_coord: Any,
        extended_atype: Any,
        nlist: Any,
        mapping: Any,
        fparam: Any,
        aparam: Any,
        charge_spin: Any,
        extended_coord_corr: Any,
        *,
        label_dict: dict[str, Any] | None = None,
        do_virial: bool = True,
        training: bool,
    ) -> dict[str, Any]:
        model = self.models[task_key]
        self._set_model_training_mode(model, training)
        call_lower_formatted = getattr(model, "_call_common_lower_formatted", None)
        if callable(call_lower_formatted):
            model_ret_lower = wrap_value(
                call_lower_formatted(
                    extended_coord,
                    extended_atype,
                    nlist,
                    mapping=mapping,
                    fparam=fparam,
                    aparam=aparam,
                    do_atomic_virial=False,
                    do_deriv_c=do_virial,
                    extended_coord_corr=extended_coord_corr,
                    charge_spin=charge_spin,
                )
            )
        else:
            model_ret_lower = model.call_common_lower(
                extended_coord,
                extended_atype,
                nlist,
                mapping=mapping,
                fparam=fparam,
                aparam=aparam,
                do_atomic_virial=False,
                do_deriv_c=do_virial,
                extended_coord_corr=extended_coord_corr,
                charge_spin=charge_spin,
                nlist_is_formatted=True,
            )
        model_ret = wrap_value(
            communicate_extended_output(
                unwrap_value(model_ret_lower),
                model.model_output_def(),
                to_tf_tensor(mapping),
                do_atomic_virial=False,
            )
        )
        return self._translate_model_ret_to_loss_dict(
            task_key,
            model_ret,
            label_dict=label_dict,
            do_virial=do_virial,
        )

    @staticmethod
    def _set_model_training_mode(model: Any, training: bool) -> None:
        """Set descriptor train/eval state before TensorFlow traces a graph.

        TF2 models are ``tf.Module`` objects rather than Keras layers, so there
        is no implicit ``training`` argument.  The compiled train and validation
        functions are traced separately; setting this Python flag at their call
        seam lets DPA4 include graph-safe random-gamma augmentation only in the
        training graph while keeping validation and exported inference stable.
        """
        atomic_model = getattr(model, "atomic_model", None)
        descriptor = getattr(atomic_model, "descriptor", None)
        setter = getattr(descriptor, "set_training_mode", None)
        if callable(setter):
            setter(training)

    def _translate_model_ret_to_loss_dict(
        self,
        task_key: str,
        model_ret: dict[str, Any],
        *,
        label_dict: dict[str, Any] | None = None,
        do_virial: bool = True,
    ) -> dict[str, Any]:
        model = self.models[task_key]
        prediction = translate_output(
            model.model_output_def(), model_ret, model_output_kind(model)
        )
        # A batch with no virial supervision omits the cell derivative. The
        # loss still consumes a tensor of the label shape before masking it.
        if not do_virial and label_dict is not None and "virial" in label_dict:
            prediction["virial"] = label_dict["virial"]
        return prediction

    def _batch_needs_virial(
        self,
        task_key: str,
        label_dict: dict[str, Any],
    ) -> bool:
        loss = self.losses[task_key]
        if not isinstance(loss, EnergyLoss) or not loss.has_v:
            return False
        return bool(np.asarray(label_dict.get("find_virial", False)).any())

    @staticmethod
    def _to_input_tensor(key: str, value: Any) -> Any:
        if value is None:
            return None
        if key == "atype":
            return tf.convert_to_tensor(value, dtype=tf.int32)
        if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.integer):
            return tf.convert_to_tensor(value, dtype=tf.int64)
        return tf.convert_to_tensor(value, dtype=tf.float64)

    @staticmethod
    def _to_label_array(key: str, value: Any) -> Any:
        if value is None:
            return None
        if key in {"type", "natoms"}:
            return to_tensorflow_array(tf.convert_to_tensor(value, dtype=tf.int32))
        if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.integer):
            return to_tensorflow_array(tf.convert_to_tensor(value, dtype=tf.int32))
        return to_tensorflow_array(tf.convert_to_tensor(value, dtype=tf.float64))

    def _assign_learning_rate(self, learning_rate: float) -> None:
        lr_attr = self.optimizer.learning_rate
        if hasattr(lr_attr, "assign"):
            lr_attr.assign(learning_rate)
        else:
            self.optimizer.learning_rate = learning_rate

    @staticmethod
    def _to_float(value: Any) -> float:
        tensor = to_tf_tensor(value)
        if tensor is not None:
            return float(tensor.numpy())
        return float(value)

    @classmethod
    def _more_loss_to_float(cls, more_loss: dict[str, Any]) -> dict[str, float]:
        return {
            key: cls._to_float(value)
            for key, value in more_loss.items()
            if "l2_" not in key
        }


DPTrainer = Trainer
