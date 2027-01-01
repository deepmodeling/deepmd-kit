#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Local training utilities for the JAX backend."""

import functools
import logging
import time
from collections.abc import (
    Callable,
    Mapping,
    Sequence,
)
from copy import (
    deepcopy,
)
from dataclasses import (
    replace,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )

import numpy as np
import orbax.checkpoint as ocp

from deepmd.config.multi_task import (
    get_case_embd_config,
)
from deepmd.data.fields import (
    DataRequirementItem,
    has_data_requirement,
)
from deepmd.data.progress import (
    DATA_PROGRESS_CHECKPOINT_KEY,
    collect_training_data_progress,
    prepare_training_data_schedule,
    restore_training_data_progress,
)
from deepmd.data.stat_file import (
    StatFileSpec,
    open_stat_file,
    stat_file_specs_by_task,
)
from deepmd.data.system import (
    DeepmdDataSystem,
)
from deepmd.dpmodel.batch import (
    split_batch,
)
from deepmd.dpmodel.loss import (
    EnergyLoss,
    EnergySpinLoss,
)
from deepmd.dpmodel.loss.factory import (
    build_losses,
)
from deepmd.dpmodel.loss.loss import (
    Loss,
)
from deepmd.dpmodel.model.transform_output import (
    communicate_extended_output,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.nlist import (
    build_neighbor_list,
    extend_coord_with_ghosts,
)
from deepmd.dpmodel.neighbor.region import (
    normalize_coord,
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
    build_checkpoint_stores,
    change_model_out_bias_by_task,
    resolve_step_schedule,
)
from deepmd.dpmodel.train.checkpoint import (
    checkpoint_files,
)
from deepmd.dpmodel.train.data import (
    register_task_data,
    validation_batch_counts,
)
from deepmd.dpmodel.train.ema import (
    get_ema_checkpoint_prefix,
)
from deepmd.dpmodel.train.entrypoint import (
    validate_training_backend,
)
from deepmd.dpmodel.train.finetune import (
    finetune_sharing,
    warn_configuration_mismatch_during_finetune,
)
from deepmd.dpmodel.train.inference import (
    infer_env_defaults,
    scoped_env_defaults,
)
from deepmd.dpmodel.train.learning_rate import (
    BaseLR,
    make_learning_rate_schedule,
)
from deepmd.dpmodel.train.trainer import (
    run_on_chief,
)
from deepmd.dpmodel.train.validation import (
    build_full_validators,
    resolve_best_checkpoint_dir,
)
from deepmd.jax.common import (
    as_pure,
    from_flat_state,
    iter_modules,
    replace_by_pure_dict,
    set_variable_value,
    to_flat_state,
    to_pure_dict,
)
from deepmd.jax.env import (
    OptState,
    jax,
    jnp,
    nnx,
)
from deepmd.jax.model.base_model import (
    BaseModel,
)
from deepmd.jax.model.model import (
    get_model,
)
from deepmd.jax.optimizer import (
    update_optimizer,
)
from deepmd.jax.train.distributed import (
    DistributedTraining,
)
from deepmd.jax.train.parameter_activity import (
    parameter_activity,
)
from deepmd.jax.utils.checkpoint_state import (
    pack_checkpoint_state,
    read_checkpoint_state,
    restore_checkpoint_state,
)
from deepmd.jax.utils.finetune import (
    merged_initialization_source,
)
from deepmd.jax.utils.graph_batch import (
    prepare_graph_batches,
)
from deepmd.jax.utils.multi_task import (
    preprocess_shared_params,
    share_jax_model_params,
)
from deepmd.jax.utils.precision import (
    MatmulPrecisionPolicy,
)
from deepmd.jax.utils.serialization import (
    _set_model_min_nbor_dist_from_data,
    read_training_metadata,
    resolve_checkpoint_path,
    restore_checkpoint_models,
    serialize_from_file,
)

log = logging.getLogger(__name__)


def validate_jax_config(config: Mapping[str, Any]) -> None:
    """Reject requests for training modes unavailable in the JAX runtime."""
    training = config.get("training", {})
    validate_training_backend(training, "jax", optimizer=config.get("optimizer"))
    if (config.get("nvnmd") or {}).get("enable"):
        raise NotImplementedError("JAX training does not support NVNMD.")
    if (config.get("validating") or {}).get("compiled_infer"):
        raise NotImplementedError(
            "JAX training does not support validating.compiled_infer."
        )
    model = config.get("model", {})
    for params in model.get("model_dict", {"Default": model}).values():
        if params.get("modifier") is not None:
            raise NotImplementedError("JAX training does not support model.modifier.")
    for key in ("profiling", "enable_profiler", "tensorboard", "enable_compile"):
        if training.get(key):
            raise NotImplementedError(f"JAX training does not support training.{key}.")
    if training.get("neighbor_graph_method", "auto") != "auto":
        raise NotImplementedError(
            "JAX training requires training.neighbor_graph_method='auto'."
        )


class PreparedBatch(NamedTuple):
    """Labels and fixed-shape model inputs consumed by a compiled training step."""

    labels: dict[str, Any]
    inputs: dict[str, Any]


class DPTrainer(AbstractTrainer):
    """Train JAX DeePMD models on local devices."""

    def __init__(
        self,
        jdata: dict,
        init_model: str | dict[str, Any] | None = None,
        restart: str | None = None,
        finetune_model: str | dict[str, Any] | None = None,
        finetune_links: dict[str, Any] | None = None,
        shared_links: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the trainer from input data and optional checkpoints."""
        sources = (init_model, restart, finetune_model)
        if sum(source is not None for source in sources) > 1:
            raise ValueError(
                "Choose only one of init_model, restart and finetune_model."
            )
        if finetune_model is not None and finetune_links is None:
            raise ValueError("JAX fine-tuning requires a source task for each model.")
        self.initializing = init_model is not None
        self.restart = resolve_checkpoint_path(restart) if restart is not None else None
        self._training_metadata: dict[str, Any] = {}
        self.finetune_model = finetune_model
        self.finetune_links = finetune_links
        self.shared_links = shared_links
        self.restart_training = restart is not None
        self.training_param = jdata["training"]
        validate_jax_config(jdata)
        self.optimizer_params = deepcopy(jdata.get("optimizer", {"type": "Adam"}))
        self._portable_training: dict[str, Any] | None = None
        self.validating_param = jdata.get("validating", {}) or {}
        self.num_steps = int(self.training_param.get("numb_steps") or 0)
        self.start_step = 0

        self.model_def_script = jdata["model"]
        self.enable_tf32 = bool(self.training_param.get("enable_tf32", False))
        self.multi_task = "model_dict" in self.model_def_script
        if (
            self.multi_task
            and self.shared_links is None
            and self.model_def_script.get("shared_dict")
        ):
            self.model_def_script, self.shared_links = preprocess_shared_params(
                self.model_def_script
            )
        self.model_keys = (
            list(self.model_def_script["model_dict"])
            if self.multi_task
            else [DEFAULT_TASK_KEY]
        )
        self.model_params_by_task = self._model_params_by_task(self.model_def_script)
        stat_file_specs = {}
        for model_key in self.model_keys:
            task_training = (
                self.training_param["data_dict"][model_key]
                if self.multi_task
                else self.training_param
            )
            stat_file_specs[model_key] = StatFileSpec(
                task_training.get("stat_file"),
                task_training.get("stat_file_mode", "update"),
            )
        self.stat_file_specs = stat_file_specs_by_task(
            stat_file_specs,
            self.model_keys,
        )

        with scoped_env_defaults(infer_env_defaults(self.validating_param)):
            if self.restart is not None:
                self._load_restart(self.restart)
            else:
                self.models = {
                    key: get_model(deepcopy(self.model_params_by_task[key]))
                    for key in self.model_keys
                }
                if init_model is not None:
                    source = (
                        init_model
                        if isinstance(init_model, dict)
                        else serialize_from_file(init_model, training=False)
                    )
                    self._check_layout(source["model_def_script"])
                    for key, model in self._deserialize_models(source).items():
                        self._copy_initial_model_state(self.models[key], model)
                elif self.multi_task:
                    _, case_indices = get_case_embd_config(
                        self.model_def_script,
                        finetune_links=self.finetune_links,
                        shared_links=self.shared_links,
                    )
                    for key, index in case_indices.items():
                        self.models[key].set_case_embd(index)
            self.matmul_precision = MatmulPrecisionPolicy(enable_tf32=self.enable_tf32)
        self.model = self.models if self.multi_task else self.models[DEFAULT_TASK_KEY]
        self.distributed = DistributedTraining(
            self.training_param, devices=self._training_devices()
        )

        learning_rate_param = jdata["learning_rate"]
        self.learning_rate_params = deepcopy(learning_rate_param)
        self.lr = self._get_lr_and_coef(learning_rate_param) if self.num_steps else None
        self.losses = build_losses(jdata, self.models, backend="jax")
        self.data_requirements_by_task = {
            model_key: list(self.losses[model_key].label_requirement)
            for model_key in self.model_keys
        }
        self.pair_filter_enabled_by_task: dict[str, bool] = {}
        self.training_data_by_task: dict[str, Any] = {}
        for model_key, requirements in self.data_requirements_by_task.items():
            loss = self.losses[model_key]
            if (
                self.models[model_key].uses_full_neighbor_list()
                and isinstance(loss, EnergyLoss)
                and not loss.supports_ragged_batches
            ):
                raise NotImplementedError(
                    f"JAX graph training for task {model_key!r} does not support "
                    "Hessian or generalized-force supervision."
                )
            # Hessians are expensive and are only exposed by models whose task
            # loss requests the corresponding label. Enable each multi-task
            # branch independently so unrelated branches keep normal outputs.
            if has_data_requirement(requirements, "hessian"):
                enable_hessian = getattr(self.models[model_key], "enable_hessian", None)
                if not callable(enable_hessian):
                    raise RuntimeError(
                        f"Model {type(self.models[model_key]).__name__} does not "
                        "support Hessian supervision."
                    )
                enable_hessian()
                self.model_params_by_task[model_key]["hessian_mode"] = True
        self.loss = self.losses if self.multi_task else self.losses[DEFAULT_TASK_KEY]

        self.valid_numb_batch_by_task = validation_batch_counts(
            self.training_param, self.model_keys
        )

        tr_data = self.training_param
        self.change_bias_after_training = bool(
            tr_data.get("change_bias_after_training", False)
        )
        self.enable_ema = bool(tr_data.get("enable_ema", False))
        self.ema_decay = float(tr_data.get("ema_decay", 0.999))
        self.ema_models: dict[str, BaseModel] = {}
        self.ema_validation_state: dict[str, Any] = {}
        self.ema_full_validator: Any | None = None
        self.numb_fparam = (
            {key: model.get_dim_fparam() for key, model in self.models.items()}
            if self.multi_task
            else self.models[DEFAULT_TASK_KEY].get_dim_fparam()
        )

        self.frz_model = None
        self.ckpt_meta = None
        self.model_type = None
        self.optimizer: nnx.Optimizer | None = None
        self._active_parameters: dict[str, Any] = {}
        self._train_step_impls: dict[str, Any] = {}
        self._validation_step_impls: dict[str, Any] = {}
        self._sample_funcs: dict[str, Any] = {}
        self.model_prob: np.ndarray | None = None
        self.full_validator: Any | None = None

        super().__init__(
            TrainerConfig.from_training_params(
                tr_data,
                num_steps=self.num_steps,
                start_step=self.start_step,
                restart_training=self.restart is not None,
            ),
            rank_context=RankContext(
                rank=int(jax.process_index()),
                world_size=int(jax.process_count()),
            ),
        )

    def _training_devices(self) -> list[jax.Device]:
        """Return the local devices of data-parallel training.

        Every device reads its own graph batch, so a model on a dense neighbor
        list trains on one device.
        """
        devices = jax.local_devices()
        if len(devices) > 1 and not all(
            model.uses_full_neighbor_list() for model in self.models.values()
        ):
            log.info(
                "A model on a dense neighbor list trains on one device: %s.",
                devices[0],
            )
            return devices[:1]
        return devices

    @staticmethod
    def _model_params_by_task(
        model_params: dict[str, Any],
    ) -> dict[str, dict[str, Any]]:
        if "model_dict" in model_params:
            return model_params["model_dict"]
        return {DEFAULT_TASK_KEY: model_params}

    @staticmethod
    def _deserialize_models(model_data: dict[str, Any]) -> dict[str, BaseModel]:
        script = model_data["model_def_script"]
        if "model_dict" not in script:
            model = BaseModel.deserialize(model_data["model"])
            _set_model_min_nbor_dist_from_data(model, model_data)
            return {DEFAULT_TASK_KEY: model}

        models = {}
        for key, params in script["model_dict"].items():
            model = BaseModel.deserialize(model_data["model"]["model_dict"][key])
            _set_model_min_nbor_dist_from_data(model, {"model_def_script": params})
            models[key] = model
        return models

    def _check_layout(self, script: dict[str, Any]) -> None:
        """Check task identities before applying a checkpoint."""
        if self.multi_task != ("model_dict" in script):
            raise ValueError(
                "JAX init/restart checkpoint task layout does not match input config."
            )
        if list(self._model_params_by_task(script)) != self.model_keys:
            raise ValueError(
                "JAX init/restart checkpoint task keys do not match input config."
            )

    def _load_restart(self, path: Path) -> None:
        """Restore native runtime variables or import a portable training record."""
        if path.suffix == ".jax":
            if (path / "training_state").is_dir():
                self._training_metadata = read_training_metadata(path)
            elif (path / "portable_training_state").is_dir():
                self._portable_training = read_checkpoint_state(
                    path / "portable_training_state"
                )
            else:
                raise ValueError(
                    f"Cannot restart from {path}: missing training state. "
                    "Use --init-model to initialize weights."
                )
            script, self.models = restore_checkpoint_models(path)
        else:
            data = serialize_from_file(str(path), training=True)
            if "training" not in data:
                raise ValueError(
                    f"Cannot restart from {path}: missing training state. "
                    "Use --init-model to initialize weights."
                )
            script = data["model_def_script"]
            self.models = self._deserialize_models(data)
            self._portable_training = data["training"]
        self._check_layout(script)
        for key, params in self.model_params_by_task.items():
            requested = params.get("type_map")
            saved = self.models[key].get_type_map()
            if requested is not None and requested != saved:
                raise ValueError(
                    f"Cannot restart {path} for task {key!r} with type_map "
                    f"{requested}. The checkpoint requires the ordered type_map {saved}."
                )
        self.model_def_script = script
        self.model_params_by_task = self._model_params_by_task(script)
        if self._portable_training is not None:
            metadata = self._portable_training
            self.start_step = int(metadata["step"])
            optimizer = metadata.get("optimizer", {}).get("config")
            if optimizer is None:
                log.warning(
                    "Portable checkpoint %s has no optimizer state. "
                    "Optimizer moments start at zero.",
                    path,
                )
        else:
            metadata = self._training_metadata
            self.start_step = int(script.get("current_step", 0))
            optimizer = metadata["optimizer"]
        self.shared_links = metadata.get("shared_links", self.shared_links)
        if optimizer is not None:
            self._adopt_checkpoint_optimizer(optimizer)

    def _adopt_checkpoint_optimizer(self, config: Mapping[str, Any]) -> None:
        """Continue a restart with the optimizer settings of its checkpoint.

        The saved moments belong to that optimizer, as a PyTorch restart
        restores its parameter groups with the state.
        """
        config = deepcopy(dict(config))
        if config != self.optimizer_params:
            log.warning(
                "The restart continues with the optimizer settings of the "
                "checkpoint, %s, instead of the input settings %s.",
                config,
                self.optimizer_params,
            )
        self.optimizer_params = config

    def _get_lr_and_coef(self, lr_param: dict[str, Any]) -> BaseLR:
        """Construct the schema-selected shared learning-rate schedule."""
        return make_learning_rate_schedule(lr_param, self.num_steps)

    def _create_full_validators(self, validation_data: Any) -> None:
        """Bind live and EMA evaluation graphs to their current model states."""
        from deepmd.jax.train.validation import (
            JAXFullValidator,
        )

        def make_validator(*, ema: bool, **options: Any) -> JAXFullValidator:
            models = self.ema_models if ema else self.models
            return JAXFullValidator(
                model=models[DEFAULT_TASK_KEY],
                validation_data=validation_data,
                loss=self.loss,
                num_steps=self.num_steps,
                rank=self.rank_context.rank,
                restart_training=self.restart_training,
                checkpoint_dir=resolve_best_checkpoint_dir(
                    self.validating_param, self.trainer_config.save_ckpt
                ),
                precision_policy=self.matmul_precision,
                **options,
            )

        self.full_validator, self.ema_full_validator = build_full_validators(
            validating_params=self.validating_param,
            num_steps=self.num_steps,
            state_store=self.model_def_script,
            ema_state_store=self.ema_validation_state if self.enable_ema else None,
            ensure_supported=lambda: self._raise_if_full_validation_unsupported(
                validation_data
            ),
            make_validator=make_validator,
        )

    def _raise_if_full_validation_unsupported(
        self,
        validation_data: DeepmdDataSystem | None,
    ) -> None:
        """Validate runtime full validation constraints."""
        if self.multi_task:
            raise ValueError(
                "validating.full_validation only supports single-task energy "
                "training; multi-task training is not supported."
            )

        if not isinstance(self.loss, (EnergyLoss, EnergySpinLoss)):
            raise ValueError(
                "validating.full_validation only supports single-task energy training."
            )

        if validation_data is None:
            raise ValueError(
                "validating.full_validation requires `training.validation_data` "
                "to be configured."
            )

    @property
    def data_requirements(self) -> list[DataRequirementItem]:
        """Labels required by the configured loss for single-task callers."""
        return self.data_requirements_by_task[DEFAULT_TASK_KEY]

    def set_min_nbor_dist(
        self,
        min_nbor_dist: float | Mapping[str, float | None] | None,
    ) -> None:
        """Attach neighbor-stat minimum distances to task models."""
        if min_nbor_dist is None:
            return
        if isinstance(min_nbor_dist, Mapping):
            for model_key, value in min_nbor_dist.items():
                if value is not None and model_key in self.models:
                    self.models[model_key].min_nbor_dist = value
            return
        self.models[DEFAULT_TASK_KEY].min_nbor_dist = min_nbor_dist

    def train(
        self,
        train_data: DeepmdDataSystem | Mapping[str, DeepmdDataSystem],
        valid_data: DeepmdDataSystem
        | Mapping[str, DeepmdDataSystem | None]
        | None = None,
    ) -> None:
        """Run the training loop with optional validation data."""
        train_data_by_task = self._normalize_data_map(train_data)
        valid_data_by_task = self._normalize_data_map(valid_data, optional=True)
        self._setup_training(train_data_by_task, valid_data_by_task)
        tasks = TrainingTaskCollection(
            [
                TrainingTask(
                    key=model_key,
                    training_data=train_data_by_task[model_key],
                    validation_data=valid_data_by_task[model_key],
                    valid_numb_batch=self.valid_numb_batch_by_task[model_key],
                    data_requirements=self.data_requirements_by_task[model_key],
                )
                for model_key in self.model_keys
            ],
            probabilities=self.model_prob,
        )
        self.run(tasks)

    def _normalize_data_map(
        self,
        data: Any,
        *,
        optional: bool = False,
    ) -> dict[str, Any]:
        if isinstance(data, Mapping):
            return {model_key: data.get(model_key) for model_key in self.model_keys}
        if optional and data is None:
            return dict.fromkeys(self.model_keys)
        return {DEFAULT_TASK_KEY: data}

    def _setup_training(
        self,
        train_data_by_task: Mapping[str, DeepmdDataSystem],
        valid_data_by_task: Mapping[str, DeepmdDataSystem | None],
    ) -> None:
        """Initialize statistics, fine-tuning, optimizers, and JIT functions."""
        self.training_data_by_task = dict(train_data_by_task)
        self.pair_filter_enabled_by_task = register_task_data(
            self.training_param,
            self.models,
            self.losses,
            train_data_by_task,
            valid_data_by_task,
            requirements=self.data_requirements_by_task,
        )

        data_progress = self._prepare_data_progress()
        schedule = resolve_step_schedule(
            self.training_param,
            multi_task=self.multi_task,
            model_keys=self.model_keys,
            training_data=train_data_by_task,
            epoch_length=lambda key: self.distributed.epoch_length(
                train_data_by_task[key]
            ),
            rank=self.rank_context.rank,
        )
        self.num_steps = schedule.num_steps
        self.model_prob = schedule.model_prob
        self.lr = self._get_lr_and_coef(self.learning_rate_params)
        self.trainer_config = replace(self.trainer_config, num_steps=self.num_steps)
        self.checkpoint_store, self.ema_checkpoint_store = build_checkpoint_stores(
            self.training_param,
            num_steps=self.num_steps,
            ema_prefix=get_ema_checkpoint_prefix(self.trainer_config.save_ckpt),
            rank=self.rank_context.rank,
            suffix=".jax",
            run_on_chief=self._run_on_chief,
        )

        for model_key in self.model_keys:
            self._sample_funcs[model_key] = make_stat_sampler(
                train_data_by_task[model_key],
                self.model_params_by_task[model_key].get("data_stat_nbatch", 10),
                filter_enabled=self.pair_filter_enabled_by_task[model_key],
                asarray=jnp.asarray,
            )

        synchronize_model_state = False
        merge_shared_statistics = False
        if not self.initializing and self.restart is None:
            for model_key in self.model_keys:
                finetune_has_new_type = (
                    self.finetune_model is not None
                    and self.finetune_links is not None
                    and model_key in self.finetune_links
                    and self.finetune_links[model_key].get_has_new_type()
                )
                if self.finetune_model is None or finetune_has_new_type:
                    self._run_on_chief(
                        lambda _model_key=model_key: self._initialize_stat(_model_key),
                        operation=f"statistics initialization for task {model_key!r}",
                    )
                    synchronize_model_state = True
                    merge_shared_statistics = True

        if self.finetune_model is not None:
            self._run_on_chief(
                self._apply_finetune,
                operation="fine-tuning initialization",
            )
            self.finetune_model = None
            synchronize_model_state = True

        self._synchronize_initial_model_state(
            state_changed=synchronize_model_state,
            merge_shared_statistics=merge_shared_statistics,
        )

        from deepmd.jax.optimizer import (
            build_optimizer,
        )

        tx = build_optimizer(
            self.models,
            self.optimizer_params,
            matrix_sharding=(
                self.distributed.data_sharding()
                if self.distributed.is_distributed
                else None
            ),
        )
        self.optimizer = nnx.Optimizer(self.models, tx, wrt=nnx.Param)
        self.optimizer.nonfinite_gradient_seen = OptState(jnp.asarray(False))
        self._active_parameters = _task_parameter_masks(self.models)
        for model_key in self.model_keys:
            (
                self._train_step_impls[model_key],
                self._validation_step_impls[model_key],
            ) = self._make_step_functions(self.losses[model_key], model_key)
        if self.enable_ema:
            self.ema_models = nnx.clone(self.models)
            for model in self.ema_models.values():
                model.eval()
        if self.restart is not None:
            self._restore_training_state(self.restart)
        self.distributed.place_state(
            self.models,
            self.optimizer,
            self.ema_models if self.enable_ema else None,
            active=self._active_parameters,
        )
        restore_training_data_progress(self.training_data_by_task, data_progress)
        self.model = self.models if self.multi_task else self.models[DEFAULT_TASK_KEY]
        self._create_full_validators(valid_data_by_task.get(DEFAULT_TASK_KEY))

    def _restore_training_state(self, path: Path) -> None:
        """Restore moments and EMA after parameter sharing fixes the state tree."""
        if self._portable_training is not None:
            from deepmd.jax.utils.checkpoint import (
                import_training_state,
            )

            self.ema_validation_state = import_training_state(
                self.models,
                self.optimizer,
                self._portable_training,
                ema_models=self.ema_models if self.enable_ema else None,
            )
            self._portable_training = None
            return

        def restore(item: str, node: Any, state: nnx.State) -> None:
            target = to_pure_dict(state)
            with ocp.Checkpointer(ocp.StandardCheckpointHandler()) as checkpointer:
                restored = checkpointer.restore(
                    path / item,
                    args=ocp.args.StandardRestore(pack_checkpoint_state(target)),
                )
            replace_by_pure_dict(state, restore_checkpoint_state(restored, target))
            nnx.update(node, state)

        restore("training_state", self.optimizer, nnx.state(self.optimizer, OptState))
        if not self.enable_ema:
            return
        if not (path / "ema_state").is_dir():
            log.warning(
                "Checkpoint %s has no EMA state. EMA starts from the restored model.",
                path,
            )
            return
        restore("ema_state", self.ema_models, nnx.state(self.ema_models))
        self.ema_validation_state = self._training_metadata["ema_validation_state"]

    def _prepare_data_progress(self) -> Mapping[str, Any] | None:
        """Bind initial sampling rules and defer the saved cursors and RNG."""
        progress = self._training_metadata.get(DATA_PROGRESS_CHECKPOINT_KEY)
        if progress is None:
            return None
        if self.training_param.get("reset_data_progress", False):
            log.warning(
                "training.reset_data_progress is true. Model, optimizer and step "
                "are restored, but training data order and selection RNG restart "
                "from their newly initialized state; batches may repeat."
            )
            return None
        prepare_training_data_schedule(self.training_data_by_task, progress)
        return progress

    def _apply_finetune(self) -> None:
        if self.finetune_model is None or self.finetune_links is None:
            return
        pretrained_data = (
            self.finetune_model
            if isinstance(self.finetune_model, dict)
            else serialize_from_file(self.finetune_model, training=False)
        )
        pretrained_params = pretrained_data["model_def_script"]
        pretrained_models = self._deserialize_models(pretrained_data)
        for model_key in self.model_keys:
            finetune_rule = self.finetune_links[model_key]
            source_key = finetune_rule.get_model_branch()
            if source_key not in pretrained_models:
                raise ValueError(
                    f"Pretrained model branch {source_key!r} is not available."
                )
            source_model = pretrained_models[source_key]
            if finetune_rule.get_finetune_tmap() != source_model.get_type_map():
                model_with_new_type_stat = (
                    self.models[model_key] if finetune_rule.get_has_new_type() else None
                )
                # Other tasks may consume the same source in another type order.
                source_model = nnx.clone(source_model)
                source_model.change_type_map(
                    finetune_rule.get_finetune_tmap(),
                    model_with_new_type_stat=model_with_new_type_stat,
                )
            self._warn_finetune_config_mismatch(
                model_key, source_key, pretrained_params
            )
            self.models[model_key] = self._copy_finetune_state(
                self.models[model_key],
                source_model,
                random_fitting=finetune_rule.get_random_fitting(),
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

    def _initialize_stat(self, model_key: str) -> None:
        """Initialize one model from its scoped statistics cache."""
        with open_stat_file(
            self.stat_file_specs[model_key],
        ) as stat_file_path:
            self.models[model_key].atomic_model.compute_or_load_stat(
                self._sample_funcs[model_key],
                stat_file_path=stat_file_path,
            )

    def _run_on_chief(
        self,
        action: Callable[[], None],
        *,
        operation: str,
    ) -> None:
        """Run an action on rank 0 and propagate failure status."""
        synchronize_failure: Callable[[bool], bool] | None = None
        if self.rank_context.world_size > 1:
            from jax.experimental import (
                multihost_utils,
            )

            def broadcast_failure(failed: bool) -> bool:
                return bool(
                    np.asarray(
                        multihost_utils.broadcast_one_to_all(
                            np.asarray(failed, dtype=np.bool_),
                            is_source=self.rank_context.is_chief,
                        )
                    ).item()
                )

            synchronize_failure = broadcast_failure

        run_on_chief(
            action,
            is_chief=self.rank_context.is_chief,
            synchronize_failure=synchronize_failure,
            operation=operation,
        )

    def _broadcast_model_states(self) -> None:
        """Broadcast complete model states from rank 0 to every JAX process."""
        if self.rank_context.world_size <= 1:
            return
        from jax.experimental import (
            multihost_utils,
        )

        for model_key in self.model_keys:
            _, state = nnx.split(self.models[model_key])
            state = multihost_utils.broadcast_one_to_all(
                to_pure_dict(state),
                is_source=self.rank_context.is_chief,
            )
            nnx.update(self.models[model_key], state)

    def _synchronize_initial_model_state(
        self,
        *,
        state_changed: bool,
        merge_shared_statistics: bool,
    ) -> None:
        """Merge, broadcast, and bind initial multi-task model state."""
        has_shared_parameters = self.multi_task and bool(self.shared_links)
        if has_shared_parameters and merge_shared_statistics:
            self._run_on_chief(
                lambda: self._share_model_params(resume=False),
                operation="shared statistics merge",
            )
            state_changed = True
        if state_changed:
            self._broadcast_model_states()
        if has_shared_parameters:
            self._share_model_params(resume=True)

    def _share_model_params(self, *, resume: bool = False) -> None:
        """Apply multi-task shared_dict links to JAX model branches."""
        if not self.multi_task or not self.shared_links:
            return
        data_stat_protect = np.array(
            [
                self.model_params_by_task[model_key].get("data_stat_protect", 1e-2)
                for model_key in self.model_keys
            ]
        )
        if not np.allclose(data_stat_protect, data_stat_protect[0]):
            raise ValueError(
                "Model key 'data_stat_protect' must be the same in each branch when multitask!"
            )
        if self.model_prob is None:
            model_prob = np.ones(len(self.model_keys), dtype=float) / len(
                self.model_keys
            )
        else:
            model_prob = self.model_prob
        share_jax_model_params(
            self.models,
            finetune_sharing(self.models, self.finetune_links, self.shared_links),
            model_key_prob_map=dict(zip(self.model_keys, model_prob, strict=True)),
            data_stat_protect=float(data_stat_protect[0]),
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

    @staticmethod
    def _copy_initial_model_state(
        target_model: BaseModel, source_model: BaseModel
    ) -> BaseModel:
        """Load matching model state while preserving target runtime configuration.

        Initialization resets the random stream and optimizer step. A plain
        checkpoint may initialize freshly constructed LoRA factors; every
        other mathematical state slot must exist with the expected shape.
        """
        source_model = merged_initialization_source(source_model)
        target = dict(to_flat_state(nnx.state(target_model)))
        source = dict(to_flat_state(nnx.state(source_model)))
        if target_model.get_type_map() != source_model.get_type_map():
            raise ValueError(
                "Init-model requires the same type_map; use fine-tuning to remap types."
            )
        adapter_fields = {
            "A_by_l",
            "B_by_l",
            "A_m0",
            "B_m0",
            "A_m",
            "B_m",
            "lora_scaling",
        }
        unexpected = source.keys() - target.keys()
        if unexpected:
            names = sorted(".".join(map(str, path)) for path in unexpected)
            raise ValueError(f"Init-model checkpoint has unexpected state: {names}.")
        for path, variable in target.items():
            if path[-1] == "rotation_key":
                continue
            name = ".".join(map(str, path))
            if path not in source:
                if adapter_fields.intersection(path):
                    continue
                raise ValueError(f"Init-model checkpoint is missing state {name!r}.")
            value = as_pure(source[path])
            expected = as_pure(variable)
            if value.shape != expected.shape:
                raise ValueError(
                    f"Init-model state {name!r} expects shape {expected.shape}, "
                    f"got {value.shape}; use fine-tuning for architecture changes."
                )
            target[path] = variable.replace(
                value=jnp.asarray(value, dtype=expected.dtype)
            )
        nnx.update(target_model, from_flat_state(target))
        target_model.min_nbor_dist = source_model.get_min_nbor_dist()
        return target_model

    @staticmethod
    def _copy_finetune_state(
        target_model: BaseModel,
        source_model: BaseModel,
        *,
        random_fitting: bool,
    ) -> BaseModel:
        source_model = merged_initialization_source(source_model)
        graphdef, target_state = nnx.split(target_model)
        _, source_state = nnx.split(source_model)
        copied = _copy_matching_state_tree(
            to_pure_dict(target_state),
            to_pure_dict(source_state),
            random_fitting=random_fitting,
        )
        replace_by_pure_dict(target_state, copied)
        return nnx.merge(graphdef, target_state)

    def _make_step_functions(self, loss_obj: Loss, task_key: str) -> tuple[Any, Any]:
        ema_decay = self.ema_decay
        precision = self.matmul_precision
        gradient_max_norm = self.training_param.get("gradient_max_norm", 0.0)
        distributed = self.distributed

        def evaluate(
            model: BaseModel,
            lr: float,
            batch: PreparedBatch,
            *,
            training: bool,
        ) -> tuple[jnp.ndarray, dict[str, jnp.ndarray], jnp.ndarray | None]:
            with precision.applied(training=training):
                model_dict = _evaluate_inputs(model, batch.inputs)
            loss, metrics = distributed.evaluate_loss(
                loss_obj,
                learning_rate=lr,
                natoms=_batch_atom_capacity(batch.inputs),
                model_dict=model_dict,
                label_dict=batch.labels,
            )
            mask = (
                None
                if training
                else ValidationMetricAccumulator.magnetic_mask(metrics, model_dict)
            )
            return loss, metrics, mask

        def loss_fn(
            models: dict[str, BaseModel],
            lr: float,
            batch: PreparedBatch,
        ) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
            loss, metrics, _ = evaluate(models[task_key], lr, batch, training=True)
            return loss, metrics

        graph, _ = nnx.split(self.models[task_key])

        @jax.jit
        def validation_step(
            state: Any,
            lr: float,
            batch: PreparedBatch,
        ) -> tuple[dict[str, jnp.ndarray], jnp.ndarray | None]:
            # Reconstruct the evaluation graph from the current state without
            # changing the mode of shared modules or returning state mutations.
            model = nnx.merge(graph, state)
            model.eval()
            _, metrics, mask = evaluate(model, lr, batch, training=False)
            return metrics, mask

        @distributed.jit_step
        def train_step(
            models: dict[str, BaseModel],
            optimizer: nnx.Optimizer,
            lr: float,
            batch: PreparedBatch,
            active: Any,
            ema_models: dict[str, BaseModel] | None,
        ) -> dict[str, jnp.ndarray]:
            # One rotation realization is shared by every derivative and
            # reference-energy evaluation within the optimization step.
            for _, module in iter_modules(models[task_key]):
                advance_random_state = getattr(module, "advance_random_state", None)
                if advance_random_state is not None:
                    advance_random_state()
            (_, metrics), grads = nnx.value_and_grad(loss_fn, has_aux=True)(
                models, lr, batch
            )
            structural = parameter_activity(
                lambda current: loss_fn(current, lr, batch)[0], models
            )
            active = jax.tree.map(jnp.logical_and, active, structural)
            grads = distributed.constrain_gradients(grads)
            if gradient_max_norm > 0:
                total_norm = _global_gradient_norm(grads)
                set_variable_value(
                    optimizer.nonfinite_gradient_seen,
                    optimizer.nonfinite_gradient_seen[...] | ~jnp.isfinite(total_norm),
                )
                grads = _clip_gradients(grads, gradient_max_norm, total_norm=total_norm)
            update_optimizer(optimizer, models, grads, learning_rate=lr, active=active)
            if ema_models is not None:
                parameters = nnx.state(models, nnx.Param)
                shadow = nnx.state(ema_models, nnx.Param)
                shadow = jax.tree_util.tree_map(
                    lambda average, value: (
                        average + (1.0 - ema_decay) * (value - average)
                    ),
                    shadow,
                    parameters,
                )
                nnx.update(ema_models, shadow)
            return metrics

        return train_step, validation_step

    def get_training_batch(self, task: TrainingTask) -> tuple[dict[str, Any], ...]:
        """Fetch the next globally valid group of per-device batches."""
        return self.distributed.get_batch_group(
            task.training_data,
            filter_enabled=self.pair_filter_enabled_by_task[task.key],
            task_key=task.key,
        )

    def train_step(self, task: TrainingTask, step: int) -> TrainStepResult:
        """Run one JAX optimizer step."""
        task_key = task.key
        if self.optimizer is None or task_key not in self._train_step_impls:
            raise RuntimeError("JAX trainer has not been initialized.")
        batches = self.get_training_batch(task)
        prepared = self._prepare_batch(batches, task_key, observe_contacts=True)
        self.models[task_key].train()
        metrics = self._train_step_impls[task_key](
            self.models,
            self.optimizer,
            self.lr.value(step),
            prepared,
            self._active_parameters[task_key],
            self.ema_models if self.enable_ema else None,
        )
        return TrainStepResult(
            task_key=task_key,
            step=step,
            train_results=metrics,
            labels=batches[0] if self.metric_accumulator is not None else None,
        )

    def evaluate_validation(
        self,
        task: TrainingTask,
        step: int,
        step_result: TrainStepResult | None,
    ) -> dict[str, float] | None:
        """Evaluate validation loss terms for display."""
        if task.validation_data is None:
            return None
        metrics = ValidationMetricAccumulator(self.losses[task.key].metric_labels)
        for _ in range(task.valid_numb_batch):
            batches = self.distributed.get_batch_group(
                task.validation_data, task_key=task.key
            )
            prepared = self._prepare_batch(batches, task.key, bucket_subdivisions=1)
            values, mask = self._evaluate_prepared_batch(task.key, step, prepared)
            # The magnetic mask follows the compact graph. Select the frames
            # of logical device zero, whose metrics the loss reports.
            inputs = labels = batches[0]
            if mask is not None and "n_node" in prepared.inputs:
                inputs, labels = prepared.inputs, prepared.labels
                if "data_group" in labels:
                    chief = labels["data_group"] == 0
                    labels = {**labels, "frame_mask": labels["frame_mask"] & chief}
            metrics.add(values, inputs, labels=labels, atom_mask=mask)
        return metrics.average()

    def learning_rate(self, step: int) -> float:
        """Return the configured learning rate for a zero-based step."""
        return float(self.lr.value(step))

    def save_checkpoint(self, step: int) -> None:
        """Stage the live and EMA checkpoints before replacing a numbered step."""
        stores = [self.checkpoint_store]
        if self.enable_ema:
            stores.append(self.ema_checkpoint_store)
        with checkpoint_files(stores, step) as paths:
            self._write_checkpoint(paths[0], step=step)
            if self.enable_ema:
                self._write_checkpoint(paths[1], step=step, ema=True)
        log.info(
            "Trained model has been saved to: %s", self.checkpoint_store.path_for(step)
        )

    def run(self, tasks: TrainingTaskCollection) -> None:
        """Run JAX training through the backend-independent trainer loop."""
        log.info("Start to train %d steps.", self.num_steps)
        wall_start = time.time()
        super().run(tasks)
        if self.change_bias_after_training and self.num_steps > self.start_step:
            self._change_bias_after_training()
            if self.rank_context.is_chief:
                self.save_checkpoint(self.num_steps)
        log.info("Training finished. Total wall time: %.2fs", time.time() - wall_start)

    def _change_bias_after_training(self) -> None:
        if self.rank_context.is_chief:
            change_model_out_bias_by_task(
                self.models,
                self._sample_funcs,
                self.model_keys,
                bias_adjust_mode="change-by-statistic",
            )
        self._broadcast_model_states()

    def run_full_validation(
        self,
        *,
        step: int,
        display_step: int,
        learning_rate: float,
    ) -> None:
        """Run optional full validation for one step."""
        # A restartable live checkpoint captures both rankings for this step.
        for ema, validator in (
            (True, self.ema_full_validator),
            (False, self.full_validator),
        ):
            if validator is not None and validator.should_run(display_step):
                if ema:
                    self._synchronize_ema_buffers()
                validator.run(
                    step_id=display_step,
                    display_step=display_step,
                    lr=learning_rate,
                    save_checkpoint=functools.partial(
                        self._save_validation_checkpoint, ema=ema
                    ),
                )

    def _synchronize_ema_buffers(self) -> None:
        """Combine EMA parameters with the live model's current non-parameter state."""
        if self.ema_models:
            nnx.update(self.ema_models, nnx.state(self.models, nnx.Not(nnx.Param)))

    def _prepare_batch(
        self,
        batches: Sequence[dict[str, Any]],
        task_key: str,
        *,
        bucket_subdivisions: int = 8,
        observe_contacts: bool = False,
    ) -> PreparedBatch:
        """Convert original device batches into labels and fixed-shape inputs.

        Parameters
        ----------
        batches : sequence of dict
            One normalized NumPy batch per logical device.
        task_key : str
            Task whose model and data requirements apply.
        bucket_subdivisions : int
            Number of node/edge capacity buckets per power-of-two interval.
        observe_contacts : bool
            Record the contacts of the batch in the contact clamps of the
            model before it is evaluated, which a training batch does.

        Returns
        -------
        PreparedBatch
            Labels and model inputs placed on the training devices.
        """
        model = self.models[task_key]
        if model.uses_full_neighbor_list():
            labels, inputs = prepare_graph_batches(
                batches,
                rcut=model.get_rcut(),
                ntypes=model.get_ntypes(),
                data_requirements=self.data_requirements_by_task[task_key],
                pair_exclude_types=model.atomic_model.pair_exclude_types,
                bucket_subdivisions=bucket_subdivisions,
            )
            if observe_contacts:
                # The host graph holds every device batch, so the record
                # covers all of them before the step reads the edges.
                model.atomic_model.observe_contacts(
                    NeighborGraph(
                        n_node=inputs["n_node"],
                        edge_index=inputs["edge_index"],
                        edge_vec=inputs["edge_vec"],
                        edge_mask=inputs["edge_mask"],
                    ),
                    inputs["atype"],
                )
            return PreparedBatch(
                *self.distributed.prepare_batch(
                    labels,
                    inputs,
                    data_requirements=self.data_requirements_by_task[task_key],
                )
            )
        if len(batches) != 1:
            raise NotImplementedError(
                "Per-device JAX batches require a model with sparse graph training, such as DPA4."
            )
        model_inputs, labels = split_batch(batches[0])
        if model_inputs.get("n_node") is not None:
            raise NotImplementedError(
                "JAX dense neighbor-list training requires rectangular batches."
            )
        nframes = model_inputs["atype"].shape[0]
        for key, value in labels.items():
            if key.startswith("find_"):
                labels[key] = np.broadcast_to(value, (nframes,))
        jax_data = jax.tree.map(jnp.asarray, model_inputs)
        extended_coord, extended_atype, nlist, mapping, fp, ap = prepare_input(
            rcut=model.get_rcut(),
            sel=model.get_sel(),
            coord=jax_data["coord"],
            atype=jax_data["atype"],
            box=jax_data.get("box") if batches[0].get("find_box", True) else None,
            fparam=jax_data.get("fparam"),
            aparam=jax_data.get("aparam"),
            pair_excl=model.atomic_model.pair_excl,
        )
        inputs = {
            "extended_coord": extended_coord,
            "extended_atype": extended_atype,
            "nlist": nlist,
            "mapping": mapping,
            "fp": fp,
            "ap": ap,
            "spin": jax_data.get("spin"),
            "charge_spin": jax_data.get("charge_spin"),
        }
        return PreparedBatch(*self.distributed.prepare_batch(labels, inputs))

    def _evaluate_prepared_batch(
        self,
        task_key: str,
        step: int,
        prepared: PreparedBatch,
    ) -> tuple[dict[str, jnp.ndarray], jnp.ndarray | None]:
        if task_key not in self._validation_step_impls:
            raise RuntimeError("JAX trainer has not been initialized.")
        return self._validation_step_impls[task_key](
            nnx.state(self.models[task_key]), self.lr.value(step), prepared
        )

    def _save_validation_checkpoint(
        self,
        save_path: Path,
        *,
        lr: float,
        step: int,
        ema: bool,
        validation_state: dict[str, Any],
    ) -> None:
        """Save the selected trajectory with its candidate ranking."""
        self._write_checkpoint(
            save_path,
            step=step,
            ema=ema,
            merge_adapters=True,
            validation_state=validation_state,
        )

    def _write_checkpoint(
        self,
        ckpt_path: Path,
        *,
        step: int,
        ema: bool = False,
        merge_adapters: bool = False,
        validation_state: dict[str, Any] | None = None,
    ) -> None:
        """Write a JAX checkpoint directory to an explicit path."""
        if self.optimizer is not None and bool(
            self.optimizer.nonfinite_gradient_seen[...]
        ):
            nonfinite = [
                ".".join(map(str, path))
                for path, variable in to_flat_state(nnx.state(self.models, nnx.Param))
                if not np.isfinite(np.asarray(as_pure(variable))).all()
            ]
            detail = ", ".join(nonfinite) or "current parameters are finite"
            raise RuntimeError(
                "A non-finite gradient norm occurred during training; "
                f"checkpoint {ckpt_path} was not written. Parameter state: {detail}."
            )
        self._synchronize_ema_buffers()
        models = self.ema_models if ema else self.models
        merged = False
        if merge_adapters:
            from deepmd.jax.descriptor.lora import (
                has_lora,
                serialize_merged_model,
            )

            merged = has_lora(models)
            if merged:
                models = {
                    key: BaseModel.deserialize(serialize_merged_model(model))
                    for key, model in models.items()
                }
        if self.multi_task:
            state = {
                "models": {
                    model_key: to_pure_dict(nnx.split(model)[1])
                    for model_key, model in models.items()
                }
            }
        else:
            _, single_state = nnx.split(models[DEFAULT_TASK_KEY])
            state = to_pure_dict(single_state)
        model_def_script_cpy = deepcopy(self.model_def_script)
        if validation_state is not None:
            model_def_script_cpy.update(validation_state)
        model_def_script_cpy["current_step"] = step
        for key, model in self.models.items():
            minimum = model.get_min_nbor_dist()
            if minimum is not None:
                params = (
                    model_def_script_cpy["model_dict"][key]
                    if self.multi_task
                    else model_def_script_cpy
                )
                params["_min_nbor_dist"] = float(minimum)
        if merged:
            model_def_script_cpy.pop("lora", None)
            for params in model_def_script_cpy.get("model_dict", {}).values():
                params.pop("lora", None)
        checkpoint_items = {
            "state": ocp.args.StandardSave(pack_checkpoint_state(state)),
            "model_def_script": ocp.args.JsonSave(model_def_script_cpy),
        }
        if not ema and not merged:
            checkpoint_items["training_state"] = ocp.args.StandardSave(
                pack_checkpoint_state(to_pure_dict(nnx.state(self.optimizer, OptState)))
            )
            checkpoint_items["training_metadata"] = ocp.args.JsonSave(
                {
                    "optimizer": self.optimizer_params,
                    "shared_links": sanitize_shared_links(self.shared_links),
                    "lr": self.lr.value(max(step - 1, 0)),
                    "gradient_max_norm": self.training_param.get(
                        "gradient_max_norm", 0.0
                    ),
                    "ema_decay": self.ema_decay,
                    "ema_validation_state": self.ema_validation_state,
                    DATA_PROGRESS_CHECKPOINT_KEY: collect_training_data_progress(
                        self.training_data_by_task
                    ),
                }
            )
            if self.enable_ema:
                checkpoint_items["ema_state"] = ocp.args.StandardSave(
                    pack_checkpoint_state(to_pure_dict(nnx.state(self.ema_models)))
                )
        with ocp.Checkpointer(
            ocp.CompositeCheckpointHandler(*checkpoint_items)
        ) as checkpointer:
            checkpointer.save(
                ckpt_path.absolute(),
                ocp.args.Composite(**checkpoint_items),
            )


def _task_parameter_masks(models: Mapping[str, BaseModel]) -> dict[str, Any]:
    """Select each task's unique variables within the shared parameter tree."""
    parameters = {
        path: variable
        for path, variable in nnx.iter_graph(models)
        if isinstance(variable, nnx.Param)
    }
    state = to_flat_state(nnx.state(models, nnx.Param))
    masks = {}
    for key, model in models.items():
        identities = {
            id(variable)
            for _, variable in nnx.iter_graph(model)
            if isinstance(variable, nnx.Param)
        }
        masks[key] = from_flat_state(
            [
                (
                    path,
                    variable.replace(
                        value=jnp.asarray(id(parameters[path]) in identities)
                    ),
                )
                for path, variable in state
            ]
        )
    return masks


def _global_gradient_norm(grads: Any) -> jnp.ndarray:
    """Compute the global L2 norm without overflowing finite gradient squares."""
    leaves = [value for value in jax.tree.leaves(grads) if value.size]
    if not leaves:
        return jnp.asarray(0.0, dtype=jnp.float64)
    maximum = jnp.max(
        jnp.stack([jnp.max(jnp.abs(value)).astype(jnp.float64) for value in leaves])
    )
    scale = jnp.where(maximum > 0, maximum, jnp.ones_like(maximum))
    scaled = [value / scale.astype(value.dtype) for value in leaves]
    # Low-precision gradients accumulate their squared norm in float32, then
    # round the scalar back to their own dtype before the float64 global norm.
    normalized = []
    for value in scaled:
        norm = jnp.linalg.vector_norm(
            value.astype(jnp.promote_types(value.dtype, jnp.float32)).reshape(-1)
        ).astype(value.dtype)
        if value.dtype in (jnp.float16, jnp.bfloat16):
            # The intervening low-precision rounding is part of the reduction
            # contract; GPU cast folding must not replace it by a float32 norm.
            norm = jax.lax.optimization_barrier(norm)
        normalized.append(norm.astype(jnp.float64))
    normalized = jnp.stack(normalized)
    return scale * jnp.linalg.vector_norm(normalized)


def _clip_gradients(
    grads: Any, max_norm: float, *, total_norm: jnp.ndarray | None = None
) -> Any:
    """Apply PyTorch-compatible global-norm clipping to one gradient tree."""
    if total_norm is None:
        total_norm = _global_gradient_norm(grads)
    scale = jnp.minimum(1.0, max_norm / (total_norm + 1e-6))
    return jax.tree.map(lambda gradient: gradient * scale.astype(gradient.dtype), grads)


def _batch_atom_capacity(inputs: dict[str, Any]) -> int:
    """Return the static atom axis used by loss terms without a physical mask."""
    if "edge_index" in inputs:
        return inputs["atype"].shape[0]
    return inputs["nlist"].shape[1]


def _evaluate_inputs(
    model: BaseModel, inputs: dict[str, Any]
) -> dict[str, jnp.ndarray]:
    """Evaluate the model's dense or graph lower interface for training losses."""
    if "edge_index" not in inputs:
        return _evaluate_model_dict(model, **inputs)
    model_dict = model.call_common_lower_graph(**inputs)
    model_dict["n_node"] = inputs["n_node"]
    return _adapt_model_outputs(model, model_dict)


def _adapt_model_outputs(
    model: BaseModel, model_dict: dict[str, jnp.ndarray]
) -> dict[str, jnp.ndarray]:
    """Expose frame properties or energies and derivatives for shared losses."""
    var_name = model.get_var_name()
    if var_name is not None:
        model_dict[f"atom_{var_name}"] = model_dict[var_name]
        model_dict[var_name] = model_dict[f"{var_name}_redu"]
        model_dict["_out_std"] = model.atomic_model.out_std[0, 0]
        model_dict["_out_bias"] = model.atomic_model.out_bias[0, 0]
        return model_dict
    model_dict["atom_energy"] = model_dict["energy"]
    model_dict["energy"] = model_dict["energy_redu"]
    model_dict["force"] = model_dict["energy_derv_r"].squeeze(-2)
    model_dict["virial"] = model_dict["energy_derv_c_redu"].squeeze(-2)
    if model_dict.get("energy_derv_r_mag") is not None:
        model_dict["force_mag"] = model_dict["energy_derv_r_mag"].squeeze(-2)
    if model_dict.get("energy_derv_r_derv_r") is not None:
        model_dict["hessian"] = model_dict["energy_derv_r_derv_r"].squeeze(-3)
    return model_dict


def _evaluate_model_dict(
    model: BaseModel,
    extended_coord: jnp.ndarray,
    extended_atype: jnp.ndarray,
    nlist: jnp.ndarray,
    mapping: jnp.ndarray | None,
    fp: jnp.ndarray | None,
    ap: jnp.ndarray | None,
    *,
    spin: jnp.ndarray | None = None,
    charge_spin: jnp.ndarray | None = None,
) -> dict[str, jnp.ndarray]:
    model_kwargs = {}
    if spin is not None:
        local_spin = spin.reshape(nlist.shape[0], nlist.shape[1], 3)
        model_kwargs["spin"] = (
            jnp.take_along_axis(local_spin, mapping[..., None], axis=1)
            if mapping is not None
            else local_spin
        )
    if charge_spin is not None:
        model_kwargs["charge_spin"] = charge_spin
    model_dict_lower = model.call_common_lower(
        extended_coord,
        extended_atype,
        nlist,
        mapping,
        fp,
        ap,
        **model_kwargs,
    )
    model_dict = communicate_extended_output(
        model_dict_lower,
        model.model_output_def(),
        mapping,
        do_atomic_virial=False,
    )
    # Loss normalization counts physical atoms, excluding padded type -1 rows.
    model_dict["mask"] = model_dict["mask"].reshape(nlist.shape[:2])
    return _adapt_model_outputs(model, model_dict)


def _copy_matching_state_tree(
    target: Any,
    source: Any,
    *,
    random_fitting: bool,
    path: tuple[Any, ...] = (),
) -> Any:
    if isinstance(target, dict):
        if not isinstance(source, dict):
            return target
        return {
            key: _copy_matching_state_tree(
                value,
                source.get(key),
                random_fitting=random_fitting,
                path=(*path, key),
            )
            for key, value in target.items()
        }
    if source is None:
        return target
    if path and path[-1] == "rotation_key":
        return target
    if random_fitting and not any("descriptor" in str(part) for part in path):
        return target
    if _same_state_leaf(target, source):
        return source.astype(target.dtype) if source.dtype != target.dtype else source
    return target


def _same_state_leaf(target: Any, source: Any) -> bool:
    target_shape = getattr(target, "shape", None)
    source_shape = getattr(source, "shape", None)
    target_dtype = getattr(target, "dtype", None)
    source_dtype = getattr(source, "dtype", None)
    return (
        target_shape is not None
        and source_shape is not None
        and target_shape == source_shape
        and (
            target_dtype == source_dtype
            or (
                jnp.issubdtype(target_dtype, jnp.floating)
                and jnp.issubdtype(source_dtype, jnp.floating)
            )
        )
    )


def prepare_input(
    *,  # enforce keyword-only arguments
    rcut: float,
    sel: list[int],
    coord: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray | None = None,
    fparam: np.ndarray | None = None,
    aparam: np.ndarray | None = None,
    pair_excl: "PairExcludeMask | None" = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Build extended coordinates and neighbor lists for a training batch."""
    nframes, nloc = atype.shape[:2]
    cc, bb, fp, ap = coord, box, fparam, aparam
    del coord, box, fparam, aparam
    if bb is not None:
        coord_normalized = normalize_coord(
            cc.reshape(nframes, nloc, 3),
            bb.reshape(nframes, 3, 3),
        )
    else:
        coord_normalized = cc.reshape(nframes, nloc, 3).copy()
    extended_coord, extended_atype, mapping = extend_coord_with_ghosts(
        coord_normalized, atype, bb, rcut
    )
    nlist = build_neighbor_list(
        extended_coord,
        extended_atype,
        nloc,
        rcut,
        sel,
        # types will be distinguished in the lower interface,
        # so it doesn't need to be distinguished here
        distinguish_types=False,
        # model-level pair exclusion is a nlist-BUILD transform (decision
        # #18/A4); the lower consumes a pre-excluded nlist.
        pair_excl=pair_excl,
    )
    extended_coord = extended_coord.reshape(nframes, -1, 3)
    return extended_coord, extended_atype, nlist, mapping, fp, ap
