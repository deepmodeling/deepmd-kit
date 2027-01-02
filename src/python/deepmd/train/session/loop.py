# SPDX-License-Identifier: LGPL-3.0-or-later
"""Optimize, validate and checkpoint a collection of training tasks."""

from __future__ import (
    annotations,
)

import gc
import json
import logging
import time
from contextlib import (
    ExitStack,
    contextmanager,
    nullcontext,
)
from functools import (
    partial,
)
from itertools import (
    chain,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
    TextIO,
)

import numpy as np
import torch
import torch.distributed as dist

from deepmd.config.task_names import (
    DEFAULT_TASK_KEY,
)
from deepmd.data.reading.paths import (
    system_files,
)
from deepmd.execution.binding.executor import (
    share_task_graphs,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
    ValidationPolicy,
    validation_policy,
)
from deepmd.execution.runtime.target import (
    cuda_device,
)
from deepmd.files.identity import (
    check_output_paths,
    file_identity,
)
from deepmd.files.log_file import (
    activate_file_logging,
    log_destinations,
)
from deepmd.tensors.device import (
    default_device,
    require_dtype,
)
from deepmd.train.gradients.clipping import (
    NORM_DTYPE,
)
from deepmd.train.gradients.participation import (
    ElementRows,
)
from deepmd.train.gradients.reduction import (
    GradientReduction,
)
from deepmd.train.optimizer.plan import (
    OptimizerPlan,
)
from deepmd.train.optimizer.zero import (
    optimizer_sharding,
)
from deepmd.train.options.learning_rate import (
    require_learning_rate,
)
from deepmd.train.options.training import (
    task_sampling_mode,
)
from deepmd.train.prepare.bias import (
    change_model_out_bias_by_task,
)
from deepmd.train.prepare.initialization import (
    bind_parameters,
    bind_task_layout,
    build_tasks,
    configure_neighbor_graph_method,
    initialize_statistics,
    prepare_task_configs,
)
from deepmd.train.progress.checkpoint import (
    CheckpointWriter,
    TrainingClock,
    TrainingProgress,
    optimizer_parameters,
    progress_digest,
)
from deepmd.train.progress.result import (
    PublishedCheckpoint,
    TrainingResult,
)
from deepmd.train.progress.sampling import (
    capture_model_rng,
    collect_training_data_progress,
    make_task_rng,
    model_rng_state,
    prepare_training_data_schedule,
    preserve_training_streams,
    restore_model_rng,
    restore_task_rng,
    restore_training_data_progress,
    task_rng_checkpoint,
    task_rng_rank_state,
    validate_task_rng_checkpoint,
    validate_training_data_progress,
)
from deepmd.train.progress.storage import (
    build_checkpoint_stores,
    check_checkpoint_conflicts,
    check_checkpoint_layout,
)
from deepmd.train.reporting.curve import (
    LearningCurveWriter,
    TaskResults,
    TrainingTimer,
    log_interval,
)
from deepmd.train.reporting.metrics import (
    MetricResults,
    RankMetrics,
    TrainingMetricAccumulator,
    metric_description,
    metric_values,
    step_metrics,
)
from deepmd.train.reporting.profiling import (
    TraceOutput,
)
from deepmd.train.reporting.selection import (
    propose_validations,
)
from deepmd.train.reporting.summary import (
    count_parameters,
    log_hessian_precision,
    log_parameter_counts,
)
from deepmd.train.reporting.tensorboard import (
    TensorBoard,
)
from deepmd.train.reporting.validation import (
    build_full_validators,
    full_validation_schedule,
    sampled_metrics,
)
from deepmd.train.sampling.delivery.batch import (
    Batch,
    Prefetchable,
    next_training_batch,
    normalize_batch,
    to_device,
)
from deepmd.train.sampling.delivery.prefetch import (
    BatchPrefetch,
)
from deepmd.train.sampling.plan import rng as sampling_rng
from deepmd.train.sampling.plan.sources import (
    lmdb_plan_settings,
)
from deepmd.train.sampling.plan.tasks import (
    bind_task_selection,
)
from deepmd.train.schedule.budget import (
    resolve_step_schedule,
)
from deepmd.train.schedule.learning_rate import (
    make_learning_rate_schedule,
)
from deepmd.train.schedule.precision import (
    TrainingAmpPolicy,
    validation_settings,
)
from deepmd.train.session.ema import (
    ModelEMA,
)
from deepmd.train.session.input import (
    output_options,
    resolved_input,
)
from deepmd.train.session.objective import (
    TrainingObjective,
    bind_objective,
)
from deepmd.train.session.parallel import (
    active_contact_clamps,
    broadcast_model_stat,
    check_settings,
    rank_operation,
    replica_layout,
    run_on_chief,
)
from deepmd.train.session.step import (
    TrainStepResult,
    attempt,
)
from deepmd.train.session.tasks import (
    TrainingBindings,
    TrainingTask,
    load_readers,
    training_readers,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Mapping,
    )
    from types import (
        TracebackType,
    )

    from deepmd.train.reporting.selection import (
        ValidationProposal,
    )
    from deepmd.train.session.input import (
        TrainingTaskConfig,
    )

log = logging.getLogger(__name__)


def _close_on_exit(stack: ExitStack, close: Callable[[], None], name: str) -> None:
    """Preserve the first failure, including a failure from an earlier close."""

    def release(
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            close()
        except (OSError, RuntimeError, ValueError):
            if exc is None:
                raise
            log.exception("Could not close the training %s", name)

    stack.push(release)


class Trainer:
    """Train one or more tasks in their configured order.

    Parameters
    ----------
    config : dict
        Normalized training configuration.
    bindings : TrainingBindings
        Source checkpoint and shared or transferred parameters.
    compute_neighbor_stats : bool
        Measure the neighbor statistics required by each task and record any
        estimated capacities in the normalized input.
    """

    _prefetch: BatchPrefetch | None = None

    def __init__(
        self,
        config: dict[str, Any],
        bindings: TrainingBindings = TrainingBindings(),
        *,
        compute_neighbor_stats: bool = True,
    ) -> None:
        self.device = default_device()
        with cuda_device(self.device), ExitStack() as resources:
            with rank_operation("configure training"):
                if torch.is_inference_mode_enabled():
                    raise RuntimeError(
                        "Training requires leaving torch.inference_mode()."
                    )
                self._config = config
                self._training, self._validating = output_options(
                    config, bindings.launch_dir
                )
                self._step_resources = ExitStack()
                source = bindings.source
                self.restart_training = source is not None and source.mode == "restart"
                settings = self._configure_run(bindings)
            if self.is_distributed:
                check_settings(settings)
            # Only LMDB pass order and synchronized task draws use the
            # chief's stream. Group selection and NPY shuffles remain local.
            lmdb_seed = self._configured_data_seed
            task_state = None
            if self.world_size > 1:
                if (
                    len(settings["tasks"]) > 1
                    and self.task_sampling == "synchronized"
                    and self._configured_data_seed is None
                ):
                    task_state = self._task_rng.bit_generator.state
                lmdb_seed, task_state = self._broadcast_value_from_rank0(
                    (lmdb_seed or 0, task_state)
                )
            with rank_operation("open training data and build tasks"):
                if task_state is not None:
                    self._task_rng.bit_generator.state = task_state
                require_learning_rate(config)
                configs = prepare_task_configs(
                    config,
                    shared_links=bindings.shared_links,
                    compute_neighbor_stats=compute_neighbor_stats,
                    launch_dir=bindings.launch_dir,
                    tasks=bindings.tasks,
                    recorded=source.task_params
                    if source is not None and source.mode != "finetune"
                    else None,
                )
                registered = set()

                def register_reader(reader: Any) -> None:
                    close = getattr(reader, "close", None)
                    if close is not None and id(reader) not in registered:
                        _close_on_exit(resources, close, "reader")
                        registered.add(id(reader))

                policy = validation_settings(
                    config.get("validating") or {}, enable_compile=self.enable_compile
                )
                self.matmul_precision = MatmulPrecisionPolicy(
                    enable_tf32=bool(config["training"].get("enable_tf32", False)),
                    device=self.device,
                    eval_precision=policy.matmul_precision,
                )
                readers = load_readers(
                    configs.values(),
                    seed=self._configured_data_seed,
                    lmdb_seed=lmdb_seed,
                    rank=self.rank,
                    world_size=self.world_size,
                    distributed=self.is_distributed,
                    register_reader=register_reader,
                )
                with validation_policy(policy):
                    self.tasks = build_tasks(config, configs, bindings, readers=readers)
            self._initialize(bindings, configs, validation=policy)
            with rank_operation("release calibration samples"):
                for task in self.tasks.values():
                    if self.change_bias_after_training:
                        resources.callback(task.sample.clear)
                    else:
                        task.sample.clear()
            self._readers = resources.pop_all()

    def _configure_run(self, bindings: TrainingBindings) -> dict[str, Any]:
        """Check precision and resolve rank, sampling stream and reporting options."""
        require_dtype(self.device, NORM_DTYPE, "Training gradient norm")
        model_params = self._config["model"]
        training_params = self._training
        self._configured_data_seed = training_params.get("seed")
        named = "model_dict" in model_params
        num_tasks = len(model_params["model_dict"]) if named else 1
        self.is_distributed = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if self.is_distributed else 0
        self.world_size = dist.get_world_size() if self.is_distributed else 1
        self.shard_optimizer = optimizer_sharding(training_params, self.world_size)
        self.trace_output = TraceOutput.from_config(
            training_params, self.rank, self.world_size
        )
        self.profiler = None
        self.tensorboard = TensorBoard(training_params)
        self.task_sampling = task_sampling_mode(training_params, num_tasks)
        # Keep task draws separate from rank-local data-loader draws.
        self._task_rng = make_task_rng(
            self.task_sampling, self._configured_data_seed, self.rank
        )
        if num_tasks > 1:
            log.info(
                "Task sampling: %s, rank %d/%d",
                self.task_sampling,
                self.rank,
                self.world_size,
            )
        self.disp_file = training_params.get("disp_file", "lcurve.out")
        self.disp_freq = training_params.get("disp_freq", 1000)
        self.disp_avg = training_params.get("disp_avg", False)
        self.save_freq = training_params.get("save_freq", 1000)
        self.display_in_training = training_params.get("disp_training", True)
        self.timing_in_training = training_params.get("time_training", True)
        self.change_bias_after_training = bool(
            training_params.get("change_bias_after_training", False)
        )
        self.enable_compile = bool(training_params.get("enable_compile", False))
        self.training_amp = TrainingAmpPolicy(
            training_params.get("enable_amp"), self.device
        )

        return {
            "task_sampling": self.task_sampling,
            "tasks": tuple(model_params.get("model_dict", ())),
            "seed": self._configured_data_seed
            if self.task_sampling == "synchronized" and num_tasks > 1
            else None,
            "source": bindings.source.mode if bindings.source is not None else None,
            "output": bindings.output is not None,
            "finetune": bindings.finetune_links,
            "shared": bindings.shared_links,
            "reset_data_progress": training_params.get("reset_data_progress", False),
            "budget": (
                training_params.get("numb_steps"),
                training_params.get("numb_epoch"),
                training_params.get("num_epoch_dict"),
            ),
            "model_prob_policy": (
                bool(training_params.get("model_prob")),
                training_params.get("model_prob_policy"),
            ),
        }

    def _initialize(
        self,
        bindings: TrainingBindings,
        configs: Mapping[str, TrainingTaskConfig],
        *,
        validation: ValidationPolicy,
    ) -> None:
        """Bind statistics, sampling and execution in parameter dependency order."""
        with rank_operation("bind task layouts and restore training data"):
            source = bindings.source
            progress = source.progress if source is not None else TrainingProgress()

            # === Step 1. Restore task state and resolve data-dependent schedules ===
            systems = [
                path
                for config in configs.values()
                for split in (config.training_data, config.validation_data)
                if split is not None
                for path in split.systems
            ]
            self.wrapper = TrainingObjective(
                self.tasks,
                model_params=self._config["model"],
                matmul_precision=self.matmul_precision,
                train_infos=progress.train_infos,
            )
            observed = bind_task_layout(
                self.wrapper,
                configs,
                source,
                bindings.finetune_links,
                bindings.shared_links,
                inherit_model=bindings.inherit_model,
            )
            self.start_step = progress.batches_consumed

            data_progress, model_rng = self._prepare_data_progress(
                progress.data_progress,
                reset=self._training.get("reset_data_progress", False),
            )
            if self.is_distributed:
                plans = {
                    key: lmdb_plan_settings(task.training_data)
                    for key, task in self.tasks.items()
                }
        if self.is_distributed:
            check_settings({"lmdb_plans": plans})
        self._bind_schedule(progress)
        self._run_on_chief(
            partial(self._prepare_outputs, bindings, configs, systems),
            operation="preparing training outputs",
        )

        # === Step 2. Calibrate and resolve shared parameter identities before sharding ===
        changed = initialize_statistics(
            self.wrapper,
            configs,
            source,
            bindings.finetune_links,
            bindings.shared_links,
            observed,
            amp=self.training_amp.dtype is not None,
            run_on_chief=self._run_on_chief,
            broadcast=self._broadcast_value_from_rank0,
        )
        bind_parameters(
            self.wrapper,
            configs,
            source,
            bindings.finetune_links,
            bindings.shared_links,
            changed=changed,
            is_chief=self.rank == 0,
            run_on_chief=self._run_on_chief,
        )
        with rank_operation("bind model parameters and precision"):
            # A survey of the target data supersedes any source checkpoint's
            # minimum distance, including when the pretraining data differ.
            for key, spec in configs.items():
                if spec.min_nbor_dist is not None:
                    self.tasks[key].model.min_nbor_dist = spec.min_nbor_dist
            self._contact_clamps = active_contact_clamps(self.wrapper)
            if source is not None:
                source.bind_references(
                    self.wrapper,
                    bindings.shared_links,
                    inherit_model=bindings.inherit_model,
                )
            parameters = optimizer_parameters(self.wrapper)
            if source is not None:
                source.validate_parameters(
                    self.wrapper, parameters, inherit_model=bindings.inherit_model
                )

            # === Step 3. Bind all consumers to the live parameters ===
            self._restore_precision(progress)
        self._bind_optimizer(progress)
        self._bind_checkpointing(configs, parameters, progress)
        with rank_operation("bind training and validation programs"):
            self._bind_execution(validation)
            self._resolved_input_path = bindings.output
            self._shared_links = bindings.shared_links
            restart_path = Path(source.path) if self.restart_training else None
        for validator in (self.full_validator, self.ema_full_validator):
            if validator is not None:
                validator.restore(restart_path)
        with rank_operation("restore random streams"):
            if self.rank == 0:
                log_parameter_counts(
                    {
                        key: count_parameters(task.model)
                        for key, task in self.tasks.items()
                    },
                    multi_task=self.wrapper.multi_task,
                )

            # Statistics and setup can read batches. Resume the consumed stream
            # only after every speculative read has completed.
            if data_progress is not None:
                restore_training_data_progress(
                    training_readers(self.tasks), data_progress
                )
            restore_model_rng(model_rng, self.device)
            if (
                self.rank == 0
                and progress.data_progress is not None
                and data_progress is None
            ):
                previous = progress.data_progress["world_size"]
                reason = (
                    f"Checkpoint world size changed from {previous} "
                    f"to {self.world_size}. "
                    "Rank-local cursors cannot be remapped."
                    if previous != self.world_size
                    else "training.reset_data_progress is true."
                )
                log.warning(
                    "%s Model weights, optimizer state and step are restored. "
                    "Data order and task sampling start over, so batches may repeat.",
                    reason,
                )

    def _run_files(self, bindings: TrainingBindings) -> list[Path]:
        """Resolve the run outputs independent of the measured step schedule."""
        outputs = self.trace_output.destinations()
        if bindings.output is not None:
            outputs.append(Path(bindings.output))
        if self.display_in_training:
            outputs.append(Path(self.disp_file))
        outputs.extend(log_destinations())
        outputs.extend(bindings.extra_outputs)
        return outputs

    def _prepare_outputs(
        self,
        bindings: TrainingBindings,
        configs: Mapping[str, TrainingTaskConfig],
        systems: list[str],
    ) -> None:
        """Check the complete training layout before calibration can write a cache."""
        protected = [] if bindings.input_file is None else [Path(bindings.input_file)]
        protected.extend(map(Path, bindings.bias_files))
        protected.extend(bindings.extra_inputs)
        source = bindings.source
        if source is not None and source.path and not self.restart_training:
            protected.append(Path(source.path))
        caches = []
        cache_members = []
        writable = []
        for config in configs.values():
            if bindings.reference_state is None:
                protected.extend(map(Path, config.pair_tables))
            spec = config.stat_file_spec
            path = spec.target
            if path is not None:
                caches.append(path)
                if path.is_dir():
                    cache_members.extend(path.rglob("*"))
                if spec.mode == "update":
                    writable.append(path)

        stores = self._periodic_stores
        enable_ema = self._training.get("enable_ema", False)
        if self.restart_training and source is not None:
            if len(stores) != len(source.progress.recent):
                raise ValueError(
                    "Checkpoint retention history does not match training.enable_ema."
                )
            for store, history in zip(stores, source.progress.recent, strict=True):
                store.restore(history, Path(source.path))
        folders = check_checkpoint_layout(stores, self.num_steps)
        reserved = [store.alias for store in stores]
        for store in stores:
            # The stable name may already point to this run's terminal step.
            final = store.path_for(self.num_steps)
            if file_identity(final) != file_identity(store.alias):
                reserved.append(final)
        if self.ckpt_store.pointer_file is not None:
            reserved.append(self.ckpt_store.pointer_file)
        outputs = self._run_files(bindings)
        validating = self._validating
        _, live, ema = full_validation_schedule(
            validating, self.num_steps, enable_ema=enable_ema
        )
        outputs.extend(path for path in (live, ema) if path is not None)
        # Creating an empty set directory alone changes the dataset.
        directories = folders.copy()
        if (live or ema) and validating.get("save_best", True):
            directories.add(self._best_directory)
        if self.tensorboard.directory is not None:
            directories.add(Path(self.tensorboard.directory))
        if self.trace_output.profile_log_dir is not None:
            directories.add(self.trace_output.profile_log_dir)
        new_dirs = [path for path in directories if not path.is_dir()]
        # Aliases share a destination but may create different intermediate directories.
        outputs.extend({path.resolve() for path in new_dirs})
        check_checkpoint_conflicts(outputs + protected + caches + cache_members, stores)
        # A restart may use the current alias or numbered checkpoint itself.
        # Only ordinary text and trace outputs must avoid the source weights.
        if self.restart_training:
            check_output_paths(outputs, [bindings.source.path])
        files = outputs + reserved
        check_checkpoint_conflicts(
            files + caches + cache_members, best_directory=self._best_directory
        )
        check_output_paths(files, chain(caches, cache_members))
        # Calibration can create members after the initial identity check.
        for output in files:
            for parent in output.resolve().parents:
                if parent in caches:
                    raise ValueError(
                        f"Output {output} conflicts with input cache {parent}."
                    )
        if not self.restart_training:
            files.extend(writable)

        def data_inputs() -> Iterator[Path]:
            # A column link may point at any step subject to replacement or pruning.
            links = []
            for path in system_files(systems, outputs=files + new_dirs):
                if path.is_symlink() or path.suffix == ".pt":
                    links.append(path)
                yield path
            if links:
                check_checkpoint_conflicts(
                    links, stores, best_directory=self._best_directory
                )

        check_output_paths(files, chain(protected, data_inputs()))
        for store in stores:
            store.check_targets(self.start_step, self.num_steps, self.save_freq)
        for folder in folders:
            folder.mkdir(parents=True, exist_ok=True)
        activate_file_logging()

    def _bind_schedule(self, state: TrainingProgress) -> None:
        """Choose tasks and reporting clocks against the restored data layout."""
        with rank_operation("resolve the training budget"):
            training_params = self._training
            saved = state.plan
            if saved is not None and tuple(saved["task_probabilities"]) != tuple(
                self.tasks
            ):
                raise ValueError("Checkpoint training plan has a different task order.")
            schedule = resolve_step_schedule(
                training_params,
                saved=saved,
                multi_task=self.wrapper.multi_task,
                tasks=self.tasks,
                world_size=self.world_size,
                rank=self.rank,
            )
        if self.is_distributed and saved is None and schedule.epoch_lengths is not None:
            schedule = self._broadcast_value_from_rank0(schedule)
        with rank_operation("bind training data and schedules"):
            self.num_steps = schedule.num_steps
            if self.num_steps < self.start_step:
                raise ValueError(
                    f"Requested {self.num_steps} batches but the restart checkpoint "
                    f"has already consumed {self.start_step}."
                )
            self.training_amp.bind_steps(self.num_steps)
            self.select_task = bind_task_selection(
                self.tasks,
                schedule.model_prob,
                self._task_rng,
                saved=saved["task_probabilities"]
                if saved is not None and not training_params.get("reset_data_progress")
                else None,
            )
            self._training_plan = {
                "num_steps": self.num_steps,
                "learning_rate": self._config["learning_rate"],
                "enable_amp": training_params.get("enable_amp"),
                "epoch_lengths": schedule.epoch_lengths,
                "task_probabilities": {
                    key: task.probability for key, task in self.tasks.items()
                },
            }

            # The retention ratio depends on the resolved step count.
            self.ckpt_store, self.ema_ckpt_store = build_checkpoint_stores(
                training_params,
                num_steps=self.num_steps,
                rank=self.rank,
            )

            self._best_directory = self.ckpt_store.best_directory(
                self._validating.get("save_best_dir")
            )
            self._periodic_stores = (self.ckpt_store,)
            if training_params.get("enable_ema"):
                self._periodic_stores += (self.ema_ckpt_store,)

            self.clock = TrainingClock(self.start_step, state.scheduler_step)
            self.lr_schedule = (
                make_learning_rate_schedule(
                    self._config["learning_rate"], self.num_steps
                )
                if self.num_steps
                else None
            )
            if (
                saved is not None
                and self.rank == 0
                and any(
                    saved[name] != self._training_plan[name]
                    for name in ("num_steps", "learning_rate", "enable_amp")
                )
            ):
                log.info(
                    "Recomputed training schedule with %d planned batches "
                    "and %d requested. "
                    "Next update index is %d. AMP cutoff is batch %d.",
                    saved["num_steps"],
                    self.num_steps,
                    state.scheduler_step,
                    self.training_amp.cutoff_step,
                )

            settings = {
                "num_steps": self.num_steps,
                "start_step": self.start_step,
                "updates_applied": state.scheduler_step,
                "task_probabilities": self._training_plan["task_probabilities"],
                "task_stream": self._task_rng.bit_generator.state
                if self.task_sampling == "synchronized" and len(self.tasks) > 1
                else None,
                "validation": (
                    self._validating.get("full_validation"),
                    self._validating.get("ema_full_validation"),
                    self._validating.get("full_val_start"),
                    self._validating.get("validation_freq"),
                    self._validating.get("save_best"),
                ),
                "ema": (
                    self._training.get("enable_ema"),
                    self._training.get("ema_decay"),
                ),
                "change_bias_after_training": self.change_bias_after_training,
                "compile": self.enable_compile,
                "profiling": (
                    self.trace_output.profile_file is not None,
                    self.trace_output.profile_log_dir is not None,
                ),
                "reporting": (
                    self.display_in_training,
                    self.disp_freq,
                    self.disp_avg,
                    self.save_freq,
                ),
            }
        if self.is_distributed:
            check_settings(settings)

    def _restore_precision(self, progress: TrainingProgress) -> None:
        """Select the precision for the next batch and restore active scaling."""
        self._set_training_precision(self.start_step)
        if (
            progress.plan is not None
            and progress.plan["num_steps"] == self.num_steps
            and self.training_amp.scaler is not None
            and progress.grad_scaler is None
        ):
            raise ValueError(
                "Missing FP16 loss scaler state in the restart checkpoint."
            )
        self.training_amp.restore(progress.grad_scaler)
        if self.rank == 0 and self.device.type == "cuda":
            log_hessian_precision(
                self.tasks,
                amp_dtype=self.training_amp.dtype,
                matmul_precision=self.matmul_precision.train_precision,
            )

    def _replica_settings(
        self, plan: OptimizerPlan, trainable_tasks: tuple[str, ...]
    ) -> dict[str, Any]:
        """Describe unique parameter and buffer order before the first broadcast."""
        scaler = self.training_amp.scaler
        return {
            **replica_layout(self.wrapper),
            "diagnostics": {
                key: tuple(task.loss.training_metrics.items())
                for key, task in self.tasks.items()
            },
            "element_rows": self._element_rows.layout,
            "trainable_tasks": trainable_tasks,
            "optimizer": plan.config,
            "roles": plan.roles,
            "shard_optimizer": self.shard_optimizer,
            "gradient_max_norm": self.gradient_max_norm,
            "amp": self.training_amp.dtype,
            "cutoff_step": self.training_amp.cutoff_step,
            "scale": scaler.state_dict() if scaler is not None else None,
            "learning_rate": self._config["learning_rate"],
        }

    def _bind_optimizer(self, progress: TrainingProgress) -> None:
        """Bind the optimizer to the selected rows and final shared parameters."""
        with rank_operation("plan the optimizer and replicas"):
            training_params = self._training
            self.gradient_max_norm = training_params.get("gradient_max_norm", 0.0)
            self._element_rows = ElementRows(self.wrapper.model, self.device)
            trainable_tasks = tuple(
                key
                for key, task in self.tasks.items()
                if task.probability > 0
                and self._element_rows.can_update(
                    key, task.model, task.loss.required_outputs
                )
            )
            plan = OptimizerPlan(
                self.wrapper,
                self._config["optimizer"],
                checkpoint=progress.optimizer,
                selected_rows=self._element_rows.selected,
            )
            live_parameters = list(self.wrapper.parameters())
            self._step_parameters = [
                p for p in live_parameters if p.requires_grad and p.numel()
            ]
            if not trainable_tasks:
                raise ValueError(
                    "No trainable parameter contributes to the requested outputs "
                    "of any task with positive sampling probability."
                )

            self._reduction = None
            if self.is_distributed:
                settings = self._replica_settings(plan, trainable_tasks)
                self._reduction = GradientReduction(
                    self._step_parameters, self._element_rows.count, self.device
                )
                if self.shard_optimizer:
                    log.info("ZeRO stage 1 partitions optimizer state across ranks.")
        if self.is_distributed:
            check_settings(settings)
            broadcast_model_stat(self.wrapper)
        with rank_operation("restore the optimizer and moving averages"):
            self.optimizer, self._deferred_optimizer = plan.bind(
                live_parameters,
                shard_optimizer=self.shard_optimizer,
                initial_lr=float(self._config["learning_rate"]["start_lr"]),
                multiple_tasks=len(self.tasks) > 1,
                gradient_max_norm=self.gradient_max_norm,
                device=self.device,
            )
            if self.lr_schedule is not None:
                self._set_learning_rate()
            self.model_ema = ModelEMA.bind(
                self.wrapper.branches,
                self._training,
                restart=self.restart_training,
                state=progress.ema,
            )

    def _bind_checkpointing(
        self,
        configs: Mapping[str, TrainingTaskConfig],
        parameters: list[tuple[list[str], bool]],
        progress: TrainingProgress,
    ) -> None:
        """Restore the display window and register its readers for the next save."""
        with rank_operation("bind checkpoint state and metrics"):
            self._configure_metrics()
            pending = self.metric_accumulator if self.disp_avg else None
            validation_readers = {}
            seed = self._configured_data_seed
            for index, task in enumerate(self.tasks.values()):
                if task.validation_data is not None:
                    task.validation_rng = np.random.RandomState(
                        None if seed is None else [seed % (2**32), index, 1]
                    )

            ranking = progress.ema.get("validation_state") if progress.ema else None
            if ranking is not None and not isinstance(ranking, dict):
                raise TypeError(
                    "EMA checkpoint field `validation_state` must be a dict."
                )
            self.checkpoints = CheckpointWriter(
                wrapper=self.wrapper,
                optimizer=self.optimizer,
                parameters=parameters,
                shard_optimizer=self.shard_optimizer,
                rank=self.rank,
                amp=self.training_amp,
                clock=self.clock,
                plan=self._training_plan,
                stores=self._periodic_stores,
                ema=self.model_ema,
                ema_validation_state=dict(ranking or {}),
                training_metrics=pending,
                validation_readers=validation_readers,
            )

        def bind_display() -> None:
            for key, config in configs.items():
                if config.validation_data is not None:
                    task = self.tasks[key]
                    identity = {
                        "selection": config.validation_data.config,
                        "snapshot": task.validation_snapshot,
                        "seed": seed,
                    }
                    validation_readers[key] = (identity, task)
            if progress.has_display:
                reset = self._training.get("reset_data_progress", False)
                progress.restore_display(
                    pending, {} if reset else validation_readers, device=self.device
                )

        if self.display_in_training:
            self._run_on_chief(
                bind_display, operation="binding learning curve progress"
            )

    def _bind_execution(self, validation: ValidationPolicy) -> None:
        """Prepare each task's training and validation programs."""
        training_params = self._training
        validating_params = self._validating
        configure_neighbor_graph_method(
            self.tasks, training_params.get("neighbor_graph_method", "auto")
        )
        for key, task in self.tasks.items():
            task.validation_policy = validation
            with self._training_context(key):
                task.training_evaluator = bind_objective(
                    task, self.device, training=True, compile=self.enable_compile
                )
        share_task_graphs(
            {
                key: task.executor
                for key, task in self.tasks.items()
                if task.executor is not None
            }
        )

        self.full_validator, self.ema_full_validator = build_full_validators(
            wrapper=self.wrapper,
            validating_params=validating_params,
            num_steps=self.num_steps,
            rank=self.rank,
            restart_training=self.restart_training,
            checkpoint_dir=self._best_directory,
            model_ema=self.model_ema,
            ema_validation_state=self.checkpoints.ema_validation_state,
        )

    def _configure_metrics(self) -> None:
        self.rank_metrics = None
        self.metric_accumulator = None
        if not self.display_in_training:
            return
        if self.world_size > 1 and self.task_sampling == "synchronized":
            self.rank_metrics = RankMetrics()
        if self.rank == 0 and (self.disp_avg or self.rank_metrics is not None):
            self.metric_accumulator = TrainingMetricAccumulator(
                {k: task.loss.training_metrics for k, task in self.tasks.items()},
                disp_freq=self.disp_freq,
                world_size=self.world_size,
                task_sampling=self.task_sampling,
            )
        self.lcurve_writer = LearningCurveWriter(
            named_tasks=self.wrapper.multi_task,
            description=metric_description(
                self.tasks,
                independent=self.task_sampling == "independent",
                average=self.disp_avg,
            ),
        )

    def next_batch(
        self,
        is_train: bool = True,
        task_key: str = DEFAULT_TASK_KEY,
    ) -> Batch:
        """Consume the next training or validation batch for one task.

        Parameters
        ----------
        is_train : bool
            Whether to fetch from training or validation data.
        task_key : str
            Task key for multi-task training.

        Returns
        -------
        Batch
            Device inputs, including any prefetched geometry, and aligned labels.
        """
        task = self.tasks[task_key]
        if not is_train and task.validation_data is None:
            raise ValueError(f"No validation reader for task {task_key!r}.")
        try:
            if is_train and self._prefetch is not None:
                pending = self._prefetch.take()
                if pending is not None:
                    return pending
            if is_train:
                batch = next_training_batch(
                    task.training_data,
                    filter_enabled=task.filter_enabled,
                    task_key=task_key,
                )
            else:
                with sampling_rng.use(task.validation_rng):
                    batch = normalize_batch(task.validation_data.get_batch())
        except (OSError, ValueError, RuntimeError) as error:
            split = "training" if is_train else "validation"
            reader = task.training_data if is_train else task.validation_data
            dataset = getattr(reader, "owned_dataset", None)
            paths = dataset.paths if dataset is not None else ()
            error.add_note(
                f"Rank {self.rank} reading {split} data for task {task_key!r}. "
                f"Sources: {paths}."
            )
            raise
        task.validate_batch(batch, training=is_train)
        return to_device(batch)

    def _run_on_chief(
        self,
        action: Callable[[], None],
        *,
        operation: str,
    ) -> None:
        """Run an action on rank zero and broadcast its outcome."""
        run_on_chief(
            action,
            is_chief=self.rank == 0,
            synchronize_failure=self._broadcast_value_from_rank0
            if self.is_distributed
            else None,
            operation=operation,
        )

    def _broadcast_value_from_rank0(self, value: Any) -> Any:
        """Keep task draws and collective boundaries identical on every rank."""
        if not self.is_distributed:
            return value
        holder = [value]
        dist.broadcast_object_list(holder, src=0, device=self.device)
        return holder[0]

    def _collect_data_progress(self) -> dict[str, Any]:
        """Gather compact rank-local progress only at a checkpoint boundary."""
        sampling = self.task_sampling
        with rank_operation("capture training data"):
            local_progress = collect_training_data_progress(
                training_readers(self.tasks)
            )
            local_progress["cursor_digest"] = progress_digest(local_progress["tasks"])
            local_progress["model_rng"] = capture_model_rng(self.device)
            local_progress.update(
                task_rng_rank_state(
                    sampling, self._configured_data_seed, self._task_rng
                )
            )
        ranks: list[Any] = [local_progress]
        if self.is_distributed:
            ranks = [None] * self.world_size
            with cuda_device(self.device):
                dist.all_gather_object(ranks, local_progress)
        return task_rng_checkpoint(sampling, self._task_rng, ranks)

    def _prepare_data_progress(
        self, progress: Mapping[str, Any] | None, *, reset: bool = False
    ) -> tuple[Mapping[str, Any] | None, Mapping[str, torch.Tensor] | None]:
        """Resolve the saved reader cursor separately from the model random stream.

        An explicit reset or a topology change keeps all freshly initialized
        streams together. The task RNG is independent of setup and data reads.
        """
        if progress is None:
            return None, None
        sampling = self.task_sampling
        saved_world_size, ranks = validate_task_rng_checkpoint(
            progress, sampling=sampling, reset=reset
        )
        model_rng = model_rng_state(ranks, self.device, rank=self.rank)
        restarting_streams = reset or saved_world_size != self.world_size
        task_rng = restore_task_rng(
            progress,
            seed=self._configured_data_seed,
            rank=self.rank,
            restart_streams=restarting_streams,
        )
        if restarting_streams:
            readers = training_readers(self.tasks)
            for index, record in enumerate(ranks):
                tasks = validate_training_data_progress(readers, record)
                if record.get("cursor_digest") != progress_digest(tasks):
                    raise ValueError(
                        f"Damaged training data progress for rank {index}."
                    )
            return None, model_rng
        local_progress = ranks[self.rank]
        prepare_training_data_schedule(training_readers(self.tasks), local_progress)
        if local_progress.get("cursor_digest") != progress_digest(
            local_progress["tasks"]
        ):
            raise ValueError(f"Damaged training data progress for rank {self.rank}.")
        self._task_rng = task_rng
        return local_progress, model_rng

    def save_checkpoint(
        self,
        step: int,
        *,
        periodic: bool = True,
        live: ValidationProposal | None = None,
        averaged: ValidationProposal | None = None,
    ) -> PublishedCheckpoint | None:
        """Collect complete progress only for a selected online checkpoint."""
        save_online = periodic or (live is not None and live.path is not None)
        if save_online and self.rank_metrics is not None:
            self.rank_metrics.collect(
                self.tasks, self.metric_accumulator, self._run_on_chief
            )
        return self.checkpoints.publish(
            step,
            self._collect_data_progress() if save_online else None,
            self._run_on_chief,
            periodic=periodic,
            live=live,
            averaged=averaged,
            final=step == self.num_steps,
        )

    def _set_training_precision(self, step: int) -> None:
        self.training_amp.set_step(step)
        if self.training_amp.dtype is torch.float32:
            self.matmul_precision.train_precision = "highest"

    @contextmanager
    def _training_context(self, task_key: str) -> Iterator[None]:
        """Keep the objective's precision active through its parameter pullback."""
        method = self.tasks[task_key].loss.hessian_method
        if method is not None:
            with self.matmul_precision.projected(method):
                yield
        else:
            with (
                self.training_amp.applied(),
                self.matmul_precision.applied(training=True),
            ):
                yield

    def _switch_training_precision(self, step: int) -> None:
        with rank_operation("switch training precision"):
            self._set_training_precision(step)
            if self._prefetch is not None:
                self._prefetch.reset_planner()
            if not self.enable_compile:
                return
            for task in self.tasks.values():
                if task.executor is not None:
                    task.executor.discard_training_graph()
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        self._precompile_outside_collectives()

    @contextmanager
    def _warmup_context(self) -> Iterator[None]:
        """Keep speculative training forwards out of data, random and contact histories."""
        records = [(m, m.contacts.clone()) for m in self._contact_clamps]
        with preserve_training_streams(training_readers(self.tasks)):
            try:
                yield
            finally:
                for clamp, contacts in records:
                    clamp.adopt(contacts)

    def _precompile_outside_collectives(self) -> None:
        """Compile each task before synchronizing gradients across ranks.

        Compilation times vary by rank. Using torch.autograd.grad compiles
        the training backward without accumulating parameter gradients.
        The rendezvous store keeps faster ranks out of timed collectives
        until all peers are ready.
        """
        if not self.enable_compile:
            return
        if not (dist.is_available() and dist.is_initialized()):
            return
        tasks = tuple(self.tasks.values())
        if not tasks:
            return
        # A process group may outlive several training runs starting at the
        # same step. Allocate a distinct rendezvous before ranks start work.
        with rank_operation("open the compilation rendezvous"):
            store = dist.distributed_c10d._get_default_store()
            generation = store.add("deepmd/precompile", 1) if self.rank == 0 else None
        generation = self._broadcast_value_from_rank0(generation)
        key = f"deepmd/precompile/{generation}"
        completed = False
        try:
            log.info(
                "Compiling training graphs before gradient synchronization.",
                extra={"rank_scope": "all"},
            )
            start = time.time()
            with self._warmup_context():
                for task in tasks:
                    batch = self.next_batch(is_train=True, task_key=task.key)
                    input_dict, label_dict = batch
                    with self._training_context(task.key):
                        loss, _, _, _ = self.wrapper(
                            **input_dict,
                            cur_lr=self.learning_rate,
                            label=label_dict,
                            task_key=task.key,
                            mat_draws=task.training_evaluator.computation.draw_mat(
                                input_dict["coord"], batch.frames
                            ),
                        )
                        if loss.requires_grad:
                            torch.autograd.grad(
                                loss, self._step_parameters, allow_unused=True
                            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            log.info(
                "Training graphs ready in %.1f s. Waiting for the other ranks.",
                time.time() - start,
                extra={"rank_scope": "all"},
            )
            completed = True
        finally:
            # A failed rank must also release peers when the host keeps the
            # process group alive. Missing ranks are subject to the store timeout.
            store.set(f"{key}/{self.rank}", "ready" if completed else "failed")
        world_size = dist.get_world_size()
        states = store.multi_get([f"{key}/{rank}" for rank in range(world_size)])
        failed = [rank for rank, state in enumerate(states) if state != b"ready"]
        if failed:
            raise RuntimeError(f"Training graph compilation failed on ranks {failed}.")
        log.info("All %d ranks compiled. Starting optimization.", world_size)

    @torch.enable_grad()
    def run(self) -> TrainingResult:
        """Publish the resolved input and train."""
        with cuda_device(self.device), ExitStack() as resources:
            resources.enter_context(self._readers)
            resources.enter_context(self._step_resources)
            consumed = self.start_step
            published = None
            if consumed < self.num_steps:
                if self._resolved_input_path is not None:
                    self._run_on_chief(
                        lambda: Path(self._resolved_input_path).write_text(
                            json.dumps(
                                resolved_input(self._config, self._shared_links),
                                indent=4,
                            )
                        ),
                        operation="writing the training configuration",
                    )
                log.info("Training from step %d to step %d.", consumed, self.num_steps)
                self._precompile_outside_collectives()
                published = self._run_steps()
            # On failure the stack unwinds with the original exception. On
            # success every rank must finish flushing before returning to the host.
            with rank_operation("release training resources"):
                resources.close()
            return TrainingResult(
                batches_consumed=self.clock.batches_consumed,
                updates_applied=self.clock.updates_applied,
                final_checkpoint=self._broadcast_value_from_rank0(published),
                tasks=tuple(self.tasks) if self.wrapper.multi_task else (None,),
            )

    def close(self) -> None:
        """Release resources of a trainer used outside the complete training loop."""
        with self._readers:
            self._step_resources.close()

    def _change_bias_after_training(self) -> None:
        self._run_on_chief(
            partial(change_model_out_bias_by_task, self.tasks.values()),
            operation="output bias calibration",
        )
        if self.is_distributed:
            broadcast_model_stat(self.wrapper)

    def _finish_step(self, step: int) -> PublishedCheckpoint | None:
        """Evaluate due rankings before making any result of the step visible."""
        periodic = self._should_save(step)
        live = self.full_validator
        averaged = self.ema_full_validator
        if live is not None and not live.should_run(step):
            live = None
        if averaged is not None and not averaged.should_run(step):
            averaged = None
        if live is None and averaged is None:
            return self.save_checkpoint(step) if periodic else None
        with ExitStack() as workspace:
            due = tuple(v for v in (live, averaged) if v is not None)
            reports = propose_validations(due, step, workspace)
            return self.save_checkpoint(
                step,
                periodic=periodic,
                live=reports.get(live),
                averaged=reports.get(averaged),
            )

    def on_train_begin(self) -> None:
        """Enter training mode and start optional profiling and batch prefetching."""
        self.wrapper.train()
        self.profiler = self.trace_output.create_profiler(
            self.num_steps - self.start_step, device=self.device
        )
        if self.profiler is not None:
            _close_on_exit(self._step_resources, self._stop_profiler, "profiler")
            self.profiler.start()

        # Only a deterministic queued decode can run ahead of task selection,
        # filtering and data-source RNG draws.
        if self.device.type != "cuda" or len(self.tasks) > 1:
            return
        task = next(iter(self.tasks.values()))
        data = task.training_data
        if (
            task.training_evaluator.plan is not None
            and isinstance(data, Prefetchable)
            and not task.filter_enabled
        ):
            self._prefetch = BatchPrefetch(
                data,
                task.training_evaluator,
                validate_batch=task.validate_batch,
            )
            _close_on_exit(self._step_resources, self._stop_prefetch, "prefetch")

    def _stop_profiler(self) -> None:
        profiler, self.profiler = self.profiler, None
        profiler.stop()

    def _stop_prefetch(self) -> None:
        prefetch, self._prefetch = self._prefetch, None
        prefetch.close()

    def _can_prefetch(self, step: int) -> bool:
        # Checkpoints and validation can inspect or rewind the data reader.
        display_step = step + 1
        if display_step == self.training_amp.cutoff_step:
            return False
        if self._should_display(display_step) or self._should_save(display_step):
            return False
        return not any(
            validator is not None and validator.should_run(display_step)
            for validator in (self.full_validator, self.ema_full_validator)
        )

    @property
    def learning_rate(self) -> float:
        """Return the absolute rate for the next successful update."""
        assert self.lr_schedule is not None
        return self.optimizer.param_groups[0]["lr"]

    def _set_learning_rate(self) -> None:
        """Set one absolute rate for the objective and all parameter groups."""
        assert self.lr_schedule is not None
        rate = float(self.lr_schedule.value(self.clock.updates_applied))
        for group in self.optimizer.param_groups:
            group["lr"] = rate

    @torch.enable_grad()
    def train_step(self, task: TrainingTask, step: int) -> TrainStepResult:
        """Prepare the precision and gradient buffers for one attempt."""
        with cuda_device(self.device):
            self.optimizer.zero_grad(set_to_none=True)
            switching = step == self.training_amp.cutoff_step and step > self.start_step
            if switching:
                self._switch_training_precision(step)
            return attempt(self, task, step, switching=switching)

    def evaluate_validation(
        self,
        task: TrainingTask,
        learning_rate: float,
        *,
        step: int | None = None,
    ) -> MetricResults | None:
        """Evaluate validation diagnostics and effective counts for one task."""
        if task.validation_data is None:
            return None

        batches = (
            self.next_batch(is_train=False, task_key=task.key)
            for _ in range(task.valid_numb_batch)
        )
        return sampled_metrics(task, self.wrapper, batches, learning_rate, step)

    def _run_steps(self) -> PublishedCheckpoint | None:
        """Advance the consumed-batch clock, including rejected AMP updates."""
        start_step, num_steps = self.start_step, self.num_steps
        published = None
        with rank_operation("start training"):
            self.on_train_begin()
            timer = TrainingTimer(
                start_step=start_step,
                num_steps=num_steps,
                disp_freq=self.disp_freq,
            )
        fout = self._open_reports()
        select_task = self.select_task
        for step in range(start_step, num_steps):
            task = select_task()
            step_result = self.train_step(task, step)
            if (
                step_result.train_results is not None
                and self.metric_accumulator is not None
                and self.rank_metrics is None
            ):
                self.metric_accumulator.add(
                    task.key,
                    step_result.display_metrics(),
                    available=step_result.available,
                )
            display_step = step + 1
            if display_step == num_steps and self.change_bias_after_training:
                self._change_bias_after_training()

            if self._should_display(display_step):
                if self.rank_metrics is not None:
                    self.rank_metrics.collect(
                        self.tasks, self.metric_accumulator, self._run_on_chief
                    )
                self._run_on_chief(
                    partial(self._display, step_result, timer, fout),
                    operation=f"training display at step {display_step}",
                )
                if self.metric_accumulator is not None:
                    self.metric_accumulator.reset()

            # Release the scalar diagnostics before full validation.
            del step_result
            published = self._finish_step(display_step)
            if self.profiler is not None:
                writing = (
                    self.profiler.current_action
                    == torch.profiler.ProfilerAction.RECORD_AND_SAVE
                )
                with (
                    rank_operation("write profiler trace") if writing else nullcontext()
                ):
                    self.profiler.step()

        with rank_operation("finish training reports"):
            self._log_average_step_time(timer)
        return published

    def _display(
        self,
        result: TrainStepResult,
        timer: TrainingTimer,
        fout: TextIO | None,
    ) -> None:
        """Report the interval without treating rejected updates as samples."""
        display_step = result.step + 1
        train, valid = self.collect_display_results(result)
        self.lcurve_writer.log_results(
            step=display_step,
            learning_rate=result.learning_rate,
            train_results=train,
            valid_results=valid,
        )
        interval = timer.record(display_step)
        log_interval(interval, timing=self.timing_in_training)
        self.tensorboard.write(interval, result.learning_rate, train, valid)
        if fout is None:
            return
        self.lcurve_writer.write_row(
            fout,
            step=display_step,
            learning_rate=result.learning_rate,
            train_results=train,
            valid_results=valid,
        )

    def collect_display_results(
        self, step_result: TrainStepResult
    ) -> tuple[TaskResults, TaskResults]:
        """Check the observed objectives on the chief at the display boundary."""
        step = step_result.step + 1
        train: TaskResults = {}
        valid: TaskResults = {}
        for key, task in self.tasks.items():
            if self.metric_accumulator is not None:
                stats = self.metric_accumulator.result(key)
            elif key == step_result.task_key and step_result.step_applied:
                stats = step_metrics(
                    task.loss.training_metrics,
                    step_result.display_metrics(),
                    available=step_result.available,
                )
            else:
                stats = step_metrics(task.loss.training_metrics)
            train[key] = metric_values(
                stats,
                step=step,
                phase="training",
                task=key,
                symm_virial=getattr(task.loss, "symm_virial", False),
            )

        # Validation covers every configured task, including those with no
        # successful optimizer update in the training window.
        validation = self._validation_metrics(step_result.learning_rate, step=step)
        for key, results in validation.items():
            valid[key] = (
                None
                if results is None
                else metric_values(
                    results,
                    step=step,
                    phase="validation",
                    task=key,
                    symm_virial=getattr(self.tasks[key].loss, "symm_virial", False),
                )
            )
        return train, valid

    def _validation_metrics(
        self, learning_rate: float, *, step: int | None = None
    ) -> dict[str, MetricResults | None]:
        """Evaluate sampled validation without advancing shared training readers."""
        validation = {
            id(task.validation_data)
            for task in self.tasks.values()
            if task.validation_data is not None
        }
        if not validation:
            return dict.fromkeys(self.tasks)
        shared = {
            key: task.training_data
            for key, task in self.tasks.items()
            if id(task.training_data) in validation
        }
        was_training = self.wrapper.training
        self.wrapper.eval()
        try:
            with preserve_training_streams(shared):
                return {
                    key: self.evaluate_validation(task, learning_rate, step=step)
                    for key, task in self.tasks.items()
                }
        finally:
            self.wrapper.train(was_training)

    def _open_reports(self) -> TextIO | None:
        """Propagate writer failures to every rank before the first forward."""
        if not self.display_in_training:
            return None
        stream = None

        def open_writers() -> None:
            nonlocal stream
            restart_step = self.start_step if self.restart_training else None
            if self.tensorboard.directory is not None:
                _close_on_exit(
                    self._step_resources, self.tensorboard.close, "TensorBoard"
                )
                self.tensorboard.open(restart_step, self.lcurve_writer.description)
            stream = self.lcurve_writer.open(
                Path(self.disp_file), restart_step=restart_step
            )
            _close_on_exit(self._step_resources, stream.close, "learning curve")
            if restart_step is not None:
                stream.write(f"# Restart from batch {restart_step}\n")

        self._run_on_chief(open_writers, operation="opening training reports")
        return stream

    def _should_display(self, display_step: int) -> bool:
        if not self.display_in_training:
            return False
        return display_step == 1 or (
            self.disp_freq > 0 and display_step % self.disp_freq == 0
        )

    def _should_save(self, display_step: int) -> bool:
        """Save at periodic boundaries and at the last consumed step."""
        return display_step == self.num_steps or (
            self.save_freq > 0 and display_step % self.save_freq == 0
        )

    def _log_average_step_time(self, timer: TrainingTimer) -> None:
        if self.rank != 0 or not self.timing_in_training:
            return
        message = timer.format_average()
        if message is not None:
            log.info(message)
