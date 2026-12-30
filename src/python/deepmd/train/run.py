# SPDX-License-Identifier: LGPL-3.0-or-later
"""Optimize, validate and checkpoint a collection of training tasks."""

from __future__ import (
    annotations,
)

import gc
import logging
import math
import time
from contextlib import (
    contextmanager,
)
from dataclasses import (
    dataclass,
)
from functools import (
    partial,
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

from deepmd.data.batch import (
    Prefetchable,
    next_training_batch,
    normalize_batch,
)
from deepmd.data.progress import (
    DATA_PROGRESS_CHECKPOINT_KEY,
    collect_training_data_progress,
    prepare_training_data_schedule,
    preserve_training_data_progress,
    restore_training_data_progress,
)
from deepmd.data.sampling import (
    compute_total_numb_batch,
)
from deepmd.execution.neighbor.contact_clamp import (
    active_contact_clamps,
    synchronize_contact_edges,
)
from deepmd.execution.programs.executor import (
    compile_tasks,
)
from deepmd.execution.programs.training import (
    CompileScope,
    bind_training,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.policy import (
    infer_compile_enabled,
    infer_env_defaults,
    scoped_env_defaults,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
)
from deepmd.loggers import (
    is_node_main_process,
)
from deepmd.train.batches import (
    Batch,
    BatchPrefetch,
    to_device,
)
from deepmd.train.objective import (
    ModelWrapper,
)
from deepmd.train.prepare.bias import (
    change_model_out_bias_by_task,
)
from deepmd.train.prepare.initialization import (
    bind_parameters,
    build_tasks,
    configure_neighbor_graph_method,
    initialize_statistics,
    prepare_task_configs,
)
from deepmd.train.progress.checkpoint import (
    CheckpointWriter,
    TrainingSource,
    optimizer_parameters,
)
from deepmd.train.progress.sampling import (
    bind_task_selection,
    capture_model_rng,
    make_task_rng,
    restore_model_rng,
    restore_task_rng,
    task_rng_checkpoint,
    task_rng_rank_state,
    task_sampling_mode,
    validate_task_rng_checkpoint,
)
from deepmd.train.progress.storage import (
    EMA_CHECKPOINT_KEY,
    build_checkpoint_stores,
    get_ema_checkpoint_prefix,
)
from deepmd.train.reporting.curve import (
    LearningCurveWriter,
    LossResults,
    TaskResults,
    TrainingTimer,
    log_interval,
)
from deepmd.train.reporting.metrics import (
    TrainingMetricAccumulator,
    ValidationMetricAccumulator,
    metric_available,
)
from deepmd.train.reporting.profiling import (
    TraceOutput,
)
from deepmd.train.reporting.summary import (
    log_hessian_precision,
    log_parameter_counts,
)
from deepmd.train.reporting.validation import (
    build_full_validators,
)
from deepmd.train.schedule import (
    resolve_step_schedule,
)
from deepmd.train.tasks import (
    DEFAULT_TASK_KEY,
    TrainingTask,
    training_readers,
)
from deepmd.train.update.amp import (
    TrainingAmpPolicy,
)
from deepmd.train.update.distributed import (
    ShardingPolicy,
    broadcast_model_stat,
    distribute,
    run_on_chief,
)
from deepmd.train.update.ema import (
    ModelEMA,
)
from deepmd.train.update.gradient import (
    NonFiniteGradGuard,
    clip_grad_norm_,
    compute_grad_norm_,
)
from deepmd.train.update.hybrid_muon import (
    HybridMuonOptimizer,
    parameter_roles,
)
from deepmd.train.update.learning_rate import (
    make_learning_rate_schedule,
)
from deepmd.train.update.optimizer import (
    create_optimizer,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Mapping,
    )

    from deepmd.train.prepare.inheritance import (
        FinetuneRuleItem,
    )

log = logging.getLogger(__name__)


@dataclass
class TrainStepResult:
    """Outcome of one training batch.

    The zero-based step counts consumed batches. A rejected update advances
    this clock but contributes no training metrics. The detached scalar
    ``train_results`` describe the forward pass before the parameter update.
    Interval averaging uses ``labels`` for per-metric availability. Neither
    requires a host read until display.
    """

    task_key: str
    step: int
    train_results: Mapping[str, Any] | None = None
    step_applied: bool = True
    labels: Mapping[str, Any] | None = None

    def display_metrics(self) -> Mapping[str, Any]:
        """Return detached metrics when the current batch needs reporting."""
        if self.train_results is None:
            raise RuntimeError("train_step did not return the metrics for display.")
        return self.train_results


def _check_total_rmse(
    metrics: LossResults | None, *, step: int, task: str, phase: str
) -> None:
    """Check the total RMSE independently of optional per-label diagnostics."""
    if metrics is None or "rmse" not in metrics:
        return
    value = metrics["rmse"]
    if not math.isfinite(value):
        reason = "NaN" if math.isnan(value) else "Infinity"
        raise RuntimeError(
            f"{reason} detected at batch {step}: {phase} RMSE for task {task!r} "
            f"is {value}."
        )


def _count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    """Count trainable and total parameter elements in a single traversal."""
    trainable = total = 0
    for parameter in model.parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
    return trainable, total


class Trainer:
    """Train one or more tasks in their configured order.

    Parameters
    ----------
    config : dict
        Normalized training configuration.
    source : TrainingSource or None
        Weights and optional state for initialization, restart or fine-tuning.
    finetune_links : dict or None
        Transfer rules keyed by target task.
    shared_links : dict or None
        Model components that share parameter identities across tasks.
    compute_neighbor_stats : bool
        Measure the neighbor statistics required by each task and record any
        estimated capacities in the normalized input.
    """

    _prefetch: BatchPrefetch | None = None

    def __init__(
        self,
        config: dict[str, Any],
        *,
        source: TrainingSource | None = None,
        finetune_links: dict[str, FinetuneRuleItem] | None = None,
        shared_links: dict | None = None,
        compute_neighbor_stats: bool = True,
    ) -> None:
        # NCCL object collectives and FSDP resolve the current device before
        # the first forward. Bind the selected ordinal before any collective.
        if env.DEVICE.type == "cuda":
            torch.cuda.set_device(env.DEVICE)
        self.restart_training = source is not None and source.mode == "restart"
        if source is not None and self.restart_training and not shared_links:
            shared_links = source.shared_links
        model_params = config["model"]
        training_params = config["training"]
        self.tensorboard_dir = (
            training_params.get("tensorboard_log_dir", "log")
            if training_params.get("tensorboard")
            else None
        )
        self.tensorboard_freq = training_params.get("tensorboard_freq", 1)
        if self.tensorboard_dir is not None and self.tensorboard_freq < 1:
            raise ValueError("tensorboard_freq must be positive")
        self.writer = None
        self._configured_data_seed = training_params.get("seed")
        validating_params = config.get("validating", {}) or {}

        # === Step 1. Resolve rank-local sampling and execution policies ===
        named = "model_dict" in model_params
        num_tasks = len(model_params["model_dict"]) if named else 1
        self.is_distributed = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if self.is_distributed else 0
        self.world_size = dist.get_world_size() if self.is_distributed else 1
        self.trace_output = TraceOutput.from_config(
            training_params, self.rank, self.world_size
        )
        self.profiler = None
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
        if (
            self.is_distributed
            and num_tasks > 1
            and self._configured_data_seed is None
            and self.task_sampling == "synchronized"
        ):
            self._task_rng.bit_generator.state = self._broadcast_value_from_rank0(
                self._task_rng.bit_generator.state if self.rank == 0 else None
            )
        self.sharding = ShardingPolicy.from_training_params(
            training_params, is_distributed=self.is_distributed, named=named
        )

        self.disp_file = training_params.get("disp_file", "lcurve.out")
        self.disp_freq = training_params.get("disp_freq", 1000)
        self.disp_avg = training_params.get("disp_avg", False)
        self.save_ckpt = training_params.get("save_ckpt", "model.ckpt")
        self.save_freq = training_params.get("save_freq", 1000)
        self.display_in_training = training_params.get("disp_training", True)
        self.timing_in_training = training_params.get("time_training", True)
        self.change_bias_after_training = bool(
            training_params.get("change_bias_after_training", False)
        )
        self.enable_compile = bool(training_params.get("enable_compile", False))
        self.training_amp = TrainingAmpPolicy(
            training_params.get("enable_amp"), env.DEVICE
        )

        # === Step 2. Bind readers, models and objectives in task order ===
        configs = prepare_task_configs(
            config,
            compute_neighbor_stats=compute_neighbor_stats,
            recorded=source.model_params
            if source is not None and source.mode == "restart"
            else None,
        )
        # Descriptor construction and the precision policy read the same
        # validation defaults, scoped to this training run.
        with scoped_env_defaults(infer_env_defaults(validating_params)):
            compile_infer = infer_compile_enabled()
            self.matmul_precision = MatmulPrecisionPolicy(
                enable_tf32=bool(training_params.get("enable_tf32", False)),
                device=env.DEVICE,
            )
            self.tasks = build_tasks(
                config,
                configs,
                source,
                rank=self.rank,
                world_size=self.world_size,
                distributed=self.is_distributed,
            )
        self.wrapper = ModelWrapper(
            self.tasks,
            model_params=config["model"],
            matmul_precision=self.matmul_precision,
        )
        if source is None and shared_links:
            self.wrapper.bind_calibration_parameters(shared_links)
        changed = initialize_statistics(
            self.wrapper,
            configs,
            source,
            finetune_links,
            amp=self.training_amp.dtype is not None,
            run_on_chief=self._run_on_chief,
            broadcast=self._broadcast_value_from_rank0,
        )
        self.start_step = self.wrapper.train_infos["step"]

        # === Step 3. Resolve the schedule against the restored data layout ===
        run_state = source.run_state if source is not None else {}
        data_progress = self._prepare_data_progress(
            run_state.get(DATA_PROGRESS_CHECKPOINT_KEY),
            reset=training_params.get("reset_data_progress", False),
        )
        schedule = resolve_step_schedule(
            training_params,
            multi_task=named,
            tasks=self.tasks,
            epoch_length=self._epoch_length,
            broadcast=self._broadcast_value_from_rank0,
            rank=self.rank,
        )
        self.num_steps = schedule.num_steps
        self.training_amp.bind_steps(self.num_steps)
        self.select_task = bind_task_selection(
            self.tasks, schedule.model_prob, self._task_rng
        )

        # num_steps is final here, so a retention ratio can be converted into an
        # absolute keep count once.
        self.ckpt_store, self.ema_ckpt_store = build_checkpoint_stores(
            training_params,
            num_steps=self.num_steps,
            ema_prefix=get_ema_checkpoint_prefix(self.save_ckpt),
            rank=self.rank,
            run_on_chief=self._run_on_chief,
        )

        self.default_best_dir = (
            self.ckpt_store.directory / (self.ckpt_store.prefix.name + ".best")
            if training_params.get("save_dir")
            else self.ckpt_store.prefix.parent
        )

        self.lr_schedule = make_learning_rate_schedule(
            config["learning_rate"], self.num_steps
        )

        self.gradient_max_norm = training_params.get("gradient_max_norm", 0.0)
        self.nonfinite_grad_guard = NonFiniteGradGuard()

        # === Step 4. Bind parameter identities before sharding ===
        shared_links = bind_parameters(
            self.wrapper,
            configs,
            source,
            finetune_links,
            shared_links,
            changed=changed,
            distributed=self.is_distributed,
            run_on_chief=self._run_on_chief,
        )
        # A survey of the target data supersedes any source checkpoint's
        # minimum distance, including when the pretraining data differ.
        for key, spec in configs.items():
            if spec.min_nbor_dist is not None:
                self.tasks[key].model.min_nbor_dist = spec.min_nbor_dist
        self._contact_clamps = active_contact_clamps(self.wrapper)
        parameters = optimizer_parameters(self.wrapper)
        if source is not None:
            source.validate_parameters(self.wrapper, parameters)
        optimizer_params = config["optimizer"]
        roles = (
            parameter_roles(self.wrapper)
            if optimizer_params.get("type") == "HybridMuon"
            else ()
        )
        self._element_rows = None
        if self.is_distributed:
            self.wrapper, self._element_rows = distribute(
                self.wrapper, self.sharding, env.DEVICE
            )
            if self.sharding.enabled:
                log.info(self.sharding.describe())

        # === Step 5. Restore the optimizer and successful-update clocks ===
        live_parameters = list(self.wrapper.parameters())
        # LambdaLR multiplies each group's initial rate by the scheduled
        # factor. A warmup can start at zero, so the base must stay nonzero.
        initial_lr = float(self.lr_schedule.start_lr)
        self.optimizer = create_optimizer(
            self.wrapper,
            live_parameters,
            optimizer_params,
            self.sharding,
            initial_lr=initial_lr,
            roles=roles,
            multiple_tasks=len(self.tasks) > 1,
            checkpoint=run_state["optimizer"] if self.restart_training else None,
        )
        self._step_parameters = [p for p in live_parameters if p.requires_grad]
        self._local_optimizer = (
            self.optimizer.optim if self.sharding.stage == 1 else self.optimizer
        )
        self._defer_clipping = (
            isinstance(self._local_optimizer, HybridMuonOptimizer)
            and not self.sharding.shards_parameters
            and env.DEVICE.type == "cuda"
            and self.gradient_max_norm > 0
        )
        self._last_train_lr: tuple[int, float] | None = None
        self._set_training_precision(self.start_step)
        self.training_amp.restore(run_state.get("grad_scaler"))
        if self.rank == 0 and env.DEVICE.type == "cuda":
            log_hessian_precision(
                self.tasks,
                amp_dtype=self.training_amp.dtype,
                matmul_precision=self.matmul_precision.train_precision,
            )
        # The scheduler counts successful updates. The AMP cutoff and data
        # cursor use the number of consumed batches, including skipped steps.
        scheduler_step = run_state.get("scheduler_step", self.start_step)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lambda step: self.lr_schedule.value(step) / initial_lr,
            last_epoch=scheduler_step - 1,
        )

        # The shadow tracks the raw models, whose parameter tensors the compiled
        # graphs keep sharing, so it is unaffected by compilation below.
        self.model_ema = (
            ModelEMA(
                self._unwrapped.branches,
                decay=float(training_params.get("ema_decay", 0.999)),
                state=run_state.get(EMA_CHECKPOINT_KEY),
            )
            if training_params.get("enable_ema")
            else None
        )

        self._configure_metrics()
        validation_readers = {}
        if (
            self.rank == 0
            and self.display_in_training
            and not self.sharding.shards_parameters
        ):
            validation_readers = {
                key: (configs[key].validation_data_params, task.validation_data)
                for key, task in self.tasks.items()
                if task.validation_data is not None
            }
        if source is not None and (
            run_state.get("training_metrics") or run_state.get("validation_progress")
        ):
            self._run_on_chief(
                partial(
                    source.restore_display,
                    self.metric_accumulator,
                    validation_readers if data_progress is not None else {},
                    device=env.DEVICE,
                ),
                operation="restoring learning curve progress",
            )
        self.checkpoints = CheckpointWriter(
            wrapper=self._unwrapped,
            optimizer=self.optimizer,
            parameters=parameters,
            sharding=self.sharding,
            rank=self.rank,
            amp=self.training_amp,
            scheduler=self.scheduler,
            ema=self.model_ema,
            training_metrics=self.metric_accumulator,
            validation_readers=validation_readers,
        )

        # === Step 6. Bind execution and validation to the live parameters ===
        configure_neighbor_graph_method(
            self.tasks, training_params.get("neighbor_graph_method", "auto")
        )
        for key, task in self.tasks.items():
            with self._training_context(key):
                task.training_plan = bind_training(
                    task.model, env.DEVICE, request=task.request
                )
        if self.enable_compile:
            compile_opts = training_params.get("compile_options", {})
            if compile_opts:
                log.info("torch.compile options: %s", compile_opts)
            executors = compile_tasks(
                self._unwrapped.model,
                {key: task.training_plan for key, task in self.tasks.items()},
                compile_opts=compile_opts,
                compile_eval=compile_infer,
                shared_links=shared_links,
            )
            for key, executor in executors.items():
                self.tasks[key].executor = executor

        self.full_validator, self.ema_full_validator = build_full_validators(
            wrapper=self._unwrapped,
            validating_params=validating_params,
            num_steps=self.num_steps,
            rank=self.rank,
            restart_training=self.restart_training,
            checkpoint_dir=Path(
                validating_params.get("save_best_dir") or self.default_best_dir
            ),
            model_ema=self.model_ema,
            sharding=self.sharding,
        )
        self.trace_output.check_paths(
            Path(self.disp_file),
            Path(source.path) if source is not None else None,
            stores=(self.ckpt_store, self.ema_ckpt_store),
            validators=(self.full_validator, self.ema_full_validator),
        )
        if is_node_main_process(self.rank):
            log_parameter_counts(
                {
                    key: _count_parameters(task.model)
                    for key, task in self.tasks.items()
                },
                multi_task=named,
            )

        # Statistics and setup can read batches. Resume the consumed stream
        # only after every speculative read has completed.
        restore_training_data_progress(training_readers(self.tasks), data_progress)
        restore_model_rng(
            run_state.get(DATA_PROGRESS_CHECKPOINT_KEY),
            env.DEVICE,
            rank=self.rank,
            world_size=self.world_size,
        )

    def _configure_metrics(self) -> None:
        self.metric_accumulator = None
        if self.rank == 0 and self.display_in_training and self.disp_avg:
            self.metric_accumulator = TrainingMetricAccumulator(
                {k: task.loss.training_metric_names for k, task in self.tasks.items()},
                {k: task.loss.metric_labels for k, task in self.tasks.items()},
                disp_freq=self.disp_freq,
            )
        self.lcurve_writer = LearningCurveWriter(
            symm_virial_tasks=[
                key
                for key, task in self.tasks.items()
                if getattr(task.loss, "symm_virial", False)
            ]
        )

    # ------------------------------------------------------------------
    # Data helpers
    # ------------------------------------------------------------------

    def get_data(
        self,
        is_train: bool = True,
        task_key: str = DEFAULT_TASK_KEY,
    ) -> Batch:
        """Fetch model inputs and labels for one task.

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
        data_sys = task.training_data if is_train else task.validation_data
        if data_sys is None:
            return Batch({}, {})
        if is_train and self._prefetch is not None:
            pending = self._prefetch.take()
            if pending is not None:
                return pending

        batch = (
            next_training_batch(
                data_sys,
                filter_enabled=task.filter_enabled,
                task_key=task_key,
            )
            if is_train
            else normalize_batch(data_sys.get_batch())
        )
        return to_device(batch)

    def _epoch_length(self, model_key: str) -> int:
        """Return the steps this rank takes during one epoch of a task.

        Parameters
        ----------
        model_key : str
            Key of the task whose training data is measured.

        Returns
        -------
        int
            Nominal number of optimizer steps in one training epoch.

        Notes
        -----
        The epoch length is ``ceil(max_i(local_batches[i] / sys_probs[i]))``.
        Each LMDB contributes its sampler's rank-local workload, including
        its own distributed padding. Replicated NumPy readers contribute
        their global batch counts divided by world size. Size-based sampling
        uses global source sizes without per-rank padding; uniform sampling
        corrects for each native stream's rank-averaged batch frame count.
        This scheduled workload differs from a replicated reader's pass length,
        which is exposed separately through ``get_batch_pass_length``.
        """
        data = self.tasks[model_key].training_data
        return compute_total_numb_batch(
            data.get_epoch_batch_counts(self.world_size), data.sys_probs
        )

    # ------------------------------------------------------------------
    # Distribution helpers
    # ------------------------------------------------------------------

    @property
    def _unwrapped(self) -> ModelWrapper:
        """Return the raw ModelWrapper, unwrapping DDP if active."""
        if hasattr(self.wrapper, "module"):
            return self.wrapper.module
        return self.wrapper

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
        """Return rank 0's copy of ``value`` on every rank.

        Unseeded task-selection RNG state must agree across ranks at startup.
        Epoch lengths round a quotient of sampling probabilities that is often
        an exact integer in real arithmetic, so a last-bit difference between
        ranks -- as reduction kernels dispatched for different CPU features
        produce -- flips the rounded result and hence ``num_steps``. Ranks that
        disagree on ``num_steps`` also disagree on the full-validation start
        step and deadlock on mismatched collective calls, so the whole world
        adopts rank 0's value.
        """
        if not self.is_distributed:
            return value
        holder = [value]
        dist.broadcast_object_list(holder, src=0, device=env.DEVICE)
        return holder[0]

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _collect_data_progress(self) -> dict[str, Any]:
        """Gather compact rank-local progress only at a checkpoint boundary."""
        local_progress = collect_training_data_progress(training_readers(self.tasks))
        local_progress["model_rng"] = capture_model_rng(env.DEVICE)
        sampling = self.task_sampling
        local_progress.update(task_rng_rank_state(sampling, self._task_rng))
        ranks: list[Any] = [local_progress]
        if self.is_distributed:
            ranks = [None] * self.world_size
            dist.all_gather_object(ranks, local_progress)
        return task_rng_checkpoint(
            sampling, self._configured_data_seed, self._task_rng, ranks
        )

    def _prepare_data_progress(
        self, progress: Mapping[str, Any] | None, *, reset: bool = False
    ) -> Mapping[str, Any] | None:
        """Bind this rank's initial sampling rules and return its saved cursors.

        An explicit reset or a topology change keeps all freshly initialized
        streams together. The task RNG is independent of setup and data reads.
        """
        if progress is None:
            return None
        sampling = self.task_sampling
        saved_world_size, ranks = validate_task_rng_checkpoint(
            progress, sampling=sampling, reset=reset
        )
        if reset:
            if self.rank == 0:
                log.warning(
                    "training.reset_data_progress is true. Model, optimizer and "
                    "step are restored, but training data order and selection "
                    "RNG restart from their newly initialized state. Batches "
                    "may repeat; exact data-order continuation is unavailable."
                )
            return None
        if saved_world_size != self.world_size:
            # Model/optimizer/step restart has always allowed a new topology.
            # Rank-local cursors cannot be remapped safely, particularly after
            # filtering, so retain the freshly initialized data and RNG instead.
            if self.rank == 0:
                log.warning(
                    "Checkpoint world size changed from %d to %d. Model, optimizer "
                    "and step are restored, but training data order and selection "
                    "RNG restart from their newly initialized state; exact "
                    "data-order continuation is unavailable.",
                    saved_world_size,
                    self.world_size,
                )
            return None
        task_rng = restore_task_rng(
            progress,
            seed=self._configured_data_seed,
            rank=self.rank,
        )
        local_progress = ranks[self.rank]
        prepare_training_data_schedule(training_readers(self.tasks), local_progress)
        self._task_rng = task_rng
        return local_progress

    def ensure_finite_gradients_for_checkpoint(self) -> None:
        """Check the accumulated gradient norm on all ranks before publication."""
        self.nonfinite_grad_guard.raise_if_nonfinite(
            self.wrapper.named_parameters, synchronize=self.is_distributed
        )

    def save_checkpoint(self, step: int) -> None:
        self.ensure_finite_gradients_for_checkpoint()
        self.checkpoints.publish(
            step,
            self._collect_data_progress(),
            self.ckpt_store,
            self.ema_ckpt_store,
            self._run_on_chief,
        )

    def _set_training_precision(self, step: int) -> None:
        self.training_amp.set_step(step)
        if self.training_amp.dtype is torch.float32:
            self.matmul_precision.train_precision = "highest"

    @contextmanager
    def _training_context(self, task_key: str) -> Iterator[None]:
        """Keep the objective's precision active through its parameter pullback."""
        method = self.tasks[task_key].hessian_method
        if method is not None:
            with self.matmul_precision.projected(method):
                yield
        elif self.training_amp.dtype is None:
            yield
        else:
            with (
                self.training_amp.applied(),
                self.matmul_precision.applied(training=True),
            ):
                yield

    def _switch_training_precision(self, step: int) -> None:
        self._set_training_precision(step)
        if self._prefetch is not None:
            self._prefetch.reset_planner()
        executors = [task.executor for task in self.tasks.values() if task.executor]
        if executors:
            for executor in executors:
                executor.discard_training_graph()
            gc.collect()
            if env.DEVICE.type == "cuda":
                torch.cuda.empty_cache()
            self._precompile_outside_collectives(step)

    @torch.compiler.disable
    def _optimizer_step(self) -> bool:
        """Unscale the global gradient and advance clocks only on a successful update."""
        scaler = self.training_amp.scaler
        local = self._local_optimizer
        # This choice must be independent of the local ZeRO partition. A
        # skipped optimizer update still participates in every rank broadcast.
        fused = scaler is not None and self._defer_clipping
        if scaler is not None and not fused:
            scaler.unscale_(self.optimizer)
        norm = scale = skip = None
        if self._defer_clipping:
            norm, scale = compute_grad_norm_(
                self._step_parameters,
                self.gradient_max_norm,
                loss_scale=self.training_amp.device_scale() if fused else None,
            )
            if fused:
                skip = self.training_amp.record_norm(norm, scale)
            local.set_next_grad_scale(scale, skip)
        elif self.gradient_max_norm > 0:
            norm = clip_grad_norm_(
                self._step_parameters,
                self.gradient_max_norm,
                stable=not self.sharding.shards_parameters,
            )
        try:
            if scaler is None or fused:
                self.optimizer.step()
            else:
                scaler.step(self.optimizer)
        finally:
            if scale is not None:
                local.set_next_grad_scale(None)
        if scaler is not None and not fused and not self.training_amp.update_scale():
            return False
        if self.model_ema is not None:
            self.model_ema.update(skip)
        if fused and not self.training_amp.finish_update():
            return False
        if norm is not None:
            self.nonfinite_grad_guard.update(norm)
        elif scaler is None:
            self.nonfinite_grad_guard.check_local(self._step_parameters)
        self.scheduler.step()
        return True

    @contextmanager
    def _warmup_context(self) -> Iterator[None]:
        """Keep speculative training forwards out of data, random and contact histories."""
        records = [(m, m.contacts.clone()) for m in self._contact_clamps]
        devices = [env.DEVICE] if env.DEVICE.type == "cuda" else []
        with (
            preserve_training_data_progress(training_readers(self.tasks)),
            torch.random.fork_rng(devices=devices),
        ):
            try:
                yield
            finally:
                for clamp, contacts in records:
                    clamp.adopt(contacts)

    def _precompile_outside_collectives(self, step: int | None = None) -> None:
        """Trigger every training-graph compilation before the first collective.

        The first optimization step both compiles the model and joins the
        first gradient all-reduce. Compilation of the larger configurations
        runs for tens of minutes with unbounded variance across ranks (GEMM
        autotuning benchmarks on each rank's own device), so a rank still
        compiling while its peers sit in that all-reduce trips the NCCL
        watchdog and aborts the job. One forward and backward per task on the
        *inner* module therefore runs first: the compiled artifacts are keyed
        by the module and its input shapes, so warming them there is what the
        optimization step reuses. ``torch.autograd.grad`` compiles the same
        backward without accumulating parameter gradients; the reducer hooks
        attached to ``AccumulateGrad`` therefore remain dormant. A rendezvous
        store barrier (which has no watchdog) then aligns the ranks before the
        first real step.
        """
        if not self.enable_compile:
            return
        if not (dist.is_available() and dist.is_initialized()):
            return
        if not isinstance(self.wrapper, torch.nn.parallel.DistributedDataParallel):
            return
        tasks = [
            task
            for task in self.tasks.values()
            if task.training_plan.scope is not CompileScope.NONE
        ]
        if not tasks:
            return
        log.info(
            "Compiling training graphs before the first collective.",
            extra={"rank_scope": "all"},
        )
        start = time.time()
        inner = self._unwrapped
        with self._warmup_context():
            for task in tasks:
                input_dict, label_dict = self.get_data(is_train=True, task_key=task.key)
                with self._training_context(task.key):
                    loss, _, _ = inner(
                        **input_dict,
                        cur_lr=self.scheduler.get_last_lr()[0],
                        label=label_dict,
                        task_key=task.key,
                    )
                    torch.autograd.grad(loss, self._step_parameters, allow_unused=True)
        if env.DEVICE.type == "cuda":
            torch.cuda.synchronize(env.DEVICE)
        log.info(
            "Training graphs ready in %.1f s; waiting for the other ranks.",
            time.time() - start,
            extra={"rank_scope": "all"},
        )
        store = dist.distributed_c10d._get_default_store()
        key = f"deepmd/precompile_ready/{self.start_step if step is None else step}"
        world_size = dist.get_world_size()
        ready = int(store.add(key, 1))
        while ready < world_size:
            time.sleep(2)
            ready = int(store.add(key, 0))
        log.info("All %d ranks compiled; entering the optimization loop.", world_size)

    def run(self) -> None:
        """Run the training loop with the configured tasks."""
        log.info("Start to train %d steps.", self.num_steps)
        try:
            self._precompile_outside_collectives()
            self._run_steps()
            if self.change_bias_after_training and self.num_steps > self.start_step:
                self._change_bias_after_training()
                self.save_checkpoint(self.num_steps)
        finally:
            if self._prefetch is not None:
                self._prefetch.close()
                self._prefetch = None
            self._close_data_systems()
        if self.rank == 0:
            log.info(f"Trained model has been saved to: {self.save_ckpt}")

    def _close_data_systems(self) -> None:
        """Release each distinct reader once, including asynchronous pipelines."""
        closed: set[int] = set()
        for task in self.tasks.values():
            for data in (task.training_data, task.validation_data):
                if data is None or id(data) in closed:
                    continue
                closed.add(id(data))
                close = getattr(data, "close", None)
                if close is not None:
                    close()

    def _change_bias_after_training(self) -> None:
        self._run_on_chief(
            partial(change_model_out_bias_by_task, self.tasks.values()),
            operation="output bias calibration",
        )
        if self.is_distributed:
            for task in self.tasks.values():
                broadcast_model_stat(task.model)

    def run_full_validation(self, *, display_step: int) -> None:
        """Rank live and averaged weights at the same consumed-batch count."""
        if self.full_validator is None and self.ema_full_validator is None:
            return

        def prepare_live() -> dict[str, Any]:
            self.ensure_finite_gradients_for_checkpoint()
            return {"data_progress": self._collect_data_progress()}

        # A restartable snapshot records both validation rankings for this step.
        for validator, save, prepare in (
            (
                self.ema_full_validator,
                self.checkpoints.write_ema,
                self.ensure_finite_gradients_for_checkpoint,
            ),
            (self.full_validator, self.checkpoints.write, prepare_live),
        ):
            if validator is not None:
                validator.run(
                    display_step=display_step,
                    save_checkpoint=save,
                    prepare_checkpoint=prepare,
                )

    def on_train_begin(self) -> None:
        """Switch the wrapper to training mode."""
        self.wrapper.train()
        if self.tensorboard_dir is not None:
            self._last_event_time = time.monotonic()
            if self.rank == 0:
                from torch.utils.tensorboard import (
                    SummaryWriter,
                )

                self.writer = SummaryWriter(
                    log_dir=self.tensorboard_dir,
                    purge_step=self.start_step + 1,
                )
        self.profiler = self.trace_output.create_profiler(
            self.num_steps - self.start_step, device=env.DEVICE
        )
        if self.profiler is not None:
            self.profiler.start()

        # Only a deterministic queued decode can run ahead of task selection,
        # filtering and data-source RNG draws.
        if (
            env.DEVICE.type != "cuda"
            or len(self.tasks) > 1
            or self.sharding.shards_parameters
        ):
            return
        task = next(iter(self.tasks.values()))
        data = task.training_data
        if isinstance(data, Prefetchable) and not task.filter_enabled:
            self._prefetch = BatchPrefetch(
                data, task.model, distributed=self.is_distributed
            )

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

    def on_train_end(self) -> None:
        try:
            if self.profiler is not None:
                self._close_resource(self.profiler.stop, "profiler")
        finally:
            self.profiler = None
            writer, self.writer = self.writer, None
            if writer is not None:
                self._close_resource(writer.close, "writer")

    def _close_resource(self, close: Callable[[], None], name: str) -> None:
        """Keep the first failure while releasing all training resources."""
        try:
            close()
        except (OSError, RuntimeError, ValueError):
            if not self._training_failed:
                self._training_failed = True
                raise
            log.exception("Could not close the training %s", name)

    def _write_train_event(
        self, task_key: str, step: int, metrics: dict[str, Any], lr: float
    ) -> None:
        records = [(task_key, metrics)]
        if self.is_distributed:
            records = [None] * self.world_size if self.rank == 0 else None
            dist.gather_object((task_key, metrics), records, dst=0)
        if self.writer is None:
            return
        grouped = {}
        for task_name, rank_values in records:
            for key, value in rank_values.items():
                grouped.setdefault((task_name, key), []).append(value)
        for (task_name, key), samples in grouped.items():
            self.writer.add_scalar(f"{task_name}/train/{key}", np.mean(samples), step)
        self.writer.add_scalar("train/learning_rate", lr, step)
        now = time.monotonic()
        self.writer.add_scalar(
            "train/interval_seconds", now - self._last_event_time, step
        )
        self._last_event_time = now

    def train_step(self, task: TrainingTask, step: int) -> TrainStepResult:
        """Run one optimizer step."""
        task_key = task.key
        self.optimizer.zero_grad(set_to_none=True)
        switching = step == self.training_amp.cutoff_step and step > self.start_step
        if switching:
            self._switch_training_precision(step)
        cur_lr_sched = self.scheduler.get_last_lr()[0]
        self._last_train_lr = (step, cur_lr_sched)
        batch = self.get_data(is_train=True, task_key=task_key)
        if self._prefetch is not None:
            self._prefetch.prepare(batch)
        if self._element_rows is not None:
            self._element_rows.observe(batch.inputs["atype"])
        if (
            self._prefetch is not None
            and not switching
            and self._prefetch.can_overlap
            and self._can_prefetch(step)
        ):
            self._prefetch.submit()
        with self._training_context(task_key):
            loss, more_loss, _ = self.wrapper(
                **batch.inputs,
                cur_lr=cur_lr_sched,
                label=batch.labels,
                task_key=task_key,
            )
            scaler = self.training_amp.scaler
            (loss if scaler is None else scaler.scale(loss)).backward()
        if self._prefetch is not None:
            self._prefetch.mark_backward()

        # The scaler reads its updated value on the host. Sample the backward
        # backlog before that synchronization when FP16 is active.
        if self._prefetch is not None and scaler is not None:
            self._prefetch.observe_overlap()
        step_applied = self._optimizer_step()
        if self._prefetch is not None and scaler is None:
            self._prefetch.observe_overlap()
        if self.is_distributed and self._contact_clamps:
            synchronize_contact_edges(self._contact_clamps)
        if (
            step_applied
            and self.tensorboard_dir is not None
            and (step == 0 or (step + 1) % self.tensorboard_freq == 0)
        ):
            fields = task.loss.metric_labels
            event = {
                key: float(value)
                for key, value in more_loss.items()
                if "l2_" not in key and metric_available(fields, key, batch.labels)
            }
            self._write_train_event(task_key, step + 1, event, cur_lr_sched)
        return TrainStepResult(
            task_key=task_key,
            step=step,
            step_applied=step_applied,
            labels=batch.labels if self.metric_accumulator is not None else None,
            train_results=(
                {key: value for key, value in more_loss.items() if "l2_" not in key}
                if step_applied
                and (
                    self.metric_accumulator is not None
                    or self._should_display(step + 1)
                )
                else None
            ),
        )

    def evaluate_validation(
        self,
        task: TrainingTask,
        step: int,
    ) -> dict[str, float] | None:
        """Evaluate validation loss terms for one task.

        Sharded parameters are gathered by the forward itself, which makes it
        a collective operation, while the display runs on the chief alone.
        Both sampled and full validation require unsharded parameters.
        """
        if task.validation_data is None or self.sharding.shards_parameters:
            return None

        metrics = ValidationMetricAccumulator(task.loss)
        for _ii in range(task.valid_numb_batch):
            val_input, val_label = self.get_data(is_train=False, task_key=task.key)
            if not val_input:
                break
            _vloss, vmore, masks = self._unwrapped(
                **val_input,
                cur_lr=self.learning_rate(step),
                label=val_label,
                task_key=task.key,
            )
            metrics.add(
                {
                    key: value.detach().double() if torch.is_tensor(value) else value
                    for key, value in vmore.items()
                    if "l2_" not in key
                },
                val_input,
                labels=val_label,
                masks=masks,
            )
            del _vloss, vmore, masks
        valid_results = metrics.average()
        if self.writer is not None:
            for key, value in valid_results.items():
                self.writer.add_scalar(f"{task.key}/validation/{key}", value, step + 1)
        return valid_results

    def learning_rate(self, step: int) -> float:
        """Report the rate used by the current batch even after skipped updates."""
        if self._last_train_lr is not None and self._last_train_lr[0] == step:
            return float(self._last_train_lr[1])
        return float(self.lr_schedule.value(step))

    def _run_steps(self) -> None:
        """Advance the consumed-batch clock, including rejected AMP updates."""
        start_step, num_steps = self.start_step, self.num_steps
        fout: TextIO | None = None
        # Only this loop owns failures raised during resource cleanup.
        self._training_failed = True
        try:
            self.on_train_begin()
            fout = self._open_learning_curve()
            timer = TrainingTimer(
                start_step=start_step,
                num_steps=num_steps,
                disp_freq=self.disp_freq,
            )
            select_task = self.select_task
            for step in range(start_step, num_steps):
                task = select_task()
                step_result = self.train_step(task, step)
                if step_result.step_applied and self.metric_accumulator is not None:
                    self.metric_accumulator.add(
                        task.key,
                        step_result.display_metrics(),
                        labels=step_result.labels,
                    )
                display_step = step + 1

                if self._should_display(display_step):
                    self._run_on_chief(
                        partial(self._display, step_result, timer, fout),
                        operation=f"training display at step {display_step}",
                    )
                    if self.metric_accumulator is not None:
                        self.metric_accumulator.reset()

                # Release batch storage before validation or the next forward.
                del step_result
                self.run_full_validation(display_step=display_step)

                # Each rank contributes its own consumed cursor, even in
                # replicated training without optimizer sharding.
                if self._should_save(display_step):
                    self.save_checkpoint(display_step)
                if self.profiler is not None:
                    self.profiler.step()

            self._log_average_step_time(timer)
            self._training_failed = False
        finally:
            try:
                if fout is not None:
                    self._close_resource(fout.close, "learning curve")
            finally:
                self.on_train_end()

    def _display(
        self,
        result: TrainStepResult,
        timer: TrainingTimer,
        fout: TextIO | None,
    ) -> None:
        """Report the interval without treating rejected updates as samples."""
        display_step = result.step + 1
        train, valid = self.collect_display_results(result)
        lr = self.learning_rate(result.step)
        self.lcurve_writer.log_results(
            step=display_step,
            learning_rate=lr,
            train_results=train,
            valid_results=valid,
        )
        log_interval(timer.record(display_step), timing=self.timing_in_training)
        if fout is None:
            return
        self.lcurve_writer.write_row(
            fout,
            step=display_step,
            learning_rate=lr,
            train_results=train,
            valid_results=valid,
        )

    def collect_display_results(
        self, step_result: TrainStepResult
    ) -> tuple[TaskResults, TaskResults]:
        """Check the observed objectives on the chief at the display boundary."""
        step = step_result.step
        train: TaskResults = {}
        sampled = set()
        for key, task in self.tasks.items():
            if self.metric_accumulator is not None:
                train[key] = self.metric_accumulator.average(key)
                if self.metric_accumulator.count(key):
                    sampled.add(key)
                continue
            current: Mapping[str, Any] = {}
            if key == step_result.task_key and step_result.step_applied:
                current = step_result.display_metrics()
                sampled.add(key)
            train[key] = {
                name: float(current.get(name, math.nan))
                for name in task.loss.training_metric_names
            }

        # Validation samples every configured task, including those with no
        # successful optimizer update in the training window.
        valid = self._validation_metrics(step)
        for key in self.tasks:
            if key in sampled:
                _check_total_rmse(train[key], step=step + 1, task=key, phase="training")
            _check_total_rmse(valid[key], step=step + 1, task=key, phase="validation")
        return train, valid

    def _validation_metrics(self, step: int) -> TaskResults:
        """Evaluate sampled validation without advancing shared training readers."""
        validation = {
            id(task.validation_data)
            for task in self.tasks.values()
            if task.validation_data is not None
        }
        if not validation or self.sharding.shards_parameters:
            return dict.fromkeys(self.tasks)
        shared = {
            key: task.training_data
            for key, task in self.tasks.items()
            if id(task.training_data) in validation
        }
        was_training = self.wrapper.training
        self.wrapper.eval()
        try:
            with preserve_training_data_progress(shared):
                return {
                    key: self.evaluate_validation(task, step)
                    for key, task in self.tasks.items()
                }
        finally:
            self.wrapper.train(was_training)

    def _open_learning_curve(self) -> TextIO | None:
        """Keep peers out of the first forward if the chief cannot open the file."""
        if not self.display_in_training:
            return None
        stream = None

        def open_curve() -> None:
            nonlocal stream
            stream = self.lcurve_writer.open(
                Path(self.disp_file),
                append=self.restart_training or self.start_step > 0,
            )

        self._run_on_chief(open_curve, operation="opening the learning curve")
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
