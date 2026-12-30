# SPDX-License-Identifier: LGPL-3.0-or-later
"""Optimize, validate and checkpoint a collection of training tasks."""

from __future__ import (
    annotations,
)

import gc
import logging
import time
from contextlib import (
    contextmanager,
)
from copy import (
    deepcopy,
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

from deepmd.config.multi_task import (
    get_case_embd_config,
)
from deepmd.data.batch import (
    normalize_batch,
)
from deepmd.data.group import (
    epoch_batch_counts,
)
from deepmd.data.lmdb.system import (
    LmdbDataSystem,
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
from deepmd.dpmodel.loss import (
    EnergyLoss,
    EnergySpinLoss,
)
from deepmd.dpmodel.loss.factory import (
    build_loss,
)
from deepmd.dpmodel.model.base_model import (
    graph_model,
    model_uses_bounded_neighbors,
)
from deepmd.execution.model import (
    compile_tasks,
)
from deepmd.execution.neighbor.contact_clamp import (
    active_contact_clamps,
    synchronize_contact_edges,
)
from deepmd.execution.policy import (
    infer_compile_enabled,
    infer_env_defaults,
    scoped_env_defaults,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
)
from deepmd.execution.training import (
    CompileScope,
    bind_training,
)
from deepmd.loggers import (
    is_node_main_process,
)
from deepmd.loggers.training import (
    log_parameter_counts,
)
from deepmd.model import (
    get_model,
)
from deepmd.train import (
    count_parameters,
)
from deepmd.train.amp import (
    TrainingAmpPolicy,
)
from deepmd.train.batches import (
    Batch,
    BatchPlanner,
    BatchPrefetch,
    to_device,
)
from deepmd.train.bias import (
    change_model_out_bias_by_task,
)
from deepmd.train.checkpoint import (
    CheckpointWriter,
    TrainingSource,
    capture_model_rng,
    optimizer_parameters,
    restore_model_rng,
)
from deepmd.train.curve import (
    LearningCurveWriter,
    LossResults,
    TaskResults,
    TrainStepResult,
    log_interval,
)
from deepmd.train.data import (
    DEFAULT_TASK_KEY,
    TaskSampler,
    TrainingTask,
    TrainingTaskConfig,
    iter_training_task_configs,
    load_readers,
    next_training_batch,
    print_data_summaries,
    training_readers,
)
from deepmd.train.distributed import (
    broadcast_model_stat,
    distribute,
    run_on_chief,
)
from deepmd.train.ema import (
    ModelEMA,
)
from deepmd.train.ema_paths import (
    EMA_CHECKPOINT_KEY,
    get_ema_checkpoint_prefix,
)
from deepmd.train.gradient import (
    NonFiniteGradGuard,
    clip_grad_norm_,
    compute_grad_norm_,
)
from deepmd.train.initialization import (
    bind_parameters,
    initialize_statistics,
)
from deepmd.train.learning_rate import (
    make_learning_rate_schedule,
)
from deepmd.train.metrics import (
    TrainingMetricAccumulator,
    ValidationMetricAccumulator,
    metric_available,
)
from deepmd.train.optimizer.factory import (
    create_optimizer,
)
from deepmd.train.optimizer.hybrid_muon import (
    HybridMuonOptimizer,
    parameter_roles,
)
from deepmd.train.profiling import (
    TraceOutput,
)
from deepmd.train.schedule import (
    resolve_step_schedule,
)
from deepmd.train.sharding import (
    ShardingPolicy,
)
from deepmd.train.storage import (
    build_checkpoint_stores,
)
from deepmd.train.task_sampling import (
    make_task_rng,
    restore_task_rng,
    task_rng_checkpoint,
    task_rng_rank_state,
    task_sampling_mode,
    validate_task_rng_checkpoint,
)
from deepmd.train.timing import (
    TrainingTimer,
)
from deepmd.train.validation import (
    build_full_validators,
)
from deepmd.train.wrapper import (
    ModelWrapper,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Mapping,
    )

    from deepmd.train.inheritance import (
        FinetuneRuleItem,
    )
    from deepmd.train.selection import (
        FullValidator,
    )

log = logging.getLogger(__name__)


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
    """

    _prefetch: BatchPrefetch | None = None

    def __init__(
        self,
        config: dict[str, Any],
        *,
        source: TrainingSource | None = None,
        finetune_links: dict[str, FinetuneRuleItem] | None = None,
        shared_links: dict | None = None,
    ) -> None:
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
        optimizer_params = config.get("optimizer", {})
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
            training_params, is_distributed=self.is_distributed
        )

        self.disp_file = training_params.get("disp_file", "lcurve.out")
        self.disp_freq = training_params.get("disp_freq", 1000)
        self.disp_avg = training_params.get("disp_avg", False)
        self.save_ckpt = training_params.get("save_ckpt", "model.ckpt")
        self.save_freq = training_params.get("save_freq", 1000)
        self.enable_ema = bool(training_params.get("enable_ema", False))
        self.display_in_training = training_params.get("disp_training", True)
        self.timing_in_training = training_params.get("time_training", True)
        self.change_bias_after_training = bool(
            training_params.get("change_bias_after_training", False)
        )
        self.enable_compile = bool(training_params.get("enable_compile", False))
        self._raise_if_sharding_unsupported(named)
        self.training_amp = TrainingAmpPolicy(
            training_params.get("enable_amp"), env.DEVICE
        )

        # === Step 2. Bind readers, models and objectives in task order ===
        configs = {task.key: task for task in iter_training_task_configs(config)}
        self.tasks = self._build_tasks(
            config, configs, initialize_cases=named and source is None
        )
        self.wrapper = ModelWrapper(
            self.tasks,
            model_params=model_params,
            matmul_precision=self.matmul_precision,
        )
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
            model_keys=list(self.tasks),
            training_data=training_readers(self.tasks),
            epoch_length=self._epoch_length,
            broadcast=self._broadcast_value_from_rank0,
            rank=self.rank,
        )
        self.num_steps = schedule.num_steps
        self.training_amp.bind_steps(self.num_steps)
        self._sampler = TaskSampler(self.tasks, schedule.model_prob)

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
        parameters = optimizer_parameters(self.wrapper)
        if source is not None:
            source.validate_parameters(self.wrapper, parameters)
        roles = (
            parameter_roles(self.wrapper)
            if optimizer_params.get("type") == "HybridMuon"
            else ()
        )
        self._element_rows = None
        if self.is_distributed:
            self.wrapper, self._element_rows = distribute(self.wrapper, self.sharding)
            if self.sharding.enabled:
                log.info(self.sharding.describe())

        # === Step 5. Restore the optimizer and successful-update clocks ===
        self._step_parameters = list(self.wrapper.parameters())
        # LambdaLR multiplies each group's initial rate by the scheduled
        # factor. A warmup can start at zero, so the base must stay nonzero.
        initial_lr = float(self.lr_schedule.start_lr)
        self.optimizer = create_optimizer(
            self.wrapper,
            self._step_parameters,
            optimizer_params,
            self.sharding,
            initial_lr=initial_lr,
            roles=roles,
            multiple_tasks=len(self.tasks) > 1,
            checkpoint=run_state["optimizer"] if self.restart_training else None,
        )
        self._last_train_lr: tuple[int, float] | None = None
        self._set_training_precision(self.start_step)
        self.training_amp.restore(run_state.get("grad_scaler"))
        self._log_hessian_precision()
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
            if self.enable_ema
            else None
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
        )

        # === Step 6. Bind execution and validation to the live parameters ===
        self._configure_neighbor_graph_method(
            training_params.get("neighbor_graph_method", "auto")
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
                self._compilation_plan(),
                compile_opts=compile_opts,
                compile_eval=self.compile_infer,
                shared_links=shared_links,
            )
            for key, executor in executors.items():
                self.tasks[key].executor = executor

        self._planner: BatchPlanner | None = None
        self._configure_metrics()
        self.full_validator, self.ema_full_validator = self._create_full_validators(
            validating_params=validating_params,
        )
        self._validate_trace_destination(source.path if source is not None else None)
        if is_node_main_process(self.rank):
            log_parameter_counts(
                {key: count_parameters(task.model) for key, task in self.tasks.items()},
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

    def _build_tasks(
        self,
        config: dict[str, Any],
        configs: Mapping[str, TrainingTaskConfig],
        *,
        initialize_cases: bool,
    ) -> dict[str, TrainingTask]:
        """Open all readers before constructing the models in script order."""
        readers = load_readers(
            configs.values(),
            seed=self._configured_data_seed,
            rank=self.rank,
            world_size=self.world_size,
            distributed=self.is_distributed,
        )
        print_data_summaries(readers)
        objectives = config.get("loss_dict", {DEFAULT_TASK_KEY: config.get("loss", {})})
        do_case_embd, case_embd_index = (
            get_case_embd_config(config["model"]) if initialize_cases else (False, {})
        )
        # Both descriptors and the matmul policy read the evaluation defaults
        # during construction. The settings remain local to this run.
        validating = config.get("validating", {}) or {}
        with scoped_env_defaults(infer_env_defaults(validating)):
            self.compile_infer = infer_compile_enabled()
            self.matmul_precision = MatmulPrecisionPolicy(
                bool(config["training"].get("enable_tf32", False))
            )
            tasks = {}
            for key, params in configs.items():
                model = get_model(deepcopy(params.model_params)).to(env.DEVICE)
                if do_case_embd:
                    model.set_case_embd(case_embd_index[key])
                loss = build_loss(
                    objectives[key], model, start_lr=config["learning_rate"]["start_lr"]
                )
                tasks[key] = TrainingTask(
                    key,
                    model,
                    loss,
                    *readers[key],
                    valid_numb_batch=params.valid_numb_batch,
                )
        return tasks

    def _validate_trace_destination(self, *sources: str | None) -> None:
        """Keep profiler traces separate from training outputs."""
        target = self.trace_output.destination
        if target is None:
            return
        path = target.resolve()
        outputs = [Path(self.disp_file), *(Path(p) for p in sources if p)]
        for store in (self.ckpt_store, self.ema_ckpt_store):
            outputs.append(Path(f"{store.prefix}{store.suffix}"))
            if store.pointer_file is not None:
                outputs.append(store.pointer_file)
            if store.holds(path):
                raise ValueError(f"profiling_file conflicts with checkpoint {target}")
        for validator in (self.full_validator, self.ema_full_validator):
            if validator is not None:
                outputs.append(validator.full_val_file)
                if (
                    path.parent == validator.checkpoint_dir.resolve()
                    and validator.best_checkpoint_pattern.fullmatch(path.name)
                ):
                    raise ValueError(
                        f"profiling_file conflicts with best checkpoint {target}"
                    )
        self.trace_output.check_paths(*outputs)

    def _configure_metrics(self) -> None:
        self.metric_accumulator = None
        if self.rank == 0 and self.display_in_training and self.disp_avg:
            self.metric_accumulator = TrainingMetricAccumulator(
                {k: task.loss.training_metric_names for k, task in self.tasks.items()},
                {k: task.loss.metric_labels for k, task in self.tasks.items()},
            )
        self.lcurve_writer = LearningCurveWriter(
            symm_virial_tasks=[
                key
                for key, task in self.tasks.items()
                if getattr(task.loss, "symm_virial", False)
            ]
        )

    def _create_full_validators(
        self, *, validating_params: dict[str, Any]
    ) -> tuple[FullValidator | None, FullValidator | None]:
        """Bind full validation to its sole supported task."""
        task = next(iter(self.tasks.values()))
        return build_full_validators(
            validating_params=validating_params,
            loss=task.loss,
            validation_data=task.validation_data,
            model=task.model,
            executor=task.executor,
            state_store=self._unwrapped.train_infos,
            num_steps=self.num_steps,
            rank=self.rank,
            restart_training=self.restart_training,
            checkpoint_dir=Path(
                validating_params.get("save_best_dir") or self.default_best_dir
            ),
            ensure_supported=lambda: self._raise_if_full_validation_unsupported(task),
            model_ema=self.model_ema,
            sharding=self.sharding,
            matmul_precision=self.matmul_precision,
        )

    def _raise_if_full_validation_unsupported(self, task: TrainingTask) -> None:
        """Check full validation constraints before constructing either flow."""
        if self._unwrapped.multi_task:
            raise ValueError(
                "validating.full_validation only supports single-task energy "
                "training; multi-task training is not supported."
            )

        if self.sharding.shards_parameters:
            raise ValueError(
                "validating.full_validation only supports single-task energy "
                "training with training.zero_stage < 2."
            )

        if not isinstance(task.loss, (EnergyLoss, EnergySpinLoss)):
            raise ValueError(
                "validating.full_validation only supports single-task energy "
                "or spin-energy training."
            )

        if task.validation_data is None:
            raise ValueError(
                "validating.full_validation requires `training.validation_data` "
                "to be configured."
            )

    def _configure_neighbor_graph_method(self, requested: str) -> None:
        """Select the search backend independently of how frames are packed."""
        from deepmd.execution.neighbor.graph_builder import (
            resolve_neighbor_graph_method,
        )

        # NV supplies full neighborhoods. The bounded search can choose a
        # cell list from the geometry unless all-pairs search is explicit.
        bounded_method = "dense" if requested == "dense" else "auto"
        full = []
        for task in self.tasks.values():
            target = graph_model(task.model)
            if model_uses_bounded_neighbors(target):
                target.neighbor_graph_method = bounded_method
            else:
                full.append(target)
        if full:
            resolved = resolve_neighbor_graph_method(requested, env.DEVICE)
            for target in full:
                target.neighbor_graph_method = resolved
        elif requested not in ("auto", "dense"):
            raise ValueError(
                f"training.neighbor_graph_method={requested!r} requires a "
                "full-neighborhood model. Use 'auto' or 'dense' for bounded neighbors."
            )

    def _compilation_plan(self) -> dict[str, set[CompileScope]]:
        """Select the training and evaluation regions requiring compilation."""
        plan = {}
        for key, task in self.tasks.items():
            scopes = {task.training_plan.scope}
            if self.compile_infer:
                scopes.add(CompileScope.MODEL)
            scopes.discard(CompileScope.NONE)
            if scopes:
                plan[key] = scopes
        return plan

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
            epoch_batch_counts(data, self.world_size), data.sys_probs
        )

    # ------------------------------------------------------------------
    # Distribution helpers
    # ------------------------------------------------------------------

    def _raise_if_sharding_unsupported(self, named: bool) -> None:
        """Reject the run configurations that state sharding cannot serve.

        Raises
        ------
        ValueError
            If the requested stage conflicts with another training option.
        """
        if not self.sharding.enabled:
            return
        if named and self.sharding.shards_parameters:
            raise ValueError(
                "training.zero_stage >= 2 is currently only supported in "
                "single-task training."
            )
        if self.change_bias_after_training:
            raise ValueError(
                "training.zero_stage does not support change_bias_after_training."
            )
        if not self.sharding.shards_parameters:
            return
        if self.enable_ema:
            raise ValueError(
                "training.enable_ema currently only supports training.zero_stage < 2."
            )
        if self.enable_compile:
            raise ValueError(
                "training.enable_compile only supports training.zero_stage < 2: "
                "the compiled graph is traced from the parameters, which FSDP2 "
                "shards as DTensors."
            )

    @property
    def _local_optimizer(self) -> torch.optim.Optimizer:
        """Return the optimizer holding parameter roles and state on this rank."""
        if self.sharding.stage == 1:
            return self.optimizer.optim
        return self.optimizer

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

    @property
    def checkpoint_is_collective(self) -> bool:
        """Whether checkpoint preflight and data collection need every rank."""
        # Frame filtering can consume different numbers of local batches, so
        # even plain DDP must contribute every rank's cursor at save time.
        return self.is_distributed or self.sharding.enabled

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

    def _log_hessian_precision(self) -> None:
        """Report the precision settings overridden at the first training step."""
        if self.rank != 0 or env.DEVICE.type != "cuda":
            return
        dtype = self.training_amp.dtype
        groups: dict[str, list[str]] = {}
        for key, task in self.tasks.items():
            if getattr(task.loss, "hessian_method", None) is None:
                continue
            # An unset schedule leaves autocast to each descriptor.
            autocast = (
                any(getattr(m, "use_amp", False) for m in task.model.modules())
                if dtype is None
                else dtype in (torch.bfloat16, torch.float16)
            )
            disabled = []
            if autocast:
                disabled.append("AMP autocast")
            if self.matmul_precision.train_precision != "highest":
                disabled.append("TF32")
            if disabled:
                groups.setdefault(" and ".join(disabled), []).append(key)
        if groups:
            changes = (
                f"{modes} for {', '.join(map(repr, keys))}"
                if len(self.tasks) > 1
                else modes
                for modes, keys in groups.items()
            )
            log.info(
                "Hessian supervision disables %s. Model precision is preserved.",
                ", ".join(changes),
            )

    @contextmanager
    def _training_context(self, task_key: str) -> Iterator[None]:
        """Keep the objective's precision active through its parameter pullback."""
        objective = self.tasks[task_key].loss
        method = getattr(objective, "hessian_method", None)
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
        if self._planner is not None:
            self._planner = BatchPlanner(next(iter(self.tasks.values())).model)
        executors = [task.executor for task in self.tasks.values() if task.executor]
        if executors:
            for executor in executors:
                executor.discard_training_graph()
            gc.collect()
            torch.cuda.empty_cache()
            self._precompile_outside_collectives(step)

    @torch.compiler.disable
    def _optimizer_step(self) -> bool:
        """Unscale the global gradient and advance clocks only on a successful update."""
        scaler = self.training_amp.scaler
        local = self._local_optimizer
        deferred = (
            isinstance(local, HybridMuonOptimizer)
            and not self.sharding.shards_parameters
            and env.DEVICE.type == "cuda"
            and self.gradient_max_norm > 0
        )
        # This choice must be independent of the local ZeRO partition. A
        # skipped optimizer update still participates in every rank broadcast.
        fused = scaler is not None and deferred
        if scaler is not None and not fused:
            scaler.unscale_(self.optimizer)
        norm = scale = skip = None
        if deferred:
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
        records = [
            (m, m.contacts.clone()) for m in active_contact_clamps(self._unwrapped)
        ]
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
        trainable_parameters = tuple(
            parameter for parameter in inner.parameters() if parameter.requires_grad
        )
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
                    torch.autograd.grad(loss, trainable_parameters, allow_unused=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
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
                self._planner = None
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

    def run_full_validation(
        self,
        *,
        step: int,
        display_step: int,
        learning_rate: float,
    ) -> None:
        """Run the active full validation flows for one step."""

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
                    step_id=display_step,
                    display_step=display_step,
                    lr=learning_rate,
                    save_checkpoint=save,
                    prepare_checkpoint=prepare,
                )

    def select_task(self) -> TrainingTask:
        """Select the next task independently of rank-local data draws."""
        return self._sampler.select(self._task_rng)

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
            self.num_steps - self.start_step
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
        if isinstance(data, LmdbDataSystem) and not task.filter_enabled:
            model = graph_model(task.model)
            # A DDP forward can broadcast buffers read by neighbor search.
            # Keep those reads on the consumer stream.
            if self.is_distributed and (
                model.atomic_model.pair_excl is not None
                or hasattr(model, "virtual_scale_mask")
            ):
                model = None
            self._prefetch = BatchPrefetch(data, model)
            self._planner = BatchPlanner(task.model)

    def _can_prefetch(self, step: int) -> bool:
        # Checkpoints and validation can inspect or rewind the data reader.
        display_step = step + 1
        if display_step == self.training_amp.cutoff_step:
            return False
        if display_step >= self.num_steps or self._should_display(display_step):
            return False
        if self.save_freq > 0 and display_step % self.save_freq == 0:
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
        if self._prefetch is not None and "prepared_batch" not in batch.inputs:
            batch.inputs["prepared_batch"] = batch.geometry(task.model)
        if self._element_rows is not None:
            self._element_rows.observe(batch.inputs["atype"])
        if self._planner is not None:
            self._planner.update(batch)
        if (
            self._prefetch is not None
            and self._planner is not None
            and not switching
            and self._prefetch.can_overlap
            and self._planner.can_prefetch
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
        if self._planner is not None:
            self._planner.observe()

        # The scaler reads its updated value on the host. Sample the backward
        # backlog before that synchronization when FP16 is active.
        if self._prefetch is not None and scaler is not None:
            self._prefetch.observe_overlap()
        step_applied = self._optimizer_step()
        if self._prefetch is not None and scaler is None:
            self._prefetch.observe_overlap()
        synchronize_contact_edges(self.wrapper)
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
        Validation is therefore skipped from stage two on; the metrics remain
        available through the independent full validation flow, which every
        rank enters together.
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
            if self.metric_accumulator is not None:
                self.metric_accumulator.reset()
            self.on_train_begin()
            fout = self._open_learning_curve()
            previous_header: str | None = ""
            if fout is not None and fout.tell():
                with Path(self.disp_file).open() as previous_curve:
                    for line in previous_curve:
                        if line.startswith("# step"):
                            previous_header = line.rstrip()
            timer = TrainingTimer(
                start_step=start_step,
                num_steps=num_steps,
                disp_freq=self.disp_freq,
            )
            for step in range(start_step, num_steps):
                task = self.select_task()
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
                        partial(
                            self._display,
                            task,
                            step_result,
                            display_step,
                            timer,
                            fout,
                            previous_header,
                        ),
                        operation=f"training display at step {display_step}",
                    )
                    previous_header = None
                    if self.metric_accumulator is not None:
                        self.metric_accumulator.reset()

                # Release batch storage before validation or the next forward.
                del step_result
                self.run_full_validation(
                    step=step,
                    display_step=display_step,
                    learning_rate=self.learning_rate(step),
                )

                if (
                    self._participates_in_checkpoint()
                    and self.save_freq > 0
                    and display_step % self.save_freq == 0
                ):
                    self.save_checkpoint(display_step)
                if self.profiler is not None:
                    self.profiler.step()

            if self._should_save_final_checkpoint():
                self.save_checkpoint(num_steps)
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
        task: TrainingTask,
        result: TrainStepResult,
        display_step: int,
        timer: TrainingTimer,
        fout: TextIO | None,
        previous_header: str | None,
    ) -> None:
        """Report the interval without treating rejected updates as samples."""
        step = display_step - 1
        train, valid = self.collect_display_results(
            active_task=task, step=step, step_result=result
        )
        if self.metric_accumulator is not None:
            unsampled = [
                key for key in self.tasks if not self.metric_accumulator.count(key)
            ]
        else:
            unsampled = [
                key for key in self.tasks if key != task.key or not result.step_applied
            ]
        lr = self.learning_rate(step)
        self.lcurve_writer.log_results(
            step=display_step,
            learning_rate=lr,
            train_results=train,
            valid_results=valid,
            unsampled_tasks=unsampled,
        )
        log_interval(timer.record(display_step), timing=self.timing_in_training)
        if fout is None:
            return
        if previous_header is not None:
            header = self.lcurve_writer.format_header(train, valid)
            if header.splitlines()[0].rstrip() != previous_header:
                fout.write(header)
        self.lcurve_writer.write_row(
            fout,
            step=display_step,
            learning_rate=lr,
            train_results=train,
            valid_results=valid,
        )

    def _training_metrics(
        self, task_key: str, current: TrainStepResult | None
    ) -> LossResults:
        """Keep the same columns for every task, including unsampled ones."""
        if self.metric_accumulator is not None:
            return self.metric_accumulator.average(task_key)
        names = self.tasks[task_key].loss.training_metric_names
        if current is None or not current.step_applied:
            return dict.fromkeys(names, float("nan"))
        metrics = current.display_metrics()
        return {name: float(metrics.get(name, float("nan"))) for name in names}

    def collect_display_results(
        self,
        *,
        active_task: TrainingTask,
        step: int,
        step_result: TrainStepResult,
    ) -> tuple[TaskResults, TaskResults]:
        """Evaluate validation without advancing shared training readers."""
        train: TaskResults = {}
        valid: TaskResults = {}
        validation = {
            id(task.validation_data)
            for task in self.tasks.values()
            if task.validation_data is not None
        }
        shared = {
            key: task.training_data
            for key, task in self.tasks.items()
            if id(task.training_data) in validation
        }
        was_training = self.wrapper.training
        self.wrapper.eval()
        try:
            with preserve_training_data_progress(shared):
                for key, task in self.tasks.items():
                    current = step_result if task is active_task else None
                    train[key] = self._training_metrics(key, current)
                    valid[key] = self.evaluate_validation(task, step)
        finally:
            self.wrapper.train(was_training)
        return train, valid

    def _open_learning_curve(self) -> TextIO | None:
        if self.rank != 0 or not self.display_in_training:
            return None
        disp_path = Path(self.disp_file)
        append = (self.restart_training or self.start_step > 0) and disp_path.exists()
        return open(disp_path, "a" if append else "w")

    def _should_display(self, display_step: int) -> bool:
        if not self.display_in_training:
            return False
        return display_step == 1 or (
            self.disp_freq > 0 and display_step % self.disp_freq == 0
        )

    def _participates_in_checkpoint(self) -> bool:
        """Whether this rank takes part in writing a checkpoint."""
        return self.rank == 0 or self.checkpoint_is_collective

    def _should_save_final_checkpoint(self) -> bool:
        if not self._participates_in_checkpoint():
            return False
        if self.num_steps <= self.start_step:
            return False
        if self.save_freq <= 0:
            return True
        return self.num_steps % self.save_freq != 0

    def _log_average_step_time(self, timer: TrainingTimer) -> None:
        if self.rank != 0 or not self.timing_in_training:
            return
        message = timer.format_average()
        if message is not None:
            log.info(message)
