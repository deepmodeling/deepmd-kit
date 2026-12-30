# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training loop with NumPy batches converted to tensors at the data boundary."""

import functools
import gc
import logging
import time
from collections.abc import (
    Callable,
    Iterator,
    Mapping,
)
from contextlib import (
    contextmanager,
)
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.optim import (
    ZeroRedundancyOptimizer,
)

try:
    from torch.distributed.fsdp import (
        fully_shard,
    )
except ImportError:
    fully_shard = None  # type: ignore[assignment]

from deepmd.config.multi_task import (
    get_case_embd_config,
    shared_finetune_groups,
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
from deepmd.data.stat_file import (
    StatFileSpec,
    open_stat_file,
    stat_file_specs_by_task,
)
from deepmd.data.system import (
    DeepmdDataSystem,
)
from deepmd.dpmodel.batch import (
    normalize_batch,
)
from deepmd.dpmodel.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.dpmodel.loss import (
    EnergyLoss,
    EnergySpinLoss,
    UniMolLoss,
)
from deepmd.dpmodel.loss.factory import (
    build_losses,
)
from deepmd.dpmodel.model.base_model import (
    graph_model,
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.model.expert_merge import (
    branch_local_parameters,
    element_banks,
    expert_atomic_models,
    fitting_has_experts,
    learned_atomic_models,
)
from deepmd.dpmodel.stats.samples import (
    make_stat_sampler,
)
from deepmd.dpmodel.train import (
    DEFAULT_TASK_KEY,
    AbstractTrainer,
    RankContext,
    ShardingPolicy,
    TrainerConfig,
    TrainingTask,
    TrainingTaskCollection,
    TrainStepResult,
    ValidationMetricAccumulator,
    build_checkpoint_stores,
    change_model_out_bias,
    change_model_out_bias_by_task,
    resolve_step_schedule,
)
from deepmd.dpmodel.train.checkpoint import (
    checkpoint_files,
)
from deepmd.dpmodel.train.data import (
    next_training_batch,
    register_task_data,
    validation_batch_counts,
)
from deepmd.dpmodel.train.ema import (
    EMA_CHECKPOINT_KEY,
    get_ema_checkpoint_prefix,
)
from deepmd.dpmodel.train.finetune import (
    FinetuneRuleItem,
    finetune_sharing,
)
from deepmd.dpmodel.train.inference import (
    infer_compile_enabled,
    infer_env_defaults,
    scoped_env_defaults,
)
from deepmd.dpmodel.train.learning_rate import (
    make_learning_rate_schedule,
)
from deepmd.dpmodel.train.metrics import (
    metric_available,
)
from deepmd.dpmodel.train.task_sampling import (
    make_task_rng,
    restore_task_rng,
    task_rng_checkpoint,
    task_rng_rank_state,
    task_sampling_mode,
    validate_task_rng_checkpoint,
)
from deepmd.dpmodel.train.trainer import (
    run_on_chief,
)
from deepmd.loggers import (
    is_node_main_process,
)
from deepmd.loggers.training import (
    log_parameter_counts,
)
from deepmd.pt_expt.execution.model import (
    compile_tasks,
)
from deepmd.pt_expt.execution.training import (
    CompileScope,
    compile_scope,
)
from deepmd.pt_expt.model import (
    get_model,
)
from deepmd.pt_expt.model.batch_graph import (
    use_batch_graph,
)
from deepmd.pt_expt.model.graph_lower import (
    model_supports_ragged_batches,
)
from deepmd.pt_expt.neighbor.contact_clamp import (
    active_contact_clamps,
    synchronize_contact_edges,
)
from deepmd.pt_expt.runtime import (
    env,
)
from deepmd.pt_expt.runtime.precision import (
    MatmulPrecisionPolicy,
    precision_scope,
)
from deepmd.pt_expt.train import (
    count_parameters,
)
from deepmd.pt_expt.train.amp import (
    TrainingAmpPolicy,
)
from deepmd.pt_expt.train.batches import (
    Batch,
    BatchPlanner,
    BatchPrefetch,
    to_device,
)
from deepmd.pt_expt.train.checkpoint import (
    TrainingSource,
    capture_model_rng,
    optimizer_parameters,
    restore_model_rng,
)
from deepmd.pt_expt.train.element_rows import (
    ElementRowReduction,
)
from deepmd.pt_expt.train.ema import (
    ModelEMA,
)
from deepmd.pt_expt.train.finetune import (
    prepare_finetune_layout,
    transfer_finetune_weights,
)
from deepmd.pt_expt.train.gradient import (
    NonFiniteGradGuard,
    clip_grad_norm_,
    compute_grad_norm_,
    separate_gradient_storage,
)
from deepmd.pt_expt.train.optimizer.hybrid_muon import (
    HybridMuonOptimizer,
)
from deepmd.pt_expt.train.profiling import (
    TraceOutput,
)
from deepmd.pt_expt.train.spin_finetune import (
    compute_native_spin_input_stats,
    resolve_spin_calibration,
)
from deepmd.pt_expt.train.validation import (
    FullValidator,
    build_full_validators,
)
from deepmd.pt_expt.train.wrapper import (
    ModelWrapper,
)
from deepmd.pt_expt.train.zero import (
    collect_optimizer_state,
    load_optimizer_state,
)

log = logging.getLogger(__name__)


def _validate_hessian_model(model: torch.nn.Module, loss: EnergyLoss) -> None:
    """Check differentiability and consistency of the supervised energy."""
    if not model.do_grad_r("energy"):
        raise ValueError("Hessian supervision requires differentiable energy")
    if loss.hvp is None:
        return
    if model.has_spin():
        raise ValueError("loss.hvp requires a differentiable nonmagnetic energy graph")
    if model.atomic_model.atom_exclude_types:
        raise ValueError("loss.hvp requires all atoms to participate in the energy")
    if loss.hvp.method != "finite_difference":
        return
    # Both displaced forces must come from the same energy function.
    dropout = {
        name
        for module in model.modules()
        for name in getattr(module, "active_dropout_options", ())
    }
    if dropout:
        raise ValueError(
            "Finite differences require deterministic forces. "
            f"Set {', '.join(sorted(dropout))} to 0."
        )
    for learned in expert_atomic_models(model):
        for component in (learned.descriptor, learned.fitting_net):
            moe = component.expert_options().get("moe")
            if moe and moe["element"] and moe["mat_prob"]:
                raise ValueError(
                    "Finite differences require deterministic expert routing. "
                    "Set moe.mat_prob to 0."
                )


def _as_task_map(
    value: Any,
    *,
    multi_task: bool,
    model_keys: list[str],
) -> dict[str, Any]:
    """Return a task-keyed mapping, wrapping single-task values as Default."""
    if multi_task:
        return {model_key: value[model_key] for model_key in model_keys}
    return {DEFAULT_TASK_KEY: value}


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class Trainer(AbstractTrainer):
    """Training driver for PyTorch models.

    Uses ``DeepmdDataSystem`` for data loading (numpy batches converted
    to torch tensors at the boundary).  Supports single-task and multi-task
    training with data parallelism and optional optimizer or parameter sharding.

    Parameters
    ----------
    config : dict
        Full training configuration.
    training_data : DeepmdDataSystem or dict
        Training data.  Dict of ``{model_key: DeepmdDataSystem}`` for multi-task.
    stat_file_spec : StatFileSpec or dict or None
        Unopened statistics-cache configuration.
    validation_data : DeepmdDataSystem or dict or None
        Validation data.
    source : TrainingSource or None
        Weights and optional training state read by the training entry point.
    finetune_links : dict or None
        Fine-tuning rules keyed by target task.
    shared_links : dict or None
        Parameter sharing rules for multi-task training.
    """

    # Data reads also serve statistics and compilation before the training
    # loop acquires a prefetch stream.
    _prefetch: BatchPrefetch | None = None

    def __init__(
        self,
        config: dict[str, Any],
        training_data: DeepmdDataSystem | dict,
        stat_file_spec: StatFileSpec | Mapping[str, StatFileSpec] | None = None,
        validation_data: DeepmdDataSystem | dict | None = None,
        source: TrainingSource | None = None,
        finetune_links: dict[str, FinetuneRuleItem] | None = None,
        shared_links: dict | None = None,
    ) -> None:
        resuming = source is not None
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

        # Task normalization --------------------------------------------------
        self.multi_task = "model_dict" in model_params
        self.model_keys = (
            list(model_params["model_dict"]) if self.multi_task else [DEFAULT_TASK_KEY]
        )
        self.num_model = len(self.model_keys)
        self.model_params_by_task = (
            {
                model_key: model_params["model_dict"][model_key]
                for model_key in self.model_keys
            }
            if self.multi_task
            else {DEFAULT_TASK_KEY: model_params}
        )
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

        # Distributed training detection
        self.is_distributed = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if self.is_distributed else 0
        self.world_size = dist.get_world_size() if self.is_distributed else 1
        self.trace_output = TraceOutput.from_config(
            training_params, self.rank, self.world_size
        )
        self.profiler = None
        self.task_sampling = task_sampling_mode(training_params, self.num_model)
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
            and self.multi_task
            and self._configured_data_seed is None
            and self.task_sampling == "synchronized"
        ):
            self._task_rng.bit_generator.state = self._broadcast_value_from_rank0(
                self._task_rng.bit_generator.state if self.rank == 0 else None
            )
        self.sharding = ShardingPolicy.from_training_params(
            training_params, is_distributed=self.is_distributed
        )

        # Iteration config
        self.disp_file = training_params.get("disp_file", "lcurve.out")
        self.disp_freq = training_params.get("disp_freq", 1000)
        self.save_ckpt = training_params.get("save_ckpt", "model.ckpt")
        self.save_freq = training_params.get("save_freq", 1000)
        self.enable_ema = bool(training_params.get("enable_ema", False))
        self.ema_decay = float(training_params.get("ema_decay", 0.999))
        self.ema_save_ckpt = get_ema_checkpoint_prefix(self.save_ckpt)
        self.display_in_training = training_params.get("disp_training", True)
        self.timing_in_training = training_params.get("time_training", True)
        self.change_bias_after_training = bool(
            training_params.get("change_bias_after_training", False)
        )
        self.enable_compile = bool(training_params.get("enable_compile", False))
        self.enable_tf32 = bool(training_params.get("enable_tf32", False))
        self._raise_if_sharding_unsupported()
        self.training_amp = TrainingAmpPolicy(
            training_params.get("enable_amp"), env.DEVICE
        )

        # Model ---------------------------------------------------------------
        self.models: dict[str, torch.nn.Module] = {}
        self._element_rows: ElementRowReduction | None = None
        do_case_embd, case_embd_index = (
            get_case_embd_config(model_params)
            if self.multi_task and not resuming
            else (False, {})
        )
        # Descriptors sample the eval-time policy variables exactly once, while
        # they are being constructed; keep the config-derived defaults scoped to
        # construction so they do not leak into the rest of the process. The
        # matmul precision policy reads the same variables and so is resolved
        # in the same scope.
        with scoped_env_defaults(infer_env_defaults(validating_params)):
            self.compile_infer = infer_compile_enabled()
            self.matmul_precision = MatmulPrecisionPolicy(self.enable_tf32)
            for model_key in self.model_keys:
                self.models[model_key] = get_model(
                    deepcopy(self.model_params_by_task[model_key])
                ).to(env.DEVICE)
                if do_case_embd:
                    self.models[model_key].set_case_embd(case_embd_index[model_key])
        if source is not None and source.mode != "finetune":
            source.validate_tasks(self.model_params_by_task)
        self.model = self.models if self.multi_task else self.models[DEFAULT_TASK_KEY]

        # Loss ----------------------------------------------------------------
        self.losses = build_losses(config, self.models)
        self.loss = self.losses if self.multi_task else self.losses[DEFAULT_TASK_KEY]

        # Model wrapper -------------------------------------------------------
        self.wrapper = ModelWrapper(
            self.model,
            self.loss,
            model_params=model_params,
            matmul_precision=self.matmul_precision,
        )
        self.start_step = 0

        if source is not None:
            log.info("Loading %s weights from %s.", source.mode, source.path)
            if source.mode == "finetune":
                assert finetune_links is not None
                for key, model in self.models.items():
                    prepare_finetune_layout(source, model, finetune_links[key])
            else:
                source.restore_weights(self.wrapper)
                self.start_step = self.wrapper.train_infos["step"]

        # Data requirements ---------------------------------------------------
        self.valid_numb_batch_by_task = validation_batch_counts(
            training_params, self.model_keys
        )
        self.pair_filter_enabled_by_task = register_task_data(
            training_params,
            self.models,
            self.losses,
            self.training_data_by_task,
            self.validation_data_by_task,
            mandatory_labels=frozenset({"hessian"}),
        )
        self.training_data = (
            self.training_data_by_task
            if self.multi_task
            else self.training_data_by_task[DEFAULT_TASK_KEY]
        )
        self.validation_data = (
            self.validation_data_by_task
            if self.multi_task
            else self.validation_data_by_task[DEFAULT_TASK_KEY]
        )
        self.valid_numb_batch = (
            self.valid_numb_batch_by_task
            if self.multi_task
            else self.valid_numb_batch_by_task[DEFAULT_TASK_KEY]
        )

        self._configure_batch_layout()

        # Statistics ----------------------------------------------------------
        synchronize_model_state = not resuming
        observed_types: dict[str, list[str] | None] = {}
        if source is not None and self.restart_training:
            branches = source.model_params.get(
                "model_dict", {DEFAULT_TASK_KEY: source.model_params}
            )
            observed_types = {
                key: params.get("info", {}).get("observed_type")
                for key, params in branches.items()
            }
        self._sample_funcs: dict[str, Any] = {}
        for model_key in self.model_keys:
            _nbatch = self.model_params_by_task[model_key].get("data_stat_nbatch", 10)
            _data = self.training_data_by_task[model_key]

            _make_sample = make_stat_sampler(
                _data, _nbatch, self.pair_filter_enabled_by_task[model_key]
            )
            self._sample_funcs[model_key] = _make_sample

            has_new_type = (
                finetune_links is not None
                and finetune_links[model_key].get_has_new_type()
            )
            if not resuming or has_new_type:
                synchronize_model_state = True

                def initialize_statistics(
                    _model_key: str = model_key,
                    _sample_func: Callable[[], list[dict[str, np.ndarray]]] = (
                        _make_sample
                    ),
                ) -> None:
                    # Calibration precedes the resolved step schedule. An explicit
                    # policy keeps the descriptor's legacy AMP flag out of statistics.
                    with (
                        precision_scope(
                            torch.float32
                            if self.training_amp.dtype is not None
                            else None
                        ),
                        open_stat_file(
                            self.stat_file_specs[_model_key]
                        ) as stat_file_path,
                    ):
                        model = self.models[_model_key]
                        info = self.model_params_by_task[_model_key].get("info", {})
                        model.compute_or_load_stat(
                            sampled_func=_sample_func,
                            stat_file_path=stat_file_path,
                            preset_observed_type=info.get("observed_type"),
                        )
                        observed_types[_model_key] = model.atomic_model.observed_type

                self._run_on_chief(
                    initialize_statistics,
                    operation=f"statistics initialization for task {model_key!r}",
                )

        if synchronize_model_state and self.is_distributed:
            observed_types = self._broadcast_value_from_rank0(observed_types)
        self.wrapper.record_observed_types(observed_types)

        # Training schedule ---------------------------------------------------
        run_state = source.run_state if source is not None else {}
        data_progress = self._prepare_data_progress(
            run_state.get(DATA_PROGRESS_CHECKPOINT_KEY),
            reset=training_params.get("reset_data_progress", False),
        )
        schedule = resolve_step_schedule(
            training_params,
            multi_task=self.multi_task,
            model_keys=self.model_keys,
            training_data=self.training_data_by_task,
            epoch_length=self._epoch_length,
            broadcast=self._broadcast_value_from_rank0,
            rank=self.rank,
        )
        self.num_steps = schedule.num_steps
        self.training_amp.bind_steps(self.num_steps)
        self.model_prob = schedule.model_prob

        # Checkpoint layout ----------------------------------------------------
        # num_steps is final here, so a retention ratio can be converted into an
        # absolute keep count once.
        self.ckpt_store, self.ema_ckpt_store = build_checkpoint_stores(
            training_params,
            num_steps=self.num_steps,
            ema_prefix=self.ema_save_ckpt,
            rank=self.rank,
            run_on_chief=self._run_on_chief,
        )

        self.default_best_dir = (
            self.ckpt_store.directory / (self.ckpt_store.prefix.name + ".best")
            if training_params.get("save_dir")
            else self.ckpt_store.prefix.parent
        )

        # Learning rate -------------------------------------------------------
        self.lr_schedule = make_learning_rate_schedule(
            config["learning_rate"], self.num_steps
        )

        # Gradient clipping
        self.gradient_max_norm = training_params.get("gradient_max_norm", 0.0)
        self.nonfinite_grad_guard = NonFiniteGradGuard()

        # Shared params (multi-task) ------------------------------------------
        share_kwargs: dict[str, Any] = {}
        if shared_links is not None:
            _data_stat_protect = np.array(
                [
                    model_params["model_dict"][ii].get("data_stat_protect", 1e-2)
                    for ii in model_params["model_dict"]
                ]
            )
            if not np.allclose(_data_stat_protect, _data_stat_protect[0]):
                raise ValueError(
                    "Model key 'data_stat_protect' must be the same in each branch when multitask!"
                )
            share_kwargs = {
                "model_key_prob_map": dict(
                    zip(self.model_keys, self.model_prob, strict=True)
                ),
                "data_stat_protect": _data_stat_protect[0],
            }
            if synchronize_model_state:
                # Before transfer only groups adding species need merged rows.
                # Sharing other weights here would alias independent checkpoint
                # writes before the pretrained owner has been selected.
                stat_links = shared_links
                if finetune_links is not None:
                    stat_links = {
                        name: group
                        for name, group in shared_links.items()
                        if group["links"][0]["shared_type"].startswith("descriptor")
                        and any(
                            finetune_links[link["model_key"]].get_has_new_type()
                            for link in group["links"]
                        )
                    }
                self._run_on_chief(
                    lambda: self.wrapper.share_params(
                        stat_links,
                        resume=False,
                        **share_kwargs,
                    ),
                    operation="shared statistics merge",
                )

        if synchronize_model_state and self.is_distributed:
            for model_key in self.model_keys:
                self._broadcast_model_stat(self.models[model_key])

        # Pretrained rows replace the corresponding statistics. New species
        # retain their statistics from the target training data.
        spin_calibration: set[str] = set()
        if source is not None and source.mode == "finetune":
            assert finetune_links is not None
            fresh_long_range: dict[str, list[torch.nn.Module]] = {}
            for key, model in self.models.items():
                owners = transfer_finetune_weights(
                    source,
                    model,
                    self.model_params_by_task[key],
                    finetune_links[key],
                )
                if owners:
                    fresh_long_range[key] = owners
            shared_links = finetune_sharing(
                self.models,
                finetune_links,
                shared_links,
                fresh_long_range=fresh_long_range,
            )
            spin_calibration = resolve_spin_calibration(
                self.models, finetune_links, shared_links
            )
            self._run_on_chief(
                functools.partial(
                    self._initialize_finetune_readouts,
                    finetune_links,
                    shared_links or {},
                    share_kwargs,
                    fresh_long_range,
                ),
                operation="fine-tuning readout statistics",
            )
            if self.is_distributed:
                for owners in fresh_long_range.values():
                    for owner in owners:
                        self._broadcast_model_stat(owner.long_range)

        if shared_links is not None:
            self.wrapper.share_params(shared_links, resume=True, **share_kwargs)

        # A shared descriptor can replace the task's encoder. Derivative
        # checks apply to the modules that actually evaluate each task.
        for key, loss in self.losses.items():
            if isinstance(loss, EnergyLoss) and loss.has_h:
                _validate_hessian_model(self.models[key], loss)

        if finetune_links is not None:
            self._initialize_finetune_grids()
            # Descriptor sharing fixes the ownership of the magnetic input
            # statistics. Every bias fit must see the same final calibration.
            spin_tasks = [
                (
                    self.models[key],
                    self._sample_funcs[key],
                    1.0 if self.model_prob is None else float(self.model_prob[index]),
                )
                for index, key in enumerate(self.model_keys)
                if key in spin_calibration
            ]
            if spin_tasks:
                self._run_on_chief(
                    functools.partial(compute_native_spin_input_stats, spin_tasks),
                    operation="native-spin input statistics",
                )

            for key, rule in finetune_links.items():
                if rule.get_resuming():
                    continue

                self._run_on_chief(
                    functools.partial(
                        change_model_out_bias,
                        self.models[key],
                        self._sample_funcs[key],
                        bias_adjust_mode=(
                            "set-by-statistic"
                            if rule.get_random_fitting()
                            else "change-by-statistic"
                        ),
                    ),
                    operation=f"fine-tuning statistics for task {key!r}",
                )
                if self.is_distributed:
                    self._broadcast_model_stat(self.models[key])

        # Task parameters -----------------------------------------------------
        # A model trained alone is the only task of its weights: the task
        # increments of its MoE would repeat the gradient of the shared
        # weights, so they keep their values.
        if not self.multi_task:
            for parameter in branch_local_parameters(self.models[DEFAULT_TASK_KEY]):
                parameter.requires_grad_(False)
        # An MoE map sums its shared weight and its task increment in one
        # table, whose backward hands slices of one buffer to both.
        separate_gradient_storage(
            parameter
            for model in self.models.values()
            for parameter in branch_local_parameters(model)
        )

        self._freeze_descriptors(source)
        self._optimizer_parameters = optimizer_parameters(self.wrapper)
        if source is not None:
            source.validate_parameters(self.wrapper, self._optimizer_parameters)

        # Distribution --------------------------------------------------------
        # The weights are in place, so a sharding strategy may cut them up.
        if self.is_distributed:
            self._distribute_wrapper()
            self._log_sharding_strategy()

        # Optimiser -----------------------------------------------------------
        self._step_parameters = list(self.wrapper.parameters())
        opt_type = optimizer_params.get("type", "Adam")
        if opt_type not in ("Adam", "AdamW", "HybridMuon"):
            raise ValueError(f"Unsupported optimizer type: {opt_type}")
        self.opt_type = opt_type
        # LambdaLR multiplies each param group's initial learning rate by the
        # lambda value.  Warmup schedules legitimately return zero at step 0,
        # so use the nonzero schedule base as the denominator and let the
        # lambda initialize the optimizer to the requested warmup value.
        initial_lr = float(self.lr_schedule.start_lr)
        adam_betas = (
            float(optimizer_params["adam_beta1"]),
            float(optimizer_params["adam_beta2"]),
        )
        weight_decay = float(optimizer_params["weight_decay"])

        if opt_type in ("Adam", "AdamW"):
            self.optimizer = self._create_optimizer(
                torch.optim.Adam if opt_type == "Adam" else torch.optim.AdamW,
                lr=initial_lr,
                betas=adam_betas,
                eps=float(optimizer_params["adam_eps"]),
                weight_decay=weight_decay,
            )
        else:
            self.optimizer = self._create_optimizer(
                HybridMuonOptimizer,
                lr=initial_lr,
                momentum=float(optimizer_params["momentum"]),
                weight_decay=weight_decay,
                adam_betas=adam_betas,
                lr_adjust=float(optimizer_params["lr_adjust"]),
                lr_adjust_coeff=float(optimizer_params["lr_adjust_coeff"]),
                muon_mode=str(optimizer_params["muon_mode"]),
                enable_gram=bool(optimizer_params["enable_gram"]),
                flash_muon=bool(optimizer_params["flash_muon"]),
                magma_muon=bool(optimizer_params["magma_muon"]),
                # Sharded parameters are DTensors, and several torch._foreach_*
                # ops lack sharding propagation, so the per-tensor path applies.
                use_foreach=False if self.sharding.shards_parameters else None,
            )
            # The parameter names route each tensor to Muon or Adam. They are
            # supplied after construction because a redundancy-sharded
            # optimizer treats every constructor keyword as a param-group
            # default, which would serialize the whole model into each
            # checkpoint.
            self._local_optimizer.set_param_names(
                self.wrapper.named_parameters(), task_models=self.models.values()
            )

        if self.restart_training:
            self._load_optimizer_state(run_state["optimizer"])
        for param_group in self.optimizer.param_groups:
            param_group["initial_lr"] = initial_lr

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

        # Exponential moving average -------------------------------------------
        # The shadow tracks the raw models, whose parameter tensors the compiled
        # graphs keep sharing, so it is unaffected by compilation below.
        self.model_ema = (
            ModelEMA(
                self.model,
                decay=self.ema_decay,
                state=run_state.get(EMA_CHECKPOINT_KEY),
            )
            if self.enable_ema
            else None
        )

        self._configure_neighbor_graph_method(
            training_params.get("neighbor_graph_method", "auto")
        )

        # torch.compile -------------------------------------------------------
        if self.enable_compile:
            compile_opts = training_params.get("compile_options", {})
            if compile_opts:
                log.info("torch.compile options: %s", compile_opts)
            self._unwrapped.executors = compile_tasks(
                self.models,
                self._compilation_plan(),
                compile_opts=compile_opts,
                compile_eval=self.compile_infer,
                shared_links=shared_links,
            )

        self._planner: BatchPlanner | None = None
        self.training_tasks = self._make_training_tasks()
        super().__init__(
            TrainerConfig.from_training_params(
                training_params,
                num_steps=self.num_steps,
                start_step=self.start_step,
                restart_training=self.restart_training,
            ),
            rank_context=RankContext(rank=self.rank, world_size=self.world_size),
        )
        self.full_validator, self.ema_full_validator = self._create_full_validators(
            validating_params=validating_params,
            validation_data=self.validation_data if not self.multi_task else None,
        )

        self._validate_trace_destination(source.path if source is not None else None)

        if is_node_main_process(self.rank):
            log_parameter_counts(
                {key: count_parameters(self.models[key]) for key in self.model_keys},
                multi_task=self.multi_task,
            )

        # Setup can draw batches. Resume the consumed stream only at its end.
        restore_training_data_progress(self.training_data_by_task, data_progress)
        restore_model_rng(
            run_state.get(DATA_PROGRESS_CHECKPOINT_KEY),
            env.DEVICE,
            rank=self.rank,
            world_size=self.world_size,
        )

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

    def _create_full_validators(
        self,
        *,
        validating_params: dict[str, Any],
        validation_data: Any | None,
    ) -> tuple[FullValidator | None, FullValidator | None]:
        """Create the live-weight and EMA-weight full validators."""
        executor = (
            self._unwrapped.executors.get(DEFAULT_TASK_KEY)
            if self.enable_compile and not self.multi_task
            else None
        )
        return build_full_validators(
            validating_params=validating_params,
            loss=self.loss,
            validation_data=validation_data,
            model=self.model,
            executor=executor,
            state_store=self._unwrapped.train_infos,
            num_steps=self.num_steps,
            rank=self.rank,
            restart_training=self.restart_training,
            checkpoint_dir=Path(
                validating_params.get("save_best_dir") or self.default_best_dir
            ),
            ensure_supported=lambda: self._raise_if_full_validation_unsupported(
                validation_data
            ),
            model_ema=self.model_ema,
            sharding=self.sharding,
            matmul_precision=self.matmul_precision,
        )

    def _freeze_descriptors(self, source: TrainingSource | None) -> None:
        """Freeze entire descriptor trees after resolving shared parameter identities."""
        descriptors = [
            module
            for module in self.wrapper.modules()
            if isinstance(module, BaseDescriptor)
            and getattr(module, "trainable", True) is False
        ]
        # Contact histories are branch-local buffers, independent of optimizer
        # flags. Restarts without a recorded freeze policy keep observing batches.
        for descriptor in descriptors:
            clamp = getattr(descriptor, "contact_clamp", None)
            if clamp is not None:
                clamp.frozen = self.wrapper.train_infos.setdefault(
                    "freeze_descriptor_contacts", not self.restart_training
                )
        parameters = {
            parameter
            for descriptor in descriptors
            for parameter in descriptor.parameters()
            if parameter.requires_grad
        }
        if not parameters:
            return
        if source is not None and source.keep_descriptor_trainability(self.wrapper):
            log.warning(
                "Restarting %s with %d trainable parameters in descriptors marked "
                "trainable=False to preserve optimizer updates. Use --init-model "
                "to freeze these parameters and start a fresh optimizer.",
                source.path,
                len(parameters),
            )
            return
        for parameter in parameters:
            parameter.requires_grad_(False)

    def _initialize_finetune_readouts(
        self,
        rules: dict[str, FinetuneRuleItem],
        groups: dict[str, Any],
        share_kwargs: dict[str, Any],
        fresh_long_range: dict[str, list[torch.nn.Module]],
    ) -> None:
        """Calibrate new readouts before binding shared parameters and statistics.

        Shared networks retain inherited input statistics or pool the training
        samples of all tasks in a new group according to their probabilities.
        """
        fresh = {
            key
            for key, rule in rules.items()
            if rule.get_random_fitting() and not fitting_has_experts(self.models[key])
        }
        fresh_charge = set(fresh_long_range)
        merge = {}
        for name, inherited, tasks in shared_finetune_groups(
            rules, groups, fresh_long_range=fresh_long_range
        ):
            group = groups[name]
            component = group["links"][0]["shared_type"]
            pending = fresh_charge if component == "long_range" else fresh
            if inherited:
                pending.difference_update(tasks)
            elif tasks[0] in pending:
                merge[name] = group

        # Initialization for new elements already collects the fitting moments.
        for key in self.model_keys:
            if key not in fresh or rules[key].get_has_new_type():
                continue
            for part in learned_atomic_models(self.models[key].atomic_model):
                part.fitting_net.compute_input_stats(
                    self._sample_funcs[key], protection=part.data_stat_protect
                )
        for key, owners in fresh_long_range.items():
            for owner in owners:
                owner.long_range.copy_case_embd(owner.fitting_net.case_embd)
                if key in fresh_charge and not rules[key].get_has_new_type():
                    owner.compute_long_range_network_stat(self._sample_funcs[key])
        if merge:
            self.wrapper.share_params(merge, resume=False, **share_kwargs)

    def _initialize_finetune_grids(self) -> None:
        """Size each task's missing grid with its cells and the bound kernel."""
        for key, model in self.models.items():
            for part in learned_atomic_models(model.atomic_model):
                readout = part.long_range
                if readout is None or not readout.needs_grid_stats():
                    continue
                self._run_on_chief(
                    functools.partial(readout.size_k_grid, self._sample_funcs[key]),
                    operation=f"reciprocal grid initialization for task {key!r}",
                )
                if self.is_distributed:
                    dist.broadcast(readout.k_grid_bounds, src=0)

    def _raise_if_full_validation_unsupported(
        self,
        validation_data: Any | None,
    ) -> None:
        """Validate runtime full validation constraints."""
        if self.multi_task:
            raise ValueError(
                "validating.full_validation only supports single-task energy "
                "training; multi-task training is not supported."
            )

        if self.sharding.shards_parameters:
            raise ValueError(
                "validating.full_validation only supports single-task energy "
                "training with training.zero_stage < 2."
            )

        if not isinstance(self.loss, (EnergyLoss, EnergySpinLoss)):
            raise ValueError(
                "validating.full_validation only supports single-task energy "
                "or spin-energy training."
            )

        if validation_data is None:
            raise ValueError(
                "validating.full_validation requires `training.validation_data` "
                "to be configured."
            )

    # ------------------------------------------------------------------
    # Batch layout, neighbor search and compilation
    # ------------------------------------------------------------------

    def _configure_batch_layout(self) -> None:
        """Bind each task's packing after weight restoration and before sampling.

        Under ``mix:N``, padding changes the atom budget and therefore the
        number of steps per epoch. The model's data contract and the loss
        determine packing independently of the graph execution engine.
        Generalized forces and full Hessians need rectangular labels. Each
        reader retains its own batching rule for non-mixing datasets.
        """
        for key, model in self.models.items():
            ragged = (
                model_supports_ragged_batches(model)
                and self.losses[key].supports_ragged_batches
            )
            for data in (
                self.training_data_by_task[key],
                self.validation_data_by_task[key],
            ):
                if hasattr(data, "use_ragged_batches"):
                    data.use_ragged_batches(ragged)

    def _configure_neighbor_graph_method(self, requested: str) -> None:
        """Select the search backend independently of how frames are packed."""
        from deepmd.pt_expt.neighbor.graph_builder import (
            resolve_neighbor_graph_method,
        )

        # NV supplies full neighborhoods. The bounded search can choose a
        # cell list from the geometry unless all-pairs search is explicit.
        bounded_method = "dense" if requested == "dense" else "auto"
        full = []
        for model in self.models.values():
            target = graph_model(model)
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

    def _training_scope(self, task_key: str) -> CompileScope:
        """Resolve the region that requires compilation for the task's objective."""
        with self._training_context(task_key):
            return compile_scope(
                self.models[task_key],
                env.DEVICE,
                request=self._unwrapped.requests[task_key],
            )

    def _compilation_plan(self) -> dict[str, set[CompileScope]]:
        """Select the training and evaluation regions requiring compilation."""
        plan = {}
        for key in self.model_keys:
            scopes = {self._training_scope(key)}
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
        task_key: str = "Default",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Fetch a batch and split into input / label dicts.

        Parameters
        ----------
        is_train : bool
            Whether to fetch from training or validation data.
        task_key : str
            Task key for multi-task training.

        Returns
        -------
        input_dict, label_dict
        """
        task_key = task_key if self.multi_task else DEFAULT_TASK_KEY
        data_sys = (
            self.training_data_by_task[task_key]
            if is_train
            else self.validation_data_by_task[task_key]
        )
        if data_sys is None:
            return {}, {}
        if is_train and self._prefetch is not None:
            pending = self._prefetch.take()
            if pending is not None:
                return pending

        batch = (
            next_training_batch(
                data_sys,
                filter_enabled=self.pair_filter_enabled_by_task[task_key],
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
        data = self.training_data_by_task[model_key]
        return compute_total_numb_batch(
            epoch_batch_counts(data, self.world_size), data.sys_probs
        )

    # ------------------------------------------------------------------
    # Distribution helpers
    # ------------------------------------------------------------------

    def _raise_if_sharding_unsupported(self) -> None:
        """Reject the run configurations that state sharding cannot serve.

        Raises
        ------
        ValueError
            If the requested stage conflicts with another training option.
        """
        if not self.sharding.enabled:
            return
        if self.multi_task and self.sharding.shards_parameters:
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

    def _may_have_unused_parameters(self) -> bool:
        """Whether the objective can omit trainable parameters from a DDP step."""
        if self.multi_task:
            return True
        if isinstance(self.loss, UniMolLoss):
            return not self.loss.uses_all_heads
        # Energy derivatives can omit coordinate-independent offsets.
        if isinstance(self.loss, EnergyLoss) and not (
            self.loss.has_e or self.loss.has_ae
        ):
            return True
        # Only a physical energy head consumes the descriptor's site energy.
        return any(
            part.descriptor.has_additive_energy()
            and not part.fitting_output_def().is_energy()
            for part in learned_atomic_models(self.model.atomic_model)
        )

    def _distribute_wrapper(self) -> None:
        """Place the wrapper under the parallel strategy of this run.

        Stages below two replicate the model and keep plain tensors, so the
        wrapper is held by ``DistributedDataParallel``. From stage two on the
        parameters themselves are sharded by FSDP2, which mutates the wrapper
        in place and therefore leaves no module to unwrap.
        """
        local_rank = None
        if env.DEVICE.type == "cuda":
            from deepmd.pt_expt.runtime.env import (
                LOCAL_RANK,
            )

            local_rank = LOCAL_RANK
            torch.cuda.set_device(local_rank)

        if not self.sharding.shards_parameters:
            kwargs: dict[str, Any] = {
                "find_unused_parameters": self._may_have_unused_parameters(),
                "gradient_as_bucket_view": True,
            }
            if local_rank is not None:
                kwargs |= {"device_ids": [local_rank], "output_device": local_rank}
            self.wrapper = torch.nn.parallel.DistributedDataParallel(
                self.wrapper, **kwargs
            )
            # The element banks of an MoE hold most of the parameters, and a
            # step trains the rows of the elements in its batches alone.
            components = [
                component
                for model in self.models.values()
                for component in element_banks(model)
            ]
            if components:
                self._element_rows = ElementRowReduction(components, env.DEVICE)
                self.wrapper.register_comm_hook(None, self._element_rows.hook)
            return

        if fully_shard is None:
            raise RuntimeError(
                "training.zero_stage>=2 requires FSDP2 "
                "(``torch.distributed.fsdp.fully_shard``), which is missing "
                f"from PyTorch {torch.__version__}. Set training.zero_stage "
                "to 0 or 1 to stay on the DDP / ZeRO-1 path."
            )
        # Unlike the DDP constructor, FSDP2 does not broadcast: the ranks have
        # to already agree on the weights before they are cut into shards.
        for tensor in (*self.wrapper.parameters(), *self.wrapper.buffers()):
            dist.broadcast(tensor.data, src=0)
        self.wrapper = fully_shard(
            self.wrapper,
            reshard_after_forward=self.sharding.reshards_after_forward,
        )

    def _log_sharding_strategy(self) -> None:
        """Report the distribution strategy once the wrapper is in place."""
        if self.sharding.enabled:
            log.info(self.sharding.describe())

    def _load_optimizer_state(self, optimizer_state_dict: dict[str, Any]) -> None:
        """Restore optimizer state recorded as one whole.

        Unlike the weights, the optimizer is necessarily built after the model
        is distributed, so under parameter sharding its state is already made
        of shards and the recorded state has to be cut up to match.

        Parameters
        ----------
        optimizer_state_dict : dict[str, Any]
            The optimizer state as recorded in a checkpoint.
        """
        if self.sharding.stage == 1:
            load_optimizer_state(self.optimizer, optimizer_state_dict)
            return
        # An overflow before the first update leaves no state to shard.
        # Distributed checkpoint loading bootstraps empty slots with a dummy
        # update, which would advance Adam's first real step.
        if not self.sharding.shards_parameters or not optimizer_state_dict["state"]:
            self.optimizer.load_state_dict(optimizer_state_dict)
            return
        # Distributed checkpoint loading initializes a slot for every
        # trainable parameter. A partial objective leaves some slots absent.
        saved = optimizer_state_dict["state"]
        inactive = [
            parameter
            for group, stored in zip(
                self.optimizer.param_groups,
                optimizer_state_dict["param_groups"],
                strict=True,
            )
            for parameter, name in zip(group["params"], stored["params"], strict=True)
            if name not in saved
        ]
        set_optimizer_state_dict(
            self.wrapper,
            self.optimizer,
            optim_state_dict=optimizer_state_dict,
            options=StateDictOptions(
                full_state_dict=True, broadcast_from_rank0=True, strict=not inactive
            ),
        )
        for parameter in inactive:
            self.optimizer.state.pop(parameter, None)

    def _create_optimizer(
        self,
        optimizer_class: type[torch.optim.Optimizer],
        **kwargs: Any,
    ) -> torch.optim.Optimizer:
        """Construct the optimizer, sharding its state when the stage asks.

        Parameters
        ----------
        optimizer_class : type[torch.optim.Optimizer]
            The optimizer to construct.
        **kwargs
            Keyword arguments forwarded to the optimizer.

        Returns
        -------
        torch.optim.Optimizer
            The optimizer, wrapped in a ``ZeroRedundancyOptimizer`` when the
            stage shards optimizer state but not the parameters; from stage
            two on FSDP2 already shards the state that the optimizer derives
            from its sharded parameters.
        """
        params = self._step_parameters
        # ZeRO chooses the bucket dtype from every parameter in a partition,
        # including frozen tensors that contribute no storage to that bucket.
        uniform = len({(p.device, p.dtype) for p in params}) == 1
        if (
            uniform
            and not self.sharding.shards_parameters
            and params[0].is_cuda
            and params[0].is_floating_point()
            and optimizer_class in (torch.optim.Adam, torch.optim.AdamW)
        ):
            kwargs["fused"] = True
        if self.sharding.stage == 1:
            return ZeroRedundancyOptimizer(
                params,
                parameters_as_bucket_view=uniform,
                optimizer_class=optimizer_class,
                **kwargs,
            )
        return optimizer_class(params, **kwargs)

    @property
    def _local_optimizer(self) -> torch.optim.Optimizer:
        """Return the optimizer that performs this rank's update.

        A redundancy-sharded optimizer owns no update of its own: it delegates
        to a local optimizer over this rank's share of the parameters, and it
        is that one which holds the per-parameter state and the name routing.
        """
        if self.sharding.stage == 1:
            return self.optimizer.optim
        return self.optimizer

    @property
    def _unwrapped(self) -> "ModelWrapper":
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

    @staticmethod
    def _broadcast_model_stat(model: torch.nn.Module) -> None:
        """Broadcast model parameters and buffers from rank 0 to all ranks."""
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        for b in model.buffers():
            dist.broadcast(b, src=0)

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
        local_progress = collect_training_data_progress(self.training_data_by_task)
        local_progress["model_rng"] = capture_model_rng(env.DEVICE)
        sampling = getattr(self, "task_sampling", "synchronized")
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
        sampling = getattr(self, "task_sampling", "synchronized")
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
        prepare_training_data_schedule(self.training_data_by_task, local_progress)
        self._task_rng = task_rng
        return local_progress

    def ensure_finite_gradients_for_checkpoint(self) -> None:
        """Check the accumulated gradient norm on all ranks before publication."""
        self.nonfinite_grad_guard.raise_if_nonfinite(
            self.wrapper.named_parameters, synchronize=self.is_distributed
        )

    def save_checkpoint(self, step: int) -> None:
        self.ensure_finite_gradients_for_checkpoint()
        data_progress = self._collect_data_progress()
        states = (
            self._collect_checkpoint_states(self._unwrapped, include_optimizer=True)
            if self.sharding.enabled
            else None
        )

        def publish() -> None:
            stores = [self.ckpt_store]
            if self.model_ema is not None:
                stores.append(self.ema_ckpt_store)
            with checkpoint_files(stores, step) as files:
                self._write_checkpoint(
                    files[0], step=step, data_progress=data_progress, states=states
                )
                if self.model_ema is not None:
                    self._write_ema_checkpoint(files[1], step)
            log.info("Saved model to %s", self.ckpt_store.path_for(step))

        self._run_on_chief(publish, operation="checkpoint publication")

    def _save_full_validation_checkpoint(
        self,
        save_path: Path,
        lr: float = 0.0,
        step: int = 0,
        *,
        data_progress: dict[str, Any] | None = None,
        validation_state: dict[str, Any] | None = None,
    ) -> None:
        """Save a checkpoint selected by full validation."""
        del lr
        self._write_checkpoint(
            save_path,
            step=step,
            data_progress=data_progress,
            validation_state=validation_state,
        )

    def _save_full_validation_ema_checkpoint(
        self,
        save_path: Path,
        lr: float = 0.0,
        step: int = 0,
        *,
        validation_state: dict[str, Any],
    ) -> None:
        """Save an EMA-weight checkpoint selected by EMA full validation.

        The validator restores the live weights before selecting a checkpoint,
        so the shadow has to be applied again while writing it.
        """
        del lr
        self._write_ema_checkpoint(save_path, step)

    def _write_ema_checkpoint(self, path: Path, step: int) -> None:
        """EMA deployment snapshots contain only replicated model weights."""
        with self.model_ema.apply_shadow(self.model):
            self._write_checkpoint(path, step=step, include_optimizer=False)

    def _write_checkpoint(
        self,
        ckpt_path: Path,
        *,
        step: int,
        include_optimizer: bool = True,
        states: tuple[dict[str, Any], dict[str, Any] | None] | None = None,
        data_progress: dict[str, Any] | None = None,
        validation_state: dict[str, Any] | None = None,
    ) -> None:
        """Serialize the wrapper, and optionally optimizer and EMA state."""
        wrapper = self._unwrapped
        model_state, optim_state = states or self._collect_checkpoint_states(
            wrapper, include_optimizer=include_optimizer
        )
        if include_optimizer and data_progress is None:
            data_progress = self._collect_data_progress()
        # Sharded state is assembled on the chief; the other ranks have played
        # their part in the collectives above and hold nothing to write.
        if self.rank != 0:
            return
        model_state["_extra_state"]["train_infos"] = {
            **wrapper.train_infos,
            **(validation_state or {}),
            "step": step,
        }
        state: dict[str, Any] = {"model": model_state}
        if optim_state is not None:
            state["optimizer"] = optim_state
            state["optimizer_parameters"] = self._optimizer_parameters
            if self.training_amp.scaler is not None:
                state["grad_scaler"] = self.training_amp.scaler.state_dict()
            if self.scheduler.last_epoch != step:
                state["scheduler_step"] = self.scheduler.last_epoch
            state[DATA_PROGRESS_CHECKPOINT_KEY] = data_progress
        if include_optimizer and self.model_ema is not None:
            state[EMA_CHECKPOINT_KEY] = self.model_ema.state_dict()
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, ckpt_path)

    def _collect_checkpoint_states(
        self,
        wrapper: "ModelWrapper",
        *,
        include_optimizer: bool,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Gather the model and optimizer state a checkpoint records.

        Parameters
        ----------
        wrapper : ModelWrapper
            The wrapper containing the original task models.
            Under parameter sharding it is the sharded wrapper itself, because
            FSDP2 shards in place and compilation is rejected alongside it.
        include_optimizer : bool
            Whether the optimizer state belongs in the checkpoint.

        Returns
        -------
        tuple[dict[str, Any], dict[str, Any] | None]
            The model state and the optimizer state. Under sharding both are
            complete only on the chief; the other ranks contribute their shards
            and receive placeholders.
        """
        if self.sharding.shards_parameters:
            # FSDP2 reassembles the shards, so every rank has to take part.
            options = StateDictOptions(full_state_dict=True, cpu_offload=True)
            model_state = get_model_state_dict(wrapper, options=options)
            if not include_optimizer:
                return model_state, None
            if self.scheduler.last_epoch == 0 and not self.optimizer.state:
                return model_state, self.optimizer.state_dict()
            return model_state, get_optimizer_state_dict(
                wrapper, self.optimizer, options=options
            )
        model_state = wrapper.state_dict()
        if not include_optimizer:
            return model_state, None
        if self.sharding.shards_optimizer_state:
            return model_state, collect_optimizer_state(self.optimizer)
        return model_state, self.optimizer.state_dict()

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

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
        for key, loss in self.losses.items():
            if getattr(loss, "hessian_method", None) is None:
                continue
            # An unset schedule leaves autocast to each descriptor.
            autocast = (
                any(getattr(m, "use_amp", False) for m in self.models[key].modules())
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
                if self.multi_task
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
        objective = self.losses[task_key]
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
            self._planner = BatchPlanner(self.model)
        executors = self._unwrapped.executors
        if executors:
            for executor in executors.values():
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

    def _make_training_tasks(self) -> TrainingTaskCollection:
        """Build the task collection in model order."""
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

    @contextmanager
    def _warmup_context(self) -> Iterator[None]:
        """Keep speculative training forwards out of data, random and contact histories."""
        records = [
            (m, m.contacts.clone()) for m in active_contact_clamps(self._unwrapped)
        ]
        devices = [env.DEVICE] if env.DEVICE.type == "cuda" else []
        with (
            preserve_training_data_progress(self.training_data_by_task),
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
        if self.opt_type not in ("Adam", "AdamW", "HybridMuon"):
            return
        tasks = [
            task
            for task in self.training_tasks
            if self._training_scope(task.key) is not CompileScope.NONE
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
            super().run(self.training_tasks)
            if self.change_bias_after_training and self.num_steps > self.start_step:
                self._change_bias_after_training()
                self.save_checkpoint(self.num_steps)
        finally:
            if self._prefetch is not None:
                self._prefetch.close()
                self._prefetch = None
                self._planner = None
            self._close_data_systems()
        if self.rank_context.is_chief:
            log.info(f"Trained model has been saved to: {self.save_ckpt}")

    def _close_data_systems(self) -> None:
        """Release asynchronous data pipelines owned by this trainer."""
        closed: set[int] = set()
        for data_by_task in (
            self.training_data_by_task,
            self.validation_data_by_task,
        ):
            for data_system in data_by_task.values():
                if data_system is None or id(data_system) in closed:
                    continue
                closed.add(id(data_system))
                close = getattr(data_system, "close", None)
                if close is not None:
                    close()

    def _change_bias_after_training(self) -> None:
        if self.rank == 0:
            change_model_out_bias_by_task(
                self.models,
                self._sample_funcs,
                self.model_keys,
                bias_adjust_mode="change-by-statistic",
            )
        if self.is_distributed:
            for model_key in self.model_keys:
                self._broadcast_model_stat(self.models[model_key])
        self.model = self.models if self.multi_task else self.models[DEFAULT_TASK_KEY]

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
                self._save_full_validation_ema_checkpoint,
                self.ensure_finite_gradients_for_checkpoint,
            ),
            (self.full_validator, self._save_full_validation_checkpoint, prepare_live),
        ):
            if validator is not None:
                validator.run(
                    step_id=display_step,
                    display_step=display_step,
                    lr=learning_rate,
                    save_checkpoint=save,
                    prepare_checkpoint=prepare,
                )

    def select_task(self, tasks: TrainingTaskCollection) -> TrainingTask:
        """Select a task independently of rank-local data draws."""
        return tasks.select(choice=self._task_rng.choice)

    def on_train_begin(self, tasks: TrainingTaskCollection) -> None:
        """Switch the wrapper to training mode."""
        self.wrapper.train()
        if self.tensorboard_dir is not None:
            self._last_event_time = time.monotonic()
            if self.rank_context.is_chief:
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
            or self.multi_task
            or self.sharding.shards_parameters
        ):
            return
        data = self.training_data_by_task[DEFAULT_TASK_KEY]
        if (
            isinstance(data, LmdbDataSystem)
            and not self.pair_filter_enabled_by_task[DEFAULT_TASK_KEY]
        ):
            model = graph_model(self.model)
            # A DDP forward can broadcast buffers read by neighbor search.
            # Keep those reads on the consumer stream.
            if self.is_distributed and (
                model.atomic_model.pair_excl is not None
                or hasattr(model, "virtual_scale_mask")
            ):
                model = None
            self._prefetch = BatchPrefetch(data, model)
            self._planner = BatchPlanner(self.model)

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

    def on_train_end(self, tasks: TrainingTaskCollection) -> None:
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
        except Exception:
            if not self._training_failed:
                self._training_failed = True
                raise
            log.exception("Could not close the training %s", name)

    def _write_train_event(
        self, task_key: str, step: int, metrics: dict[str, Any], lr: float
    ) -> None:
        records = [(task_key, metrics)]
        if self.is_distributed:
            records = [None] * self.world_size if self.rank_context.is_chief else None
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

    def collect_display_results(
        self,
        tasks: TrainingTaskCollection,
        *,
        active_task: TrainingTask,
        step: int,
        step_result: TrainStepResult,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Collect display metrics in eval mode, then resume training mode."""
        was_training = self.wrapper.training
        self.wrapper.eval()
        try:
            return super().collect_display_results(
                tasks, active_task=active_task, step=step, step_result=step_result
            )
        finally:
            self.wrapper.train(was_training)

    def train_step(self, task: TrainingTask, step: int) -> TrainStepResult:
        """Run one optimizer step."""
        task_key = task.key
        self.optimizer.zero_grad(set_to_none=True)
        switching = step == self.training_amp.cutoff_step and step > self.start_step
        if switching:
            self._switch_training_precision(step)
        cur_lr_sched = self.scheduler.get_last_lr()[0]
        self._last_train_lr = (step, cur_lr_sched)
        model = self.models[task_key]
        batch = Batch(*self.get_data(is_train=True, task_key=task_key))
        geometry = (
            self._prefetch.take_geometry() if self._prefetch is not None else None
        )
        if self._prefetch is not None and geometry is None:
            geometry = batch.geometry(model)
        if self._element_rows is not None:
            self._element_rows.observe(batch.inputs["atype"])
        if self._planner is not None:
            self._planner.update(batch, geometry)
        if (
            self._prefetch is not None
            and self._planner is not None
            and not switching
            and self._prefetch.can_overlap
            and self._planner.can_prefetch
            and self._can_prefetch(step)
        ):
            self._prefetch.submit()
        with self._training_context(task_key), use_batch_graph(model, geometry):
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
            fields = self.losses[task_key].metric_labels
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

    def on_iteration_end(self) -> None:
        """Advance the profiler after all events for this step."""
        if self.profiler is not None:
            self.profiler.step()

    def evaluate_validation(
        self,
        task: TrainingTask,
        step: int,
        step_result: TrainStepResult | None,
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

        metrics = ValidationMetricAccumulator(self.losses[task.key].metric_labels)
        for _ii in range(task.valid_numb_batch):
            val_input, val_label = self.get_data(is_train=False, task_key=task.key)
            if not val_input:
                break
            _vloss, vmore, atom_mask = self._unwrapped(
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
                atom_mask=atom_mask,
            )
            del _vloss, vmore, atom_mask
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


def model_change_out_bias(
    _model: Any,
    _sample_func: Any,
    _bias_adjust_mode: str = "change-by-statistic",
    preset_out_bias: dict | None = None,
) -> Any:
    """Change the output bias of a model based on sampled data.

    Parameters
    ----------
    _model
        The model whose bias should be adjusted.
    _sample_func
        Callable that returns sampled data for bias computation.
    _bias_adjust_mode
        ``"change-by-statistic"`` or ``"set-by-statistic"``.
    preset_out_bias
        Optional preset override. An empty mapping ignores checkpoint presets;
        omitting it preserves training and fine-tuning behavior.

    Returns
    -------
    The model with updated bias.
    """
    from deepmd.dpmodel.model.dp_model import (
        DPModelBase,
    )

    return change_model_out_bias(
        _model,
        _sample_func,
        bias_adjust_mode=_bias_adjust_mode,
        recompute_input_stats=isinstance(_model, DPModelBase),
        preset_out_bias=preset_out_bias,
    )
