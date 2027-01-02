# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read training inputs and publish model or restart checkpoints."""

from __future__ import (
    annotations,
)

import filecmp
import hashlib
import json
import logging
import math
import os
import shutil
from dataclasses import (
    dataclass,
    field,
)
from functools import (
    cached_property,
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
    Literal,
)

from deepmd import (
    checkpoint,
)
from deepmd.checkpoint.archive import (
    write_snapshot,
)
from deepmd.checkpoint.tasks import (
    TaskDirectory,
    check_tensor_layout,
    project_state,
    restore_task,
    shared_links,
    task_state,
)
from deepmd.config.task_names import (
    DEFAULT_TASK_KEY,
    validate_tasks,
)
from deepmd.files.identity import (
    check_output_paths,
)
from deepmd.files.log_file import (
    log_destinations,
)
from deepmd.files.models import (
    resolve_model_path,
)
from deepmd.train.progress.result import (
    PublishedCheckpoint,
)
from deepmd.train.progress.sampling import (
    DATA_PROGRESS_CHECKPOINT_KEY,
)
from deepmd.train.progress.storage import (
    checkpoint_files,
)
from deepmd.train.sampling.plan import rng as sampling_rng

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )

    import torch

    from deepmd.checkpoint.tasks import (
        CheckpointHead,
    )
    from deepmd.dpmodel.assembly.sharing import (
        SharedGroup,
    )
    from deepmd.dpmodel.assembly.tasks import (
        TaskModels,
    )
    from deepmd.train.progress.storage import (
        CheckpointStore,
    )
    from deepmd.train.reporting.metrics import (
        TrainingMetricAccumulator,
    )
    from deepmd.train.reporting.selection import (
        ValidationProposal,
    )
    from deepmd.train.schedule.precision import (
        TrainingAmpPolicy,
    )
    from deepmd.train.session.ema import (
        ModelEMA,
    )
    from deepmd.train.session.objective import (
        TrainingObjective,
    )
    from deepmd.train.session.tasks import (
        TrainingTask,
    )

log = logging.getLogger(__name__)

type TrainingMode = Literal["init", "restart", "finetune"]

_TRAINING_VERSION = 4
EMA_CHECKPOINT_KEY = "ema"


def check_finite_updates(
    model: dict[str, Any],
    parameters: list[tuple[list[str], bool]],
    optimizer: dict[str, Any] | None,
    shadows: dict[str, torch.Tensor],
) -> None:
    """Check trainable weights, EMA shadows and update state at publication.

    Model buffers can contain infinite sentinels. A full snapshot can combine
    device weights, host moments and scalar counters on either device.
    """
    import torch

    from deepmd.train.optimizer.state import (
        nonfinite_flags,
    )

    weights = [model[names[0]] for names, trainable in parameters if trainable]
    weights.extend(dict.fromkeys(shadows.values()))
    if optimizer is not None:
        for record in (*optimizer["state"].values(), *optimizer["param_groups"]):
            weights.extend(v for v in record.values() if isinstance(v, torch.Tensor))
    for invalid in nonfinite_flags(weights):
        if invalid:
            raise RuntimeError(
                "Non-finite weight or optimizer state. Cannot save checkpoint. "
                "Check the learning rate, gradient_max_norm and training precision."
            )


def optimizer_parameters(wrapper: TaskModels) -> list[tuple[list[str], bool]]:
    """Record each optimizer slot's model paths and trainability before sharding.

    The first occurrence of a parameter determines its position in
    ``wrapper.parameters()``. Subsequent occurrences identify every task
    whose gradients contribute to that slot.
    """
    aliases: dict[torch.nn.Parameter, list[str]] = {}
    for name, parameter in wrapper.named_parameters(remove_duplicate=False):
        aliases.setdefault(parameter, []).append(name)
    return [(names, parameter.requires_grad) for parameter, names in aliases.items()]


def progress_digest(value: Any) -> str:
    """Identify checkpoint metadata without copying device tensors."""
    import torch

    def tensor_layout(item: Any) -> tuple[tuple[int, ...], str]:
        if not isinstance(item, torch.Tensor):
            raise TypeError(
                f"Invalid checkpoint metadata of type {type(item).__name__}."
            )
        return tuple(item.shape), str(item.dtype)

    data = json.dumps(value, separators=(",", ":"), default=tensor_layout)
    return hashlib.sha256(data.encode()).hexdigest()


def _progress_digests(
    progress: Mapping[str, Any], train_infos: Mapping[str, Any]
) -> dict[str, str]:
    """Bind optional records to their original contents, including empty states.

    The model and optimizer loaders validate tensor slots against live parameters.
    The remaining state must be complete even if this run changes its data,
    discards pending diagnostics or disables a feature.
    """
    records = {
        name: progress[name]
        for name in (
            "training_plan",
            "recent",
            "grad_scaler",
            "training_metrics",
            "validation_progress",
            EMA_CHECKPOINT_KEY,
        )
    }
    records["ranking"] = {
        key: value
        for key, value in train_infos.items()
        if key.startswith("full_validation_")
    }
    return {name: progress_digest(value) for name, value in records.items()}


def _validate_optimizer_clocks(
    path: str, slots: dict[int, dict[str, Any]], updates: int
) -> None:
    """No parameter or row can have completed more updates than the run."""
    import torch

    for key, slot in slots.items():
        if not isinstance(slot, dict):
            raise ValueError(f"Invalid optimizer slot {key!r} in '{path}'.")
        if "step" not in slot:
            continue
        clock = torch.as_tensor(slot["step"], device="cpu")
        if not ((clock >= 0) & (clock <= updates)).all():
            raise ValueError(
                f"Optimizer step for slot {key!r} in '{path}' must be between 0 and {updates}."
            )


@dataclass(frozen=True)
class TrainingProgress:
    """Training state recorded alongside the weights of a restart checkpoint."""

    batches_consumed: int = 0
    train_infos: dict[str, Any] | None = None
    optimizer: dict[str, Any] | None = None
    optimizer_parameters: list[tuple[list[str], bool]] | None = None
    scheduler_step: int = 0
    plan: dict[str, Any] | None = None
    recent: tuple[dict[int, tuple[int, ...]], ...] = ()
    grad_scaler: dict[str, Any] | None = None
    ema: dict[str, Any] | None = None
    data_progress: dict[str, Any] | None = None
    training_metrics: dict[str, Any] | None = None
    validation_progress: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_checkpoint(
        cls,
        path: str,
        run: dict[str, Any] | None,
        train_infos: dict[str, Any] | None,
    ) -> TrainingProgress:
        """Require a complete v4 snapshot before applying any restart policy."""
        if (
            run is None
            or type(run.get("training_version")) is not int
            or run["training_version"] != _TRAINING_VERSION
        ):
            raise ValueError(
                f"Cannot restart '{path}'. --restart requires a complete v4 training "
                "checkpoint. Use --init-model for compatible weights alone."
            )
        required = {
            "optimizer",
            "optimizer_parameters",
            "progress_digests",
            "optimizer_slots",
            "training_plan",
            "recent",
            "scheduler_step",
            "grad_scaler",
            EMA_CHECKPOINT_KEY,
            DATA_PROGRESS_CHECKPOINT_KEY,
            "training_metrics",
            "validation_progress",
        }
        if missing := required.difference(run):
            raise ValueError(
                f"Cannot restart '{path}'. Missing training state {sorted(missing)}. "
                "Use --init-model for weights alone."
            )
        step = train_infos.get("step") if isinstance(train_infos, dict) else None
        scheduler_step = run["scheduler_step"]
        if (
            type(step) is not int
            or type(scheduler_step) is not int
            or not 0 <= scheduler_step <= step
        ):
            raise ValueError(
                f"Invalid training progress in '{path}'. Expected "
                "0 <= scheduler_step <= step, got "
                f"scheduler_step={scheduler_step!r}, step={step!r}."
            )
        optimizer = run["optimizer"]
        if (
            not isinstance(optimizer, dict)
            or not isinstance(optimizer.get("state"), dict)
            or not isinstance(run["optimizer_parameters"], list)
            or tuple(optimizer["state"]) != run["optimizer_slots"]
        ):
            raise ValueError(f"Incomplete optimizer slots in '{path}'.")
        _validate_optimizer_clocks(path, optimizer["state"], scheduler_step)
        for key in (
            DATA_PROGRESS_CHECKPOINT_KEY,
            "training_metrics",
            "validation_progress",
        ):
            if not isinstance(run[key], dict):
                raise ValueError(f"Invalid {key} in '{path}'.")
        for key in ("grad_scaler", EMA_CHECKPOINT_KEY):
            if run[key] is not None and not isinstance(run[key], dict):
                raise ValueError(f"Invalid {key} in '{path}'.")
        expected = run["progress_digests"]
        for name, digest in _progress_digests(run, train_infos).items():
            if not isinstance(expected, dict) or expected.get(name) != digest:
                raise ValueError(f"Incomplete or modified {name} in '{path}'.")
        recent = run["recent"]
        if (
            not isinstance(recent, tuple)
            or len(recent) != 1 + int(run[EMA_CHECKPOINT_KEY] is not None)
            or not all(isinstance(records, dict) for records in recent)
        ):
            raise ValueError(f"Invalid checkpoint retention history in '{path}'.")
        plan = run["training_plan"]
        if (
            not isinstance(plan, dict)
            or type(plan.get("num_steps")) is not int
            or plan["num_steps"] < step
            or "epoch_lengths" not in plan
            or "enable_amp" not in plan
            or not isinstance(plan.get("learning_rate"), dict)
            or not {"start_lr", "type"}.issubset(plan["learning_rate"])
            or not isinstance(plan.get("task_probabilities"), dict)
        ):
            raise ValueError(f"Invalid or incomplete training plan in '{path}'.")
        probabilities = list(plan["task_probabilities"].values())
        if not all(
            type(p) in (int, float) and 0 <= p <= 1 for p in probabilities
        ) or not math.isclose(sum(probabilities), 1.0, rel_tol=1e-12):
            raise ValueError(f"Invalid task probabilities in '{path}'.")
        return cls(
            batches_consumed=step,
            train_infos={k: v for k, v in train_infos.items() if k != "step"},
            optimizer=optimizer,
            plan=plan,
            recent=recent,
            optimizer_parameters=run["optimizer_parameters"],
            scheduler_step=scheduler_step,
            grad_scaler=run["grad_scaler"],
            ema=run[EMA_CHECKPOINT_KEY],
            data_progress=run[DATA_PROGRESS_CHECKPOINT_KEY],
            training_metrics=run["training_metrics"],
            validation_progress=run["validation_progress"],
        )

    @property
    def has_display(self) -> bool:
        """Whether the chief has a metric window or reader cursor to restore."""
        return bool(self.training_metrics or self.validation_progress)

    def restore_display(
        self,
        accumulator: TrainingMetricAccumulator | None,
        readers: Mapping[str, tuple[Mapping[str, Any], TrainingTask]],
        *,
        device: torch.device,
    ) -> None:
        """Continue the chief's display window and matching validation streams.

        The validation readers maintain their own cursors. Only a reader
        with an unchanged configuration can resume the saved position.
        """
        window = self.training_metrics
        if accumulator is not None and window:
            accumulator.load_state_dict(window, device=device)
        validation = self.validation_progress
        for key, (params, task) in readers.items():
            if key in validation:
                saved, cursor = validation[key]
                # Version 1 stored the chief's seed with training progress.
                # Validation runs on the chief regardless of the rank count.
                if (
                    self.data_progress is not None
                    and self.data_progress["version"] == 1
                ):
                    saved = {**saved, "seed": self.data_progress["configured_seed"]}
                if params == saved:
                    task.validation_rng.set_state(
                        sampling_rng.numpy_state(cursor["rng"])
                    )
                    task.validation_data.load_state_dict(cursor["reader"])


@dataclass(frozen=True)
class TrainingSource:
    """Host-side weights and the run state needed by one training operation.

    Initialization and restart preserve the distinction between omitted
    settings and explicit values when applying checkpoint defaults to the
    target. Fine-tuning resolves source defaults before deriving its rules.
    """

    path: str
    mode: TrainingMode
    model_params: dict[str, Any]
    model_state: Mapping[str, Any]
    progress: TrainingProgress = field(default_factory=TrainingProgress)
    sha256: str | None = None

    @classmethod
    def load(
        cls,
        *,
        init_model: str | Path | TrainingSource | None = None,
        restart_model: str | Path | TrainingSource | None = None,
        finetune_model: str | Path | TrainingSource | None = None,
    ) -> TrainingSource | None:
        """Open the requested source once, retaining optimizer state only for restart."""
        requests: list[tuple[TrainingMode, str | Path | TrainingSource]] = [
            (mode, path)
            for mode, path in (
                ("init", init_model),
                ("restart", restart_model),
                ("finetune", finetune_model),
            )
            if path is not None
        ]
        if not requests:
            return None
        if len(requests) != 1:
            raise ValueError(
                "init_model, restart_model and finetune_model are mutually exclusive."
            )
        import torch.distributed as dist

        mode, path = requests[0]
        if isinstance(path, cls):
            if path.mode != mode:
                raise ValueError(f"Expected a {mode} source, got {path.mode}.")
            return path
        source = resolve_model_path(path, suffixes=(".pt",))
        # In distributed training the chief checks the reserved log as part
        # of the synchronized output preparation.
        distributed = "LOCAL_RANK" in os.environ or (
            dist.is_available() and dist.is_initialized()
        )
        if logs := log_destinations(pending=not distributed):
            check_output_paths(logs, [source])
        return cls.from_path(source, mode=mode, fingerprint=distributed)

    @classmethod
    def from_path(
        cls, path: str, *, mode: TrainingMode, fingerprint: bool = False
    ) -> TrainingSource:
        """Read an already resolved local file for one training operation."""
        # Output checks may run in a different working directory. Preserve
        # the selected entry as well as any numbered target it points to.
        path = str(Path(path).absolute())
        from deepmd.dpmodel.definition.records import (
            MODEL_VERSION,
        )

        if Path(path).suffix != ".pt":
            raise ValueError(f"Expected a .pt checkpoint, got {path!r}.")
        with Path(path).open("rb") as stream:
            digest = None
            if fingerprint:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                stream.seek(0)
            saved = checkpoint.read(stream, include_progress=mode == "restart")
        progress = TrainingProgress()
        if mode == "restart":
            if saved.version != MODEL_VERSION:
                raise ValueError(
                    f"Cannot restart '{path}' from a version {saved.version} checkpoint. "
                    "Use --init-model or --finetune for its weights."
                )
            progress = TrainingProgress.from_checkpoint(
                path, saved.progress, saved.state["_extra_state"].get("train_infos")
            )
        params = (
            saved.definition
            if mode == "finetune"
            else saved.state["_extra_state"]["model_params"]
        )
        return cls(path, mode, params, saved.state, progress=progress, sha256=digest)

    @cached_property
    def task_params(self) -> dict[str, dict[str, Any]]:
        """Expose task scripts in checkpoint order, preserving absent metadata."""
        if "model_dict" in self.model_params:
            return self.model_params["model_dict"]
        return {DEFAULT_TASK_KEY: self.model_params} if self.model_params else {}

    def select_finetune_head(
        self, head: CheckpointHead = None
    ) -> tuple[TrainingSource, dict[str, Any], str]:
        """Select one source task and preserve its original name and weights."""
        if self.mode != "finetune":
            raise ValueError("Selecting a transfer task requires a fine-tuning source.")
        tasks = TaskDirectory(self.model_params)
        name = tasks.resolve(head)
        if name is None:
            return self, self.model_params, DEFAULT_TASK_KEY
        state = task_state(
            self.model_state, self.model_params, name, preserve_name=True
        )
        script = state["_extra_state"]["model_params"]
        source = TrainingSource(self.path, self.mode, script, state, sha256=self.sha256)
        return source, tasks.definition(name), name

    def restore_finetune_model(
        self, head: str
    ) -> tuple[torch.nn.Module, dict[str, Any]]:
        """Return an independent model for type remapping and its source script."""
        state = task_state(
            self.model_state,
            self.model_params,
            head if "model_dict" in self.model_params else None,
        )
        return restore_task(state), state["_extra_state"]["model_params"]

    @cached_property
    def shared_links(self) -> dict[str, SharedGroup] | None:
        """Return the sharing topology of an expanded multi-task script."""
        return shared_links(self.model_state)

    def bind_references(
        self,
        wrapper: TaskModels,
        groups: Mapping[str, SharedGroup] | None,
        *,
        inherit_model: bool,
    ) -> None:
        """Resolve archived identities before selecting optimizer slots.

        Restart and definition inheritance preserve every reference. An
        explicit initialization target owns its sharing layout. When the
        original groups are retained, check their saved uses, excluding
        expert banks introduced by the target.
        """
        if not wrapper.multi_task or self.mode == "finetune":
            return
        extra = self.model_state["_extra_state"]
        if extra.get("model_version", 3) == 3:
            return
        references = extra.get("references", {})
        if self.mode == "restart" or inherit_model:
            wrapper.restore_references(references)
            return
        if groups and self.shared_links:
            # Component names and the declaration order do not determine
            # identity. Each selected use includes its sharing level.
            source = {frozenset(g.links) for g in self.shared_links.values()}
            target = {frozenset(g.links) for g in groups.values()}
            if source == target:
                wrapper.restore_references(references, included=self.model_state.keys())

    def model_defaults(self, target: dict[str, Any]) -> dict[str, Any]:
        """Match the input layout before using the checkpoint to expand presets.

        A single task and a named task called Default use the same weight
        paths but different EMA keys. Initialization can project one onto
        the other. Restart must also preserve task indices and optimizer order.
        """
        if self.mode == "restart":
            if not self.model_params:
                raise ValueError(
                    f"Cannot restart '{self.path}' without model_params to verify "
                    "task and element order. Use --init-model for weights alone."
                )
            for definition in (self.model_params, target):
                if "model_dict" in definition:
                    validate_tasks(definition["model_dict"])
            saved = list(self.model_params.get("model_dict", ()))
            requested = list(target.get("model_dict", ()))
            if saved != requested:
                raise ValueError(
                    f"Cannot restart '{self.path}' with a different model_dict layout. "
                    f"Expected {saved or 'an unnamed model'}, got "
                    f"{requested or 'an unnamed model'}. Use --init-model for weights alone."
                )
        if "model_dict" in target:
            if "model_dict" not in self.model_params:
                return {"model_dict": self.task_params}
            return self.model_params
        return self.task_params.get(DEFAULT_TASK_KEY, {})

    def restore_weights(self, wrapper: TaskModels) -> None:
        """Load weights into the target architecture before binding the optimizer."""
        import torch

        from deepmd.train.prepare.inheritance import (
            validate_saved_readouts,
        )
        from deepmd.train.prepare.weights import (
            added_expert_banks,
            task_type_table,
        )

        extra = wrapper.get_extra_state()
        validate_saved_readouts(self, extra["model_params"])
        state = project_state(
            self.model_state,
            lambda name: (
                name if self.mode == "restart" or not task_type_table(name) else None
            ),
        )
        tables = {
            name: value
            for name, value in wrapper.named_buffers(remove_duplicate=False)
            if task_type_table(name)
        }
        if self.mode == "restart":
            additions = check_tensor_layout(wrapper.model, state)
            # The input must describe the same effective exclusions, including
            # symmetric pairs and any type remapping in a composed model.
            for name, table in tables.items():
                saved = self.model_state.get(name)
                if saved is not None and not torch.equal(table.cpu(), saved):
                    raise ValueError(
                        f"Cannot restart '{self.path}' with different exclusions "
                        f"or type mappings at {name!r}. Use --init-model to "
                        "initialize a task with different settings."
                    )
        else:
            # Initialization keeps the target's type tables and may add
            # complete expert banks without inheriting their values.
            state.update(tables)
            additions = check_tensor_layout(
                wrapper.model,
                state,
                additions=added_expert_banks(wrapper, self.task_params),
            )
        state["_extra_state"] = extra
        missing, unexpected = wrapper.load_state_dict(
            state, strict=self.mode == "restart"
        )
        if unexpected:
            raise ValueError(
                "The checkpoint contains entries absent from the target model: "
                f"{', '.join(unexpected[:5])}"
            )
        if missing and (required := set(missing) - additions):
            raise ValueError(
                "The checkpoint is missing required entries: "
                f"{', '.join(sorted(required)[:5])}"
            )

    def _validate_shared_values(self, wrapper: TaskModels) -> None:
        """Require one archived value for every shared destination tensor."""
        import torch

        # Restart checks parameter aliases against the optimizer slot table.
        # Initialization can bind independent sources to a shared target.
        slots = wrapper.named_buffers(remove_duplicate=False)
        if self.mode == "init":
            slots = chain(slots, wrapper.named_parameters(remove_duplicate=False))
        owners: dict[torch.Tensor, str] = {}
        for name, slot in slots:
            value = self.model_state.get(name)
            if value is None:
                continue
            owner = owners.setdefault(slot, name)
            if owner == name:
                continue
            first = self.model_state[owner]
            if not first.is_set_to(value) and not torch.equal(first, value):
                raise ValueError(
                    f"Conflicting values for shared state in {self.path!r} at "
                    f"{owner!r} and {name!r}. Select a common source or use "
                    "independent components."
                )

    def _matches_sharing(self, parameters: list[tuple[list[str], bool]]) -> bool:
        """Check that saved tensors identify the expected parameter owners."""
        import torch

        explicit = self.progress.optimizer_parameters is not None
        owners: dict[int, int] = {}
        for slot, (names, _) in enumerate(parameters):
            first = None
            for name in names:
                tensor = self.model_state.get(name)
                if tensor is None or not tensor.numel():
                    continue
                # ZeRO views can share storage at distinct offsets. Each
                # nonempty address must belong to exactly one optimizer slot.
                if owners.setdefault(tensor.data_ptr(), slot) != slot:
                    return False
                if first is None:
                    first = tensor
                elif not first.is_set_to(tensor):
                    # A full-state gather may copy each alias independently.
                    # Only the name table establishes identity in this case.
                    if (
                        not explicit
                        or first.dtype != tensor.dtype
                        or not torch.equal(first, tensor)
                    ):
                        return False
        return True

    def keep_descriptor_trainability(self, wrapper: TaskModels) -> bool:
        """Preserve residual updates only when explicitly recorded for these slots."""
        return (
            self.mode == "restart"
            and self.progress.optimizer_parameters == optimizer_parameters(wrapper)
        )

    def validate_parameters(
        self,
        wrapper: TaskModels,
        parameters: list[tuple[list[str], bool]],
        *,
        inherit_model: bool = False,
    ) -> None:
        """Check the effective sharing and ordering before distributing parameters."""
        if wrapper.multi_task and self.mode in ("init", "restart"):
            self._validate_shared_values(wrapper)
        if self.mode != "restart":
            if (
                inherit_model
                and wrapper.multi_task
                and self.shared_links is None
                and not self._matches_sharing(parameters)
            ):
                raise ValueError(
                    f"Parameter sharing in '{self.path}' does not match the input. "
                    "Supply the original shared_dict references with --use-pretrain-script."
                )
            return

        if (
            self.progress.optimizer_parameters != parameters
            or not self._matches_sharing(parameters)
        ):
            raise ValueError(
                f"Cannot restart '{self.path}' with a different optimizer parameter "
                "order, trainability or sharing. Use the checkpoint's model settings "
                "or --init-model to initialize weights without optimizer state."
            )
        self._validate_optimizer_state(parameters)

    def _validate_optimizer_state(
        self, parameters: list[tuple[list[str], bool]]
    ) -> None:
        """Match stored slots to the complete model before any sharding.

        The optimizer owns a single ordered group, including frozen and
        inactive parameters. State may omit unused slots. Every stored
        slot belongs to the group and uses its global integer index.
        """
        optimizer = self.progress.optimizer
        assert optimizer is not None
        groups = optimizer.get("param_groups")
        state = optimizer.get("state")
        if (
            not isinstance(groups, list)
            or len(groups) != 1
            or not isinstance(groups[0], dict)
            or not isinstance(groups[0].get("params"), list)
            or not isinstance(state, dict)
        ):
            raise ValueError(
                f"Invalid optimizer in '{self.path}'. Expected a state dictionary "
                "and a single parameter group."
            )
        keys = groups[0]["params"]
        if len(keys) != len(parameters) or any(
            type(key) is not int or key != index for index, key in enumerate(keys)
        ):
            raise ValueError(
                f"Cannot restart '{self.path}' with a different optimizer parameter "
                "group or slot order."
            )
        for key, slot in state.items():
            if type(key) is not int or not 0 <= key < len(keys):
                raise ValueError(
                    f"Optimizer state in '{self.path}' refers to unknown slot {key!r}."
                )
            if not isinstance(slot, dict):
                raise ValueError(
                    f"Expected an optimizer state dictionary for {parameters[key][0][0]!r} "
                    f"in '{self.path}'."
                )


@dataclass
class TrainingClock:
    """Committed batches and successful updates, including restored progress."""

    batches_consumed: int
    updates_applied: int

    def commit(self, applied: bool) -> None:
        self.batches_consumed += 1
        self.updates_applied += int(applied)


@dataclass
class CheckpointWriter:
    """Publish the training state of one update or its EMA weights alone.

    The wrapper and optimizer remain live throughout training. Parameter
    names and aliases describe the complete model before distribution.
    """

    wrapper: TrainingObjective
    optimizer: torch.optim.Optimizer
    parameters: list[tuple[list[str], bool]]
    shard_optimizer: bool
    rank: int
    amp: TrainingAmpPolicy
    clock: TrainingClock
    plan: dict[str, Any]
    stores: tuple[CheckpointStore, ...]
    ema: ModelEMA | None
    ema_validation_state: dict[str, Any]
    training_metrics: TrainingMetricAccumulator | None = None
    validation_readers: dict[str, tuple[Mapping[str, Any], TrainingTask]] = field(
        default_factory=dict
    )

    def collect(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Collect the complete optimizer state alongside the chief's model."""
        if not self.shard_optimizer:
            return self.wrapper.state_dict(), self.optimizer.state_dict()
        from deepmd.train.optimizer.zero import (
            collect_optimizer_state,
        )
        from deepmd.train.session.parallel import (
            rank_operation,
        )

        with rank_operation("capture the model before gathering optimizer shards"):
            model = self.wrapper.state_dict() if self.rank == 0 else {}
        return model, collect_optimizer_state(self.optimizer)

    def _write(
        self,
        path: Path,
        step: int,
        model: dict[str, Any],
        *,
        train_infos: dict[str, Any],
        progress: dict[str, Any] | None = None,
    ) -> None:
        from deepmd.train.session.ema import (
            EMA_MODEL_STATE_KEY,
        )

        progress = progress or {}
        shadows = (
            progress[EMA_CHECKPOINT_KEY][EMA_MODEL_STATE_KEY]
            if progress.get(EMA_CHECKPOINT_KEY) is not None
            else {}
        )
        check_finite_updates(model, self.parameters, progress.get("optimizer"), shadows)
        model["_extra_state"]["train_infos"] = {**train_infos, "step": step}
        if progress:
            progress["progress_digests"] = _progress_digests(
                progress, model["_extra_state"]["train_infos"]
            )
        write_snapshot(path, model, progress=progress)

    def write_restart_checkpoint(
        self,
        path: Path,
        *,
        step: int,
        data_progress: dict[str, Any],
        validation_state: dict[str, Any] | None = None,
        ema_validation: dict[str, Any] | None = None,
        periodic: bool = False,
        snapshot: tuple[dict[str, Any], dict[str, Any]] | None = None,
        ema_path: Path | None = None,
    ) -> None:
        """Write the restart state and reuse its averaged weights for a periodic save."""
        model, optimizer = snapshot or self.collect()
        if self.rank != 0:
            return
        # Explicit empty states distinguish inactive features and untouched
        # optimizer slots from a truncated training record.
        progress = {
            "training_version": _TRAINING_VERSION,
            "training_plan": self.plan,
            "optimizer": optimizer,
            "optimizer_parameters": self.parameters,
            "optimizer_slots": tuple(optimizer["state"]),
            "scheduler_step": self.clock.updates_applied,
            "grad_scaler": self.amp.scaler.state_dict()
            if self.amp.scaler is not None
            else None,
            EMA_CHECKPOINT_KEY: self.ema.state_dict() if self.ema is not None else None,
            DATA_PROGRESS_CHECKPOINT_KEY: data_progress,
            "training_metrics": self.training_metrics.state_dict()
            if self.training_metrics is not None
            else {},
            "validation_progress": {
                key: (
                    params,
                    {
                        "reader": task.validation_data.state_dict(),
                        "rng": sampling_rng.get_state(task.validation_rng),
                    },
                )
                for key, (params, task) in self.validation_readers.items()
            },
        }
        if self.ema is not None:
            progress[EMA_CHECKPOINT_KEY]["validation_state"] = {
                **self.ema_validation_state,
                **(ema_validation or {}),
            }
        # A continuation protects the online source while managing prior
        # numbered entries and its paired EMA publication.
        recent = tuple(store.history() for store in self.stores)
        if ema_path is not None:
            self.write_ema_weights(
                ema_path,
                step=step,
                snapshot=progress[EMA_CHECKPOINT_KEY],
                validation_state=progress[EMA_CHECKPOINT_KEY]["validation_state"],
            )
            if periodic:
                recent[1][step] = self.stores[1].staged_revision(ema_path)
        progress["recent"] = recent
        self._write(
            path,
            step,
            model,
            train_infos=self.wrapper.train_infos | (validation_state or {}),
            progress=progress,
        )

    def write_ema_weights(
        self,
        path: Path,
        *,
        step: int,
        validation_state: dict[str, Any],
        snapshot: dict[str, Any] | None = None,
    ) -> None:
        """Write replicated EMA weights without mutating the live model."""
        assert self.ema is not None
        model = self.ema.averaged_state(self.wrapper, snapshot)
        self._write(path, step, model, train_infos=validation_state)

    def publish(
        self,
        step: int,
        data_progress: dict[str, Any] | None,
        run_on_chief: Callable[..., None],
        *,
        periodic: bool,
        live: ValidationProposal | None,
        averaged: ValidationProposal | None,
        final: bool,
    ) -> PublishedCheckpoint | None:
        """Publish every selected file and validation record from one snapshot."""
        reports = tuple(report for report in (live, averaged) if report is not None)
        states = (
            self.collect()
            if self.shard_optimizer and data_progress is not None
            else None
        )
        stores = self.stores if periodic else ()

        published = None

        def save() -> None:
            nonlocal published
            with checkpoint_files(stores, step, reports=reports) as files:
                live_path = live.path if live is not None else None
                ema_path = averaged.path if averaged is not None else None
                if files:
                    live_path = files[0]
                    if self.ema is not None:
                        ema_path = files[1]
                if live_path is not None:
                    assert data_progress is not None
                    self.write_restart_checkpoint(
                        live_path,
                        step=step,
                        data_progress=data_progress,
                        snapshot=states,
                        periodic=periodic,
                        ema_path=ema_path,
                        validation_state=live.state if live is not None else None,
                        ema_validation=averaged.state if averaged is not None else None,
                    )
                elif ema_path is not None:
                    assert averaged is not None
                    self.write_ema_weights(
                        ema_path, step=step, validation_state=averaged.state
                    )

                # A periodic file and its ranked copy must be independent
                # entries with identical contents, even on different mounts.
                for source, report in zip(files, (live, averaged), strict=False):
                    if report is None or report.path is None:
                        continue
                    shutil.copyfile(source, report.path)
                    if not filecmp.cmp(source, report.path, shallow=False):
                        raise OSError(f"Incomplete ranked checkpoint at {report.path}.")

                if files and final:
                    with files[0].open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    published = PublishedCheckpoint(
                        stores[0].path_for(step).absolute(), digest
                    )

        run_on_chief(save, operation="checkpoint publication")
        for report in reports:
            report.commit()
        if stores and self.rank == 0:
            log.info("Saved model to %s", stores[0].path_for(step))
        return published
