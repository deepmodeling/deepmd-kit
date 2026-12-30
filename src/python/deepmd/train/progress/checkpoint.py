# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read training inputs and publish model or restart checkpoints."""

from __future__ import (
    annotations,
)

import logging
from copy import (
    deepcopy,
)
from dataclasses import (
    dataclass,
    field,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.config.branches import (
    resolve_checkpoint_head,
)
from deepmd.config.bridging import (
    expand_bridging_method,
)
from deepmd.data.progress import (
    DATA_PROGRESS_CHECKPOINT_KEY,
)
from deepmd.dpmodel.model.expert_merge import (
    check_expert_state,
)
from deepmd.dpmodel.nn.expert_route import (
    element_names,
)
from deepmd.dpmodel.spin import (
    spin_selection,
)
from deepmd.execution.checkpoint import (
    checkpoint_head_state,
    normalize_pt_model_params,
    read_checkpoint,
)
from deepmd.pretrained import (
    resolve_model_path,
)
from deepmd.train.progress.storage import (
    EMA_CHECKPOINT_KEY,
    checkpoint_files,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Mapping,
    )
    from pathlib import (
        Path,
    )

    import torch

    from deepmd.config.branches import (
        CheckpointHead,
    )
    from deepmd.execution.bindings.state import (
        ModelState,
    )
    from deepmd.train.progress.storage import (
        CheckpointStore,
    )
    from deepmd.train.reporting.metrics import (
        TrainingMetricAccumulator,
    )
    from deepmd.train.update.amp import (
        TrainingAmpPolicy,
    )
    from deepmd.train.update.distributed import (
        ShardingPolicy,
    )
    from deepmd.train.update.ema import (
        ModelEMA,
    )

log = logging.getLogger(__name__)


def _task_type_table(name: str) -> bool:
    """Identify tables derived from a task's type order and exclusions."""
    return ".mapping_list." in name or name.endswith(".type_mask")


def iter_finetune_weights(
    state: Mapping[str, torch.Tensor],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Select transferable weights in the source branch's local namespace.

    Child type mappings and exclusion masks belong to the target configuration.
    They remain persistent for checkpoint restoration.
    """
    for name, value in state.items():
        if not _task_type_table(name):
            yield name, value


def optimizer_parameters(wrapper: ModelState) -> list[tuple[list[str], bool]]:
    """Record each optimizer slot's model paths and trainability before sharding.

    The first occurrence of a parameter determines its position in
    ``wrapper.parameters()``. Subsequent occurrences identify every task
    whose gradients contribute to that slot.
    """
    aliases: dict[torch.nn.Parameter, list[str]] = {}
    for name, parameter in wrapper.named_parameters(remove_duplicate=False):
        aliases.setdefault(parameter, []).append(name)
    return [(names, parameter.requires_grad) for parameter, names in aliases.items()]


def _element_rows(params: dict[str, Any]) -> dict[str, list[str]]:
    """Identify the ordered labels of type and expert weights in one task."""
    rows = {}

    def visit(node: dict[str, Any], path: str, types: list[str] | None) -> None:
        # A child inherits the parent order unless it declares its own.
        types = node.get("type_map", types)
        if types is not None:
            rows[f"{path}type_map"] = types
        moe = node.get("moe")
        if moe is not None:
            elements = element_names(moe.get("element", True), types)
            if elements:
                rows[f"{path}moe.element"] = elements
        for key in ("descriptor", "fitting_net"):
            if key in node:
                visit(node[key], f"{path}{key}.", types)
        for key in ("models", "list"):
            for index, child in enumerate(node.get(key, ())):
                visit(child, f"{path}{key}[{index}].", types)

    # The concise and explicit forms of a bridge share the same weight paths.
    model = expand_bridging_method(
        params, add_potential=params.get("fitting_net", {}).get("type") != "property"
    )
    visit(model, "", None)
    return rows


def _frozen_layers(config: dict | list) -> dict:
    """Extract non-default freeze settings from an expanded training script."""
    frozen = {}
    items = config.items() if isinstance(config, dict) else enumerate(config)
    for key, value in items:
        if key in ("trainable", "trainable_ln") and isinstance(value, (bool, list)):
            flags = value if isinstance(value, list) else [value]
            if not all(flags):
                frozen[key] = flags if any(flags) else False
        elif key != "shared_dict" and isinstance(value, (dict, list)):
            layers = _frozen_layers(value)
            if layers:
                frozen[key] = layers
    return frozen


@dataclass(frozen=True)
class TrainingSource:
    """Host-side weights and the run state needed by one training operation.

    The training script stays in its original form for initialization and
    restart, since an omitted compatibility field differs from an explicit
    value. Fine-tuning resolves the source defaults before deriving its rules.
    """

    path: str
    mode: str
    model_params: dict[str, Any]
    model_state: dict[str, Any]
    run_state: dict[str, Any] = field(default_factory=dict)
    frozen_model: torch.nn.Module | None = None
    inherit_model: bool = False

    @classmethod
    def load(
        cls,
        *,
        init_model: str | None = None,
        restart_model: str | None = None,
        finetune_model: str | None = None,
        use_pretrain_script: bool = False,
    ) -> TrainingSource | None:
        """Open the requested source once, retaining optimizer state only for restart."""
        requests = [
            (mode, str(path))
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
        mode, path = requests[0]
        suffixes = (".pt", ".pt2", ".pte") if mode == "finetune" else (".pt",)
        path = resolve_model_path(path, suffixes=suffixes)
        if not path.endswith(suffixes):
            raise ValueError(
                f"Cannot {mode} training from '{path}'. Expected a model "
                f"with one of these suffixes: {', '.join(suffixes)}."
            )
        if path.endswith((".pte", ".pt2")):
            from deepmd.execution.bindings.records import (
                deserialize_export_model,
            )
            from deepmd.execution.bindings.state import (
                ModelState,
            )
            from deepmd.execution.programs.archive import (
                read_archive,
            )

            record = read_archive(path).model_record()
            params = record.get("model_def_script")
            if not isinstance(params, dict) or not params:
                raise ValueError(
                    f"Cannot fine-tune '{path}' without a model_def_script. "
                    "Freeze the training checkpoint with its model configuration."
                )
            model = deserialize_export_model(record, restore_network=True).cpu()
            state = ModelState(model, params).state_dict()
            return cls(path, mode, params, state, frozen_model=model)

        state, run = read_checkpoint(path)
        extra = state.get("_extra_state", {})
        if not isinstance(extra, dict):
            raise ValueError(f"Invalid '_extra_state' in '{path}'.")
        params = extra.get("model_params", {})
        if not isinstance(params, dict) or (mode == "finetune" and not params):
            raise ValueError(f"Invalid '_extra_state.model_params' in '{path}'.")
        if mode == "restart":
            progress = extra.get("train_infos")
            if (
                run is None
                or not isinstance(run.get("optimizer"), dict)
                or not isinstance(progress, dict)
                or "step" not in progress
            ):
                raise ValueError(
                    f"Cannot restart from '{path}' without optimizer state and "
                    "training step. Use --init-model for weights alone."
                )
            step = progress["step"]
            scheduler_step = run.get("scheduler_step", step)
            if (
                type(step) is not int
                or step < 0
                or type(scheduler_step) is not int
                or not 0 <= scheduler_step <= step
            ):
                raise ValueError(
                    f"Invalid training progress in '{path}'. Expected "
                    "0 <= scheduler_step <= step, got "
                    f"scheduler_step={scheduler_step!r}, step={step!r}."
                )
            return cls(path, mode, params, state, run_state=run)
        if mode == "finetune":
            normalize_pt_model_params(params)
        return cls(
            path,
            mode,
            params,
            state,
            inherit_model=mode == "init" and use_pretrain_script,
        )

    def select_finetune_head(
        self, head: CheckpointHead = None
    ) -> tuple[TrainingSource, dict[str, Any], str]:
        """Restrict transfer to one task, including a fresh fitting network.

        A fresh fitting inherits the first available descriptor. Keep the
        chosen task as the only source, with its original name and weights.
        """
        if self.mode != "finetune":
            raise ValueError("Selecting a transfer task requires a fine-tuning source.")
        tasks = self.model_params.get("model_dict")
        name = resolve_checkpoint_head(tasks, head)
        if name is None:
            return self, self.model_params, "Default"
        state = checkpoint_head_state(
            self.model_state, self.model_params, name, preserve_name=True
        )
        script = state["_extra_state"]["model_params"]
        source = TrainingSource(self.path, self.mode, script, state)
        return source, tasks[name], name

    def finetune_head(self, head: str) -> tuple[torch.nn.Module, dict[str, Any]]:
        """Return an independent model for type remapping and its source script."""
        if self.frozen_model is not None:
            # Portable records include resources such as pair tables whose
            # original paths in the training script need not be accessible.
            return deepcopy(self.frozen_model), self.model_params
        from deepmd.execution.bindings.factory import (
            restore_model_state,
        )

        state = checkpoint_head_state(
            self.model_state,
            self.model_params,
            head if "model_dict" in self.model_params else None,
        )
        return restore_model_state(state), state["_extra_state"]["model_params"]

    @property
    def shared_links(self) -> dict[str, Any] | None:
        """Return the sharing topology of an expanded multi-task script."""
        return self.model_state.get("_extra_state", {}).get("shared_links")

    def validate_tasks(self, models: Mapping[str, dict[str, Any]]) -> None:
        """Match weight rows and preserve task order and magnetic elements on restart."""
        # Optimizers restore slots by parameter position and task sampling
        # chooses an index. Initialization alone loads weights by task name.
        branches = self.model_params.get("model_dict")
        if (
            self.mode == "restart"
            and branches is not None
            and list(branches) != list(models)
        ):
            raise ValueError(
                f"Cannot restart '{self.path}' with tasks {list(models)}. "
                f"Use the checkpoint's model_dict order {list(branches)} "
                "or --init-model to initialize weights without optimizer state."
            )
        for key, model in models.items():
            branch = self.model_params if branches is None else branches.get(key, {})
            current = _element_rows(model)
            # Missing metadata in a legacy checkpoint and fresh zero-valued
            # expert banks have no saved row assignments to compare.
            for name, saved in _element_rows(branch).items():
                if name not in current or current[name] == saved:
                    continue
                raise ValueError(
                    f"Cannot load '{self.path}' for task {key!r} with "
                    f"{name} {current[name]}. The checkpoint requires "
                    f"the ordered {name} {saved}."
                )
            if self.mode != "restart":
                continue
            # The model rebuilds spin gates from the input. Equal weight shapes
            # therefore cannot establish that the same elements carry spin.
            expected = spin_selection(branch)
            actual = spin_selection(model)
            if expected != actual:
                raise ValueError(
                    f"Cannot restart '{self.path}' for task {key!r} with different "
                    "spin settings (spin.use_spin, scheme or virtual_scale). "
                    f"The checkpoint requires {expected}, got {actual}."
                )

    def restore_display(
        self,
        accumulator: TrainingMetricAccumulator | None,
        readers: Mapping[str, tuple[Mapping[str, Any], Any]],
        *,
        device: torch.device,
    ) -> None:
        """Continue the chief's display window and matching validation streams.

        The validation readers maintain their own cursors. Only a reader
        with an unchanged configuration can resume the saved position.
        """
        window = self.run_state.get("training_metrics")
        if accumulator is not None and window:
            accumulator.load_state_dict(window, device=device)
        validation = self.run_state.get("validation_progress") or {}
        for key, (params, reader) in readers.items():
            if key in validation:
                saved, cursor = validation[key]
                if params == saved:
                    reader.load_state_dict(cursor)

    def restore_weights(self, wrapper: ModelState) -> None:
        """Load weights into the target architecture before parameter sharding."""
        import torch

        extra = wrapper.get_extra_state()
        tables = {
            name: value
            for name, value in wrapper.named_buffers(remove_duplicate=False)
            if _task_type_table(name)
        }
        if self.mode == "restart":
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
            extra["train_infos"] = deepcopy(
                self.model_state["_extra_state"]["train_infos"]
            )
            wrapper.load_state_dict({**self.model_state, "_extra_state": extra})
            return

        # Initialization and fine-tuning use the target task's type tables.
        # An absent expert bank starts at zero only for weight transfer.
        state: dict[str, Any] = dict(iter_finetune_weights(self.model_state))
        state.update(tables)
        state["_extra_state"] = extra
        incompatible = wrapper.load_state_dict(state, strict=False)
        check_expert_state(incompatible.missing_keys, incompatible.unexpected_keys)

    def _matches_sharing(self, parameters: list[tuple[list[str], bool]]) -> bool:
        """Check that saved tensors identify the expected parameter owners."""
        import torch

        explicit = "optimizer_parameters" in self.run_state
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

    def _matches_optimizer_layout(
        self, parameters: list[tuple[list[str], bool]]
    ) -> bool:
        if "optimizer_parameters" in self.run_state:
            if self.run_state["optimizer_parameters"] != parameters:
                return False
        else:
            # Without an explicit name table the first occurrence of *any*
            # alias in serialization order establishes each optimizer slot.
            slots = {
                path: index
                for index, (paths, _) in enumerate(parameters)
                for path in paths
            }
            recorded = dict.fromkeys(
                slots[name] for name in self.model_state if name in slots
            )
            if list(recorded) != list(range(len(parameters))):
                return False
        return self._matches_sharing(parameters)

    def _same_freeze_settings(self, wrapper: ModelState) -> bool:
        return _frozen_layers(self.model_params) == _frozen_layers(wrapper.model_params)

    def keep_descriptor_trainability(self, wrapper: ModelState) -> bool:
        """Preserve optimizer updates inside a nominally frozen descriptor.

        Checkpoints without explicit parameter flags used the trainability
        of the constructed modules. A missing Adam slot can mean that a
        parameter received no gradient, so it cannot identify a frozen layer.
        """
        return (
            self.mode == "restart"
            and "optimizer" in self.run_state
            and self._same_freeze_settings(wrapper)
            and self._matches_optimizer_layout(optimizer_parameters(wrapper))
        )

    def validate_parameters(
        self, wrapper: ModelState, parameters: list[tuple[list[str], bool]]
    ) -> None:
        """Check the effective sharing and ordering before distributing parameters."""
        if self.mode != "restart":
            if (
                self.inherit_model
                and wrapper.multi_task
                and self.shared_links is None
                and not self._matches_sharing(parameters)
            ):
                raise ValueError(
                    f"Parameter sharing in '{self.path}' does not match the input. "
                    "Supply the original shared_dict references with --use-pretrain-script."
                )
            return

        compatible = self._matches_optimizer_layout(parameters)
        if "optimizer_parameters" not in self.run_state and self.model_params:
            # A state_dict detaches parameters. Only the script records which
            # layers were frozen when no explicit optimizer layout is present.
            compatible = compatible and self._same_freeze_settings(wrapper)
        if not compatible:
            raise ValueError(
                f"Cannot restart '{self.path}' with a different optimizer parameter "
                "order, trainability or sharing. Use the checkpoint's model settings "
                "or --init-model to initialize weights without optimizer state."
            )
        self._validate_optimizer_state(wrapper, parameters)

    def _validate_optimizer_state(
        self, wrapper: ModelState, parameters: list[tuple[list[str], bool]]
    ) -> None:
        """Match stored slots to the complete model before any sharding.

        The optimizer owns a single ordered group, including frozen and
        inactive parameters. Replicated models and ZeRO-1 use integer indices.
        FSDP records the first path of each parameter instead. The state can
        omit unused slots, but every present slot must belong to the group.
        """
        import torch

        optimizer = self.run_state["optimizer"]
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
        names = [aliases[0] for aliases, _ in parameters]
        positional = len(keys) == len(names) and all(
            type(key) is int and key == index for index, key in enumerate(keys)
        )
        if not positional and keys != names:
            raise ValueError(
                f"Cannot restart '{self.path}' with a different optimizer parameter "
                "group or slot order."
            )
        members = set(keys)
        key_type = int if positional else str
        for key in state:
            if type(key) is not key_type or key not in members:
                raise ValueError(
                    f"Optimizer state in '{self.path}' refers to unknown slot {key!r}."
                )
        for key, name, parameter in zip(keys, names, wrapper.parameters(), strict=True):
            slot = state.get(key, {})
            if not isinstance(slot, dict):
                raise ValueError(
                    f"Expected an optimizer state dictionary for {name!r} in '{self.path}'."
                )
            for moment in (
                "exp_avg",
                "exp_avg_sq",
                "max_exp_avg_sq",
                "momentum_buffer",
            ):
                if moment not in slot:
                    continue
                value = slot[moment]
                if (
                    not isinstance(value, torch.Tensor)
                    or value.shape != parameter.shape
                ):
                    raise ValueError(
                        f"Invalid optimizer {moment} for {name!r} in '{self.path}'. "
                        f"Expected a tensor of shape {tuple(parameter.shape)}, "
                        f"got {getattr(value, 'shape', type(value))}."
                    )


@dataclass
class CheckpointWriter:
    """Publish the training state of one update or its EMA weights alone.

    The wrapper and optimizer remain live throughout training. Parameter
    names and aliases describe the complete model before distribution.
    """

    wrapper: ModelState
    optimizer: torch.optim.Optimizer
    parameters: list[tuple[list[str], bool]]
    sharding: ShardingPolicy
    rank: int
    amp: TrainingAmpPolicy
    scheduler: torch.optim.lr_scheduler.LRScheduler
    ema: ModelEMA | None
    training_metrics: TrainingMetricAccumulator | None = None
    validation_readers: dict[str, tuple[Mapping[str, Any], Any]] = field(
        default_factory=dict
    )

    def collect(
        self, *, include_optimizer: bool
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Assemble the model and optimizer on the chief from all shards."""
        if self.sharding.shards_parameters:
            from torch.distributed.checkpoint.state_dict import (
                StateDictOptions,
                get_model_state_dict,
                get_optimizer_state_dict,
            )

            options = StateDictOptions(full_state_dict=True, cpu_offload=True)
            model = get_model_state_dict(self.wrapper, options=options)
            if not include_optimizer:
                return model, None
            # The distributed serializer initializes empty state with a dummy
            # update. An overflow before the first update must leave it empty.
            if self.scheduler.last_epoch == 0 and not self.optimizer.state:
                return model, self.optimizer.state_dict()
            return model, get_optimizer_state_dict(
                self.wrapper, self.optimizer, options=options
            )
        model = self.wrapper.state_dict()
        if not include_optimizer:
            return model, None
        if self.sharding.shards_optimizer_state:
            from deepmd.train.update.zero import (
                collect_optimizer_state,
            )

            return model, collect_optimizer_state(self.optimizer)
        return model, self.optimizer.state_dict()

    def _save(
        self,
        path: Path,
        step: int,
        model: dict[str, Any],
        optimizer: dict[str, Any] | None,
        *,
        data_progress: dict[str, Any] | None = None,
        validation_state: dict[str, Any] | None = None,
    ) -> None:
        import torch

        if self.rank != 0:
            return
        model["_extra_state"]["train_infos"] = {
            **self.wrapper.train_infos,
            **(validation_state or {}),
            "step": step,
        }
        state: dict[str, Any] = {"model": model}
        if optimizer is not None:
            state["optimizer"] = optimizer
            state["optimizer_parameters"] = self.parameters
            if self.amp.scaler is not None:
                state["grad_scaler"] = self.amp.scaler.state_dict()
            if self.scheduler.last_epoch != step:
                state["scheduler_step"] = self.scheduler.last_epoch
            state[DATA_PROGRESS_CHECKPOINT_KEY] = data_progress
            if self.training_metrics is not None:
                window = self.training_metrics.state_dict()
                if window:
                    state["training_metrics"] = window
            if self.validation_readers:
                state["validation_progress"] = {
                    key: (params, reader.state_dict())
                    for key, (params, reader) in self.validation_readers.items()
                }
            if self.ema is not None:
                state[EMA_CHECKPOINT_KEY] = self.ema.state_dict()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, path)

    def write(
        self,
        path: Path,
        *,
        step: int,
        data_progress: dict[str, Any],
        validation_state: dict[str, Any],
    ) -> None:
        """Write a restartable checkpoint selected by validation."""
        self._save(
            path,
            step,
            *self.collect(include_optimizer=True),
            data_progress=data_progress,
            validation_state=validation_state,
        )

    def write_ema(
        self,
        path: Path,
        *,
        step: int,
        validation_state: dict[str, Any] | None = None,
    ) -> None:
        """Write replicated EMA weights without live optimizer or ranking state."""
        del validation_state
        assert self.ema is not None
        with self.ema.apply_shadow(self.wrapper.branches):
            self._save(path, step, *self.collect(include_optimizer=False))

    def publish(
        self,
        step: int,
        data_progress: dict[str, Any],
        store: CheckpointStore,
        ema_store: CheckpointStore,
        run_on_chief: Callable[..., None],
    ) -> None:
        """Publish a periodic live checkpoint and its optional EMA snapshot."""
        # Sharded collection is collective. Replicated models require a
        # snapshot only on the writer, inside the publication transaction.
        states = self.collect(include_optimizer=True) if self.sharding.enabled else None

        def save() -> None:
            stores = [store] if self.ema is None else [store, ema_store]
            with checkpoint_files(stores, step) as files:
                snapshot = states or self.collect(include_optimizer=True)
                self._save(files[0], step, *snapshot, data_progress=data_progress)
                if self.ema is not None:
                    self.write_ema(files[1], step=step)
            log.info("Saved model to %s", store.path_for(step))

        run_on_chief(save, operation="checkpoint publication")
