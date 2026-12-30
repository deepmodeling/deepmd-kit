# SPDX-License-Identifier: LGPL-3.0-or-later
"""Request-local input for initialization, restart and fine-tuning."""

from __future__ import (
    annotations,
)

from copy import (
    copy,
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

from deepmd.config.bridging import (
    expand_bridging_method,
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
from deepmd.pt_expt.checkpoint import (
    checkpoint_head_state,
    load_pt_checkpoint,
    normalize_pt_model_params,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Mapping,
    )

    import torch

    from deepmd.pt_expt.model.state import (
        ModelState,
    )


def capture_model_rng(device: torch.device) -> dict[str, torch.Tensor]:
    """Snapshot the default generators used by this rank's training forwards."""
    import torch

    state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_model_rng(
    progress: Mapping[str, Any] | None,
    device: torch.device,
    *,
    rank: int,
    world_size: int,
) -> None:
    """Resume stochastic forwards independently of any data cursor reset.

    The validated rank records carry generator states alongside their cursors
    in a single collective. A changed topology has no rank-wise continuation.
    Checkpoints predating these records keep the initialized generators.
    """
    import torch

    if progress is None or progress["world_size"] != world_size:
        return
    state = progress["ranks"][rank].get("model_rng")
    if state is None:
        return
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device)


def iter_finetune_weights(
    state: Mapping[str, torch.Tensor], prefix: str = ""
) -> Iterator[tuple[str, torch.Tensor]]:
    """Select transferable weights in the source branch's local namespace.

    Child type mappings and exclusion masks belong to the target configuration.
    They remain persistent for checkpoint restoration.
    """
    for key, value in state.items():
        if not key.startswith(prefix):
            continue
        name = key.removeprefix(prefix)
        if name.startswith("atomic_model.mapping_list.") or name.endswith(".type_mask"):
            continue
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
        if path.endswith((".pte", ".pt2")):
            if mode != "finetune":
                raise ValueError(
                    f"Cannot {mode} training from frozen model '{path}'. "
                    "Use a .pt training checkpoint or --finetune."
                )
            from deepmd.pt_expt.export.archive import (
                deserialize_export_model,
            )
            from deepmd.pt_expt.export.serialization import (
                serialize_from_file,
            )
            from deepmd.pt_expt.model.state import (
                ModelState,
            )

            record = serialize_from_file(path)
            params = record.get("model_def_script")
            if not isinstance(params, dict) or not params:
                raise ValueError(
                    f"Cannot fine-tune '{path}' without a model_def_script. "
                    "Freeze the training checkpoint with its model configuration."
                )
            model = deserialize_export_model(record, restore_network=True).cpu()
            state = ModelState(model, params).state_dict()
            return cls(path, mode, params, state, frozen_model=model)

        from deepmd.pt_expt.model.checkpoint import (
            checkpoint_weights,
        )

        payload = load_pt_checkpoint(path)
        state = checkpoint_weights(payload.get("model", payload))
        extra = state.get("_extra_state", {})
        if not isinstance(extra, dict):
            raise ValueError(f"Invalid '_extra_state' in '{path}'.")
        params = extra.get("model_params", {})
        if not isinstance(params, dict) or (mode == "finetune" and not params):
            raise ValueError(f"Invalid '_extra_state.model_params' in '{path}'.")
        if mode == "restart":
            progress = extra.get("train_infos")
            if (
                not isinstance(payload.get("optimizer"), dict)
                or not isinstance(progress, dict)
                or "step" not in progress
            ):
                raise ValueError(
                    f"Cannot restart from '{path}' without optimizer state and "
                    "training step. Use --init-model for weights alone."
                )
            run = {key: value for key, value in payload.items() if key != "model"}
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

    def finetune_head(self, head: str) -> tuple[torch.nn.Module, dict[str, Any]]:
        """Return an independent model for type remapping and its source script."""
        if self.frozen_model is not None:
            # Portable records include resources such as pair tables whose
            # original paths in the training script need not be accessible.
            return deepcopy(self.frozen_model), self.model_params
        from deepmd.pt_expt.model.checkpoint import (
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

    def restore_weights(self, wrapper: ModelState) -> None:
        """Load weights into the target architecture before parameter sharding."""
        extra = wrapper.get_extra_state()
        if self.mode == "restart":
            extra["train_infos"] = deepcopy(
                self.model_state["_extra_state"]["train_infos"]
            )
        # Module loaders migrate archived keys and reconstruct derived buffers
        # before checking the permitted zero-initialized MoE additions.
        state = copy(self.model_state)
        state["_extra_state"] = extra
        incompatible = wrapper.load_state_dict(state, strict=False)
        check_expert_state(incompatible.missing_keys, incompatible.unexpected_keys)

    def _matches_sharing(self, parameters: list[tuple[list[str], bool]]) -> bool:
        """Compare parameter identities when the file has no explicit link map."""
        slots = set()
        for names, _ in parameters:
            tensors = (self.model_state[n] for n in names if n in self.model_state)
            first = next(tensors, None)
            if first is None or not first.numel():
                continue
            # Distinct ZeRO views can share a storage but have different offsets.
            if first.data_ptr() in slots or any(
                not first.is_set_to(t) for t in tensors
            ):
                return False
            slots.add(first.data_ptr())
        return True

    def _matches_optimizer_layout(
        self, parameters: list[tuple[list[str], bool]]
    ) -> bool:
        if "optimizer_parameters" in self.run_state:
            return self.run_state["optimizer_parameters"] == parameters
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
