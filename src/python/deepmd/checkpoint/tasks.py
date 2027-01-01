# SPDX-License-Identifier: LGPL-3.0-or-later
"""Task parameter identity in source checkpoints."""

from __future__ import (
    annotations,
)

from collections import (
    OrderedDict,
)
from collections.abc import (
    Callable,
    Iterable,
    Mapping,
)
from copy import (
    copy,
)
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.options import (
    DEFAULT_TASK_KEY,
    CheckpointHead,
    resolve_checkpoint_head,
)

if TYPE_CHECKING:
    import torch

    from deepmd.config.multi_task import (
        SharedGroup,
    )


@dataclass(frozen=True)
class TaskDirectory:
    """Ordered task identities and physical definitions in one source model."""

    script: dict[str, Any]

    @property
    def named(self) -> bool:
        """Distinguish a named collection from an ordinary single model."""
        return "model_dict" in self.script

    @property
    def names(self) -> tuple[str, ...]:
        """List formal names in their saved order, excluding aliases."""
        return tuple(self.script.get("model_dict", ()))

    def resolve(
        self, task: CheckpointHead = None, *, require_explicit: bool = False
    ) -> str | None:
        """Resolve a name or alias. An ordinary model has no named branch."""
        return resolve_checkpoint_head(
            self.script.get("model_dict"),
            task,
            require_head=require_explicit,
            source_task=self.script.get("task"),
        )

    def branch(self, name: str | None) -> dict[str, Any]:
        """Return the recorded branch, retaining its aliases within the collection."""
        branches = self.script.get("model_dict", {})
        if name not in branches:
            raise ValueError(
                f"Expected a formal task from {list(branches)}, got {name!r}."
            )
        return branches[name]

    def definition(self, name: str | None) -> dict[str, Any]:
        """Project a task into an ordinary model with its original formal name."""
        if not self.named and name is None:
            return self.script
        definition = {**self.branch(name), "task": name}
        definition.pop("model_branch_alias", None)
        return definition


def shared_links(state: Mapping[str, Any]) -> dict[str, SharedGroup] | None:
    """Decode explicit references, distinguishing absent records from no sharing."""
    from deepmd.config.multi_task import (
        SharedGroup,
    )

    records = state.get("_extra_state", {}).get("shared_links")
    if records is None:
        return None
    if not isinstance(records, Mapping):
        raise ValueError("Checkpoint shared_links must map names to groups.")
    tasks = state["_extra_state"]["model_params"].get("model_dict", {})
    groups = {}
    locations = set()
    for name, record in records.items():
        group = SharedGroup.from_checkpoint(record)
        for ref in group.links:
            if ref.task not in tasks:
                raise ValueError(
                    f"Shared component {name!r} refers to unknown task {ref.task!r}."
                )
            location = (ref.task, ref.shared_type)
            if location in locations:
                raise ValueError(f"Repeated sharing declaration at {location!r}.")
            locations.add(location)
        owner = group.links[0].task
        for ref in group.links[1:]:
            if tasks[owner].get("type_map") != tasks[ref.task].get("type_map"):
                raise ValueError(
                    f"Shared component {name!r} requires matching type_map for "
                    f"tasks {owner!r} and {ref.task!r}."
                )
        groups[name] = group
    return groups


def project_state(
    state: Mapping[str, Any], project: Callable[[str], str | None]
) -> dict[str, Any]:
    """Apply one path mapping to parameters, buffers and module metadata.

    A module path ends in a dot except for the root, whose path is empty.
    A path mapped to None is omitted. Tensor storage stays with the source.
    """
    weights = OrderedDict()
    for key, value in state.items():
        if not isinstance(key, str):
            raise ValueError(f"Expected a string model state key, got {key!r}.")
        target = project(key)
        if target is None:
            continue
        if target in weights:
            raise ValueError(f"Duplicate checkpoint weights for {target!r}.")
        weights[target] = value
    metadata = getattr(state, "_metadata", None)
    if metadata is not None:
        # PyTorch records module paths without a trailing dot. Descendants
        # follow their parents, so the inner module supplies the metadata
        # when removing a wrapper maps both modules to one path.
        weights._metadata = {
            target.removesuffix("."): values
            for path, values in metadata.items()
            if (target := project(path + "." if path else "")) is not None
        }
    return weights


def task_state(
    state: dict[str, Any],
    script: dict[str, Any],
    name: str | None,
    *,
    preserve_name: bool = False,
) -> dict[str, Any]:
    """Select one branch, retaining its name for task-specific transfer rules."""
    extra = state["_extra_state"]
    tasks = TaskDirectory(script)
    if preserve_name and name is not None:
        definition = {**script, "model_dict": {name: tasks.branch(name)}}
    else:
        definition = tasks.definition(name)
    if name is None:
        weights = copy(state)
        weights["_extra_state"] = {**extra, "model_params": definition}
        return weights

    selected = {
        key: value
        for key, value in extra.items()
        if key not in ("shared_links", "srtab_vacuum_ref", "references")
    }
    references = extra.get("srtab_vacuum_ref", {})
    if name in references:
        selected["srtab_vacuum_ref"] = {
            name if preserve_name else DEFAULT_TASK_KEY: references[name]
        }
    selected["model_params"] = definition
    prefix = f"model.{name}."
    target = prefix if preserve_name else f"model.{DEFAULT_TASK_KEY}."

    def select(key: str) -> str | None:
        if key in ("", "model."):
            return key
        return target + key[len(prefix) :] if key.startswith(prefix) else None

    weights = project_state(state, select)
    weights["_extra_state"] = selected
    return weights


def _compatible_dtype(
    models: torch.nn.ModuleDict, key: str, saved: torch.Tensor, target: torch.Tensor
) -> bool:
    """Allow wider floating storage and both interface precisions."""
    import torch

    if saved.dtype == target.dtype:
        return True
    if not (saved.is_floating_point() and target.is_floating_point()):
        return False
    if saved.element_size() > target.element_size():
        return True
    # The interface precision selects the dtype of physical buffers and
    # layers declared with precision="default" in the saving process.
    if saved.dtype != torch.float32 or target.dtype != torch.float64:
        return False
    if not isinstance(target, torch.nn.Parameter):
        return True
    path = key.removeprefix("model.").rpartition(".")[0]
    return getattr(models.get_submodule(path), "precision", None) == "default"


def check_tensor_layout(
    models: torch.nn.ModuleDict,
    state: Mapping[str, Any],
    *,
    additions: Iterable[set[str]] = (),
) -> set[str]:
    """Check tensors before assignment and identify wholly new parameter groups.

    A transfer may introduce an entire group of parameters. A partial group
    still denotes inherited state and must supply every required entry.
    """
    import torch

    from deepmd.checkpoint.definition import (
        MODEL_VERSION,
    )

    extra = state["_extra_state"]
    name = extra["model_params"].get("task")
    source = "Checkpoint" if name is None else f"Checkpoint task {name!r}"
    expected = models.state_dict(prefix="model.", keep_vars=True)
    # Legacy components can migrate omitted or renamed records. Component
    # loaders also recognize nonpersistent arrays derived from the definition.
    missing = expected.keys() - state.keys()
    new = set()
    if missing:
        for group in additions:
            if group <= missing:
                new.update(group)
        missing -= new
    if missing and extra.get("model_version") == MODEL_VERSION:
        raise ValueError(f"{source} is missing required tensors: {sorted(missing)}.")
    finite: dict[torch.device, dict[str, torch.Tensor]] = {}
    for key, target in expected.items():
        if key not in state or not isinstance(target, torch.Tensor):
            continue
        value = state[key]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"{source} requires a tensor at {key!r}.")
        if value.shape != target.shape or not _compatible_dtype(
            models, key, value, target
        ):
            raise ValueError(
                f"{source} requires a tensor at {key!r} with "
                f"{tuple(target.shape)} {target.dtype}, got "
                f"{tuple(value.shape)} {value.dtype}."
            )
        if value.is_floating_point():
            # Check the effective precision as narrowing can overflow. Group
            # flags by device to avoid synchronizing once per parameter.
            flags = finite.setdefault(value.device, {})
            flags[key] = torch.isfinite(value.to(target.dtype)).all()
    for flags in finite.values():
        valid = torch.stack(tuple(flags.values()))
        if valid.all():
            continue
        for key, ok in zip(flags, valid.tolist(), strict=True):
            if not ok and not _contact_history(models, key):
                raise ValueError(f"{source} contains non-finite values at {key!r}.")
    return new


def _contact_history(models: torch.nn.ModuleDict, key: str) -> bool:
    """The clamp validates empty slots encoded as positive infinity."""
    from deepmd.dpmodel.neighbor.contact_clamp import (
        ContactClamp,
    )

    path, _, field = key.removeprefix("model.").rpartition(".")
    return field == "contacts" and isinstance(models.get_submodule(path), ContactClamp)


def restore_task(state: dict[str, Any]) -> torch.nn.Module:
    """Build one selected definition and strictly load its named tensors."""
    from deepmd.execution.bindings.factory import (
        get_model,
    )
    from deepmd.execution.bindings.state import (
        ModelState,
    )

    definition = state["_extra_state"]["model_params"]
    model = get_model(definition, reference_state=state)
    wrapper = ModelState(model)
    check_tensor_layout(wrapper.model, state)
    wrapper.load_state_dict(state)
    return model


def bind_references(
    models: dict[str, torch.nn.Module], references: Mapping[str, str]
) -> None:
    """Bind each selected use to the first available member of its saved group.

    A canonical owner can be absent when only a subset of tasks is restored.
    Use the archived paths, never equality of weights or shared storage, to
    decide which parameters and buffers must remain the same object.
    """
    owners = {}
    for name in dict.fromkeys((*references.values(), *references)):
        _, task, path = name.split(".", 2)
        if task not in models:
            continue
        module, _, field = path.rpartition(".")
        parent = models[task].get_submodule(module)
        tensor = getattr(parent, field)
        owner = owners.setdefault(references.get(name, name), tensor)
        if owner is tensor:
            continue
        if (
            type(owner) is not type(tensor)
            or owner.dtype != tensor.dtype
            or owner.shape != tensor.shape
            or owner.requires_grad != tensor.requires_grad
        ):
            raise ValueError(f"Incompatible shared checkpoint tensor at {name!r}.")
        setattr(parent, field, owner)
