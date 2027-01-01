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
    Literal,
)

from deepmd.config.task_names import (
    DEFAULT_TASK_KEY,
    resolve_task,
)
from deepmd.dpmodel.assembly.sharing import (
    SHARED_COMPONENTS,
    SharedGroup,
    SharedReference,
)

if TYPE_CHECKING:
    import torch


type CheckpointHead = str | Literal[0] | None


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
        branches = self.script.get("model_dict")
        if require_explicit and branches is not None and task is None:
            raise ValueError(f"Select a task from {list(branches)}.")
        if task is not None and not isinstance(task, str):
            if type(task) is not int or task != 0:
                raise ValueError(
                    f"Expected a task name or 0 for the first task, got {task!r}."
                )
            return next(iter(branches)) if branches else None
        if branches is not None:
            return resolve_task(branches, task).name
        names = [DEFAULT_TASK_KEY]
        recorded = self.script.get("task")
        if isinstance(recorded, str) and recorded != DEFAULT_TASK_KEY:
            names.append(recorded)
        if task is not None and not any(task.casefold() == n.casefold() for n in names):
            raise ValueError(
                f"Unknown task {task!r}. This single-task checkpoint provides {names}."
            )
        return None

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


def _parse_shared_type(name: str) -> tuple[str, int | None]:
    """Resolve the component and optional hybrid index of a sharing link."""
    if name in SHARED_COMPONENTS:
        return name, None
    kind, _, index = name.partition("_hybrid_")
    if kind == "descriptor" and index.isdecimal():
        return kind, int(index)
    raise ValueError(f"Unknown shared component {name!r}.")


def _decode_reference(link: Mapping[str, Any]) -> SharedReference:
    """Decode one serialized sharing link into a structured reference."""
    if not isinstance(link, Mapping):
        raise ValueError(f"Expected a sharing link mapping, got {link!r}.")
    task = link.get("model_key")
    shared_type = link.get("shared_type")
    if not isinstance(task, str) or not task:
        raise ValueError(f"Invalid sharing link model_key {task!r}.")
    if not isinstance(shared_type, str):
        raise ValueError(f"Invalid sharing link shared_type {shared_type!r}.")
    field, index = _parse_shared_type(shared_type)
    level = link.get("shared_level")
    if isinstance(level, str) and level.isdecimal():
        level = int(level)
    if isinstance(level, bool) or not isinstance(level, int) or level < 0:
        raise ValueError(f"Invalid sharing level {level!r} for task {task!r}.")
    return SharedReference(task, field, index, level)


def decode_group(record: Mapping[str, Any]) -> SharedGroup:
    """Restore order and hybrid positions from the saved component names."""
    if not isinstance(record, Mapping) or not isinstance(
        record.get("links"), (list, tuple)
    ):
        raise ValueError(f"Invalid shared group record {record!r}.")
    return SharedGroup(tuple(_decode_reference(link) for link in record["links"]))


def encode_group(group: SharedGroup, component_type: str) -> dict[str, Any]:
    """Record each use, including distinct positions within one hybrid."""
    return {
        "type": component_type,
        "links": [
            {
                "model_key": ref.task,
                "shared_type": ref.shared_type,
                "shared_level": ref.level,
            }
            for ref in group.links
        ],
    }


def shared_links(state: Mapping[str, Any]) -> dict[str, SharedGroup] | None:
    """Decode explicit references, distinguishing absent records from no sharing."""
    records = state.get("_extra_state", {}).get("shared_links")
    if records is None:
        return None
    if not isinstance(records, Mapping):
        raise ValueError("Checkpoint shared_links must map names to groups.")
    tasks = state["_extra_state"]["model_params"].get("model_dict", {})
    groups = {}
    locations = set()
    for name, record in records.items():
        group = decode_group(record)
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


def _compatible_dtype(saved: torch.Tensor, target: torch.Tensor) -> bool:
    """Allow wider floating storage and both interface precisions."""
    import torch

    if saved.dtype == target.dtype:
        return True
    if not (saved.is_floating_point() and target.is_floating_point()):
        return False
    if saved.element_size() > target.element_size():
        return True
    # Physical buffers follow the interface precision. Parameters belong to
    # their component's restored declaration, regardless of module nesting.
    return (
        saved.dtype == torch.float32
        and target.dtype == torch.float64
        and not isinstance(target, torch.nn.Parameter)
    )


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

    from deepmd.dpmodel.definition.records import (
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
        if value.shape != target.shape or not _compatible_dtype(value, target):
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
    from deepmd.dpmodel.neighbor.environment.contact_clamp import (
        ContactClamp,
    )

    path, _, field = key.removeprefix("model.").rpartition(".")
    return field == "contacts" and isinstance(models.get_submodule(path), ContactClamp)


def restore_task(state: dict[str, Any]) -> torch.nn.Module:
    """Build one selected definition and strictly load its named tensors."""
    from deepmd.checkpoint.definition import (
        restore_definition,
    )
    from deepmd.dpmodel import (
        build,
    )
    from deepmd.dpmodel.assembly.tasks import (
        TaskModels,
    )

    definition = state["_extra_state"]["model_params"]
    model = build(restore_definition(definition, state, f"model.{DEFAULT_TASK_KEY}."))
    wrapper = TaskModels(model)
    check_tensor_layout(wrapper.model, state)
    wrapper.load_state_dict(state)
    if references := state["_extra_state"].get("references"):
        wrapper.restore_references(references)
    return model
