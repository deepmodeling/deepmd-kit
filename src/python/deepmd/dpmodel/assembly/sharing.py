# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared parameters and task-specific settings for multi-task models."""

from __future__ import (
    annotations,
)

from copy import (
    deepcopy,
)
from dataclasses import (
    dataclass,
)
from typing import (
    Any,
    NamedTuple,
)

from deepmd.config.task_names import (
    validate_tasks,
)
from deepmd.dpmodel.definition.names import (
    canonical_descriptor_type,
)
from deepmd.dpmodel.definition.registry import (
    installed_component,
)

# References to a component in ``shared_dict`` bind its parameters across
# branches. References to settings provide a copy for each branch.
MODEL_COMPONENTS = ("descriptor", "fitting_net", "long_range")
LONG_RANGE_COMPONENTS = ("charge_net", "kernel")
SHARED_COMPONENTS = (
    *MODEL_COMPONENTS,
    *(f"long_range.{name}" for name in LONG_RANGE_COMPONENTS),
)
SHARED_SETTINGS = ("type_map", "spin", "preset_out_bias")
SHARED_ENTRIES = (*SHARED_SETTINGS, *MODEL_COMPONENTS)


# Level one shares the element embedding without the interaction blocks.
DESCRIPTOR_SHARING = dict.fromkeys(
    ("se_atten", "se_atten_v2", "se_e3_tebd", "dpa2", "dpa3", "unimol"), (0, 1)
)
FITTING_SHARING = {"unimol_pretrain": ()}


def shared_levels(kind: str, name: str | None) -> tuple[int, ...]:
    """Determine which portions of a component can have shared parameters."""
    if name is None:
        return (0,)
    extension = installed_component(kind, name)
    if extension is not None:
        return extension.constructor.shared_levels
    if kind == "descriptor":
        return DESCRIPTOR_SHARING.get(canonical_descriptor_type(name), (0,))
    return FITTING_SHARING.get(name, (0,))


def split_shared_reference(reference: str) -> tuple[str, str | None]:
    """Split a shared name and its optional level before resolving the component."""
    name, separator, level = reference.partition(":")
    return name, level if separator else None


class SharedReference(NamedTuple):
    """A component path in a task, optionally indexed within a hybrid descriptor."""

    task: str
    field: str
    index: int | None = None
    level: int = 0

    @property
    def shared_type(self) -> str:
        """Encode the component field and optional hybrid slot for checkpoints."""
        if self.index is None:
            return self.field
        return f"{self.field}_hybrid_{self.index}"

    def recorded_value(self, tasks: dict[str, Any]) -> Any:
        """Read the corresponding component of an expanded task record."""
        value = tasks.get(self.task, {})
        for field in self.field.split("."):
            value = value.get(field) if isinstance(value, dict) else None
        if self.index is None:
            return value
        children = value.get("list", ()) if isinstance(value, dict) else ()
        if self.index >= len(children):
            raise ValueError(
                f"Task {self.task!r} has no recorded hybrid descriptor at "
                f"index {self.index}."
            )
        return children[self.index]

    def assign(self, tasks: dict[str, Any], value: Any) -> None:
        """Set the component or reference at this task's declared position."""
        branch = tasks[self.task]
        *parents, field = self.field.split(".")
        for parent in parents:
            branch = branch[parent]
        if self.index is None:
            branch[field] = value
        else:
            branch[field]["list"][self.index] = value


@dataclass(frozen=True)
class SharedGroup:
    """Two or more uses of a single component, in checkpoint order."""

    links: tuple[SharedReference, ...]

    def __post_init__(self) -> None:
        if len(self.links) < 2 or len({ref.field for ref in self.links}) != 1:
            raise ValueError("A shared group requires multiple uses of one component.")

    def record(self, component_type: str) -> dict[str, Any]:
        """Represent each use in PyTorch module state, preserving hybrid slots."""
        return {
            "type": component_type,
            "links": [
                {
                    "model_key": ref.task,
                    "shared_type": ref.shared_type,
                    "shared_level": ref.level,
                }
                for ref in self.links
            ],
        }


def shared_references(
    branches: dict[str, Any],
) -> dict[str, list[SharedReference]]:
    """Group uses of each shared declaration in input order."""
    groups: dict[str, list[SharedReference]] = {}

    def add(task: str, field: str, reference: str, index: int | None = None) -> None:
        name, level = split_shared_reference(reference)
        group = groups.setdefault(name, [])
        if group and group[0].field != field:
            raise ValueError(
                f"Shared entry {name!r} cannot supply both {group[0].field} and {field}."
            )
        if not name or (
            level is not None
            and (field not in SHARED_COMPONENTS or not level.isdecimal())
        ):
            expected = (
                "name or name:level with a nonnegative level"
                if field in SHARED_COMPONENTS
                else "a name without a sharing level"
            )
            raise ValueError(
                f"Task {task!r} has invalid {field}={reference!r}. Use {expected}."
            )
        group.append(SharedReference(task, field, index, int(level or 0)))

    for task, branch in branches.items():
        if not isinstance(branch, dict):
            continue
        for field, value in branch.items():
            if field in SHARED_ENTRIES and isinstance(value, str):
                add(task, field, value)
            elif (
                field == "long_range"
                and isinstance(value, dict)
                and value.get("type") == "latent_charge"
            ):
                for child in LONG_RANGE_COMPONENTS:
                    if isinstance(value.get(child), str):
                        add(task, f"{field}.{child}", value[child])
            elif (
                field == "descriptor"
                and isinstance(value, dict)
                and value.get("type") == "hybrid"
                and isinstance(value.get("list"), list)
            ):
                for index, item in enumerate(value["list"]):
                    if isinstance(item, str):
                        add(task, field, item, index)
    return groups


def task_models(model_config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Resolve task ownership and aliases without loading any model resources."""
    from deepmd.dpmodel.definition.constraints import (
        resolve_task_options,
    )

    branches = model_config["model_dict"]
    validate_tasks(branches)
    defaults = {
        key: value
        for key, value in model_config.items()
        if key not in ("model_dict", "shared_dict")
    }
    tasks = {task: deepcopy(defaults | branch) for task, branch in branches.items()}
    for model in tasks.values():
        resolve_task_options(model)
    return tasks


def preprocess_shared_params(
    model_config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, SharedGroup]]:
    """Expand ``shared_dict`` references and build structured sharing groups.

    Parameters
    ----------
    model_config : dict[str, Any]
        Multi-task model configuration containing ``model_dict`` and an optional
        ``shared_dict``. The input is left unchanged. Top-level defaults
        apply to every branch without an explicit value.

    Returns
    -------
    model_config : dict[str, Any]
        An expanded copy of the input configuration.
    shared_links : dict[str, SharedGroup]
        Each referenced component of ``shared_dict`` maps to its ordered
        ``SharedReference`` group. Its implementation is selected when
        building the model.

    Raises
    ------
    ValueError
        If a reference is missing, a sharing level is invalid or tasks do
        not define the same type map in the same order.
    """
    from deepmd.dpmodel.definition.constraints import (
        fitting_type_of,
    )

    branches = task_models(model_config)
    shared_dict = model_config.get("shared_dict", {})
    shared_links: dict[str, SharedGroup] = {}

    for name, references in shared_references(branches).items():
        field = references[0].field
        if name not in shared_dict:
            raise ValueError(
                f"Task {references[0].task!r} references {field} {name!r} "
                "missing from shared_dict."
            )
        for ref in references:
            ref.assign(branches, deepcopy(shared_dict[name]))
        if field not in SHARED_COMPONENTS:
            continue
        levels = (0,)
        if field == "fitting_net":
            types = {fitting_type_of(branches[ref.task]) for ref in references}
            if len(types) > 1:
                raise ValueError(
                    f"Tasks infer different fitting types {sorted(types)} for {name!r}. "
                    "Specify the fitting type in shared_dict."
                )

            levels = shared_levels("fitting", types.pop())
        elif field == "descriptor" and isinstance(shared_dict[name], dict):
            levels = shared_levels("descriptor", shared_dict[name].get("type"))
        # A single reference copies the declaration without binding parameters.
        if not levels:
            if len(references) > 1:
                raise ValueError(
                    f"{field} {name!r} does not support parameter sharing."
                )
            levels = (0,)
        for ref in references:
            if ref.level not in levels:
                raise ValueError(
                    f"Task {ref.task!r} cannot share {field} {name!r} at level "
                    f"{ref.level}. Supported levels are {levels}."
                )
        if len(references) == 1:
            continue
        # Checkpoint links record spin tasks first. Runtime binding selects
        # the owner independently from the lowest sharing level.
        references.sort(key=lambda ref: ("spin" not in branches[ref.task], ref.level))
        shared_links[name] = SharedGroup(tuple(references))
    type_maps = [params.get("type_map") for params in branches.values()]
    if (
        not type_maps
        or type_maps[0] is None
        or any(type_map != type_maps[0] for type_map in type_maps[1:])
    ):
        raise ValueError(
            "Multitask models must define the same type_map, including element order."
        )
    expanded = {"model_dict": branches}
    if "shared_dict" in model_config:
        expanded["shared_dict"] = deepcopy(shared_dict)
    return expanded, shared_links


def get_atomic_model_attr(model: Any, attr: str) -> Any | None:
    """Get an attribute from the unique learned component of an atomic model."""
    owner = _atomic_model_attr_owner(model.atomic_model, attr)
    return getattr(owner, attr) if owner is not None else None


def _atomic_model_attr_owner(atomic_model: Any, attr: str) -> Any | None:
    """Find an unambiguous component while leaving analytical children intact."""
    if hasattr(atomic_model, attr):
        return atomic_model
    owners = [
        owner
        for child in getattr(atomic_model, "models", ())
        if (owner := _atomic_model_attr_owner(child, attr)) is not None
    ]
    if len(owners) > 1:
        raise ValueError(
            f"The atomic-model composition has {len(owners)} components with {attr!r}; "
            "the requested shared component is ambiguous."
        )
    return owners[0] if owners else None
