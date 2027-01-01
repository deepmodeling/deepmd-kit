# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inspect recorded model definitions and weights without running predictions."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
)
from itertools import (
    groupby,
)
from operator import (
    itemgetter,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.options import (
    DEFAULT_TASK_KEY,
)

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
    )

    import torch


_DEFINITION_FIELDS = {
    "type-map": "type_map",
    "descriptor": "descriptor",
    "fitting-net": "fitting_net",
}


def _variable_size(value: Any) -> int:
    """Count serialized array entries without copying or rewriting the record."""
    import numpy as np

    if isinstance(value, np.ndarray):
        return value.size
    if isinstance(value, dict):
        return sum(map(_variable_size, value.values()))
    if isinstance(value, list):
        return sum(map(_variable_size, value))
    return 0


def _format_size(size: int) -> str:
    for threshold, suffix in ((10**9, "B"), (10**6, "M"), (10**3, "K")):
        if size >= threshold:
            return f"{size / threshold:.1f}{suffix}"
    return str(size)


@dataclass(frozen=True)
class Node:
    """Display a component and the number of array elements in its subtree."""

    name: str
    size: int
    children: dict[str, Node]

    @classmethod
    def deserialize(cls, data: dict | list) -> Node:
        """Read the display tree without retaining weights or scalar options."""
        if isinstance(data, list):
            children = {
                str(index): cls.deserialize(item)
                for index, item in enumerate(data)
                if isinstance(item, (dict, list))
            }
            return cls("ListNode", sum(c.size for c in children.values()), children)
        if not isinstance(data, dict):
            raise ValueError("Expected a model record or list of records.")
        name = data.get("@class")
        if name is None:
            name = "Node"
        elif data.get("type") is not None:
            name = f"{name} {data['type']}"
        children = {}
        for key, item in data.items():
            if key == "@variables" or not isinstance(item, (dict, list)):
                continue
            child = cls.deserialize(item)
            if not isinstance(item, list) or child.children:
                children[key] = child
        size = _variable_size(data.get("@variables"))
        return cls(name, size + sum(c.size for c in children.values()), children)

    def __str__(self) -> str:
        lines = [f"{self.name} (size={_format_size(self.size)})"]
        # Only adjacent, visually identical subtrees share a label.
        displays = ((key, str(child)) for key, child in self.children.items())
        remaining = len(self.children)
        for text, group in groupby(displays, key=itemgetter(1)):
            keys = [key for key, _ in group]
            remaining -= len(keys)
            label = (
                f"[{keys[0]}...{keys[-1]}]"
                if self.name == "ListNode" and len(keys) > 2
                else ", ".join(keys)
            )
            branch, indent = ("├──", "│  ") if remaining else ("└──", "   ")
            lines.append(f"{branch}{label} -> " + text.replace("\n", "\n" + indent))
        return "\n".join(lines)


def count_parameters(model: torch.nn.Module) -> dict[str, int]:
    """Count registered parameters by ownership in the selected branch.

    A weight shared by descriptor and fitting modules counts once in each
    component and once in the total. Independent long-range networks count
    only toward the total. Buffers are excluded throughout.
    """
    from deepmd.dpmodel.atomic_model import (
        DPAtomicModel,
    )

    descriptors = set()
    fittings = set()
    for module in model.modules():
        if isinstance(module, DPAtomicModel):
            descriptors.update(module.descriptor.parameters())
            fittings.update(module.fitting_net.parameters())
    return {
        "descriptor": sum(parameter.numel() for parameter in descriptors),
        "fitting-net": sum(parameter.numel() for parameter in fittings),
        "total": sum(parameter.numel() for parameter in model.parameters()),
    }


def observed_types(params: Mapping[str, Any]) -> dict[str, Any]:
    """Distinguish an absent training record from an explicitly empty list."""
    observed = params.get("info", {}).get("observed_type")
    if observed is None:
        return {"type_num": None, "observed_type": None}
    return {"type_num": len(observed), "observed_type": list(observed)}


def checkpoint_report(
    path: str, requested: set[str], task: str | None
) -> dict[str, Any]:
    """Resolve the task once and reconstruct weights only for structural queries."""
    from deepmd import (
        checkpoint,
    )

    source = checkpoint.read(path)
    script = source.definition
    branches = script.get("model_dict")
    definitions = branches if branches is not None else {DEFAULT_TASK_KEY: script}
    if task is not None:
        name = source.tasks.resolve(task)
        if name is not None:
            definitions = {name: definitions[name]}

    if not requested:
        return {"multitask": branches is not None, "tasks": definitions}
    tasks = {}
    report: dict[str, Any] = {"multitask": branches is not None, "tasks": tasks}

    models = {}
    if requested.intersection(("size", "serialization-tree")):
        from deepmd.execution.runtime import (
            torch,
        )
        from deepmd.execution.runtime.policy import (
            validation_policy,
        )
        from deepmd.execution.runtime.target import (
            kernel_target,
        )

        with kernel_target(torch.device("cpu")), validation_policy(None):
            models = source.restore_tasks(definitions)
        if "size" in requested:
            # Earlier multi-task checkpoints can lack the sharing topology.
            # Tensor values and storage addresses do not establish identity.
            total = None
            if (
                len(models) == 1
                or source.shared_links is not None
                or source.tensor_references
            ):
                total = sum(p.numel() for p in models.parameters())
            report["size"] = {"total": total}

    for name, params in definitions.items():
        fields = {
            field: params.get(key)
            for field, key in _DEFINITION_FIELDS.items()
            if field in requested
        }
        if "model-branch" in requested:
            fields["model-branch"] = {
                "alias": params.get("model_branch_alias", []),
                "info": params.get("info", {}),
            }
        if "observed-type" in requested:
            fields["observed-type"] = observed_types(params)["observed_type"]
        if "size" in requested:
            fields["size"] = count_parameters(models[name])
        if "serialization-tree" in requested:
            fields["serialization-tree"] = str(
                Node.deserialize(models[name].serialize())
            )
        tasks[name] = fields
    return report


def deployment_report(
    path: str, requested: set[str], task: str | None
) -> dict[str, Any]:
    """Describe the selected program without binding a runtime or loading weights."""
    from deepmd.deploy.package import (
        as_record,
        inspect,
    )

    info = inspect(path)
    if task is not None and task != info.task:
        raise ValueError(f"Expected deployed task {info.task!r}, got {task!r}.")
    fields = {}
    if not requested or "type-map" in requested:
        fields["type-map"] = list(info.type_map)
    if not requested or "deployment" in requested:
        fields["deployment"] = {
            "task": info.task,
            "cutoff": info.cutoff,
            "entries": [as_record(entry) for entry in info.entries],
        }
    return {"multitask": False, "tasks": {info.task or DEFAULT_TASK_KEY: fields}}
