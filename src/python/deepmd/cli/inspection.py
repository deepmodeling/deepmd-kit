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

from deepmd.config.task_names import (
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
    def from_module(cls, module: torch.nn.Module) -> Node:
        """Describe registered tensor slots without copying the tensor contents.

        Each occurrence contributes to its containing subtree, even if another
        component shares the weight. The parameter report counts unique objects.
        """
        children = {
            key: cls.from_module(child)
            for key, child in module._modules.items()
            if child is not None
        }
        for kind, entries in (
            ("Parameter", module.named_parameters),
            ("Buffer", module.named_buffers),
        ):
            for key, tensor in entries(recurse=False, remove_duplicate=False):
                label = f"{kind} {tensor.dtype} {tuple(tensor.shape)}"
                children[key] = cls(label, tensor.numel(), {})
        return cls(
            type(module).__name__,
            sum(child.size for child in children.values()),
            children,
        )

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
                if self.name in {"ModuleList", "Sequential"} and len(keys) > 2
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
    from deepmd.dpmodel.composition.terms.learned import (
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
    single_name = script.get("task") or DEFAULT_TASK_KEY
    definitions = branches if branches is not None else {single_name: script}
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
        from deepmd.execution.runtime.precision import (
            validation_policy,
        )
        from deepmd.execution.runtime.target import (
            kernel_target,
        )
        from deepmd.execution.runtime.torch_version import (
            torch,
        )

        with kernel_target(torch.device("cpu")), validation_policy(None):
            models = source.restore_tasks(definitions if branches is not None else None)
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
        if models:
            model = models[name if branches is not None else DEFAULT_TASK_KEY]
            if "size" in requested:
                fields["size"] = count_parameters(model)
            if "serialization-tree" in requested:
                fields["serialization-tree"] = str(Node.from_module(model))
        tasks[name] = fields
    return report


def deployment_report(
    path: str, requested: set[str], task: str | None
) -> dict[str, Any]:
    """Describe the selected program without binding a runtime or loading weights."""
    from deepmd.deploy.manifest import (
        as_record,
    )
    from deepmd.deploy.package import (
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
