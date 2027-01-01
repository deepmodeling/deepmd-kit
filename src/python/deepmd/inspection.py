# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inspect recorded model definitions and weights without running predictions."""

from __future__ import (
    annotations,
)

from contextlib import (
    contextmanager,
)
from dataclasses import (
    dataclass,
)
from functools import (
    cache,
    partial,
)
from itertools import (
    groupby,
)
from operator import (
    itemgetter,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.config.branches import (
    resolve_checkpoint_head,
)
from deepmd.dpmodel.elements import (
    sort_element_type,
)
from deepmd.pretrained import (
    is_portable_model,
    resolve_model_path,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Mapping,
        Sequence,
    )

    import torch

    from deepmd.dpmodel.model.base_model import (
        BaseModel,
    )


_DEFINITION_FIELDS = {
    "type-map": "type_map",
    "descriptor": "descriptor",
    "fitting-net": "fitting_net",
}
INSPECTION_FIELDS = (
    "model-branch",
    *_DEFINITION_FIELDS,
    "size",
    "observed-type",
    "serialization-tree",
    "deployment",
)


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


def observed_types(
    params: Mapping[str, Any], get_model: Callable[[], BaseModel]
) -> dict[str, Any]:
    """Read observed types, consulting the bias mask only for missing metadata."""
    observed = params.get("info", {}).get("observed_type")
    if observed is None:
        observed = sort_element_type(get_model().get_observed_type_list())
    return {"type_num": len(observed), "observed_type": observed}


def inspect_model(
    input_file: str | Path,
    attributes: Sequence[str] = (),
    *,
    head: str | None = None,
) -> dict[str, Any]:
    """Return model declarations and selected weight statistics for each task.

    Parameters
    ----------
    input_file : str or Path
        Checkpoint, portable model, deployment archive or model prefix.
    attributes : sequence of str
        Fields to report, using the names accepted by ``dp show``. An empty
        sequence returns each selected task's stored definition.
    head : str, optional
        Name or alias of a task. Omit to include all tasks.

    Returns
    -------
    dict
        A multi-task flag and the selected fields keyed by canonical task name.
    """
    requested = set(attributes)
    unknown = requested.difference(INSPECTION_FIELDS)
    if unknown:
        raise ValueError(f"Unknown model attributes: {sorted(unknown)}.")
    source = resolve_model_path(input_file)
    if "deployment" in requested and (
        source.endswith(".pt") or is_portable_model(source)
    ):
        raise ValueError(
            "The 'deployment' attribute requires a .pt2 or .pte deployment archive."
        )
    if source.endswith(".pt"):
        tasks, branches = _checkpoint_tasks(source, requested, head)
    else:
        branches = None
        tasks = {"Default": _single_task(source, requested, head)}

    if "model-branch" in requested:
        if branches is None:
            raise RuntimeError("The 'model-branch' option requires a multitask model.")
        for name, fields in tasks.items():
            branch = branches[name]
            fields["model-branch"] = {
                "alias": branch.get("model_branch_alias", []),
                "info": branch.get("info", {}),
            }
    return {"multitask": branches is not None, "tasks": tasks}


@contextmanager
def _inspect_weights() -> Iterator[None]:
    """Restore tensors on the host independently of prediction and training."""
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
        yield


def _checkpoint_tasks(
    source: str, requested: set[str], head: str | None
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    """Share checkpoint storage across tasks and restore only requested weights."""
    from deepmd.execution.checkpoint import (
        checkpoint_head_state,
        checkpoint_model_params,
        load_model_state,
        normalize_pt_model_params,
    )

    state = load_model_state(source)
    script = checkpoint_model_params(state)
    branches = script.get("model_dict")
    definitions = branches if branches is not None else {"Default": script}
    if head is not None:
        selected = resolve_checkpoint_head(branches, head)
        if selected is not None:
            definitions = {selected: branches[selected]}

    @cache
    def resolved_script() -> dict[str, Any]:
        return normalize_pt_model_params(checkpoint_model_params(state))

    def restore(name: str) -> BaseModel:
        from deepmd.execution.bindings.factory import (
            restore_model_state,
        )

        weights = checkpoint_head_state(
            state, resolved_script(), name if branches is not None else None
        )
        with _inspect_weights():
            return restore_model_state(weights)

    tasks = {
        name: _fields(params, requested, partial(restore, name))
        for name, params in definitions.items()
    }
    return tasks, branches


def _single_task(source: str, requested: set[str], head: str | None) -> dict[str, Any]:
    """Read a portable record or an archive without loading a compiled program."""
    resolve_checkpoint_head(None, head)

    def metadata_only(params: dict[str, Any]) -> bool:
        if not requested.isdisjoint(("size", "serialization-tree")):
            return False
        return (
            "observed-type" not in requested
            or params.get("info", {}).get("observed_type") is not None
        )

    if is_portable_model(source):
        from deepmd.dpmodel.serialization import (
            deserialize_model,
            load_dp_model,
        )

        if "size" in requested:
            raise NotImplementedError(
                "Parameter counts require a .pt checkpoint or a .pte or .pt2 "
                "archive containing model weights."
            )

        def needs_mapping(params: dict[str, Any]) -> bool:
            return "type-map" in requested or (
                not requested and "type_map" not in params
            )

        def declaration_only(record: dict[str, Any]) -> bool:
            params = record.get("model_def_script") or {}
            return metadata_only(params) and (
                not needs_mapping(params) or record["model"].get("type_map") is not None
            )

        record = load_dp_model(source, metadata_only=declaration_only)
        params = dict(record.get("model_def_script") or {})
        restore = cache(partial(deserialize_model, record))
        if needs_mapping(params):
            mapping = record["model"].get("type_map")
            params["type_map"] = (
                mapping if mapping is not None else restore().get_type_map()
            )
        return _fields(params, requested, restore, lambda: record)

    from deepmd.execution.programs.archive import (
        read_archive,
    )

    archive = read_archive(
        source,
        metadata_only=metadata_only,
        mode="inspect" if "deployment" in requested else "weights",
    )
    params = dict(archive.model_def_script or {})
    if "type_map" in archive.metadata and (
        "type-map" in requested or not requested or "type_map" not in params
    ):
        params["type_map"] = archive.metadata["type_map"]
    # The serialized tree and parameter counts can share the decoded record.
    load_record = cache(archive.model_record)

    def restore_archive() -> BaseModel:
        from deepmd.execution.bindings.records import (
            deserialize_export_model,
        )

        with _inspect_weights():
            return deserialize_export_model(load_record())

    fields = _fields(params, requested, restore_archive, load_record)
    if "deployment" in requested:
        fields["deployment"] = _deployment_summary(source, archive.metadata)
    return fields


def _deployment_summary(source: str, metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Return validated archive declarations for target, graph, outputs and conditions."""
    fields = (
        "lower_input_kind",
        "canonical_evaluator",
        "bounded_neighbors",
        "graph_selection_limit",
        "graph_edge_dtype",
        "graph_coord_dtype",
        "rcut",
        "auxiliary_tables",
        "topologies",
        "canonical_has_long_range",
        "output_kind",
        "output_keys",
        "do_atomic_virial",
        "supports_embedding",
        "dim_fparam",
        "dim_aparam",
        "dim_chg_spin",
        "is_spin",
        "spin_scheme",
        "has_message_passing",
        "graph_main_halo",
        "has_comm_artifact",
        "graph_replicated_domain",
        "graph_reads_n_global",
    )
    return {
        "format": Path(source).suffix.lstrip("."),
        "device": metadata["program_layout"]["device"],
        **{key: metadata.get(key) for key in fields},
        "charge_state_rebuild": "charge_state_constants" in metadata,
        "has_checkpoint_program": bool(metadata.get("canonical_checkpoint")),
    }


def _fields(
    params: dict[str, Any],
    requested: set[str],
    restore: Callable[[], BaseModel],
    load_record: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Materialize the model at most once when a requested field needs it."""
    if not requested:
        return dict(params)
    fields = {
        key: params[name]
        for key, name in _DEFINITION_FIELDS.items()
        if key in requested and name in params
    }
    model = cache(restore)
    if "type-map" in requested and "type-map" not in fields:
        fields["type-map"] = model().get_type_map()
    if "size" in requested:
        fields["size"] = count_parameters(model())
    if "observed-type" in requested:
        fields["observed-type"] = observed_types(params, model)["observed_type"]
    if "serialization-tree" in requested:
        tree = model().serialize() if load_record is None else load_record()["model"]
        fields["serialization-tree"] = str(Node.deserialize(tree))
    return fields
