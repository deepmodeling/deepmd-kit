# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inspect recorded model definitions and weights without running predictions."""

from __future__ import (
    annotations,
)

from functools import (
    cache,
    partial,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.config.branches import (
    get_model_dict,
    resolve_checkpoint_head,
)
from deepmd.dpmodel.elements import (
    sort_element_type,
)
from deepmd.dpmodel.serialization import (
    Node,
    deserialize_model,
    load_dp_model,
)
from deepmd.pretrained import (
    is_portable_model,
    resolve_model_path,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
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
_WEIGHT_FIELDS = ("size", "observed-type", "serialization-tree")


def count_parameters(model: torch.nn.Module) -> dict[str, int]:
    """Count unique parameters of a selected branch, excluding buffers."""
    counts = {"descriptor": 0, "fitting-net": 0, "total": 0}
    for name, parameter in model.named_parameters():
        size = parameter.numel()
        counts["total"] += size
        if "descriptor" in name:
            counts["descriptor"] += size
        if "fitting" in name:
            counts["fitting-net"] += size
    return counts


def observed_types(
    params: Mapping[str, Any], get_model: Callable[[], BaseModel]
) -> dict[str, Any]:
    """Read observed types, consulting the bias mask only for missing metadata."""
    observed = params.get("info", {}).get("observed_type")
    if observed is None:
        observed = sort_element_type(get_model().get_observed_type_list())
    return {"type_num": len(observed), "observed_type": observed}


def inspect_model(
    input_file: str,
    attributes: Sequence[str] = (),
    *,
    head: str | None = None,
) -> dict[str, Any]:
    """Return model declarations and selected weight statistics for each task.

    Parameters
    ----------
    input_file : str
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
    unknown = requested.difference(_DEFINITION_FIELDS, _WEIGHT_FIELDS, {"model-branch"})
    if unknown:
        raise ValueError(f"Unknown model attributes: {sorted(unknown)}.")
    source = resolve_model_path(str(input_file))
    if source.endswith(".pt"):
        tasks, branches = _checkpoint_tasks(source, requested, head)
    else:
        branches = None
        tasks = {"Default": _single_task(source, requested, head)}

    if "model-branch" in requested:
        if branches is None:
            raise RuntimeError("The 'model-branch' option requires a multitask model.")
        _, details = get_model_dict(branches)
        for name, fields in tasks.items():
            fields["model-branch"] = details[name]
    return {"multitask": branches is not None, "tasks": tasks}


def _checkpoint_tasks(
    source: str, requested: set[str], head: str | None
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    """Share checkpoint storage across tasks and restore only requested weights."""
    from deepmd.execution.checkpoint import (
        checkpoint_head_state,
        checkpoint_model_params,
        load_model_state,
    )

    state = load_model_state(source)
    script = checkpoint_model_params(state)
    branches = script.get("model_dict")
    definitions = branches if branches is not None else {"Default": script}
    if head is not None:
        selected = resolve_checkpoint_head(branches, head)
        if selected is not None:
            definitions = {selected: branches[selected]}

    def restore(name: str) -> BaseModel:
        from deepmd.execution.bindings.factory import (
            restore_model_state,
        )

        weights = checkpoint_head_state(
            state, script, name if branches is not None else None
        )
        return restore_model_state(weights)

    tasks = {
        name: _fields(params, requested, partial(restore, name))
        for name, params in definitions.items()
    }
    return tasks, branches


def _single_task(source: str, requested: set[str], head: str | None) -> dict[str, Any]:
    """Read a portable record or an archive without loading a compiled program."""
    resolve_checkpoint_head(None, head)
    if is_portable_model(source):
        if "size" in requested:
            raise NotImplementedError(
                "Parameter counts require a checkpoint or an archive with weights."
            )
        record = load_dp_model(source)
        params = dict(record.get("model_def_script") or {})
        if not requested and "type_map" not in params:
            params["type_map"] = deserialize_model(record).get_type_map()
        return _fields(
            params, requested, partial(deserialize_model, record), lambda: record
        )

    from deepmd.execution.bindings.records import (
        deserialize_export_model,
    )
    from deepmd.execution.programs.archive import (
        read_archive,
    )

    def metadata_only(params: dict[str, Any]) -> bool:
        if not requested.isdisjoint(("size", "serialization-tree")):
            return False
        return (
            "observed-type" not in requested
            or params.get("info", {}).get("observed_type") is not None
        )

    archive = read_archive(source, metadata_only=metadata_only)
    params = {
        "type_map": archive.metadata["type_map"],
        **(archive.model_def_script or {}),
    }
    # The serialized tree and parameter counts can share the decoded record.
    load_record = cache(archive.model_record)
    return _fields(
        params, requested, lambda: deserialize_export_model(load_record()), load_record
    )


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
