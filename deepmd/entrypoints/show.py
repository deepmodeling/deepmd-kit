# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inspect recorded model definitions and selected prediction heads."""

from __future__ import (
    annotations,
)

import argparse
import json
import logging
from typing import (
    TYPE_CHECKING,
    Any,
)

from .arguments import (
    command,
    task_option,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )

    from deepmd.infer import (
        DeepEval,
    )

log = logging.getLogger(__name__)

_FIELDS = {
    "type-map": ("type_map", "type_map"),
    "descriptor": ("descriptor", "descriptor parameter"),
    "fitting-net": ("fitting_net", "fitting_net parameter"),
}
_WEIGHT_FIELDS = ("size", "observed-type", "serialization-tree")
_ATTRIBUTES = ("model-branch", *_FIELDS, *_WEIGHT_FIELDS)


def add_command(commands: argparse._SubParsersAction) -> None:
    """Bind model inspection without importing model implementations."""

    def display(args: argparse.Namespace) -> None:
        if not args.ATTRIBUTES and not args.json:
            parser.error("Provide at least one attribute or use --json.")
        if args.json:
            report = inspect_model(args.INPUT, args.ATTRIBUTES, head=args.head)
            print(json.dumps(report, allow_nan=False))  # noqa: T201
        else:
            show(INPUT=args.INPUT, ATTRIBUTES=args.ATTRIBUTES, head=args.head)

    def attribute(name: str) -> str:
        if name not in _ATTRIBUTES:
            raise argparse.ArgumentTypeError(
                f"Unknown attribute {name!r}. Choose from {', '.join(_ATTRIBUTES)}."
            )
        return name

    parser = command(commands, "show", display, "Inspect a checkpoint or frozen model.")
    parser.add_argument("INPUT", help="Model file.")
    parser.add_argument(
        "ATTRIBUTES",
        metavar="ATTRIBUTE",
        type=attribute,
        nargs="*",
        help=f"Choose from {', '.join(_ATTRIBUTES)}. "
        "Omit with --json for the recorded model definition.",
    )
    parser.add_argument(
        "--json", action="store_true", help="Write one JSON object to standard output."
    )
    task_option(parser)


def inspect_model(
    input_file: str,
    attributes: Sequence[str] = (),
    *,
    head: str | None = None,
) -> dict[str, Any]:
    """Return JSON-compatible model declarations keyed by canonical task name.

    Without attributes, report each selected task's stored definition. An
    archive without a training script still supplies the deployed type map.
    Parameter counts and observed elements refer to the selected weights.
    """
    from deepmd.config.branches import (
        get_model_dict,
    )
    from deepmd.export.reader import (
        resolve_model_path,
    )

    requested = set(attributes)
    unknown = requested.difference(_ATTRIBUTES)
    if unknown:
        raise ValueError(f"Unknown model attributes: {sorted(unknown)}.")
    source = resolve_model_path(str(input_file))
    if source.endswith(".pt"):
        tasks, branches = _checkpoint_tasks(source, requested, head)
    else:
        branches = None
        tasks = {"Default": _inspect_single(source, requested, head)}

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
    """Load checkpoint storage once and materialize only the requested models."""
    from deepmd.model.records import (
        checkpoint_head_state,
        load_model_state,
        select_checkpoint_head,
    )

    state = load_model_state(source)
    # Selection by zero permits inspection of checkpoints without a Default.
    first, script, selected = select_checkpoint_head(state, 0 if head is None else head)
    branches = script.get("model_dict")
    definitions = branches if branches is not None else {"Default": script}
    if selected is not None and head is not None:
        definitions = {selected: branches[selected]}
    tasks = {}
    for name, params in definitions.items():
        fields = _recorded_fields(params, requested)
        pending = requested.intersection((*_WEIGHT_FIELDS, "type-map")).difference(
            fields
        )
        if pending:
            from deepmd.infer import (
                DeepEval,
            )
            from deepmd.model.checkpoint import (
                restore_model_state,
            )

            weights = (
                first
                if branches is None or name == selected
                else checkpoint_head_state(state, script, name)
            )
            with DeepEval(restore_model_state(weights).eval()) as model:
                _inspect_weights(model, fields, pending)
        tasks[name] = fields
    return tasks, branches


def _inspect_single(
    source: str, requested: set[str], head: str | None
) -> dict[str, Any]:
    """Read a deployment declaration without executing its compiled program."""
    if source.endswith((".pte", ".pt2")) and requested.isdisjoint(_WEIGHT_FIELDS):
        from deepmd.config.branches import (
            resolve_checkpoint_head,
        )
        from deepmd.export.archive import (
            read_archive,
        )

        resolve_checkpoint_head(None, head)
        archive = read_archive(source, for_inference=True)
        params = archive.model_def_script or {}
        definition = {"type_map": archive.metadata["type_map"], **params}
        return _recorded_fields(definition, requested)

    from deepmd.infer import (
        DeepEval,
    )

    with DeepEval(source, head=head) as model:
        definition = {"type_map": model.get_type_map(), **model.get_model_def_script()}
        fields = _recorded_fields(definition, requested)
        _inspect_weights(model, fields, requested.difference(fields))
        return fields


def _recorded_fields(params: dict[str, Any], attributes: set[str]) -> dict[str, Any]:
    if not attributes:
        return dict(params)
    fields = {
        name: params[key]
        for name, (key, _) in _FIELDS.items()
        if name in attributes and key in params
    }
    observed = params.get("info", {}).get("observed_type")
    if "observed-type" in attributes and observed is not None:
        fields["observed-type"] = observed
    return fields


def _inspect_weights(
    model: DeepEval, fields: dict[str, Any], pending: set[str]
) -> None:
    """Collect attributes requiring the model itself in one pass per head."""
    if "type-map" in pending:
        fields["type-map"] = model.get_type_map()
    if "size" in pending:
        fields["size"] = model.get_model_size()
    if "observed-type" in pending:
        fields["observed-type"] = model.get_observed_types()["observed_type"]
    if "serialization-tree" in pending:
        from deepmd.dpmodel.serialization import (
            Node,
        )

        fields["serialization-tree"] = str(Node.deserialize(model.serialize()))


def show(
    *,
    INPUT: str,
    ATTRIBUTES: list[str],
    head: str | None = None,
) -> None:
    """Display selected model attributes using the standard text report."""
    from deepmd.config.branches import (
        OrderedDictTableWrapper,
    )

    report = inspect_model(INPUT, ATTRIBUTES, head=head)
    multitask = report["multitask"]
    tasks = report["tasks"]
    log.info("This is a %s model", "multitask" if multitask else "singletask")
    if "model-branch" in ATTRIBUTES:
        details = {name: fields["model-branch"] for name, fields in tasks.items()}
        log.info(
            "Available model branches are %s, "
            "where 'RANDOM' means using a randomly initialized fitting net.",
            [*tasks, "RANDOM"],
        )
        log.info(
            "Detailed information: \n%s", OrderedDictTableWrapper(details).as_table()
        )

    for option, (_, label) in _FIELDS.items():
        if option not in ATTRIBUTES:
            continue
        for name, fields in tasks.items():
            if option not in fields:
                log.warning(
                    "%s parameters not available "
                    "(model was not frozen with training config).",
                    option.replace("-", " ").capitalize(),
                )
            elif multitask:
                log.info("The %s of branch %s is %s", label, name, fields[option])
            else:
                log.info("The %s is %s", label, fields[option])

    if "size" in ATTRIBUTES:
        sizes = next(iter(tasks.values()))["size"]
        suffix = " for a single branch model" if multitask else ""
        log.info("Parameter counts%s:", suffix)
        for key in sorted(sizes):
            log.info("Parameters in %s: %s", key, f"{sizes[key]:,}")

    if "observed-type" in ATTRIBUTES:
        from deepmd.dpmodel.elements.configuration import (
            sort_element_type,
        )

        scope = "each branch" if multitask else "this model"
        log.info("The observed types for %s: ", scope)
        total = []
        for name, fields in tasks.items():
            observed = fields["observed-type"]
            prefix = f"{name}: " if multitask else ""
            log.info("%sNumber of observed types: %d ", prefix, len(observed))
            log.info("%sObserved types: %s ", prefix, observed)
            total.extend(observed)
        if multitask:
            elements = sort_element_type(list(dict.fromkeys(total)))
            log.info("TOTAL number of observed types in the model: %d ", len(elements))
            log.info("TOTAL observed types in the model: %s ", elements)

    if "serialization-tree" in ATTRIBUTES:
        for name, fields in tasks.items():
            suffix = f" of branch {name}" if multitask else ""
            tree = fields["serialization-tree"]
            log.info("Model serialization tree%s:\n%s", suffix, tree)
