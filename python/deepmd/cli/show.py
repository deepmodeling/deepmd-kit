# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inspect recorded model definitions and selected prediction heads."""

import argparse
import json
import logging

from .arguments import (
    command,
    task_option,
)

log = logging.getLogger(__name__)

_FIELDS = {
    "type-map": "type_map",
    "descriptor": "descriptor parameter",
    "fitting-net": "fitting_net parameter",
}
_WEIGHT_FIELDS = ("size", "observed-type", "serialization-tree")
_ATTRIBUTES = ("model-branch", *_FIELDS, *_WEIGHT_FIELDS)


def add_command(commands: argparse._SubParsersAction) -> None:
    """Bind model inspection without importing model implementations."""

    def display(args: argparse.Namespace) -> None:
        if not args.ATTRIBUTES and not args.json:
            parser.error("Provide at least one attribute or use --json.")
        show(
            INPUT=args.INPUT,
            ATTRIBUTES=args.ATTRIBUTES,
            head=args.head,
            as_json=args.json,
        )

    def attribute(name: str) -> str:
        if name not in _ATTRIBUTES:
            raise argparse.ArgumentTypeError(
                f"Unknown attribute {name!r}. Choose from {', '.join(_ATTRIBUTES)}."
            )
        return name

    parser = command(
        commands,
        "show",
        display,
        "Inspect model definitions, task names and parameter counts.",
        example="dp show model.ckpt-2.pt type-map size",
    )
    parser.add_argument("INPUT", help="Checkpoint, frozen archive or portable model.")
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
    task_option(parser, help="Inspect one task by name or alias. Defaults to all.")


def show(
    *,
    INPUT: str,
    ATTRIBUTES: list[str],
    head: str | None = None,
    as_json: bool = False,
) -> None:
    """Display selected model attributes as text or a single JSON object."""
    from deepmd.infer.session.inspection import (
        inspect_model,
    )

    report = inspect_model(INPUT, ATTRIBUTES, head=head)
    if as_json:
        print(json.dumps(report, allow_nan=False))  # noqa: T201
        return
    multitask = report["multitask"]
    tasks = report["tasks"]
    log.info("This is a %s model", "multitask" if multitask else "singletask")
    if "model-branch" in ATTRIBUTES:
        log.info("Available model branches: %s", ", ".join(tasks))
        for name, fields in tasks.items():
            details = fields["model-branch"]
            log.info("%s aliases: %s", name, details["alias"])
            for key, value in details["info"].items():
                log.info("%s %s: %s", name, key, value)
        log.info("Use RANDOM to initialize a fresh fitting network when fine-tuning.")

    for option, label in _FIELDS.items():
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
        for name, fields in tasks.items():
            suffix = f" for branch {name}" if multitask else ""
            log.info("Parameter counts%s:", suffix)
            for key, count in sorted(fields["size"].items()):
                log.info("Parameters in %s: %s", key, f"{count:,}")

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
