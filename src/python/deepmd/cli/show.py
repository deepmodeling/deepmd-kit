# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inspect recorded model definitions and selected prediction heads."""

import argparse
import json
import logging
from pathlib import (
    Path,
)

from deepmd.inspection import (
    INSPECTION_FIELDS,
    inspect_model,
)
from deepmd.pretrained import (
    resolve_model_path,
)

from .arguments import (
    command,
    configure_logging,
    task_option,
)

log = logging.getLogger(__name__)

_LABELS = {
    "type-map": "Type map",
    "descriptor": "Descriptor",
    "fitting-net": "Fitting network",
}


def add_command(commands: argparse._SubParsersAction) -> None:
    """Bind model inspection without importing model implementations."""
    available = ", ".join(INSPECTION_FIELDS)

    def display(args: argparse.Namespace) -> None:
        if not args.ATTRIBUTES and not args.json:
            parser.error("Provide at least one attribute or use --json.")
        source = Path(resolve_model_path(args.INPUT))
        configure_logging(args, [source])
        show(
            INPUT=source,
            ATTRIBUTES=args.ATTRIBUTES,
            head=args.head,
            as_json=args.json,
        )

    def attribute(name: str) -> str:
        if name not in INSPECTION_FIELDS:
            raise argparse.ArgumentTypeError(
                f"Unknown attribute {name!r}. Choose from {available}."
            )
        return name

    parser = command(
        commands,
        "show",
        display,
        "Inspect model definitions, tasks, parameter counts and deployment settings.",
        example="dp show model.ckpt-2.pt type-map size",
    )
    parser.add_argument("INPUT", help="Checkpoint, deployment archive or local prefix.")
    parser.add_argument(
        "ATTRIBUTES",
        metavar="ATTRIBUTE",
        type=attribute,
        nargs="*",
        help=f"Choose from {available}. "
        "Use deployment for .pt2 and .pte archives and model-branch for "
        "multi-task checkpoints. For size, supply a .pt "
        "checkpoint or a .pte or .pt2 archive containing model weights. "
        "Omit attributes with --json for the recorded model definition.",
    )
    parser.add_argument(
        "--json", action="store_true", help="Write one JSON object to standard output."
    )
    task_option(parser, help="Inspect one task by name or alias. Defaults to all.")


def show(
    *,
    INPUT: str | Path,
    ATTRIBUTES: list[str],
    head: str | None = None,
    as_json: bool = False,
) -> None:
    """Display selected model attributes as text or a single JSON object."""
    report = inspect_model(INPUT, ATTRIBUTES, head=head)
    if as_json:
        print(json.dumps(report, allow_nan=False))  # noqa: T201
        return
    multitask = report["multitask"]
    tasks = report["tasks"]
    log.info("Multi-task model" if multitask else "Single-task model")
    if "model-branch" in ATTRIBUTES:
        log.info("Selected tasks: %s", ", ".join(tasks))

    for name, fields in tasks.items():
        suffix = f" for task {name}" if multitask else ""
        if "model-branch" in fields:
            details = fields["model-branch"]
            if details["alias"]:
                log.info("%s aliases: %s", name, details["alias"])
            for key, value in details["info"].items():
                if key == "observed_type" and "observed-type" in fields:
                    continue
                log.info("%s %s: %s", name, key, value)
        for option, label in _LABELS.items():
            if option in fields:
                log.info("%s%s: %s", label, suffix, fields[option])
            elif option in ATTRIBUTES:
                log.warning("No %s definition was recorded%s.", label.lower(), suffix)
        if "deployment" in fields:
            log.info("Deployment:")
            for key, value in fields["deployment"].items():
                if value is not None:
                    log.info("%s=%s", key, value)
        if "size" in fields:
            log.info("Parameter counts%s:", suffix)
            for key, count in sorted(fields["size"].items()):
                label = _LABELS.get(key, key).lower()
                log.info("Parameters in %s: %s", label, f"{count:,}")
        if "observed-type" in fields:
            observed = fields["observed-type"]
            label = f"{name} — observed types" if multitask else "Observed types"
            log.info("%s (%d) %s", label, len(observed), observed)
        if "serialization-tree" in fields:
            log.info(
                "Model serialization tree%s:\n%s", suffix, fields["serialization-tree"]
            )

    if "observed-type" in ATTRIBUTES and len(tasks) > 1:
        from deepmd.dpmodel.elements import (
            sort_element_type,
        )

        types = (item for task in tasks.values() for item in task["observed-type"])
        elements = sort_element_type(list(dict.fromkeys(types)))
        log.info(
            "Observed types across selected tasks (%d) %s", len(elements), elements
        )
