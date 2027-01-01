# SPDX-License-Identifier: LGPL-3.0-or-later
"""Show recorded checkpoint facts or deployment declarations."""

import argparse
import json
from collections.abc import (
    Iterator,
)

from deepmd.cli.inspection import (
    checkpoint_report,
    deployment_report,
)
from deepmd.cli.log_setup import (
    command_logging,
)
from deepmd.files.models import (
    MODEL_SUFFIXES,
    resolve_model_path,
)

from .arguments import (
    command,
    task_option,
)

_LABELS = {
    "type-map": "Type map",
    "descriptor": "Descriptor",
    "fitting-net": "Fitting network",
}

_SUMMARY = ("model-branch", *_LABELS, "observed-type", "size")
_ATTRIBUTES = (*_SUMMARY, "serialization-tree", "deployment")


def add_command(commands: argparse._SubParsersAction) -> None:
    """Bind inspection without importing model implementations."""
    available = ", ".join(_ATTRIBUTES)

    def attribute(name: str) -> str:
        if name not in _ATTRIBUTES:
            raise argparse.ArgumentTypeError(
                f"Unknown attribute {name!r}. Choose from {available}."
            )
        return name

    parser = command(
        commands,
        "show",
        _display,
        "Inspect checkpoint tasks and parameters or a deployment program.",
        example="dp show model.ckpt-2.pt type-map size",
    )
    parser.add_argument("INPUT", help="Checkpoint, deployment program or local prefix.")
    parser.add_argument(
        "ATTRIBUTES",
        metavar="ATTRIBUTE",
        type=attribute,
        nargs="*",
        help=f"Choose from {available}. A .pt2 program supports deployment and type-map.",
    )
    parser.add_argument(
        "--json", action="store_true", help="Write one JSON object to standard output."
    )
    task_option(
        parser, help="Select one task by name or checkpoint alias. Defaults to all."
    )


def _display(args: argparse.Namespace) -> None:
    requested = set(args.ATTRIBUTES)
    checkpoint_only = requested - {"deployment", "type-map"}
    if "deployment" in requested and checkpoint_only:
        raise ValueError(
            f"Cannot inspect checkpoint attributes {sorted(checkpoint_only)} with deployment."
        )
    suffixes = MODEL_SUFFIXES
    if checkpoint_only:
        suffixes = (".pt",)
    elif "deployment" in requested:
        suffixes = (".pt2",)
    source = resolve_model_path(args.INPUT, suffixes=suffixes)
    with command_logging(args.log_level, args.log_path, source):
        if source.endswith(".pt"):
            if not requested and not args.json:
                requested.update(_SUMMARY)
            report = checkpoint_report(source, requested, args.task)
        else:
            report = deployment_report(source, requested, args.task)
    result = (
        json.dumps(report, allow_nan=False) if args.json else "\n".join(_lines(report))
    )
    print(result)  # noqa: T201


def _lines(report: dict) -> Iterator[str]:
    tasks = report["tasks"]
    for name, fields in tasks.items():
        yield f"Task: {name}"
        if "model-branch" in fields:
            branch = fields["model-branch"]
            if branch["alias"]:
                yield f"Aliases: {', '.join(branch['alias'])}"
            for key, value in branch["info"].items():
                if key != "observed_type" or "observed-type" not in fields:
                    yield f"{key}: {value}"
        for key, label in _LABELS.items():
            if key in fields:
                value = fields[key]
                yield f"{label}: {value if value is not None else 'unknown'}"
        if "observed-type" in fields:
            observed = fields["observed-type"]
            yield f"Observed types: {observed if observed is not None else 'unknown'}"
        if "size" in fields:
            for key, count in fields["size"].items():
                yield f"Parameters in {key}: {count:,}"
        if "serialization-tree" in fields:
            yield fields["serialization-tree"]
        if "deployment" in fields:
            yield from _deployment_lines(fields["deployment"])
    if "size" in report and len(tasks) > 1:
        total = report["size"]["total"]
        count = "unknown" if total is None else f"{total:,}"
        yield f"Unique parameters across tasks: {count}"


def _deployment_lines(deployment: dict) -> Iterator[str]:
    yield f"Cutoff: {deployment['cutoff']} Å"
    for entry in deployment["entries"]:
        yield f"Entry: {entry['entry_id']}"
        for key, value in entry.items():
            if key not in ("entry_id", "inputs", "outputs") and value is not None:
                yield f"  {key}={value}"
        for group in ("inputs", "outputs"):
            for slot in entry[group]:
                properties = ", ".join(
                    f"{key}={value}" for key, value in slot.items() if value is not None
                )
                yield f"  {group}: {properties}"
