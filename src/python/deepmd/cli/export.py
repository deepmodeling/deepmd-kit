# SPDX-License-Identifier: LGPL-3.0-or-later
"""Create a verified inference program from one checkpoint task."""

import argparse
import logging
from collections.abc import (
    Iterable,
)

from deepmd.cli.log_setup import (
    command_logging,
)

from .arguments import (
    command,
    task_option,
)

log = logging.getLogger(__name__)


def log_citations(keys: Iterable[str]) -> None:
    """Log the software paper and each distinct method used by a frozen model."""
    from deepmd.files.citation import (
        SOFTWARE_KEY,
        bibliography,
    )

    if log.isEnabledFor(logging.INFO):
        records = bibliography()
        log.info(
            "Please cite DeePMD-kit and the methods used by this model.\n\n%s",
            "".join(
                records[key] for key in dict.fromkeys((SOFTWARE_KEY, *keys))
            ).rstrip(),
        )


def _freeze(args: argparse.Namespace) -> None:
    from deepmd import (
        deploy,
    )

    with command_logging(
        args.log_level, args.log_path, args.checkpoint, args.training_script
    ):
        artifact = deploy.freeze(
            args.checkpoint,
            args.output,
            task=args.task,
            fparam_units=args.fparam_units,
            aparam_units=args.aparam_units,
            compression="required" if args.compress else "off",
            charge_spin=args.charge_spin,
            training_script=args.training_script,
            periodic=args.periodic,
        )
        log.info("Saved verified model to %s", artifact.path)
        log_citations(artifact.info.citations)


def add_commands(commands: argparse._SubParsersAction) -> None:
    """Bind deployment operations."""
    freeze = command(
        commands,
        "freeze",
        _freeze,
        "Freeze one task from a training checkpoint for inference.",
        example="dp freeze -c model.ckpt-2.pt -o model.pt2",
    )
    freeze.add_argument(
        "-c",
        "--checkpoint",
        metavar="PATH",
        default=".",
        help="Training checkpoint (.pt) or directory containing model.ckpt.pt. "
        "Defaults to the current directory.",
    )
    freeze.add_argument(
        "-o",
        "--output",
        default="frozen_model.pt2",
        help="Compiled program destination. Bare and numbered prefixes select .pt2.",
    )
    task_option(
        freeze,
        help="Task name or alias, required for multi-task checkpoints.",
    )
    for name in ("fparam", "aparam"):
        freeze.add_argument(
            f"--{name}-units",
            action="extend",
            nargs="+",
            metavar="UNIT",
            help=f"Declare one unit per {name} column in training order, "
            "without converting values. Omit for unspecified units.",
        )
    freeze.add_argument(
        "--compress",
        action="store_true",
        help="Replace supported functions with lookup tables.",
    )
    freeze.add_argument(
        "--charge-spin",
        nargs=2,
        type=int,
        metavar=("Q", "M"),
        help="Fix total charge and spin multiplicity for compression.",
    )
    freeze.add_argument(
        "--training-script",
        metavar="INPUT.json",
        help="Measure a missing compression distance using this task's training data.",
    )
    freeze.add_argument(
        "--periodic",
        choices=("source", "pme"),
        default="source",
        help="Preserve each reciprocal-space method or explicitly switch to PME.",
    )
