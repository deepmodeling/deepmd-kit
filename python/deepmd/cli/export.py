# SPDX-License-Identifier: LGPL-3.0-or-later
"""Deployment commands for checkpoints, model records and export archives."""

import argparse

from .arguments import (
    command,
    task_option,
)


def _freeze(args: argparse.Namespace) -> None:
    from deepmd.export.checkpoint import (
        export_checkpoint,
    )
    from deepmd.utils.bibliography import (
        log_citations,
    )

    keys = export_checkpoint(
        args.checkpoint_folder,
        args.output,
        head=args.head,
        lower_kind=args.lower_kind,
        with_comm=not args.no_comm_artifact,
        compress=args.compress,
    )
    log_citations(keys)


def _compress(args: argparse.Namespace) -> None:
    from deepmd.export.compress import (
        compress_file,
    )
    from deepmd.utils.bibliography import (
        log_citations,
    )

    keys = compress_file(
        args.input,
        args.output,
        stride=args.step,
        extrapolate=args.extrapolate,
        check_frequency=args.frequency,
        training_script=args.training_script,
        recompute_min_nbor_dist=args.recompute_min_nbor_dist,
    )
    if keys:
        log_citations(keys)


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
        "--checkpoint-folder",
        dest="checkpoint_folder",
        metavar="PATH",
        default=".",
        help="Training checkpoint (.pt) or directory containing model.ckpt.pt. "
        "Defaults to the current directory.",
    )
    freeze.add_argument(
        "-o",
        "--output",
        default="frozen_model",
        help="Write a compiled .pt2 package or an exported .pte program. "
        "Without a suffix, full neighborhoods use .pt2 and bounded neighborhoods "
        "use .pte. The prefix defaults to %(default)s.",
    )
    task_option(freeze, help="Task name or alias, required for multi-task checkpoints.")
    freeze.add_argument(
        "--lower-kind",
        default="auto",
        choices=("auto", "nlist", "graph"),
        help="Keep the model neighborhood with auto (default) or graph. "
        "Use nlist to request bounded neighbors where supported.",
    )
    freeze.add_argument(
        "--no-comm-artifact",
        "--single-rank",
        action="store_true",
        help="Omit the separate MPI program for single-rank inference.",
    )
    freeze.add_argument(
        "--compress",
        action="store_true",
        help="Tabulate supported model functions before export.",
    )
    compress = command(
        commands,
        "compress",
        _compress,
        "Tabulate supported functions in a frozen or portable model.",
        example="dp compress -i model.pt2 -o compressed.pt2",
    )
    compress.add_argument(
        "-i",
        "--input",
        default="frozen_model",
        help="Frozen archive (.pte or .pt2) or portable model (.dp, .yaml or .yml). "
        "For a checkpoint, run 'dp freeze --compress'. Defaults to %(default)s.",
    )
    compress.add_argument(
        "-o",
        "--output",
        default="frozen_model_compressed",
        help="Write an archive for frozen input or a portable model for portable "
        "input. The prefix defaults to %(default)s.",
    )
    compress.add_argument(
        "-s",
        "--step",
        default=0.01,
        type=float,
        help="Table spacing in the training range. Smaller values increase table "
        "size and can reduce interpolation error. Defaults to %(default)s.",
    )
    compress.add_argument(
        "-e",
        "--extrapolate",
        default=5,
        type=int,
        help="Scale the upper table bound by this factor. Defaults to %(default)s.",
    )
    compress.add_argument(
        "-f",
        "--frequency",
        default=-1,
        type=int,
        help="Steps between overflow checks. Negative values disable checks (default).",
    )
    compress.add_argument(
        "-t",
        "--training-script",
        help="Training input for computing a missing minimum neighbor distance.",
    )
    compress.add_argument(
        "--recompute-min-nbor-dist",
        action="store_true",
        help="Recompute the minimum distance for a frozen archive from the data "
        "in --training-script.",
    )
