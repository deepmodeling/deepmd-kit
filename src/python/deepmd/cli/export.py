# SPDX-License-Identifier: LGPL-3.0-or-later
"""Deployment commands for checkpoints, model records and export archives."""

import argparse

from .arguments import (
    command,
    deferred_logging,
    task_option,
)


def _freeze(args: argparse.Namespace) -> None:
    from deepmd.citation import (
        log_citations,
    )
    from deepmd.export.checkpoint import (
        export_checkpoint,
    )

    with deferred_logging(args, [args.checkpoint_folder]):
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
    from deepmd.citation import (
        log_citations,
    )
    from deepmd.export.compress import (
        compress_file,
    )

    with deferred_logging(args, [args.input, args.training_script]):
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
        help="Write a compiled package (default %(default)s.pt2). "
        "Bare and numbered prefixes select .pt2. "
        "Use an explicit .pte suffix for a Python-only PyTorch export.",
    )
    task_option(freeze, help="Task name or alias, required for multi-task checkpoints.")
    freeze.add_argument(
        "--lower-kind",
        default="auto",
        choices=("auto", "nlist", "graph"),
        help="Keep auto (default) to preserve the model's neighborhood. "
        "Compressed multi-block DPA4C on NVIDIA GPUs requires auto and .pt2. "
        "Choose graph for the standard layout with the same neighbors. "
        "Where supported, nlist limits neighbor counts and can change predictions.",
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
        help="Without a suffix, keep the input archive format (.pt2 or .pte) "
        "or write .dp for a portable model. The prefix defaults to %(default)s.",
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
        help="Scale the upper SE table bound by this factor. Defaults to %(default)s. "
        "DPA4C tables extend to the radial cutoff.",
    )
    compress.add_argument(
        "-f",
        "--frequency",
        default=-1,
        type=int,
        help="Record this value in SE table metadata (default %(default)s). "
        "SE extrapolates along the endpoint tangent without periodic range "
        "checks. DPA4C uses a bounded radial domain and ignores this option.",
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
