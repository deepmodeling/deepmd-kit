# SPDX-License-Identifier: LGPL-3.0-or-later
"""Deployment commands for checkpoints, model records and export archives."""

import argparse
from pathlib import (
    Path,
)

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


def _archive_path(path: str) -> str:
    suffix = Path(path).suffix
    if not suffix:
        return f"{path}.pte"
    if suffix in (".pte", ".pt2"):
        return path
    raise ValueError(
        f"dp compress requires .pte or .pt2 files, got {path!r}. "
        "To compress a training checkpoint, use dp freeze --compress -c MODEL.pt."
    )


def _compress(args: argparse.Namespace) -> None:
    from deepmd.export.reader import (
        is_portable_model,
        resolve_model_path,
    )

    source = resolve_model_path(args.input)
    options = {
        "stride": args.step,
        "extrapolate": args.extrapolate,
        "check_frequency": args.frequency,
        "training_script": args.training_script,
    }
    if is_portable_model(source):
        from deepmd.dpmodel.compression.portable import (
            compress_file,
        )

        output = args.output if Path(args.output).suffix else args.output + ".dp"
        if not is_portable_model(output):
            raise ValueError(
                "Choose .dp, .yaml or .yml for a compressed portable model."
            )
        if args.recompute_min_nbor_dist:
            raise ValueError(
                "--recompute-min-nbor-dist requires a .pte or .pt2 archive."
            )
        compress_file(source, output, **options)
    else:
        from deepmd.export.compress import (
            compress_file,
        )
        from deepmd.utils.bibliography import (
            log_citations,
        )

        keys = compress_file(
            input_file=_archive_path(source),
            output=_archive_path(args.output),
            recompute_min_nbor_dist=args.recompute_min_nbor_dist,
            **options,
        )
        log_citations(keys)


def add_commands(commands: argparse._SubParsersAction) -> None:
    """Bind deployment operations."""
    freeze = command(
        commands,
        "freeze",
        _freeze,
        "Export a training checkpoint.",
        example="dp freeze -c model.ckpt.pt -o model.pt2",
    )
    freeze.add_argument(
        "-c",
        "--checkpoint-folder",
        "--checkpoint",
        default=".",
        help="Checkpoint file or directory containing model.ckpt.pt.",
    )
    freeze.add_argument(
        "-o",
        "--output",
        default="frozen_model",
        help="Output path. Without a suffix, full neighborhoods use .pt2 and bounded neighborhoods use .pte.",
    )
    task_option(freeze)
    freeze.add_argument(
        "--lower-kind",
        default="auto",
        choices=("auto", "nlist", "graph"),
        help="Choose the graph layout. 'nlist' requests bounded neighbors where supported.",
    )
    freeze.add_argument(
        "--no-comm-artifact",
        "--single-rank",
        action="store_true",
        help="Omit the separate MPI program for single-rank inference.",
    )
    freeze.add_argument(
        "--compress", action="store_true", help="Compress the model before export."
    )
    compress = command(
        commands,
        "compress",
        _compress,
        "Tabulate a frozen or portable model.",
        example="dp compress -i model.pt2 -o compressed.pt2",
    )
    compress.add_argument(
        "-i",
        "--input",
        default="frozen_model",
        help="Single-head archive (.pte or .pt2) or portable model (.dp, .yaml or .yml). Select checkpoint heads with dp freeze --compress --task NAME.",
    )
    compress.add_argument(
        "-o",
        "--output",
        default="frozen_model_compressed",
        help="Compressed model path.",
    )
    compress.add_argument(
        "-s",
        "--step",
        default=0.01,
        type=float,
        help="Table spacing over the training range. Smaller values improve accuracy and increase size.",
    )
    compress.add_argument(
        "-e",
        "--extrapolate",
        default=5,
        type=int,
        help="Extrapolation factor for the upper table bound.",
    )
    compress.add_argument(
        "-f",
        "--frequency",
        default=-1,
        type=int,
        help="Step interval for overflow checks. A negative value disables checks.",
    )
    compress.add_argument(
        "-t",
        "--training-script",
        help="Training configuration for computing the minimum neighbor distance.",
    )
    compress.add_argument(
        "--recompute-min-nbor-dist",
        action="store_true",
        help="Recompute the minimum distance from training data for .pte or .pt2. Requires --training-script.",
    )
