# SPDX-License-Identifier: LGPL-3.0-or-later
"""Commands for training and editing checkpoints."""

import argparse
from itertools import (
    chain,
)

from deepmd.config.branches import (
    RANDOM_HEAD_DOC,
)
from deepmd.pretrained import (
    resolve_model_path,
)

from .arguments import (
    command,
    configure_logging,
    data_options,
    deferred_logging,
    task_option,
)


def _train(args: argparse.Namespace) -> None:
    from deepmd.train.progress.checkpoint import (
        FINETUNE_SUFFIXES,
    )
    from deepmd.train.workflow import (
        train,
    )

    source = args.init_model or args.restart or args.finetune
    if source is not None and args.log_path:
        suffixes = FINETUNE_SUFFIXES if args.finetune is not None else (".pt",)
        source = resolve_model_path(source, suffixes=suffixes)
    with deferred_logging(args, [args.INPUT, source, args.output]):
        train(
            args.INPUT,
            init_model=args.init_model,
            restart=args.restart,
            finetune=args.finetune,
            model_branch=args.model_branch,
            use_pretrain_script=args.use_pretrain_script,
            skip_neighbor_stat=args.skip_neighbor_stat,
            output=args.output,
        )


def _change_bias(args: argparse.Namespace) -> None:
    from deepmd.data.paths import (
        process_systems,
        read_system_list,
        system_files,
    )
    from deepmd.train.prepare.bias import (
        bias_output_path,
        change_bias,
    )

    source, output = args.INPUT, args.output
    systems = []
    if args.log_path:
        source = resolve_model_path(source, suffixes=(".pt",))
        output = bias_output_path(source, output)
        if args.bias_value is None:
            paths = read_system_list(args.datafile) if args.datafile else args.system
            systems = process_systems(paths, formats=("deepmd",))
    configure_logging(
        args, chain([source, output, args.datafile], system_files(systems))
    )
    change_bias(
        source,
        mode=args.mode,
        bias_value=args.bias_value,
        datafile=args.datafile,
        system=args.system,
        numb_batch=args.numb_batch,
        model_branch=args.model_branch,
        output=output,
    )


def _merge(args: argparse.Namespace) -> None:
    from deepmd.train.prepare.moe_merge import (
        moe_merge,
    )

    source = args.INPUT
    if args.log_path:
        source = resolve_model_path(source, suffixes=(".pt",))
    configure_logging(args, [source, args.output])
    moe_merge(
        source,
        args.output,
        elements=args.elements,
        charge_spin=args.charge_spin,
        head=args.head,
    )


def add_commands(commands: argparse._SubParsersAction) -> None:
    """Bind the training and checkpoint operations."""
    train = command(
        commands,
        "train",
        _train,
        "Train a model and save checkpoints, or resume a run.",
        example=(
            "dp train quickstart/dpa4c.json\n"
            "dp train quickstart/dpa4c.json --restart model.ckpt-1.pt\n"
            "For training and restart instructions, run 'dp skills read deepmd-train'."
        ),
    )
    train.add_argument(
        "INPUT",
        help="Training configuration in JSON or YAML. Run from the directory "
        "used for relative data paths.",
    )
    source = train.add_mutually_exclusive_group()
    source.add_argument(
        "-i",
        "--init-model",
        metavar="FILE",
        help="Start at step zero with weights from a matching .pt checkpoint.",
    )
    source.add_argument(
        "-r",
        "--restart",
        metavar="FILE",
        help="Restore the step and optimizer from a full .pt training checkpoint.",
    )
    source.add_argument(
        "-t",
        "--finetune",
        metavar="FILE",
        help="Transfer weights from a .pt checkpoint or a .pte or .pt2 archive "
        "with weights and a model definition.",
    )
    train.add_argument(
        "--use-pretrain-script",
        action="store_true",
        help="Inherit the model definition from --init-model or --finetune.",
    )
    train.add_argument(
        "-o",
        "--output",
        default="out.json",
        help="Write the resolved training input to this file. Defaults to %(default)s.",
    )
    train.add_argument(
        "--skip-neighbor-stat",
        action="store_true",
        help=(
            "Skip the neighbor survey. Supply explicit capacities for a fresh "
            "bounded model. Restart can reuse checkpoint values. DPA4 and "
            "DPA4C never require this survey."
        ),
    )
    train.add_argument(
        "-m",
        "--mpi-log",
        choices=("master", "collect", "workers"),
        help="Write MPI logs on the main rank, collectively, or per worker.",
    )
    task_option(
        train,
        dest="model_branch",
        default="",
        help="With --finetune, choose a source task by name or alias. "
        + RANDOM_HEAD_DOC,
    )

    bias = command(
        commands,
        "change-bias",
        _change_bias,
        "Fit the output bias to data or set per-type energy biases.",
        example="dp change-bias model.ckpt-2.pt -s datasets/water/tiny -o adjusted.pt",
    )
    bias.add_argument("INPUT", help="Training checkpoint (.pt).")
    data_options(
        bias,
        datafile_help="Search each listed path recursively, one path per line.",
    ).add_argument(
        "-b",
        "--bias-value",
        type=float,
        nargs="+",
        help="Set one energy bias in eV per element, in type-map order.",
    )
    bias.add_argument(
        "-n",
        "--numb-batch",
        default=0,
        type=int,
        help="Maximum frames per system. Zero selects all frames (default).",
    )
    bias.add_argument(
        "-m",
        "--mode",
        default="change",
        choices=("change", "set"),
        help="Fit to prediction errors (change, default) or directly to labels (set).",
    )
    bias.add_argument(
        "-o",
        "--output",
        help="Output checkpoint. By default, INPUT.pt becomes INPUT_updated.pt.",
    )
    task_option(
        bias,
        dest="model_branch",
        help="Task name or alias, required for a multi-task checkpoint.",
    )

    merge = command(
        commands,
        "moe-merge",
        _merge,
        "Merge experts for one set of elements, charge and spin.",
        example="dp moe-merge experts.pt --elements O H --charge-spin 0 1 -o merged.pt",
    )
    merge.add_argument("INPUT", help="Training checkpoint of the expert model.")
    merge.add_argument(
        "--elements",
        nargs="+",
        help="Keep individual weights for the listed elements. Use 'all' to keep "
        "every available element-specific contribution. Omit this option to use "
        "only shared weights if the model supports it.",
    )
    merge.add_argument(
        "--charge-spin",
        nargs=2,
        type=float,
        metavar=("CHARGE", "MULTIPLICITY"),
        help="Set the frame charge and spin multiplicity for descriptors that "
        "route experts by these values. Omit to use the model defaults.",
    )
    merge.add_argument(
        "-o",
        "--output",
        default="merged.pt",
        help="Merged checkpoint. Defaults to %(default)s.",
    )
    task_option(merge, help="Task name or alias, required for a multi-task checkpoint.")
