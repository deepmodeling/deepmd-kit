# SPDX-License-Identifier: LGPL-3.0-or-later
"""Commands for training and editing checkpoints."""

import argparse

from .arguments import (
    command,
    data_options,
    task_option,
)


def _train(args: argparse.Namespace) -> None:
    from deepmd.pt_expt.entrypoints.main import (
        train,
    )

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
    from deepmd.pt_expt.entrypoints.main import (
        change_bias,
    )

    change_bias(
        args.INPUT,
        mode=args.mode,
        bias_value=args.bias_value,
        datafile=args.datafile,
        system=args.system,
        numb_batch=args.numb_batch,
        model_branch=args.model_branch,
        output=args.output,
    )


def _merge(args: argparse.Namespace) -> None:
    from deepmd.pt_expt.entrypoints.moe_merge import (
        moe_merge,
    )

    moe_merge(
        args.INPUT,
        args.output,
        elements=args.elements,
        charge_spin=args.charge_spin,
        head=args.head,
    )


def add_commands(commands: argparse._SubParsersAction) -> None:
    """Bind the training and checkpoint operations."""
    from deepmd.skills import (
        workflow_help,
    )

    train = command(
        commands,
        "train",
        _train,
        "Train a model.",
        example=workflow_help("deepmd-train"),
    )
    train.add_argument("INPUT", help="Training configuration in JSON or YAML.")
    source = train.add_mutually_exclusive_group()
    source.add_argument(
        "-i", "--init-model", help="Initialize model weights from a checkpoint."
    )
    source.add_argument("-r", "--restart", help="Resume from a training checkpoint.")
    source.add_argument(
        "-t", "--finetune", help="Fine-tune a checkpoint or frozen model."
    )
    train.add_argument(
        "--use-pretrain-script",
        action="store_true",
        help="Inherit the pretrained model configuration.",
    )
    train.add_argument(
        "-o", "--output", default="out.json", help="Write the resolved configuration."
    )
    train.add_argument(
        "--skip-neighbor-stat",
        action="store_true",
        help="Skip neighbor statistics. Set neighbor counts explicitly.",
    )
    train.add_argument(
        "-m",
        "--mpi-log",
        choices=("master", "collect", "workers"),
        help="Write MPI logs on the main rank, collectively, or per worker.",
    )
    task_option(train, dest="model_branch", default="")

    bias = command(
        commands, "change-bias", _change_bias, "Adjust the output bias of a checkpoint."
    )
    bias.add_argument("INPUT", help="Training checkpoint (.pt).")
    data_options(bias).add_argument(
        "-b",
        "--bias-value",
        type=float,
        nargs="+",
        help="Energy biases in type-map order.",
    )
    bias.add_argument(
        "-n",
        "--numb-batch",
        default=0,
        type=int,
        help="Frames per system. Use zero for all frames.",
    )
    bias.add_argument(
        "-m",
        "--mode",
        default="change",
        choices=("change", "set"),
        help="Fit the bias to prediction errors (change) or to the labels (set).",
    )
    bias.add_argument("-o", "--output", help="Output checkpoint.")
    task_option(bias, dest="model_branch")

    merge = command(
        commands, "moe-merge", _merge, "Merge model experts for one scenario."
    )
    merge.add_argument("INPUT", help="Training checkpoint of the expert model.")
    merge.add_argument(
        "--elements",
        nargs="+",
        help="Elements retaining individual weights. Use 'all' for all experts or omit to keep only shared weights.",
    )
    merge.add_argument(
        "--charge-spin", nargs=2, type=float, help="Frame charge and spin multiplicity."
    )
    merge.add_argument("-o", "--output", default="merged.pt", help="Merged checkpoint.")
    task_option(merge)
