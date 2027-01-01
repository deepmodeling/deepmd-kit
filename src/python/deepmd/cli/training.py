# SPDX-License-Identifier: LGPL-3.0-or-later
"""Commands for training and editing checkpoints."""

import argparse

from deepmd.loggers import (
    command_logging,
)
from deepmd.options import (
    RANDOM_HEAD_DOC,
)

from .arguments import (
    command,
    data_options,
    task_option,
)


def _train(args: argparse.Namespace) -> None:
    from deepmd.train import (
        run,
    )

    with command_logging(args.log_level, args.log_path):
        run(
            args.INPUT,
            init_model=args.init_model,
            restart=args.restart,
            finetune=args.finetune,
            source_task=args.source_task,
            use_pretrain_script=args.use_pretrain_script,
            skip_neighbor_stat=args.skip_neighbor_stat,
            output=args.output,
        )


def _change_bias(args: argparse.Namespace) -> None:
    from deepmd.train.prepare.bias import (
        change_bias,
    )

    with command_logging(args.log_level, args.log_path, args.datafile):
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
    from deepmd.train.prepare.moe_merge import (
        moe_merge,
    )

    with command_logging(args.log_level, args.log_path):
        moe_merge(
            args.INPUT,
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
            "To continue an interrupted run from the latest full checkpoint, use\n"
            "dp train quickstart/dpa4c.json --restart model.ckpt.pt -o resumed.json\n"
            "For training and restart instructions, run 'dp skills read deepmd-train'."
        ),
    )
    train.add_argument(
        "INPUT",
        help="Training configuration in JSON. Run from the directory "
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
        help="Transfer weights from a .pt checkpoint to the target tasks.",
    )
    train.add_argument(
        "--use-pretrain-script",
        action="store_true",
        help=(
            "With --init-model, inherit the model definition and shared references. "
            "With --finetune, supply the target type map or preset in INPUT. "
            "Inherit the descriptor and any retained readout with its long-range term."
        ),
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
            "Skip the neighbor survey. Bounded components need explicit or "
            "inherited capacities. Restart can reuse saved capacities. "
            "DPA4 and DPA4C descriptors use the full neighborhood."
        ),
    )
    task_option(
        train,
        dest="source_task",
        help=(
            "With --finetune and a single target, choose a source name or alias. "
            "This overrides model.finetune_head. For model_dict targets, "
            "set finetune_head in each entry instead. " + RANDOM_HEAD_DOC
        ),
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
        help="Set final energy biases in eV in type-map order. These values "
        "replace the stored biases even in change mode.",
    )
    bias.add_argument(
        "-n",
        "--numb-batch",
        default=0,
        type=int,
        help="Maximum frames per NPY system or LMDB statistics group. "
        "Zero selects all frames (default).",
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
