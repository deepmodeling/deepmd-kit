# SPDX-License-Identifier: LGPL-3.0-or-later
"""Commands for assessing data, predictions and learned representations."""

from __future__ import (
    annotations,
)

from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

from deepmd.cli.log_setup import (
    command_logging,
)

from .arguments import (
    command,
    data_options,
    system_option,
    task_option,
)

if TYPE_CHECKING:
    import argparse


def _sources(args: argparse.Namespace) -> Path | list[str]:
    if args.datafile is None:
        return [args.system]
    manifest = Path(args.datafile)
    if not manifest.is_file():
        raise FileNotFoundError(f"Expected a system list at {manifest}.")
    return manifest


def _test(args: argparse.Namespace) -> None:
    from deepmd.infer import (
        DatasetSplit,
        evaluate_dataset,
    )

    if args.train_json is not None:
        sources = DatasetSplit(args.train_json, "training")
    elif args.valid_json is not None:
        sources = DatasetSplit(args.valid_json, "validation")
    else:
        sources = _sources(args)
    with command_logging(
        args.log_level, args.log_path, args.train_json, args.valid_json, args.datafile
    ):
        evaluate_dataset(
            args.model,
            sources,
            task=args.task,
            data_task=args.data_task,
            atomic=args.atomic,
            symm_virial=args.symm_virial,
            detail_file=args.detail_file,
        )


def _deviation(args: argparse.Namespace) -> None:
    from deepmd.infer import (
        write_model_deviation,
    )

    with command_logging(args.log_level, args.log_path):
        write_model_deviation(
            models=args.models,
            systems=[args.system],
            output=args.output,
            frequency=args.frequency,
            real_error=args.real_error,
            atomic=args.atomic,
            relative=args.relative,
            relative_v=args.relative_v,
        )


def _embed(args: argparse.Namespace) -> None:
    from deepmd.infer import (
        write_embeddings,
    )

    with command_logging(args.log_level, args.log_path, args.datafile):
        write_embeddings(
            args.model,
            _sources(args),
            args.output,
            task=args.task,
            dtype=args.dtype,
        )


def _neighbors(args: argparse.Namespace) -> None:
    from deepmd.infer.analysis.neighbors import (
        neighbor_stat,
    )

    with command_logging(args.log_level, args.log_path):
        neighbor_stat(
            system=args.system,
            rcut=args.rcut,
            type_map=args.type_map,
            mixed_type=args.mixed_type,
        )


def add_commands(commands: argparse._SubParsersAction) -> None:
    """Bind model evaluation, feature extraction and neighbor statistics."""
    test = command(
        commands,
        "test",
        _test,
        "Predict every frame in source order and compare available labels.",
        example="dp test -m model.ckpt-2.pt -s datasets/water/tiny",
    )
    test.add_argument(
        "-m",
        "--model",
        default="frozen_model",
        help="Checkpoint (.pt), deployment program (.pt2) or unambiguous model "
        "prefix. Defaults to %(default)s.",
    )
    data = data_options(test)
    data.add_argument(
        "--train-data",
        dest="train_json",
        metavar="INPUT",
        help="Read training system paths from a JSON input, relative to "
        "the launch directory. Training filters and copy counts do not apply.",
    )
    data.add_argument(
        "--valid-data",
        dest="valid_json",
        metavar="INPUT",
        help="Read validation system paths from a JSON input, relative to "
        "the launch directory. Training filters and copy counts do not apply.",
    )
    task_option(test)
    test.add_argument(
        "--data-task",
        metavar="NAME",
        help="Select a separate data task for --train-data or --valid-data. "
        "By default, --task selects both the model and the data.",
    )
    test.add_argument(
        "-d",
        "--detail-file",
        help="Append quantity suffixes to this prefix for references and "
        "predictions. For example, run.A produces run.A.e.out for energy.",
    )
    test.add_argument(
        "-a",
        "--atomic",
        action="store_true",
        help="Compare per-atom labels. Energy models require atom_ener.",
    )
    test.add_argument(
        "--symm-virial",
        action="store_true",
        help="Compare the symmetric parts of virial and stress tensors.",
    )

    embed = command(
        commands,
        "embed",
        _embed,
        "Save descriptors, atomic features, frame sums and atom types to HDF5.",
        example="dp embed -m model.ckpt-2.pt -s datasets/water/tiny -o embedding.hdf5",
    )
    embed.add_argument(
        "-m",
        "--model",
        default="model.ckpt.pt",
        help="Source checkpoint (.pt) or prefix. Defaults to %(default)s.",
    )
    data_options(embed)
    embed.add_argument(
        "-o",
        "--output",
        default="embedding.hdf5",
        help="HDF5 file. Defaults to %(default)s.",
    )
    embed.add_argument(
        "--dtype",
        choices=("fp32", "fp64", "native"),
        default="fp32",
        help="Output precision. Native preserves model precision. Defaults to %(default)s.",
    )
    task_option(embed)

    devi = command(
        commands,
        "model-devi",
        _deviation,
        "Measure disagreement among energy models on a trajectory.",
        example="dp model-devi -m model.ckpt-1.pt model.ckpt-2.pt "
        "-s datasets/water/tiny",
    )
    devi.add_argument(
        "-m",
        "--models",
        default=["graph.000", "graph.001", "graph.002", "graph.003"],
        nargs="+",
        help="Compatible potential files or prefixes. Defaults to %(default)s.",
    )
    system_option(devi)
    devi.add_argument(
        "-o",
        "--output",
        default="model_devi.out",
        help="Append one row per frame to this file. Defaults to %(default)s.",
    )
    devi.add_argument(
        "-f",
        "--frequency",
        type=int,
        default=1,
        help="Positive number of simulation steps between saved frames. Defaults to %(default)s.",
    )
    devi.add_argument(
        "--real_error",
        action="store_true",
        help="Report RMS errors against labels. Missing labels give NaN.",
    )
    devi.add_argument(
        "--atomic", action="store_true", help="Include force deviation for each atom."
    )
    devi.add_argument(
        "--relative",
        type=float,
        help="Divide force deviations by the force norm plus this finite positive level in eV/Å.",
    )
    devi.add_argument(
        "--relative_v",
        type=float,
        help="Divide the RMS Frobenius deviation by the per-atom virial norm plus this "
        "finite positive level in eV per atom.",
    )

    stat = command(
        commands,
        "neighbor-stat",
        _neighbors,
        "Report the minimum pair distance and maximum neighbor counts.",
        example="dp neighbor-stat -s datasets/water/tiny -r 6 -t O H",
    )
    system_option(stat)
    stat.add_argument(
        "-r",
        "--rcut",
        type=float,
        required=True,
        help="Positive finite cutoff in Å. Reported minimum distances are capped at 10 Å.",
    )
    stat.add_argument(
        "-t", "--type-map", nargs="+", help="Element names in counting order."
    )
    stat.add_argument(
        "--mixed-type",
        "--one-type",
        action="store_true",
        help="Count all elements together.",
    )
