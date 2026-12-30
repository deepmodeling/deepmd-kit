# SPDX-License-Identifier: LGPL-3.0-or-later
"""Commands for testing predictions and inspecting representations."""

import argparse

from .arguments import (
    command,
    data_options,
    task_option,
)


def _test(args: argparse.Namespace) -> None:
    from deepmd.export.reader import (
        resolve_model_path,
    )

    from .test import (
        test,
    )

    test(
        model=resolve_model_path(args.model),
        system=args.system,
        datafile=args.datafile,
        train_json=args.train_json,
        valid_json=args.valid_json,
        numb_test=args.numb_test,
        rand_seed=args.rand_seed,
        shuffle_test=args.shuffle_test,
        detail_file=args.detail_file,
        atomic=args.atomic,
        head=args.head,
        symm_virial=args.symm_virial,
    )


def _deviation(args: argparse.Namespace) -> None:
    from deepmd.export.reader import (
        resolve_model_path,
    )
    from deepmd.infer.model_devi import (
        make_model_devi,
    )

    make_model_devi(
        models=[resolve_model_path(m) for m in args.models],
        system=args.system,
        output=args.output,
        frequency=args.frequency,
        real_error=args.real_error,
        atomic=args.atomic,
        relative=args.relative,
        relative_v=args.relative_v,
    )


def _descriptor(args: argparse.Namespace) -> None:
    from .eval_desc import (
        eval_desc,
    )

    eval_desc(**_feature_inputs(args))


def _embedding(args: argparse.Namespace) -> None:
    from .embedding import (
        embedding,
    )

    embedding(**_feature_inputs(args))


def _feature_inputs(args: argparse.Namespace) -> dict:
    from deepmd.export.reader import (
        resolve_model_path,
    )

    return {
        "model": resolve_model_path(args.model),
        "system": args.system,
        "datafile": args.datafile,
        "head": args.head,
        "output": args.output,
        "dtype": args.dtype,
    }


def _neighbors(args: argparse.Namespace) -> None:
    from .neighbor_stat import (
        neighbor_stat,
    )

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
        "Evaluate a model against labeled systems.",
        example="dp test -m model.pt -s data -n 30",
    )
    test.add_argument(
        "-m",
        "--model",
        default="frozen_model",
        help="Model file or frozen model prefix.",
    )
    data = data_options(test)
    data.add_argument(
        "--train-data",
        dest="train_json",
        help="Evaluate training systems from this configuration.",
    )
    data.add_argument(
        "--valid-data",
        dest="valid_json",
        help="Evaluate validation systems from this configuration.",
    )
    test.add_argument(
        "--symm-virial",
        action="store_true",
        help="Compare symmetric virials and stresses.",
    )
    test.add_argument(
        "-n",
        "--numb-test",
        default=0,
        type=int,
        help="Frames per system. Zero selects all frames.",
    )
    test.add_argument("-r", "--rand-seed", type=int, help="Seed for frame sampling.")
    test.add_argument(
        "--shuffle-test", action="store_true", help="Shuffle frames before selection."
    )
    test.add_argument(
        "-d",
        "--detail-file",
        help="Prefix for files containing references and predictions.",
    )
    test.add_argument(
        "-a", "--atomic", action="store_true", help="Evaluate per-atom labels."
    )
    task_option(test)

    for name, action, summary, model, output, dtype in (
        (
            "eval-desc",
            _descriptor,
            "Save descriptors as NumPy arrays.",
            "frozen_model",
            "desc",
            "native",
        ),
        (
            "embed",
            _embedding,
            "Save descriptors and atomic and structural features to HDF5.",
            "model.ckpt.pt",
            "embedding.hdf5",
            "fp32",
        ),
    ):
        features = command(commands, name, action, summary)
        features.add_argument(
            "-m",
            "--model",
            default=model,
            help="Training checkpoint (.pt) or .pte/.pt2 archive with weights.",
        )
        data_options(features)
        features.add_argument("-o", "--output", default=output, help="Output path.")
        features.add_argument(
            "--dtype",
            choices=("fp32", "fp64", "native"),
            default=dtype,
            help="Output precision. Native preserves the model precision.",
        )
        task_option(features)

    devi = command(
        commands,
        "model-devi",
        _deviation,
        "Compute model deviation along a trajectory.",
    )
    devi.add_argument(
        "-m",
        "--models",
        default=["graph.000", "graph.001", "graph.002", "graph.003"],
        nargs="+",
        help="Model files or prefixes.",
    )
    devi.add_argument("-s", "--system", default=".", help="System directory.")
    devi.add_argument("-o", "--output", default="model_devi.out", help="Output file.")
    devi.add_argument(
        "-f",
        "--frequency",
        type=int,
        default=1,
        help="Simulation steps between frames.",
    )
    devi.add_argument(
        "--real_error",
        action="store_true",
        help="Compute root mean square errors against labels.",
    )
    devi.add_argument(
        "--atomic", action="store_true", help="Include force deviation for each atom."
    )
    devi.add_argument(
        "--relative", type=float, help="Level for relative force deviation."
    )
    devi.add_argument(
        "--relative_v", type=float, help="Level for relative virial deviation."
    )

    stat = command(
        commands,
        "neighbor-stat",
        _neighbors,
        "Compute minimum distances and maximum neighbor counts.",
    )
    stat.add_argument("-s", "--system", default=".", help="System directory.")
    stat.add_argument(
        "-r", "--rcut", type=float, required=True, help="Cutoff radius in angstrom."
    )
    stat.add_argument(
        "-t", "--type-map", nargs="+", help="Element names in model order."
    )
    stat.add_argument(
        "--mixed-type",
        "--one-type",
        action="store_true",
        help="Count all elements together.",
    )
