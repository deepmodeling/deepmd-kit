# SPDX-License-Identifier: LGPL-3.0-or-later
"""Commands for assessing data, predictions and learned representations."""

from __future__ import (
    annotations,
)

import logging
from contextlib import (
    ExitStack,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

from .arguments import (
    command,
    data_options,
    deferred_logging,
    system_option,
    task_option,
)

if TYPE_CHECKING:
    import argparse

    from deepmd.config.branches import (
        CheckpointHead,
    )
    from deepmd.data.paths import (
        DatasetFormat,
    )

log = logging.getLogger(__name__)


def _systems(
    system: str,
    datafile: str | None = None,
    *,
    formats: tuple[DatasetFormat, ...] = ("deepmd",),
) -> list[str]:
    """Preserve listed system order or discover systems in supported formats."""
    from deepmd.data.paths import (
        expand_sys_str,
        is_lmdb,
        read_system_list,
    )

    if datafile is not None:
        systems = read_system_list(datafile)
        for path in systems:
            if "lmdb" not in formats and is_lmdb(path):
                raise ValueError(
                    f"Expected a NumPy or HDF5 system in {datafile!r}, got LMDB {path!r}."
                )
        return systems
    systems = expand_sys_str(system, formats=formats)
    if not systems:
        raise RuntimeError(f"No supported systems found under {system!r}.")
    return systems


def _configured_systems(
    source: str,
    kind: str,
    head: str | None,
    data_task: str | None,
) -> tuple[list[str], CheckpointHead]:
    """Resolve relative paths from the working directory used for training."""
    from deepmd.config.branches import (
        resolve_task,
    )
    from deepmd.config.compat import (
        data_sections,
    )
    from deepmd.config.input import (
        j_loader,
    )
    from deepmd.config.model import (
        resolve_task_options,
    )
    from deepmd.config.multi_task import (
        cascade_top_level_defaults,
    )
    from deepmd.data.sources import (
        DataSelection,
    )

    config = data_sections(j_loader(source))
    training = config.get("training", {})
    model_head: CheckpointHead = head
    selected = None
    if "data_dict" in training:
        cascade_top_level_defaults(config["model"])
        for branch in config["model"]["model_dict"].values():
            resolve_task_options(branch)
        requested = data_task if data_task is not None else head
        selected = resolve_task(config["model"]["model_dict"], requested)
        training = training["data_dict"].get(selected.name, {})
        if data_task is None:
            model_head = selected
    elif data_task is not None:
        raise ValueError("--data-task requires a multi-task data configuration.")
    key = f"{kind}_data"
    params = training.get(key)
    if params is None:
        task = f" for task {selected.name!r}" if selected is not None else ""
        raise RuntimeError(f"No {key} configuration{task} in {source!r}.")
    return DataSelection(params).systems, model_head


def _test(args: argparse.Namespace) -> None:
    from deepmd import (
        sampling_rng,
    )
    from deepmd.data.paths import (
        system_files,
    )
    from deepmd.evaluation.compare import (
        evaluate_dataset,
    )
    from deepmd.evaluation.dataset import (
        DetailFiles,
    )
    from deepmd.files import (
        check_output_paths,
    )

    model_head: CheckpointHead = args.head
    if args.train_json is not None or args.valid_json is not None:
        training = args.train_json is not None
        systems, model_head = _configured_systems(
            args.train_json if training else args.valid_json,
            "training" if training else "validation",
            args.head,
            args.data_task,
        )
    elif args.data_task is not None:
        raise ValueError("--data-task requires --train-data or --valid-data.")
    else:
        systems = _systems(args.system, args.datafile, formats=("deepmd", "lmdb"))
    config = args.train_json or args.valid_json
    manifests = [Path(path) for path in (config, args.datafile) if path is not None]
    with deferred_logging(args, manifests) as logs:
        if logs:
            check_output_paths(logs, system_files(systems, outputs=logs))
        if config is not None:
            log.info(
                "Reading system paths from %s without training batch-size filters.",
                config,
            )
        if args.rand_seed is not None:
            sampling_rng.seed(args.rand_seed % (2**32))
        details = (
            DetailFiles(Path(args.detail_file), tuple(manifests))
            if args.detail_file is not None
            else None
        )
        evaluate_dataset(
            args.model,
            systems,
            head=model_head,
            atomic=args.atomic,
            symm_virial=args.symm_virial,
            shuffle_test=args.shuffle_test,
            numb_test=args.numb_test,
            detail_file=details,
        )


def _deviation(args: argparse.Namespace) -> None:
    from deepmd.evaluation.model_devi import (
        make_model_devi,
    )
    from deepmd.infer import (
        DeepPot,
    )

    systems = _systems(args.system)
    with deferred_logging(args, ()), ExitStack() as stack:
        models = [stack.enter_context(DeepPot(path)) for path in args.models]
        make_model_devi(
            models=models,
            systems=systems,
            output=args.output,
            frequency=args.frequency,
            real_error=args.real_error,
            atomic=args.atomic,
            relative=args.relative,
            relative_v=args.relative_v,
        )


def _features(args: argparse.Namespace) -> None:
    from deepmd.evaluation.features import (
        write_descriptors,
        write_embeddings,
    )
    from deepmd.infer import (
        DeepEval,
    )

    systems = _systems(args.system, args.datafile)
    write = write_descriptors if args.command == "eval-desc" else write_embeddings
    with (
        deferred_logging(args, [args.datafile]),
        DeepEval(args.model, head=args.head) as model,
    ):
        write(
            model,
            systems=systems,
            output=args.output,
            dtype=args.dtype,
            datafile=args.datafile,
        )


def _neighbors(args: argparse.Namespace) -> None:
    from .neighbor_stat import (
        neighbor_stat,
    )

    with deferred_logging(args, ()):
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
        "Compare predictions with available labels across systems.",
        example="dp test -m model.ckpt-2.pt -s datasets/water/tiny -n 1",
    )
    test.add_argument(
        "-m",
        "--model",
        default="frozen_model",
        help="Checkpoint (.pt), frozen archive (.pte or .pt2), portable model "
        "(.dp, .yaml or .yml) or unambiguous model prefix. Defaults to %(default)s. "
        "Portable models use NumPy. Testing force labels or periodic virial "
        "labels requires a PyTorch model with the corresponding outputs.",
    )
    data = data_options(test)
    data.add_argument(
        "--train-data",
        dest="train_json",
        metavar="INPUT",
        help="Read training system paths from a JSON or YAML input, relative to "
        "the working directory. Training batch-size filters do not apply.",
    )
    data.add_argument(
        "--valid-data",
        dest="valid_json",
        metavar="INPUT",
        help="Read validation system paths from a JSON or YAML input, relative to "
        "the working directory. Training batch-size filters do not apply.",
    )
    task_option(test)
    test.add_argument(
        "--data-task",
        metavar="NAME",
        help="Select a separate data task for --train-data or --valid-data. "
        "By default, --task selects both the model and the data.",
    )
    test.add_argument(
        "-n",
        "--numb-test",
        default=0,
        type=int,
        help="Zero selects all frames (default). A positive limit applies per "
        "system or, in LMDB, per group of frames with the same number of "
        "atom slots, including padding.",
    )
    test.add_argument(
        "--shuffle-test", action="store_true", help="Shuffle frames before selection."
    )
    test.add_argument("-r", "--rand-seed", type=int, help="Seed for frame sampling.")
    test.add_argument(
        "-d",
        "--detail-file",
        help="Write references and predictions. Use a prefix without an extension. "
        "Both run.A and run.B produce run.e.out for energy.",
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

    for name, summary, model, output, dtype in (
        (
            "eval-desc",
            "Save per-atom descriptors in one NumPy file per system.",
            "frozen_model",
            "desc",
            "native",
        ),
        (
            "embed",
            "Save descriptors, atomic features, frame sums and atom types to HDF5.",
            "model.ckpt.pt",
            "embedding.hdf5",
            "fp32",
        ),
    ):
        features = command(
            commands,
            name,
            _features,
            summary,
            example=f"dp {name} -m model.ckpt-2.pt -s datasets/water/tiny -o {output}",
        )
        features.add_argument(
            "-m",
            "--model",
            default=model,
            help="Checkpoint (.pt) or archive (.pte or .pt2) with model weights. "
            "Defaults to %(default)s.",
        )
        data_options(features)
        target = "Directory for .npy files" if name == "eval-desc" else "HDF5 file"
        features.add_argument(
            "-o", "--output", default=output, help=f"{target}. Defaults to %(default)s."
        )
        features.add_argument(
            "--dtype",
            choices=("fp32", "fp64", "native"),
            default=dtype,
            help="Output precision. Native preserves model precision. "
            "Defaults to %(default)s.",
        )
        task_option(features)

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
        help="Model files or prefixes with the same type map. Defaults to %(default)s.",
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
        help="Divide virial deviations by the per-atom virial norm plus this "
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
