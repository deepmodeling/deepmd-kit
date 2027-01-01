# SPDX-License-Identifier: LGPL-3.0-or-later
"""Adapt pretrained descriptors, evaluate predictors and prepare molecular data."""

from __future__ import (
    annotations,
)

import argparse
import json
import logging
import sys
from contextlib import (
    ExitStack,
)
from itertools import (
    chain,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

from deepmd.cli.arguments import (
    add_log_arguments,
    get_ll,
)
from deepmd.files import (
    check_output_paths,
)
from dpa_adapt import (
    __version__,
)
from dpa_adapt._validation import (
    POOLING_METHODS,
    REGRESSORS,
    STRATEGIES,
    label_key,
    resolve_pretrained,
)
from dpa_adapt.data.errors import (
    DPADataError,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )

    import numpy as np

    from dpa_adapt.regression import (
        DPARegressor,
    )

_LOG = logging.getLogger("dpa_adapt")


def _command_handlers(level: int, log_path: str | None) -> list[logging.Handler]:
    """Set up logging to console and optionally a file."""
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(formatter)
    handlers: list[logging.Handler] = [console]
    if log_path:
        path = Path(log_path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        handlers.append(file_handler)
    return handlers


def _prepare_command(args: argparse.Namespace, resources: ExitStack) -> None:
    """Resolve inputs once and protect them before opening any command output."""
    sources = []
    if hasattr(args, "model"):
        from dpa_adapt.regression import (
            FittedRegressor,
        )

        args.bundle = FittedRegressor.load(args.model, pretrained=args.pretrained)
        resources.callback(args.bundle.close)
        sources.extend([args.model, args.bundle.extractor.pretrained])

    outputs = [args.log_path] if args.log_path else []
    if args.command in ("predict", "extract-descriptors"):
        if not args.output.endswith(".npy"):
            args.output += ".npy"
        outputs.append(args.output)
    elif args.command == "fit" and args.strategy == "frozen_sklearn":
        outputs.append(args.output)
    if args.command == "data" and args.data_command == "convert":
        from dpa_adapt.data.conversion import (
            Conversion,
        )

        args.conversion = Conversion(
            args.input,
            args.output,
            args.fmt,
            args.mol_dir,
            args.mol_template,
            args.smiles_col,
        )
        if args.log_path:
            args.conversion.check_log(args.log_path)
        return
    if args.command == "data" and args.data_command == "attach-labels":
        import numpy as np

        from dpa_adapt.data.labels import (
            label_targets,
        )

        args.targets = label_targets(
            Path(args.data), args.head, np.load(args.values), overwrite=args.overwrite
        )
        check_output_paths(args.targets, [args.values])
    if args.command == "fit":
        for key in ("train_data", "valid_data", "aux_data"):
            setattr(args, key, _maybe_split_list(getattr(args, key)))
    if args.command == "cv" and args.manifest:
        sources.append(args.manifest)
    if not outputs:
        return

    from deepmd.data.paths import (
        system_files,
    )
    from dpa_adapt.data.labels import (
        METADATA,
    )
    from dpa_adapt.data.loader import (
        resolve_system_paths,
        training_selection,
    )

    if getattr(args, "pretrained", None):
        if args.command == "fit" and args.strategy != "frozen_sklearn":
            from dpa_adapt.training import (
                check_training_log,
            )

            check_training_log(
                args.log_path, args.output_dir, joint=args.strategy == "mft"
            )
        args.pretrained = Path(resolve_pretrained(args.pretrained))
        sources.append(args.pretrained)
    if args.command == "data" and args.data_command == "attach-labels":
        sources.extend([args.values, *args.targets])
        roots = {path.parent.parent for path in args.targets if path.suffix == ".npy"}
        systems = [args.data, *map(str, roots)]
        sources.extend(root / METADATA for root in roots)
    else:
        systems = []
        keys = (
            ("train_data", "valid_data", "aux_data")
            if args.command == "fit"
            else ("data",)
        )
        for key in keys:
            patterns = getattr(args, key)
            if patterns is None:
                continue
            if args.command == "fit" and args.strategy != "frozen_sklearn":
                selection = training_selection(patterns, key)
                setattr(args, key, selection)
                systems.extend(selection.systems)
            else:
                paths = resolve_system_paths(patterns, key)
                if args.command != "data":
                    from deepmd.data import (
                        open_dataset,
                    )

                    sources.extend(paths)
                    with open_dataset(
                        paths[0] if len(paths) == 1 else paths, base=Path.cwd()
                    ) as dataset:
                        paths = list(dataset.paths)
                setattr(args, key, paths)
                systems.extend(map(str, paths))
                sources.extend(path / METADATA for path in paths if path.is_dir())
    check_output_paths(outputs, chain(sources, system_files(systems, outputs=outputs)))


def _maybe_split_list(val: str | Sequence[str] | None) -> list[str] | None:
    """Normalize comma-separated strings or string sequences to a flat list."""
    if val is None:
        return None
    if isinstance(val, str):
        values = [val]
    else:
        values = val
    return [
        item
        for value in values
        for item in (part.strip() for part in value.split(","))
        if item
    ]


def _parse_batch_size(val: str) -> str | int:
    """Parse DeePMD batch-size specs, preserving strings like ``auto:512``."""
    text = val.strip()
    if not text:
        raise argparse.ArgumentTypeError("batch size must not be empty")
    try:
        return int(text)
    except ValueError:
        return text


def _parse_cv(value: str) -> int | str:
    if value == "holdout":
        return value
    message = "Use holdout or an integer of at least 2 for --cv."
    try:
        folds = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(message) from exc
    if folds < 2:
        raise argparse.ArgumentTypeError(message)
    return folds


def _regressor(args: argparse.Namespace) -> DPARegressor:
    from dpa_adapt import (
        DPARegressor,
    )

    return DPARegressor(
        pretrained=args.pretrained,
        model_branch=args.model_branch,
        predictor=args.predictor,
        pooling=args.pooling,
        seed=args.seed,
        type_map=_maybe_split_list(args.type_map),
        fparam_dim=args.fparam_dim,
        n_committee=args.n_committee,
    )


def _cmd_fit(args: argparse.Namespace) -> int:
    keys = _maybe_split_list(args.target_key)
    if not keys:
        raise DPADataError("Specify a nonempty --target-key.")
    if (args.strategy == "mft") != (args.aux_data is not None):
        raise DPADataError("--aux-data is required only for --strategy mft.")
    if args.strategy == "frozen_sklearn":
        targets = keys[0] if len(keys) == 1 else keys
        with _regressor(args).fit(args.train_data, target_key=targets) as model:
            model.save(args.output)
        return 0
    if len(keys) > 1:
        raise DPADataError("Specify one neural target and its width with --task-dim.")

    settings = {
        "pretrained": args.pretrained,
        "seed": args.seed,
        "property_name": keys[0],
        "task_dim": args.task_dim,
        "intensive": args.intensive,
        "learning_rate": args.learning_rate,
        "stop_lr": args.stop_lr,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "output_dir": args.output_dir,
        "save_freq": args.save_freq,
        "disp_freq": args.disp_freq,
        "type_map": _maybe_split_list(args.type_map),
        "fparam_dim": args.fparam_dim,
    }
    if args.strategy == "mft":
        from dpa_adapt import (
            MFTFineTuner,
        )

        joint = MFTFineTuner(
            **settings,
            aux_branch=args.aux_branch,
            aux_prob=args.aux_prob,
            downstream_task_type=args.downstream_task_type,
            aux_batch_size=args.aux_batch_size,
            downstream_batch_size=args.downstream_batch_size,
        )
        result = joint.fit(args.train_data, args.aux_data, valid_data=args.valid_data)
    else:
        from dpa_adapt import (
            DPATrainer,
        )

        result = DPATrainer(
            **settings,
            init_branch=args.model_branch,
            freeze_backbone=args.strategy == "frozen_head",
            train_systems=args.train_data,
            valid_systems=args.valid_data,
        ).fit()
    _LOG.info("Checkpoint: %s, task: %s", result.checkpoint.path, result.task)
    return 0


def _cmd_cv(args: argparse.Namespace) -> int:
    from dpa_adapt import (
        cross_validate,
    )

    result = cross_validate(
        _regressor(args),
        args.data,
        label_key=_maybe_split_list(args.label_key),
        cv=args.cv,
        group_by=None
        if args.group_by == "system"
        else _maybe_split_list(args.group_by),
        granularity=args.granularity,
        split_seed=args.split_seed,
        manifest=args.manifest,
    )
    for name, scores in result["scores"].items():
        _LOG.info("N valid[%s] = %s", name, scores["n_valid"])
        aggregate = scores["aggregate"]
        for key, label in (("mae", "MAE"), ("rmse", "RMSE"), ("r2", "R²")):
            folds = aggregate[f"{key}_folds"]
            summary = (
                f"{aggregate[f'{key}_mean']:.4f} ± {aggregate[f'{key}_std']:.4f}"
                if folds
                else "undefined"
            )
            _LOG.info(
                "%s[%s] = %s (%d folds), pooled = %.4f",
                label,
                name,
                summary,
                folds,
                scores["pooled"][key],
            )
    _LOG.info("%s groups", result["n_groups"])
    for warning in result["warnings"]:
        _LOG.warning("%s", warning)
    return 0


def _write_array(path: str, values: np.ndarray) -> None:
    """Publish prediction arrays independently of earlier output links."""
    import numpy as np

    from deepmd.files import (
        staged_file_path,
    )

    with staged_file_path(path) as staged:
        np.save(staged, values)


def _cmd_extract_descriptors(args: argparse.Namespace) -> int:
    from dpa_adapt import (
        extract_descriptors,
    )

    features = extract_descriptors(
        args.data,
        pretrained=args.pretrained,
        model_branch=args.model_branch,
        pooling=args.pooling,
        cache=not args.no_cache,
        type_map=_maybe_split_list(args.type_map),
    )
    _write_array(args.output, features)
    _LOG.info("Descriptors shape=%s → %s", features.shape, args.output)
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    result = args.bundle.predict(args.data)
    _write_array(args.output, result.predictions)
    _LOG.info("Predictions shape=%s → %s", result.predictions.shape, args.output)
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    metrics = args.bundle.evaluate(args.data)
    for name, values in (
        ("MAE", metrics.mae),
        ("RMSE", metrics.rmse),
        ("R²", metrics.r2),
        ("N valid", metrics.n_valid),
    ):
        if isinstance(values, dict):
            for target, value in values.items():
                _LOG.info("%s[%s] = %.6f", name, target, value)
        else:
            _LOG.info("%-4s : %.6f", name, values)
    _LOG.info("N    : %s", metrics.predictions.shape[0])
    return 0


def _cmd_data_convert(args: argparse.Namespace) -> int:
    type_map = _maybe_split_list(args.type_map)

    result = args.conversion.run(
        type_map=type_map,
        property_name=args.property_name or args.property_col,
        property_col=args.property_col,
        train_ratio=args.train_ratio,
        test_ratio=args.test_ratio,
        group_col=args.group_col,
        split_seed=args.split_seed,
        conformer_seed=args.conformer_seed,
        overwrite=args.overwrite,
        validate=args.validate,
        strict=args.strict,
        verbose=False,
    )
    if result["method"] == "smiles":
        _LOG.info("Train systems: %s", len(result["train_systems"]))
        _LOG.info("Valid systems: %s", len(result["valid_systems"]))
        _LOG.info("Type map     : %s", result["type_map"])
        _LOG.info("Samples used : %s", result["samples_used"])
        _LOG.info("Failed rows  : %s", len(result["failed_rows"]))
        _LOG.info("Test systems: %s", len(result["test_systems"]))
        _LOG.info("Row manifest: %s", result["manifest"])
    elif result["method"] == "batch_dpdata":
        _LOG.info("Output dirs  : %s", len(result["output_dirs"]))
        _LOG.info("Manifest     : %s", result["manifest"])
    else:
        _LOG.info("Wrote deepmd/npy → %s", result["output_dir"])
    return 0


def _cmd_data_validate(args: argparse.Namespace) -> int:
    from dpa_adapt import (
        check_data,
    )
    from dpa_adapt.data.loader import (
        load_data,
    )

    systems = load_data(args.data)
    issues = check_data(systems, strict=False)
    if not issues:
        _LOG.info("OK: %s system(s) clean.", len(systems))
        return 0
    n_err = sum(1 for i in issues if i.severity == "error")
    for i in issues:
        log = _LOG.error if i.severity == "error" else _LOG.warning
        source = f"{i.system}/{i.set_dir}" if i.set_dir else i.system
        log("%s: %s", source, i.description)
    _LOG.info(
        "%s issue(s): %s error, %s warning", len(issues), n_err, len(issues) - n_err
    )
    return 1 if (n_err > 0 or (args.strict and issues)) else 0


def _cmd_data_attach_labels(args: argparse.Namespace) -> int:
    from dpa_adapt.data.labels import (
        write_labels,
    )

    write_labels(Path(args.data), args.targets)
    _LOG.info("Labels attached to %s", args.data)
    return 0


def get_parser() -> argparse.ArgumentParser:
    """Build the command tree without importing training or inference libraries."""
    parser = argparse.ArgumentParser(
        description="Adapt a pretrained DPA model to predict properties of structures.",
        epilog="Run dpa-adapt COMMAND --help for the inputs and outputs of a command.",
    )
    parser_log = argparse.ArgumentParser(add_help=False)
    add_log_arguments(parser_log)
    parser.add_argument(
        "--version", action="version", version=f"dpa-adapt (DeePMD-kit {__version__})"
    )

    subparsers = parser.add_subparsers(title="subcommands", dest="command")

    source = argparse.ArgumentParser(add_help=False, parents=[parser_log])
    source.add_argument(
        "--pretrained", required=True, help="Training checkpoint (.pt)."
    )
    source.add_argument(
        "--model-branch",
        help="Checkpoint task or alias. For joint training, use --aux-branch.",
    )
    source.add_argument(
        "--pooling",
        default="mean",
        choices=POOLING_METHODS,
        help="Pool atomic descriptors within each frame (default: mean).",
    )
    source.add_argument(
        "--type-map",
        help="Comma-separated element order for neural training or for inputs "
        "without element names when extracting fixed features.",
    )
    regressor = argparse.ArgumentParser(add_help=False, parents=[source])
    regressor.add_argument(
        "--predictor",
        default="rf",
        choices=REGRESSORS,
        help="Scikit-learn regressor (default: rf).",
    )
    regressor.add_argument(
        "--seed", type=int, default=42, help="Estimator or training seed."
    )
    regressor.add_argument(
        "--n-committee",
        type=int,
        default=1,
        help="Independently fitted RF or MLP members.",
    )
    regressor.add_argument(
        "--fparam-dim",
        type=int,
        default=0,
        help="Width of the per-frame context in set.*/fparam.npy (default 0).",
    )
    bundle = argparse.ArgumentParser(add_help=False, parents=[parser_log])
    bundle.add_argument(
        "--model", required=True, help="Path to a trusted predictor bundle (.pth)."
    )
    bundle.add_argument(
        "--pretrained", help="Identical copy of the fitted source checkpoint."
    )
    bundle.add_argument("--data", required=True, nargs="+", help="System directories.")

    parser_extract = subparsers.add_parser(
        "extract-descriptors",
        help="Extract pooled DPA descriptors to .npy",
        parents=[source],
    )
    parser_extract.set_defaults(handler=_cmd_extract_descriptors)
    parser_extract.add_argument(
        "--data", required=True, nargs="+", help="System directories."
    )
    parser_extract.add_argument("--output", required=True, help="Output .npy path.")
    parser_extract.add_argument(
        "--no-cache", action="store_true", help="Bypass descriptor cache."
    )

    parser_fit = subparsers.add_parser(
        "fit",
        help="Fit a regressor or train a DeePMD task from a checkpoint",
        parents=[regressor],
    )
    parser_fit.set_defaults(handler=_cmd_fit)
    parser_fit.add_argument(
        "--train-data", required=True, nargs="+", help="Training system directories."
    )
    parser_fit.add_argument(
        "--valid-data",
        nargs="+",
        help="Validation systems, required for frozen_head and finetune.",
    )
    parser_fit.add_argument(
        "--strategy",
        default="frozen_sklearn",
        choices=STRATEGIES,
        help="Fit a scikit-learn regressor (default), train a head only, "
        "update the full model, or jointly train an auxiliary task.",
    )
    parser_fit.add_argument(
        "--target-key",
        default="property",
        help="Label filename without .npy. Use a comma-separated list for "
        "multiple scalar targets with frozen_sklearn.",
    )
    fixed = parser_fit.add_argument_group("Fixed features (frozen_sklearn)")
    fixed.add_argument(
        "--output", default="regressor.pth", help="Scikit-learn predictor bundle."
    )
    neural = parser_fit.add_argument_group(
        "Neural training (frozen_head, finetune and mft)"
    )
    neural.add_argument(
        "--task-dim", type=int, default=1, help="Values per frame in a neural target."
    )
    neural.add_argument(
        "--intensive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Average atomic properties. Use --no-intensive for their sum.",
    )
    neural.add_argument("--max-steps", type=int, default=100_000)
    neural.add_argument("--learning-rate", type=float, default=1e-3)
    neural.add_argument("--stop-lr", type=float, default=1e-5)
    neural.add_argument(
        "--batch-size",
        type=_parse_batch_size,
        default="auto:512",
        help="Batch size for single-task training or both energy branches. "
        "Property MFT uses the branch-specific batch sizes below.",
    )
    neural.add_argument("--output-dir", default="./dpa_output")
    neural.add_argument("--save-freq", type=int, default=10_000)
    neural.add_argument("--disp-freq", type=int, default=1_000)
    joint = parser_fit.add_argument_group("Joint training (mft)")
    joint.add_argument(
        "--aux-data", nargs="+", help="Auxiliary energy systems, required for mft."
    )
    joint.add_argument(
        "--aux-branch", default="Default", help="Checkpoint energy task."
    )
    joint.add_argument(
        "--aux-prob",
        type=float,
        default=0.5,
        help="Sampling weight for the energy task.",
    )
    joint.add_argument(
        "--downstream-task-type",
        default="property",
        choices=["ener", "property"],
        help="Downstream head type.",
    )
    joint.add_argument(
        "--aux-batch-size",
        type=_parse_batch_size,
        help="Auxiliary batch size (default auto:128 for property MFT).",
    )
    joint.add_argument(
        "--downstream-batch-size",
        type=_parse_batch_size,
        help="Downstream batch size (default auto:512 for property MFT).",
    )

    parser_cv = subparsers.add_parser(
        "cv",
        help="Cross-validate frozen_sklearn baseline",
        parents=[regressor],
    )
    parser_cv.set_defaults(handler=_cmd_cv)
    parser_cv.add_argument(
        "--data", required=True, nargs="+", help="System directories."
    )
    parser_cv.add_argument("--label-key", default="energy")
    parser_cv.add_argument(
        "--cv",
        type=_parse_cv,
        default=5,
        help="Number of folds (default: 5) or holdout.",
    )
    parser_cv.add_argument(
        "--group-by",
        default="system",
        help="One group per source or recorded molecule (system), or comma-separated group names in source order.",
    )
    parser_cv.add_argument(
        "--split-seed", type=int, default=42, help="Group shuffle seed."
    )
    parser_cv.add_argument("--manifest", help="JSON partitions of all named groups.")
    parser_cv.add_argument(
        "--granularity",
        default="frame",
        choices=["frame", "group"],
        help="Fit and score individual frames or group averages.",
    )

    parser_predict = subparsers.add_parser(
        "predict",
        help="Predict with a scikit-learn predictor bundle",
        parents=[bundle],
    )
    parser_predict.set_defaults(handler=_cmd_predict)
    parser_predict.add_argument("--output", required=True, help="Output .npy path.")

    parser_evaluate = subparsers.add_parser(
        "evaluate",
        help="Evaluate a scikit-learn predictor bundle against stored labels",
        parents=[bundle],
    )
    parser_evaluate.set_defaults(handler=_cmd_evaluate)

    parser_data = subparsers.add_parser(
        "data",
        help="Data conversion and validation tools",
        parents=[parser_log],
    )
    data_subparsers = parser_data.add_subparsers(
        dest="data_command",
        required=True,
    )

    data_log = argparse.ArgumentParser(add_help=False)
    add_log_arguments(data_log, suppress_defaults=True)
    parser_data_convert = data_subparsers.add_parser(
        "convert",
        help="Convert structure/CSV file → deepmd/npy (format auto-detected)",
        parents=[data_log],
    )
    parser_data_convert.set_defaults(handler=_cmd_data_convert)
    parser_data_convert.add_argument("--input", required=True)
    parser_data_convert.add_argument("--output", required=True)
    parser_data_convert.add_argument(
        "--fmt",
        default=None,
        help="Override format detection with a dpdata format or 'smiles' for "
        "a molecular table. Use 'smiles' with --mol-dir for pre-generated structures.",
    )
    parser_data_convert.add_argument("--type-map", default=None)
    parser_data_convert.add_argument(
        "--no-validate",
        dest="validate",
        action="store_false",
        help="Skip validation of converted structure files.",
    )
    parser_data_convert.add_argument(
        "--strict",
        action="store_true",
        help="For structure files, stop at the first conversion or validation issue.",
    )
    parser_data_convert.add_argument("--property-name", default=None)
    parser_data_convert.add_argument("--property-col", default="Property")
    parser_data_convert.add_argument("--smiles-col", default="SMILES")
    parser_data_convert.add_argument("--mol-dir", default=None)
    parser_data_convert.add_argument(
        "--mol-template",
        default="id{row}.mol",
        help="Template under --mol-dir. Use {row} for the zero-based data row index.",
    )
    parser_data_convert.add_argument(
        "--train-ratio",
        type=float,
        default=0.9,
        help="Training fraction of non-test groups.",
    )
    parser_data_convert.add_argument(
        "--test-ratio",
        type=float,
        default=0,
        help="Reserve a fraction of molecular groups for testing.",
    )
    parser_data_convert.add_argument(
        "--group-col", help="Table column identifying each molecule across conformers."
    )
    parser_data_convert.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="Random seed for train/valid split (SMILES input).",
    )
    parser_data_convert.add_argument(
        "--conformer-seed",
        type=int,
        default=None,
        help="Random seed for RDKit conformer generation (SMILES input).",
    )
    parser_data_convert.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing structure sets, type files and the batch manifest. "
        "For molecular tables, replace the directory after writing both partitions.",
    )

    # data validate
    parser_data_validate = data_subparsers.add_parser(
        "validate",
        help="Sanity-check deepmd/npy directories",
        parents=[data_log],
    )
    parser_data_validate.set_defaults(handler=_cmd_data_validate)
    parser_data_validate.add_argument("--data", required=True, nargs="+")
    parser_data_validate.add_argument(
        "--strict", action="store_true", help="Fail on warnings as well as errors."
    )

    # data attach-labels
    parser_data_attach = data_subparsers.add_parser(
        "attach-labels",
        help="Attach .npy labels to deepmd/npy directory",
        parents=[data_log],
    )
    parser_data_attach.set_defaults(handler=_cmd_data_attach_labels)
    parser_data_attach.add_argument("--data", required=True)
    parser_data_attach.add_argument(
        "--head", required=True, help="Label name without .npy."
    )
    parser_data_attach.add_argument(
        "--head-json", action="store_true", help="Parse --head as JSON."
    )
    parser_data_attach.add_argument(
        "--values", required=True, help="Read label values from this .npy file."
    )

    parser_data_attach.add_argument(
        "--overwrite", action="store_true", help="Replace existing target columns."
    )

    return parser


def main(args: Sequence[str] | None = None) -> None:
    """Run the selected command or display usage when the command is omitted."""
    parser = get_parser()
    options = parser.parse_args(args)
    if options.command is None:
        parser.print_help()
        return
    if getattr(options, "head_json", False):
        try:
            options.head = json.loads(options.head)
            label_key(options.head)
        except (TypeError, ValueError):
            parser.error(
                "With --head-json, pass a valid JSON fitting definition "
                "or a JSON string naming the label."
            )
    with ExitStack() as resources:
        _prepare_command(options, resources)
        level = get_ll(options.log_level)
        resources.callback(_LOG.setLevel, _LOG.level)
        _LOG.setLevel(level)
        for handler in _command_handlers(level, options.log_path):
            resources.callback(handler.close)
            _LOG.addHandler(handler)
            resources.callback(_LOG.removeHandler, handler)
        try:
            status = options.handler(options)
        except DPADataError as exc:
            _LOG.error("%s", exc)
            status = 1
    sys.exit(status)
