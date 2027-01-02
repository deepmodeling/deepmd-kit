# SPDX-License-Identifier: LGPL-3.0-or-later
"""Adapt pretrained descriptors, evaluate predictors and prepare molecular data."""

from __future__ import (
    annotations,
)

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
    parse_log_level,
)
from deepmd.files.identity import (
    check_output_paths,
)
from deepmd.files.publication import (
    staged_file_path,
)
from dpa_adapt.cli.arguments import (
    get_parser,
)
from dpa_adapt.data.errors import (
    DPADataError,
    OptionalDependencyError,
)
from dpa_adapt.descriptors.extraction import (
    resolve_pretrained,
)

if TYPE_CHECKING:
    import argparse
    from collections.abc import (
        Sequence,
    )

    import numpy as np

    from dpa_adapt.regression.estimators import (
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
        from dpa_adapt.regression.estimators import (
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

    from deepmd.data.reading.paths import (
        system_files,
    )
    from dpa_adapt.data.labels import (
        METADATA,
    )
    from dpa_adapt.data.systems import (
        resolve_system_paths,
    )

    if getattr(args, "pretrained", None):
        if args.command == "fit" and args.strategy != "frozen_sklearn":
            from dpa_adapt.neural.training import (
                check_training_log,
                training_selection,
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
                paths = list(map(Path, selection.systems))
            elif args.command == "data":
                paths = resolve_system_paths(patterns, key)
                setattr(args, key, paths)
            else:
                from deepmd.data import (
                    open_dataset,
                )

                roots = resolve_system_paths(patterns, key)
                sources.extend(roots)
                dataset = resources.enter_context(
                    open_dataset(
                        roots[0] if len(roots) == 1 else roots, base=Path.cwd()
                    )
                )
                setattr(args, key, dataset)
                paths = dataset.paths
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
            model.save(args.staged)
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

    np.save(path, values)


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
    _write_array(args.staged, features)
    _LOG.info("Descriptors shape=%s → %s", features.shape, args.output)
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    result = args.bundle.predict(args.data)
    _write_array(args.staged, result.predictions)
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
    from dpa_adapt.data.systems import (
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


_COMMANDS = {
    "fit": _cmd_fit,
    "cv": _cmd_cv,
    "predict": _cmd_predict,
    "evaluate": _cmd_evaluate,
    "extract-descriptors": _cmd_extract_descriptors,
    "convert": _cmd_data_convert,
    "validate": _cmd_data_validate,
    "attach-labels": _cmd_data_attach_labels,
}


def main(args: Sequence[str] | None = None) -> None:
    """Run the selected command or display usage when the command is omitted."""
    parser = get_parser()
    options = parser.parse_args(args)
    if options.command is None:
        parser.print_help()
        return
    if options.command != "data":
        from deepmd.execution.runtime.threads import (
            configure_threads,
        )

        configure_threads()
    if getattr(options, "head_json", False):
        from dpa_adapt.data.labels import (
            label_key,
        )

        try:
            options.head = json.loads(options.head)
            label_key(options.head)
        except (TypeError, ValueError):
            parser.error(
                "With --head-json, pass a valid JSON fitting definition "
                "or a JSON string naming the label."
            )
    try:
        with ExitStack() as publication, ExitStack() as resources:
            _prepare_command(options, resources)
            if options.command in ("predict", "extract-descriptors") or (
                options.command == "fit" and options.strategy == "frozen_sklearn"
            ):
                Path(options.output).parent.mkdir(parents=True, exist_ok=True)
                options.staged = publication.enter_context(
                    staged_file_path(options.output)
                )
            level = parse_log_level(options.log_level)
            resources.callback(_LOG.setLevel, _LOG.level)
            _LOG.setLevel(level)
            log_path = options.log_path
            if (
                options.command == "fit"
                and options.strategy != "frozen_sklearn"
                and log_path
            ):
                from deepmd.cli.log_setup import (
                    command_logging,
                )

                resources.enter_context(command_logging(level, log_path))
                log_path = None
            for handler in _command_handlers(level, log_path):
                resources.callback(handler.close)
                _LOG.addHandler(handler)
                resources.callback(_LOG.removeHandler, handler)
            status = _COMMANDS[getattr(options, "data_command", options.command)](
                options
            )
    except (DPADataError, OptionalDependencyError) as exc:
        _LOG.error("%s", exc)
        sys.exit(1)
    sys.exit(status)
