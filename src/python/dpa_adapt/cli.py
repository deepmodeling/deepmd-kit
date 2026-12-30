# SPDX-License-Identifier: LGPL-3.0-or-later
"""Adapt pretrained descriptors, evaluate predictors and prepare molecular data."""

from __future__ import (
    annotations,
)

import argparse
import json
import logging
import os
import sys
from typing import (
    TYPE_CHECKING,
)

from dpa_adapt import (
    __version__,
)
from dpa_adapt._validation import (
    POOLING_METHODS,
)
from dpa_adapt.data.errors import (
    DPADataError,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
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
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        handlers.append(file_handler)
    return handlers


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


def _cmd_fit(args: argparse.Namespace) -> int:
    from dpa_adapt import (
        DPAFineTuner,
    )

    train = _maybe_split_list(args.train_data) or []
    valid = _maybe_split_list(args.valid_data) if args.valid_data else None
    type_map = _maybe_split_list(args.type_map)

    keys = _maybe_split_list(args.target_key)
    if not keys:
        raise DPADataError("Specify a nonempty --target-key.")
    if len(keys) > 1 and args.strategy != "frozen_sklearn":
        raise DPADataError(
            "Only frozen_sklearn supports comma-separated target names. "
            "Use --task-dim for a vector-valued neural target."
        )

    model = DPAFineTuner(
        pretrained=args.pretrained,
        model_branch=args.model_branch,
        predictor=args.predictor,
        pooling=args.pooling,
        seed=args.seed,
        strategy=args.strategy,
        property_name=keys[0],
        task_dim=args.task_dim,
        intensive=args.intensive,
        learning_rate=args.learning_rate,
        stop_lr=args.stop_lr,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        save_freq=args.save_freq,
        disp_freq=args.disp_freq,
        # MFT
        aux_branch=args.aux_branch,
        aux_prob=args.aux_prob,
        type_map=_maybe_split_list(args.mft_type_map),
        downstream_task_type=args.downstream_task_type,
        aux_batch_size=args.aux_batch_size,
        downstream_batch_size=args.downstream_batch_size,
        fparam_dim=args.fparam_dim,
    )
    aux_data = _maybe_split_list(args.aux_data) if args.aux_data else None
    model.fit(
        train_data=train,
        valid_data=valid,
        type_map=type_map,
        target_key=keys[0] if len(keys) == 1 else keys,
        aux_data=aux_data,
    )
    if args.strategy == "frozen_sklearn":
        out = model.freeze(args.output)
        _LOG.info("Frozen model → %s", out)
    else:
        _LOG.info("Checkpoint → %s", args.output_dir)
    return 0


def _cmd_cv(args: argparse.Namespace) -> int:
    from dpa_adapt import (
        DPAFineTuner,
        cross_validate,
        load_dataset,
    )

    systems = load_dataset(args.data, label_key=args.label_key)
    _LOG.info("%s systems", len(systems))

    model = DPAFineTuner(
        pretrained=args.pretrained,
        model_branch=args.model_branch,
        predictor=args.predictor,
        pooling=args.pooling,
        seed=args.seed,
    )
    result = cross_validate(
        model,
        systems,
        label_key=args.label_key,
        cv=args.cv if args.cv == "holdout" else int(args.cv),
        group_by=None if args.group_by == "system" else args.group_by,
        granularity=args.granularity,
        seed=args.seed,
    )
    aggregate = result["aggregate"]
    for key, label in (("mae", "MAE"), ("rmse", "RMSE"), ("r2", "R²")):
        if f"{key}_mean" in aggregate:
            _LOG.info(
                "%s = %.4f ± %.4f",
                label,
                aggregate[f"{key}_mean"],
                aggregate[f"{key}_std"],
            )
    _LOG.info("n   = %s independent groups", result["n_independent"])
    for w in result.get("warnings", []):
        _LOG.warning("%s", w)
    return 0


def _cmd_extract_descriptors(args: argparse.Namespace) -> int:
    import numpy as np

    from dpa_adapt import (
        extract_descriptors,
    )

    features = extract_descriptors(
        args.data,
        pretrained=args.pretrained,
        model_branch=args.model_branch,
        pooling=args.pooling,
        cache=not args.no_cache,
    )
    np.save(args.output, features)
    _LOG.info("Descriptors shape=%s → %s", features.shape, args.output)
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    import numpy as np

    from dpa_adapt import (
        DPAPredictor,
    )

    predictor = DPAPredictor(args.model)
    result = predictor.predict(args.data)
    np.save(args.output, result.predictions)
    _LOG.info("Predictions shape=%s → %s", result.predictions.shape, args.output)
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from dpa_adapt import (
        DPAPredictor,
    )

    predictor = DPAPredictor(args.model)
    metrics = predictor.evaluate(args.data)
    for name, values in (
        ("MAE", metrics.mae),
        ("RMSE", metrics.rmse),
        ("R²", metrics.r2),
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

    from dpa_adapt import (
        convert,
    )

    result = convert(
        input_path=args.input,
        output_dir=args.output,
        fmt=args.fmt,
        type_map=type_map,
        property_name=args.property_name or args.property_col,
        property_col=args.property_col,
        train_ratio=args.train_ratio,
        smiles_col=args.smiles_col,
        mol_dir=args.mol_dir,
        mol_template=args.mol_template,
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
        _LOG.info("Skipped zero : %s", result["skipped_zero"])
        _LOG.info("Skipped overlap: %s", result["skipped_overlap"])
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
        log("%s/%s :: %s", i.system, i.set_dir, i.description)
    _LOG.info(
        "%s issue(s): %s error, %s warning", len(issues), n_err, len(issues) - n_err
    )
    return 1 if (n_err > 0 or (args.strict and issues)) else 0


def _cmd_data_attach_labels(args: argparse.Namespace) -> int:
    import numpy as np

    from dpa_adapt import (
        attach_labels,
    )

    values = np.load(args.values)
    if args.head_json:
        head = json.loads(args.head)
    else:
        head = args.head
    attach_labels(args.data, head=head, values=values)
    _LOG.info("Labels attached to %s", args.data)
    return 0


def get_parser() -> argparse.ArgumentParser:
    """Build the command tree without importing training or inference libraries."""
    parser = argparse.ArgumentParser(
        description="Adapt a pretrained DPA model to predict properties of structures.",
        epilog="Run dpa-adapt COMMAND --help for the inputs and outputs of a command.",
    )
    parser_log = argparse.ArgumentParser(add_help=False)
    parser_log.add_argument(
        "-v",
        "--log-level",
        choices=["DEBUG", "3", "INFO", "2", "WARNING", "1", "ERROR", "0"],
        default="INFO",
        help="set verbosity level by string or number, 0=ERROR, 1=WARNING, "
        "2=INFO and 3=DEBUG",
    )
    parser_log.add_argument(
        "-l",
        "--log-path",
        type=str,
        default=None,
        help="set log file to log messages to disk, if not specified, "
        "the logs will only be output to console",
    )

    parser.add_argument(
        "--version", action="version", version=f"dpa-adapt v{__version__}"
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
    regressor = argparse.ArgumentParser(add_help=False, parents=[source])
    regressor.add_argument(
        "--predictor",
        default="rf",
        choices=["rf", "linear", "ridge", "mlp"],
        help="Scikit-learn regressor (default: rf). Both linear and ridge use Ridge.",
    )
    regressor.add_argument("--seed", type=int, default=42, help="Random seed.")
    bundle = argparse.ArgumentParser(add_help=False, parents=[parser_log])
    bundle.add_argument(
        "--model", required=True, help="Path to a trusted predictor bundle (.pth)."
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
        "--valid-data", default=None, nargs="+", help="Validation system directories."
    )
    parser_fit.add_argument(
        "--strategy",
        default="frozen_sklearn",
        choices=["frozen_sklearn", "frozen_head", "finetune", "mft"],
        help="Fit a scikit-learn regressor (default), train a head only, "
        "update the full model, or jointly train an auxiliary task.",
    )
    parser_fit.add_argument(
        "--target-key",
        default="property",
        help="Label filename without .npy. Use a comma-separated list for "
        "multiple scalar targets with frozen_sklearn.",
    )
    parser_fit.add_argument(
        "--output", default="frozen_model.pth", help="Scikit-learn predictor bundle."
    )
    parser_fit.add_argument(
        "--type-map", help="Comma-separated symbols in local type order."
    )
    parser_fit.add_argument(
        "--task-dim", type=int, default=1, help="Values per frame in a neural target."
    )
    parser_fit.add_argument(
        "--intensive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Average atomic properties. Use --no-intensive for their sum.",
    )
    parser_fit.add_argument("--max-steps", type=int, default=100_000)
    parser_fit.add_argument("--learning-rate", type=float, default=1e-3)
    parser_fit.add_argument("--stop-lr", type=float, default=1e-5)
    parser_fit.add_argument("--batch-size", type=_parse_batch_size, default="auto:512")
    parser_fit.add_argument("--output-dir", default="./dpa_output")
    parser_fit.add_argument("--save-freq", type=int, default=10_000)
    parser_fit.add_argument("--disp-freq", type=int, default=1_000)
    # MFT-only flags
    parser_fit.add_argument(
        "--aux-data",
        default=None,
        nargs="+",
        help="(mft) Auxiliary system directories.",
    )
    parser_fit.add_argument(
        "--aux-branch",
        default="Default",
        help="(mft) Aux branch name in checkpoint.",
    )
    parser_fit.add_argument(
        "--aux-prob",
        type=float,
        default=0.5,
        help="(mft) Sampling weight for aux branch.",
    )
    parser_fit.add_argument(
        "--mft-type-map",
        default=None,
        help="(mft) Global (shared) type map for MFT. Must be the union of "
        "elements in both aux and downstream datasets. "
        "Comma-separated, e.g. 'H,C,N,O'. "
        "Auto-detected from checkpoint if omitted.",
    )
    parser_fit.add_argument(
        "--downstream-task-type",
        default="property",
        choices=["ener", "property"],
        help="(mft) Downstream head type.",
    )
    parser_fit.add_argument(
        "--aux-batch-size",
        type=_parse_batch_size,
        default=None,
        help="(mft) Batch size for aux branch.",
    )
    parser_fit.add_argument(
        "--downstream-batch-size",
        type=_parse_batch_size,
        default=None,
        help="(mft) Batch size for downstream.",
    )
    parser_fit.add_argument(
        "--fparam-dim",
        type=int,
        default=0,
        help="Width of the per-frame context in set.*/fparam.npy (default: 0).",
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
        "--cv", default="5", help="Number of folds (default: 5) or holdout."
    )
    parser_cv.add_argument(
        "--group-by",
        choices=["formula", "system"],
        default="formula",
        help="Keep systems under the same parent directory together (formula) "
        "or treat each input system as an independent group (system).",
    )
    parser_cv.add_argument(
        "--granularity", default="composition", choices=["frame", "composition"]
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

    # data convert
    parser_data_convert = data_subparsers.add_parser(
        "convert",
        help="Convert structure/CSV file → deepmd/npy (format auto-detected)",
        parents=[parser_log],
    )
    parser_data_convert.set_defaults(handler=_cmd_data_convert)
    parser_data_convert.add_argument("--input", required=True)
    parser_data_convert.add_argument("--output", required=True)
    parser_data_convert.add_argument(
        "--fmt",
        default=None,
        help="Format hint (auto-detected if omitted). "
        "Use 'smiles' for CSV+SMILES, otherwise "
        "dpdata format string (vasp/poscar, vasp/outcar, …).",
    )
    parser_data_convert.add_argument("--type-map", default=None)
    parser_data_convert.add_argument(
        "--no-validate", dest="validate", action="store_false"
    )
    parser_data_convert.add_argument("--strict", action="store_true")
    parser_data_convert.add_argument("--property-name", default=None)
    parser_data_convert.add_argument("--property-col", default="Property")
    parser_data_convert.add_argument("--smiles-col", default="SMILES")
    parser_data_convert.add_argument("--mol-dir", default=None)
    parser_data_convert.add_argument(
        "--mol-template",
        default="id{row}.mol",
        help="Filename template under --mol-dir; use {row} for the CSV row index.",
    )
    parser_data_convert.add_argument("--train-ratio", type=float, default=0.9)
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
    parser_data_convert.add_argument("--overwrite", action="store_true")

    # data validate
    parser_data_validate = data_subparsers.add_parser(
        "validate",
        help="Sanity-check deepmd/npy directories",
        parents=[parser_log],
    )
    parser_data_validate.set_defaults(handler=_cmd_data_validate)
    parser_data_validate.add_argument("--data", required=True, nargs="+")
    parser_data_validate.add_argument("--strict", action="store_true")

    # data attach-labels
    parser_data_attach = data_subparsers.add_parser(
        "attach-labels",
        help="Attach .npy labels to deepmd/npy directory",
        parents=[parser_log],
    )
    parser_data_attach.set_defaults(handler=_cmd_data_attach_labels)
    parser_data_attach.add_argument("--data", required=True)
    parser_data_attach.add_argument("--head", required=True)
    parser_data_attach.add_argument("--head-json", action="store_true")
    parser_data_attach.add_argument("--values", required=True)

    return parser


def main(args: Sequence[str] | None = None) -> None:
    """Run the selected command or display usage when the command is omitted."""
    parser = get_parser()
    options = parser.parse_args(args)
    if options.command is None:
        parser.print_help()
        return
    level = options.log_level
    level = (4 - int(level)) * 10 if level.isdigit() else getattr(logging, level)
    previous = _LOG.level
    handlers = _command_handlers(level, options.log_path)
    _LOG.setLevel(level)
    for handler in handlers:
        _LOG.addHandler(handler)
    try:
        status = options.handler(options)
    except DPADataError as exc:
        _LOG.error("%s", exc)
        status = 1
    finally:
        _LOG.setLevel(previous)
        for handler in handlers:
            _LOG.removeHandler(handler)
            handler.close()
    sys.exit(status)
