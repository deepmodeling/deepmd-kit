# SPDX-License-Identifier: LGPL-3.0-or-later
"""Arguments for the DPA-ADAPT commands."""

from __future__ import (
    annotations,
)

import argparse

from deepmd.cli.arguments import (
    add_log_arguments,
)
from dpa_adapt import (
    __version__,
)
from dpa_adapt.descriptors.extraction import (
    POOLING_METHODS,
)
from dpa_adapt.regression.options import (
    REGRESSORS,
)

STRATEGIES = ("frozen_sklearn", "frozen_head", "finetune", "mft")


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
    parser_predict.add_argument("--output", required=True, help="Output .npy path.")

    subparsers.add_parser(
        "evaluate",
        help="Evaluate a scikit-learn predictor bundle against stored labels",
        parents=[bundle],
    )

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
