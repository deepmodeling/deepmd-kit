# SPDX-License-Identifier: LGPL-3.0-or-later
"""The entry points for DeePMD-kit.

If only printing the help message, this module does not call
the main DeePMD-kit module to avoid the slow import of TensorFlow.
"""

import argparse
import logging
import os
import textwrap
import warnings
from collections import (
    defaultdict,
)
from typing import (
    Any,
)

from deepmd.backend.backend import (
    Backend,
)
from deepmd.backend.pt_expt import (
    FITTING_PRODUCTS,
)
from deepmd.pretrained.registry import (
    available_model_names,
)
from deepmd.skills import (
    add_parser,
)
from deepmd.skills import run as run_skills
from deepmd.skills import (
    workflow_help,
)

try:
    from deepmd._version import version as __version__
except ImportError:
    __version__ = "unknown"


def get_ll(log_level: str) -> int:
    """Convert string to python logging level.

    Parameters
    ----------
    log_level : str
        allowed input values are: DEBUG, INFO, WARNING, ERROR, 3, 2, 1, 0

    Returns
    -------
    int
        one of python logging module log levels - 10, 20, 30 or 40
    """
    if log_level.isdigit():
        int_level = (4 - int(log_level)) * 10
    else:
        int_level = getattr(logging, log_level)

    return int_level


class RawTextArgumentDefaultsHelpFormatter(
    argparse.RawTextHelpFormatter, argparse.ArgumentDefaultsHelpFormatter
):
    """This formatter is used to print multile-line help message with default value."""


BACKENDS: dict[str, type[Backend]] = Backend.get_backends_by_feature(
    Backend.Feature.ENTRY_POINT
)
BACKEND_TABLE: dict[str, str] = {kk: vv.name.lower() for kk, vv in BACKENDS.items()}


class BackendOption(argparse.Action):
    """Map backend alias to unique name."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, BACKEND_TABLE[values])


class DeprecateAction(argparse.Action):
    # See https://stackoverflow.com/a/69052677/9567349 by Ibolit under CC BY-SA 4.0
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.call_count = 0
        if "help" in kwargs:
            kwargs["help"] = f"[DEPRECATED] {kwargs['help']}"
        super().__init__(*args, **kwargs)

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        if self.call_count == 0:
            warnings.warn(
                f"The option `{option_string}` is deprecated. It will be ignored.",
                FutureWarning,
            )
            delattr(namespace, self.dest)
        self.call_count += 1


def main_parser() -> argparse.ArgumentParser:
    """DeePMD-Kit commandline options argument parser.

    Returns
    -------
    argparse.ArgumentParser
        main parser of DeePMD-kit
    """
    parser = argparse.ArgumentParser(
        description="DeePMD-kit: A deep learning package for many-body potential energy"
        " representation and molecular dynamics",
        formatter_class=RawTextArgumentDefaultsHelpFormatter,
        epilog=textwrap.dedent(
            """\
        Use --tf, --pt or --pd to choose the backend:
            dp --tf train input.json
            dp --pt train input.json
            dp --pd train input.json
        """
        ),
    )

    # default backend is TF for compatibility
    default_backend = os.environ.get("DP_BACKEND", "tensorflow").lower()
    if default_backend not in BACKEND_TABLE.keys():
        raise ValueError(
            f"Unknown backend {default_backend}. "
            f"Set DP_BACKEND to one of: {', '.join(sorted(BACKEND_TABLE))}."
        )

    parser_backend = parser.add_mutually_exclusive_group()
    parser_backend.add_argument(
        "-b",
        "--backend",
        choices=list(BACKEND_TABLE.keys()),
        action=BackendOption,
        default=default_backend,
        help=(
            "The backend of the model. Default can be set by environment variable "
            "DP_BACKEND."
        ),
    )

    BACKEND_ALIAS: dict[str, list[str]] = defaultdict(list)
    for alias, backend in BACKEND_TABLE.items():
        BACKEND_ALIAS[backend].append(alias)
    for backend, alias in BACKEND_ALIAS.items():
        parser_backend.add_argument(
            *[f"--{aa}" for aa in alias],
            action="store_const",
            dest="backend",
            const=backend,
            help=f"Alias for --backend {backend}",
        )

    subparsers = parser.add_subparsers(title="Valid subcommands", dest="command")
    add_parser(subparsers)

    # * logging options parser *********************************************************
    # with use of the parent argument this options will be added to every parser
    parser_log = argparse.ArgumentParser(
        add_help=False, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser_log.add_argument(
        "-v",
        "--log-level",
        choices=["DEBUG", "3", "INFO", "2", "WARNING", "1", "ERROR", "0"],
        default="INFO",
        help="set verbosity level by string or number, 0=ERROR, 1=WARNING, 2=INFO "
        "and 3=DEBUG",
    )
    parser_log.add_argument(
        "-l",
        "--log-path",
        type=str,
        default=None,
        help="set log file to log messages to disk, if not specified, the logs will "
        "only be output to console",
    )
    parser_common = argparse.ArgumentParser(add_help=False, parents=[parser_log])
    parser_common.set_defaults(_common=True)

    # * mpi logging parser *************************************************************
    parser_mpi_log = argparse.ArgumentParser(
        add_help=False, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser_mpi_log.add_argument(
        "-m",
        "--mpi-log",
        type=str,
        default="master",
        choices=("master", "collect", "workers"),
        help="Set the manner of logging when running with MPI. 'master' logs only on "
        "main process, 'collect' broadcasts logs from workers to master and 'workers' "
        "means each process will output its own log",
    )

    # * transfer script ****************************************************************
    parser_transfer = subparsers.add_parser(
        "transfer",
        parents=[parser_log],
        help="(Supported backend: TensorFlow) pass parameters to another model",
    )
    parser_transfer.add_argument(
        "-r",
        "--raw-model",
        default="raw_frozen_model.pb",
        type=str,
        help="the model receiving parameters",
    )
    parser_transfer.add_argument(
        "-O",
        "--old-model",
        default="old_frozen_model.pb",
        type=str,
        help="the model providing parameters",
    )
    parser_transfer.add_argument(
        "-o",
        "--output",
        default="frozen_model.pb",
        type=str,
        help="the model after passing parameters",
    )

    # * config parser ******************************************************************
    parser_train = subparsers.add_parser(
        "train",
        parents=[parser_log, parser_mpi_log],
        help="train a model",
        formatter_class=RawTextArgumentDefaultsHelpFormatter,
        epilog=textwrap.dedent(
            """\
        examples:
            dp train input.json
            dp train input.json --restart model.ckpt
            dp train input.json --init-model model.ckpt
        """
        ),
    )
    parser_train.add_argument(
        "INPUT", help="the input parameter file in json or yaml format"
    )
    parser_train_subgroup = parser_train.add_mutually_exclusive_group()
    parser_train_subgroup.add_argument(
        "-i",
        "--init-model",
        type=str,
        default=None,
        help="Initialize the model by the provided path prefix of checkpoint files.",
    )
    parser_train_subgroup.add_argument(
        "-r",
        "--restart",
        type=str,
        default=None,
        help="Restart the training from the provided path prefix of checkpoint files.",
    )
    parser_train_subgroup.add_argument(
        "-f",
        "--init-frz-model",
        type=str,
        default=None,
        help="Initialize training from a frozen model (TensorFlow, PyTorch, Paddle).",
    )
    parser_train_subgroup.add_argument(
        "-t",
        "--finetune",
        type=str,
        default=None,
        help="Fine-tune a pretrained model.",
    )
    parser_train.add_argument(
        "--use-pretrain-script",
        action="store_true",
        help="When performing fine-tuning or init-model, "
        "utilize the model parameters provided by the script of the pretrained model rather than relying on user input. "
        "It is important to note that in TensorFlow, this behavior is the default and cannot be modified for fine-tuning. ",
    )
    parser_train.add_argument(
        "-o",
        "--output",
        type=str,
        default="out.json",
        help="The output file of the parameters used in training.",
    )
    parser_train.add_argument(
        "--skip-neighbor-stat",
        action="store_true",
        help="Skip calculating neighbor statistics. Sel checking, automatic sel, and model compression will be disabled.",
    )
    parser_train.add_argument(
        # -m has been used by mpi-log
        "--task",
        "--head",
        "--model-branch",
        dest="model_branch",
        type=str,
        default="",
        help="Task to select from a multi-task model when fine-tuning.",
    )
    parser_train.add_argument(
        "--force-load",
        action="store_true",
        help="Load a checkpoint and initialize missing tensors from scratch (PyTorch, Paddle).",
    )

    # * freeze script ******************************************************************
    parser_frz = subparsers.add_parser(
        "freeze",
        parents=[parser_log],
        help="freeze the model",
        formatter_class=RawTextArgumentDefaultsHelpFormatter,
        epilog=textwrap.dedent(
            """\
        examples:
            dp freeze
            dp freeze -o graph.pb
        """
        ),
    )
    parser_frz.add_argument(
        "-c",
        "--checkpoint-folder",
        "--checkpoint",
        type=str,
        default=".",
        help="Path to checkpoint, either a folder containing checkpoint or the checkpoint prefix",
    )
    parser_frz.add_argument(
        "-o",
        "--output",
        type=str,
        default="frozen_model",
        help="Output model path or prefix. PyTorch Exportable defaults to .pt2 "
        "for graphs and .pte for fixed-size neighbor lists on both CPU and CUDA. "
        "PyTorch normally writes .pth and uses .pt2 for supported DPA4/SeZM "
        "energy models. TensorFlow writes .pb, TensorFlow2 writes .savedmodeltf, "
        "JAX defaults to .hlo, and Paddle writes .json and .pdiparams.",
    )
    parser_frz.add_argument(
        "-n",
        "--node-names",
        type=str,
        default=None,
        help="(Supported backend: TensorFlow) the frozen nodes, if not set, determined from the model type",
    )
    parser_frz.add_argument(
        "-w",
        "--nvnmd-weight",
        type=str,
        default=None,
        help="(Supported backend: TensorFlow) the name of weight file (.npy), if set, save the model's weight into the file",
    )
    parser_frz.add_argument(
        "--task",
        "--head",
        "--model-branch",
        dest="head",
        default=None,
        type=str,
        help="Task to freeze from a multi-task model.",
    )
    parser_frz.add_argument(
        "--hessian",
        action="store_true",
        default=False,
        help="(Supported backend: JAX) Add the Hessian to the frozen model output.",
    )
    parser_frz.add_argument(
        "--lower-kind",
        default=argparse.SUPPRESS,
        type=str,
        choices=["auto", "nlist", "graph"],
        help="(Supported backend: PyTorch Exportable) Select the frozen model input. "
        "The default 'auto' uses a graph when supported. 'graph' includes every "
        "neighbor within the cutoff. 'nlist' limits the neighbor count and is "
        "unavailable for DPA4/SeZM and DPA4C.",
    )
    parser_frz.add_argument(
        "--no-comm-artifact",
        "--single-rank",
        action="store_true",
        help="(Supported backend: PyTorch Exportable) Omit the separate MPI "
        "communication program for single-rank .pt2 inference.",
    )
    parser_frz.add_argument(
        "--compress",
        action="store_true",
        help="(Supported backend: PyTorch Exportable) Compress the model before "
        "export using the default compression settings. Eligible .pt2 models "
        "use the accelerated compressed graph without an intermediate export.",
    )

    # * test script ********************************************************************
    parser_tst = subparsers.add_parser(
        "test",
        parents=[parser_common],
        help="test the model",
        formatter_class=RawTextArgumentDefaultsHelpFormatter,
        epilog=textwrap.dedent(
            """\
        examples:
            dp test -m graph.pb -s /path/to/system -n 30
        """
        ),
    )
    parser_tst.add_argument(
        "-m",
        "--model",
        default="frozen_model",
        type=str,
        help="Model file or prefix. Use .pb for TensorFlow, .pth for TorchScript, "
        ".pte or .pt2 for PyTorch Exportable, or .pt for either PyTorch checkpoint.",
    )
    parser_tst_subgroup = parser_tst.add_mutually_exclusive_group()
    parser_tst_subgroup.add_argument(
        "-s",
        "--system",
        default=".",
        type=str,
        help="The system dir. Recursively detect systems in this directory",
    )
    parser_tst_subgroup.add_argument(
        "-f",
        "--datafile",
        default=None,
        type=str,
        help="The path to the datafile, each line of which is a path to one data system.",
    )
    parser_tst_subgroup.add_argument(
        "--train-data",
        dest="train_json",
        default=None,
        type=str,
        help=(
            "The input json file. Training data in the file will be used for testing."
        ),
    )
    parser_tst_subgroup.add_argument(
        "--valid-data",
        dest="valid_json",
        default=None,
        type=str,
        help=(
            "The input json file. Validation data in the file will be used for testing."
        ),
    )
    parser_tst.add_argument(
        "--symm-virial",
        action="store_true",
        help="Compare symmetric virials and stresses for energy and spin-energy models.",
    )
    parser_tst.add_argument(
        "-S",
        "--set-prefix",
        action=DeprecateAction,
        help="Deprecated argument.",
    )
    parser_tst.add_argument(
        "-n",
        "--numb-test",
        default=0,
        type=int,
        help="The number of data for test. 0 means all data.",
    )
    parser_tst.add_argument(
        "-r",
        "--rand-seed",
        type=int,
        default=None,
        help="The random seed",
    )
    parser_tst.add_argument(
        "--shuffle-test", action="store_true", default=False, help="Shuffle test data"
    )
    parser_tst.add_argument(
        "-d",
        "--detail-file",
        type=str,
        default=None,
        help="The prefix to files where details of energy, force and virial accuracy/accuracy per atom will be written",
    )
    parser_tst.add_argument(
        "-a",
        "--atomic",
        action="store_true",
        default=False,
        help="Test the accuracy of atomic label, i.e. energy / tensor (dipole, polar)",
    )
    parser_tst.add_argument(
        "--task",
        "--head",
        "--model-branch",
        dest="head",
        default=None,
        type=str,
        help="Task to test from a multi-task checkpoint.",
    )

    # * eval_desc script ***************************************************************
    parser_eval_desc = subparsers.add_parser(
        "eval-desc",
        parents=[parser_common],
        help="evaluate descriptors using the model",
        formatter_class=RawTextArgumentDefaultsHelpFormatter,
        epilog=textwrap.dedent(
            """\
        examples:
            dp eval-desc -m graph.pb -s /path/to/system -o desc
        """
        ),
    )
    parser_eval_desc.add_argument(
        "-m",
        "--model",
        default="frozen_model",
        type=str,
        help="Model file or prefix. Use .pb for TensorFlow, .pth for TorchScript, "
        ".pte or .pt2 for PyTorch Exportable, or .pt for either PyTorch checkpoint.",
    )
    parser_eval_desc_subgroup = parser_eval_desc.add_mutually_exclusive_group()
    parser_eval_desc_subgroup.add_argument(
        "-s",
        "--system",
        default=".",
        type=str,
        help="The system dir. Recursively detect systems in this directory",
    )
    parser_eval_desc_subgroup.add_argument(
        "-f",
        "--datafile",
        default=None,
        type=str,
        help="The path to the datafile, each line of which is a path to one data system.",
    )
    parser_eval_desc.add_argument(
        "-o",
        "--output",
        default="desc",
        type=str,
        help="Output directory for descriptor files. Descriptors will be saved as desc/(system_name).npy",
    )
    parser_eval_desc.add_argument(
        "--dtype",
        choices=["fp32", "fp64", "native"],
        default="native",
        type=str,
        help="Output dtype for descriptors. `native` keeps the model output precision (default).",
    )
    parser_eval_desc.add_argument(
        "--task",
        "--head",
        "--model-branch",
        dest="head",
        default=None,
        type=str,
        help="Task to evaluate from a multi-task checkpoint.",
    )

    # * embedding script *************************************************************
    parser_embedding = subparsers.add_parser(
        "embed",
        parents=[parser_common],
        help="evaluate model embeddings (descriptor, atomic feature, structural feature)",
        formatter_class=RawTextArgumentDefaultsHelpFormatter,
        epilog=textwrap.dedent(
            """\
        examples:
            dp embed -m model.ckpt.pt -s /path/to/system -o embedding.hdf5
        """
        ),
    )
    parser_embedding.add_argument(
        "-m",
        "--model",
        default="model.ckpt.pt",
        type=str,
        help="Load a PyTorch or PyTorch Exportable checkpoint (.pt) or a frozen "
        "model (.pth, .pt2 or .pte).",
    )
    parser_embedding_subgroup = parser_embedding.add_mutually_exclusive_group()
    parser_embedding_subgroup.add_argument(
        "-s",
        "--system",
        default=".",
        type=str,
        help="The system dir. Recursively detect systems in this directory",
    )
    parser_embedding_subgroup.add_argument(
        "-f",
        "--datafile",
        default=None,
        type=str,
        help="The path to the datafile, each line of which is a path to one data system.",
    )
    parser_embedding.add_argument(
        "-o",
        "--output",
        default="embedding.hdf5",
        type=str,
        help="Output HDF5 file. Each system is stored as a group holding the "
        "descriptor, atomic_feature, and structural_feature datasets.",
    )
    parser_embedding.add_argument(
        "--dtype",
        choices=["fp32", "fp64", "native"],
        default="fp32",
        type=str,
        help="Output dtype for embeddings. `native` keeps the model output precision.",
    )
    parser_embedding.add_argument(
        "--task",
        "--head",
        "--model-branch",
        dest="head",
        default=None,
        type=str,
        help="(Supported backend: PyTorch, PyTorch Exportable) Task (aliases: "
        "head, model branch) to use if in multi-task mode.",
    )

    # * compress model *****************************************************************
    # Compress a model, which including tabulating the embedding-net.
    # The table is composed of fifth-order polynomial coefficients and is assembled
    # from two sub-tables. The first table takes the step(parameter) as it's uniform
    # step, while the second table takes 10 * step as it\s uniform step
    #  The range of the first table is automatically detected by deepmd-kit, while the
    # second table ranges from the first table's upper boundary(upper) to the
    # extrapolate(parameter) * upper.
    parser_compress = subparsers.add_parser(
        "compress",
        parents=[parser_log, parser_mpi_log],
        help="Compress a model",
        formatter_class=RawTextArgumentDefaultsHelpFormatter,
        epilog=textwrap.dedent(
            """\
        examples:
            dp compress
            dp --tf compress -i frozen_model.pb -o compressed_model.pb
            dp --pt compress -i frozen_model.pth -o compressed_model.pth
            dp --pt-expt compress -i frozen_model.pt2 -o compressed_model.pt2
            dp --dp compress -i frozen_model.dp -o compressed_model.dp
            dp --jax compress -i frozen_model.hlo -o compressed_model.hlo
        """
        ),
    )
    parser_compress.add_argument(
        "-i",
        "--input",
        default="frozen_model",
        type=str,
        help="Model to compress. Use .pte (default) or .pt2 for PyTorch Exportable, "
        ".pth for PyTorch, .pb for TensorFlow, a .tf2 checkpoint directory or prefix "
        "for TensorFlow2, .dp for DPModel, or .hlo or .jax for JAX.",
    )
    parser_compress.add_argument(
        "-o",
        "--output",
        default="frozen_model_compressed",
        type=str,
        help="Compressed model path. Use .pte (default) or .pt2 for PyTorch Exportable, "
        ".pth for PyTorch, .pb for TensorFlow, .savedmodeltf for TensorFlow2, "
        ".dp for DPModel, or .hlo or .jax for JAX.",
    )
    parser_compress.add_argument(
        "-s",
        "--step",
        default=0.01,
        type=float,
        help="Model compression uses fifth-order polynomials to interpolate the embedding-net. "
        "It introduces two tables with different step size to store the parameters of the polynomials. "
        "The first table covers the range of the training data, while the second table is an extrapolation of the training data. "
        "The domain of each table is uniformly divided by a given step size. "
        "And the step(parameter) denotes the step size of the first table and the second table will "
        "use 10 * step as it's step size to save the memory. "
        "Usually the value ranges from 0.1 to 0.001. "
        "Smaller step means higher accuracy and bigger model size",
    )
    parser_compress.add_argument(
        "-e",
        "--extrapolate",
        default=5,
        type=int,
        help="The domain range of the first table is automatically detected by the code: [d_low, d_up]. "
        "While the second table ranges from the first table's upper boundary(d_up) to the extrapolate(parameter) * d_up: [d_up, extrapolate * d_up]",
    )
    parser_compress.add_argument(
        "-f",
        "--frequency",
        default=-1,
        type=int,
        help="The frequency of tabulation overflow check(Whether the input environment "
        "matrix overflow the first or second table range). "
        "By default do not check the overflow",
    )
    parser_compress.add_argument(
        "-c",
        "--checkpoint-folder",
        type=str,
        default="model-compression",
        help="path to checkpoint folder",
    )
    parser_compress.add_argument(
        "-t",
        "--training-script",
        type=str,
        default=None,
        help="The training script of the input frozen model",
    )
    parser_compress.add_argument(
        "--recompute-min-nbor-dist",
        action="store_true",
        help="(Supported backend: PyTorch Exportable) Ignore the minimal neighbor "
        "distance saved in the model and recompute it from the training data. "
        "Requires -t,--training-script. Only applies to models whose compression "
        "consumes the statistic; it is ignored for a model that tabulates over an "
        "analytically bounded domain",
    )
    parser_compress.add_argument(
        "--task",
        "--head",
        "--model-branch",
        dest="head",
        default=None,
        type=str,
        help="Task to compress from a multi-task model. For PyTorch Exportable, "
        "select the task with freeze --compress --task NAME.",
    )

    for command in (parser_frz, parser_compress):
        command.add_argument(
            "--fitting-precision",
            choices=tuple(FITTING_PRODUCTS),
            default=argparse.SUPPRESS,
            help="Explicit modes require a compressed CUDA DPA4C .pt2 model. "
            "The default auto uses six split FP16 products with FP32 accumulation "
            "on supported CUDA targets and FP32 otherwise. Use fp32 to disable "
            "the split or fp16x3 or fp16x6 to require it.",
        )

    # * print docs script **************************************************************
    parsers_doc = subparsers.add_parser(
        "doc-train-input",
        parents=[parser_common],
        help="print the documentation (in rst format) of input training parameters.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parsers_doc.add_argument(
        "--out-type",
        default="rst",
        choices=["rst", "json", "json_schema"],
        type=str,
        help="The output type",
    )
    parsers_doc.add_argument(
        "--multi-task",
        action="store_true",
        help="Print the documentation of multi-task training input parameters.",
    )

    # * make model deviation ***********************************************************
    parser_model_devi = subparsers.add_parser(
        "model-devi",
        parents=[parser_common],
        help="calculate model deviation",
        formatter_class=RawTextArgumentDefaultsHelpFormatter,
        epilog=textwrap.dedent(
            """\
        examples:
            dp model-devi -m graph.000.pb graph.001.pb graph.002.pb graph.003.pb -s ./data -o model_devi.out
        """
        ),
    )
    parser_model_devi.add_argument(
        "-m",
        "--models",
        default=["graph.000", "graph.001", "graph.002", "graph.003"],
        nargs="+",
        type=str,
        help="Model files or prefixes. Use .pb for TensorFlow, .pth for TorchScript, "
        ".pte or .pt2 for PyTorch Exportable, or .pt for either PyTorch checkpoint.",
    )
    parser_model_devi.add_argument(
        "-s",
        "--system",
        default=".",
        type=str,
        help="The system directory. Recursively detect systems in this directory.",
    )
    parser_model_devi.add_argument(
        "-S", "--set-prefix", action=DeprecateAction, help="Deprecated argument."
    )
    parser_model_devi.add_argument(
        "-o",
        "--output",
        default="model_devi.out",
        type=str,
        help="The output file for results of model deviation",
    )
    parser_model_devi.add_argument(
        "-f",
        "--frequency",
        default=1,
        type=int,
        help="The trajectory frequency of the system",
    )
    parser_model_devi.add_argument(
        "--real_error",
        action="store_true",
        default=False,
        help="Calculate the RMS real error of the model. The real data should be given in the systems.",
    )
    parser_model_devi.add_argument(
        "--atomic",
        action="store_true",
        default=False,
        help="Print the force model deviation of each atom.",
    )
    parser_model_devi.add_argument(
        "--relative",
        type=float,
        help="Calculate the relative model deviation of force. The level parameter for computing the relative model deviation of the force should be given.",
    )
    parser_model_devi.add_argument(
        "--relative_v",
        type=float,
        help="Calculate the relative model deviation of virial. The level parameter for computing the relative model deviation of the virial should be given.",
    )

    # * convert models
    parser_transform = subparsers.add_parser(
        "convert-from",
        parents=[parser_log],
        help="(Supported backend: TensorFlow) convert lower model version to supported version",
        formatter_class=RawTextArgumentDefaultsHelpFormatter,
        epilog=textwrap.dedent(
            """\
        examples:
            dp convert-from -i graph.pb -o graph_new.pb
            dp convert-from auto -i graph.pb -o graph_new.pb
            dp convert-from 1.0 -i graph.pb -o graph_new.pb
        """
        ),
    )
    parser_transform.add_argument(
        "FROM",
        nargs="?",
        default="auto",
        type=str,
        choices=["auto", "0.12", "1.0", "1.1", "1.2", "1.3", "2.0", "pbtxt"],
        help="The original model compatibility",
    )
    parser_transform.add_argument(
        "-i",
        "--input-model",
        default="frozen_model.pb",
        type=str,
        help="the input model",
    )
    parser_transform.add_argument(
        "-o",
        "--output-model",
        default="convert_out.pb",
        type=str,
        help="the output model\nIf OUTPUT_MODEL ends with '.pbtxt', the provided model will be converted to pbtxt format, without version conversion.",
    )

    # neighbor_stat
    parser_neighbor_stat = subparsers.add_parser(
        "neighbor-stat",
        parents=[parser_common],
        help="Calculate neighbor statistics",
        formatter_class=RawTextArgumentDefaultsHelpFormatter,
        epilog=textwrap.dedent(
            """\
        examples:
            dp neighbor-stat -s data -r 6.0 -t O H
        """
        ),
    )
    parser_neighbor_stat.add_argument(
        "-s",
        "--system",
        default=".",
        type=str,
        help="The system dir. Recursively detect systems in this directory",
    )
    parser_neighbor_stat.add_argument(
        "-r",
        "--rcut",
        type=float,
        required=True,
        help="cutoff radius",
    )
    parser_neighbor_stat.add_argument(
        "-t",
        "--type-map",
        type=str,
        nargs="+",
        required=False,
        help="Type map. If not provided, the type map of data will be used.",
    )
    parser_neighbor_stat.add_argument(
        "--mixed-type",
        "--one-type",
        action="store_true",
        default=False,
        help="treat all types as a single type. Used with se_atten descriptor.",
    )

    # change_bias
    parser_change_bias = subparsers.add_parser(
        "change-bias",
        parents=[parser_log],
        help="Change model out bias according to the input data.",
        formatter_class=RawTextArgumentDefaultsHelpFormatter,
        epilog=textwrap.dedent(
            """\
        examples:
            dp --pt change-bias model.pt -s data -n 10 -m change
            dp --tf change-bias model.ckpt -s data -n 10 -m change
        """
        ),
    )
    parser_change_bias.add_argument(
        "INPUT",
        help="The input model file. The --pt-expt backend requires a .pt training checkpoint.",
    )
    parser_change_bias_source = parser_change_bias.add_mutually_exclusive_group()
    parser_change_bias_source.add_argument(
        "-s",
        "--system",
        default=".",
        type=str,
        help="The system dir. Recursively detect systems in this directory",
    )
    parser_change_bias_source.add_argument(
        "-f",
        "--datafile",
        default=None,
        type=str,
        help="The path to the datafile, each line of which is a path to one data system.",
    )
    parser_change_bias_source.add_argument(
        "-b",
        "--bias-value",
        default=None,
        type=float,
        nargs="+",
        help="The user defined value for each type in the type_map of the model, split with spaces.\n"
        "For example, '-93.57 -187.1' for energy bias of two elements. "
        "Only supports energy bias changing.",
    )
    parser_change_bias.add_argument(
        "-n",
        "--numb-batch",
        default=0,
        type=int,
        help="The number of frames for bias changing in one data system. 0 means all data.",
    )
    parser_change_bias.add_argument(
        "-m",
        "--mode",
        type=str,
        default="change",
        choices=["change", "set"],
        help="The mode for changing energy bias: \n"
        "change (default) : perform predictions using input model on target dataset, "
        "and do least square on the errors to obtain the target shift as bias.\n"
        "set : directly use the statistic bias in the target dataset.",
    )
    parser_change_bias.add_argument(
        "-o",
        "--output",
        default=None,
        type=str,
        help="The model after changing bias.",
    )
    parser_change_bias.add_argument(
        "--task",
        "--head",
        "--model-branch",
        dest="model_branch",
        type=str,
        default=None,
        help="Task (aliases: head, model branch) chosen for changing bias if multi-task model.",
    )

    # * merge an MoE model ****************************************************************
    parser_moe_merge = subparsers.add_parser(
        "moe-merge",
        parents=[parser_log],
        help="(Supported backend: PyTorch Exportable) Merge the experts of an MoE "
        "model for one scenario.",
        formatter_class=RawTextArgumentDefaultsHelpFormatter,
        epilog=textwrap.dedent(
            """\
        examples:
            dp --pt-expt moe-merge model.ckpt.pt -o plain.pt
            dp --pt-expt moe-merge model.ckpt.pt --elements H C N O -o merged.pt
            dp --pt-expt moe-merge model.ckpt.pt --elements all --charge-spin 0 1 -o merged.pt
            dp --pt-expt moe-merge model.ckpt.pt --task water -o plain.pt
        """
        ),
    )
    parser_moe_merge.add_argument(
        "INPUT", help="The training checkpoint of the MoE model"
    )
    parser_moe_merge.add_argument(
        "--elements",
        nargs="+",
        default=None,
        help="Elements that keep weights of their own in the merged model, or "
        "`all` alone for every element that has them. The other elements use "
        "the weights shared by all elements. Default: no element, which gives "
        "a model without MoE.",
    )
    parser_moe_merge.add_argument(
        "--charge-spin",
        nargs=2,
        type=float,
        default=None,
        help="Frame charge and spin multiplicity of the scenario, for a model "
        "whose router reads them. Default: the default of the model.",
    )
    parser_moe_merge.add_argument(
        "--task",
        "--head",
        "--model-branch",
        dest="head",
        default=None,
        type=str,
        help="Task (aliases: head, model branch) to merge if multi-task; it is "
        "the task of the merged model.",
    )
    parser_moe_merge.add_argument(
        "-o",
        "--output",
        default="merged.pt",
        type=str,
        help="The checkpoint of the merged model, which holds its weights.",
    )

    # --version
    parser.add_argument(
        "--version", action="version", version=f"DeePMD-kit v{__version__}"
    )

    # * train nvnmd script ******************************************************************
    parser_train_nvnmd = subparsers.add_parser(
        "train-nvnmd",
        parents=[parser_log],
        help="(Supported backend: TensorFlow) train nvnmd model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=textwrap.dedent(
            """\
        examples:
            dp train-nvnmd input_cnn.json -s s1
            dp train-nvnmd input_qnn.json -s s2
            dp train-nvnmd input_cnn.json -s s1 --restart model.ckpt
            dp train-nvnmd input_cnn.json -s s2 --init-model model.ckpt
        """
        ),
    )
    parser_train_nvnmd.add_argument(
        "INPUT", help="the input parameter file in json format"
    )
    parser_train_nvnmd.add_argument(
        "-i",
        "--init-model",
        type=str,
        default=None,
        help="Initialize the model by the provided path prefix of checkpoint files.",
    )
    parser_train_nvnmd.add_argument(
        "-r",
        "--restart",
        type=str,
        default=None,
        help="Restart the training from the provided prefix of checkpoint files.",
    )
    parser_train_nvnmd.add_argument(
        "-s",
        "--step",
        default="s1",
        type=str,
        choices=["s1", "s2"],
        help="steps to train model of NVNMD: s1 (train CNN), s2 (train QNN)",
    )
    parser_train_nvnmd.add_argument(
        "--skip-neighbor-stat",
        action="store_true",
        help="Skip calculating neighbor statistics. Sel checking, automatic sel, and model compression will be disabled.",
    )

    # gui
    parser_gui = subparsers.add_parser(
        "gui",
        parents=[parser_common],
        help="Serve DP-GUI.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser_gui.add_argument(
        "-p",
        "--port",
        type=int,
        default=6042,
        help="The port to serve DP-GUI on.",
    )
    parser_gui.add_argument(
        "--bind_all",
        action="store_true",
        help=(
            "Serve on all public interfaces. This will expose your DP-GUI instance "
            "to the network on both IPv4 and IPv6 (where available)."
        ),
    )

    # convert_backend
    parser_convert_backend = subparsers.add_parser(
        "convert-backend",
        parents=[parser_common],
        help="Convert model to another backend.",
        formatter_class=RawTextArgumentDefaultsHelpFormatter,
        epilog=textwrap.dedent(
            """\
        examples:
            dp convert-backend model.pb model.pth
            dp convert-backend model.pb model.dp
        """
        ),
    )
    parser_convert_backend.add_argument("INPUT", help="The input model file.")
    parser_convert_backend.add_argument("OUTPUT", help="The output model file.")
    parser_convert_backend.add_argument(
        "--atomic-virial",
        action="store_true",
        default=False,
        help="Include the per-atom virial correction for a fixed-size neighbor "
        "list in .pt2 or .pte output. Graph models include per-atom virials "
        "automatically. Forces and the total virial do not require this option.",
    )

    # * show model ******************************************************************
    parser_show = subparsers.add_parser(
        "show",
        parents=[parser_common],
        help="Show the information of a model",
        formatter_class=RawTextArgumentDefaultsHelpFormatter,
        epilog=textwrap.dedent(
            """\
        examples:
            dp --pt show model.pt model-branch type-map descriptor fitting-net
            dp --pt show frozen_model.pth type-map descriptor fitting-net
        """
        ),
    )
    parser_show.add_argument(
        "INPUT", help="The input checkpoint file or frozen model file"
    )
    parser_show.add_argument(
        "ATTRIBUTES",
        choices=[
            "model-branch",
            "type-map",
            "descriptor",
            "fitting-net",
            "size",
            "observed-type",
            "serialization-tree",
        ],
        nargs="+",
    )

    # pretrained
    parser_pretrained = subparsers.add_parser(
        "pretrained",
        parents=[parser_common],
        help="Manage builtin pretrained models",
        formatter_class=RawTextArgumentDefaultsHelpFormatter,
    )
    pretrained_subparsers = parser_pretrained.add_subparsers(
        dest="pretrained_command",
        required=True,
    )
    parser_pretrained_download = pretrained_subparsers.add_parser(
        "download",
        help="Download one pretrained model",
    )

    parser_pretrained_download.add_argument(
        "MODEL",
        choices=available_model_names(),
        help="Pretrained model name",
    )
    parser_pretrained_download.add_argument(
        "--cache-dir",
        default=None,
        type=str,
        help="Optional cache directory for pretrained model files",
    )

    parser.epilog += "\nDiscover bundled workflow guides: dp skills list."
    guidance = workflow_help("deepmd-train")
    if guidance:
        parser_train.epilog = (parser_train.epilog or "") + "\n" + guidance
    return parser


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    """Parse arguments and convert argument strings to objects.

    Parameters
    ----------
    args : list[str]
        list of command line arguments, main purpose is testing default option None
        takes arguments from sys.argv

    Returns
    -------
    argparse.Namespace
        the populated namespace
    """
    parser = main_parser()
    parsed_args = parser.parse_args(args=args)
    backend = BACKEND_TABLE[parsed_args.backend]
    if hasattr(parsed_args, "fitting_precision") and backend != "pytorch-exportable":
        parser.error(f"{parsed_args.command} --fitting-precision requires --pt-expt")
    if parsed_args.command == "freeze":
        if backend != "pytorch-exportable":
            for requested, option in (
                (hasattr(parsed_args, "lower_kind"), "--lower-kind"),
                (parsed_args.compress, "--compress"),
                (parsed_args.no_comm_artifact, "--single-rank/--no-comm-artifact"),
            ):
                if requested:
                    parser.error(
                        f"freeze {option} requires --pt-expt (PyTorch Exportable)"
                    )
        if parsed_args.hessian and backend != "jax":
            parser.error("freeze --hessian requires --jax")
        if backend != "tensorflow" and (
            parsed_args.node_names is not None or parsed_args.nvnmd_weight is not None
        ):
            parser.error("freeze --node-names and --nvnmd-weight require --tf")
        parsed_args.lower_kind = getattr(parsed_args, "lower_kind", "auto")
    elif parsed_args.command == "compress":
        if parsed_args.recompute_min_nbor_dist and backend != "pytorch-exportable":
            parser.error("compress --recompute-min-nbor-dist requires --pt-expt")
    elif parsed_args.command == "train" and backend == "tensorflow":
        if parsed_args.force_load:
            parser.error("train --force-load requires --pt or --pd")
    if parsed_args.command is None:
        parser.print_help()
    elif parsed_args.command != "skills":
        parsed_args.log_level = get_ll(parsed_args.log_level)

    return parsed_args


def main(args: list[str] | None = None) -> None:
    """DeePMD-kit new entry point.

    Parameters
    ----------
    args : list[str]
        list of command line arguments, main purpose is testing default option None
        takes arguments from sys.argv

    Raises
    ------
    RuntimeError
        if no command was input
    """
    args = parse_args(args=args)

    if args.command == "skills":
        run_skills(args)
        return

    if args.command is None:
        return
    if vars(args).pop("_common", False):
        from deepmd.entrypoints.main import main as deepmd_main
    else:
        deepmd_main = BACKENDS[args.backend]().entry_point_hook

    deepmd_main(args)
