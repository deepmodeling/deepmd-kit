# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training input documentation and schema generation."""

import argparse
from typing import (
    Any,
)

from .arguments import (
    command,
)


def add_command(commands: argparse._SubParsersAction) -> None:
    """Bind training input documentation to the configuration schema."""
    parser = command(
        commands,
        "doc-train-input",
        _doc,
        "Print training input documentation or schema.",
    )
    parser.add_argument(
        "--out-type",
        default="rst",
        choices=("rst", "json", "json_schema"),
        help="Output format.",
    )
    parser.add_argument(
        "--multi-task", action="store_true", help="Describe multi-task inputs."
    )


def _doc(args: argparse.Namespace) -> None:
    doc_train_input(out_type=args.out_type, multi_task=args.multi_task)


def doc_train_input(
    *, out_type: str = "rst", multi_task: bool = False, **kwargs: Any
) -> None:
    """Print the documentation or schema for a training input."""
    from deepmd.utils.argcheck import (
        gen_doc,
        gen_json,
        gen_json_schema,
    )

    if out_type == "rst":
        doc_str = gen_doc(make_anchor=True, multi_task=multi_task)
    elif out_type == "json":
        doc_str = gen_json(multi_task=multi_task)
    elif out_type == "json_schema":
        doc_str = gen_json_schema(multi_task=multi_task)
    else:
        raise RuntimeError(f"Unsupported out type {out_type}")
    print(doc_str)  # noqa: T201
