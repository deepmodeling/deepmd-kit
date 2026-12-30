# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training input documentation and schema generation."""

import argparse

from .arguments import (
    command,
)


def add_command(commands: argparse._SubParsersAction) -> None:
    """Bind training input documentation to the configuration schema."""
    parser = command(
        commands,
        "doc-train-input",
        _doc,
        "Print the training input reference or a validation schema.",
        example="dp doc-train-input --out-type json_schema > schema.json",
    )
    parser.add_argument(
        "--out-type",
        default="rst",
        choices=("rst", "json", "json_schema"),
        help="Write reStructuredText (default), argument definitions (json) "
        "or a JSON Schema (json_schema).",
    )
    parser.add_argument(
        "--multi-task",
        action="store_true",
        help="Describe the model and data dictionaries for multi-task training.",
    )


def _doc(args: argparse.Namespace) -> None:
    from deepmd.utils.argcheck import (
        gen_doc,
        gen_json,
        gen_json_schema,
    )

    render = {"rst": gen_doc, "json": gen_json, "json_schema": gen_json_schema}
    print(render[args.out_type](multi_task=args.multi_task))  # noqa: T201
