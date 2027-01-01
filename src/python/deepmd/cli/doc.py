# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training input documentation and schema generation."""

from __future__ import (
    annotations,
)

import json
from typing import (
    TYPE_CHECKING,
    Any,
)

if TYPE_CHECKING:
    import argparse

    from dargs import Argument

from .arguments import (
    command,
    configure_logging,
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
        help="Write the reStructuredText reference with installed model presets "
        "(rst, default), argument definitions (json) or a JSON Schema (json_schema).",
    )
    parser.add_argument(
        "--multi-task",
        action="store_true",
        help="Describe the model and data dictionaries for multi-task training.",
    )


def _doc(args: argparse.Namespace) -> None:
    configure_logging(args)

    render = {"rst": gen_doc, "json": gen_json, "json_schema": gen_json_schema}
    print(render[args.out_type](multi_task=args.multi_task))  # noqa: T201


def _document_fields(field: Argument) -> None:
    """Present only canonical names in the command and website reference."""
    field.alias = ()
    for child in field.sub_fields.values():
        _document_fields(child)
    for variant in field.sub_variants.values():
        variant.choice_alias.clear()
        for choice in variant.choice_dict.values():
            _document_fields(choice)


def gen_args(multi_task: bool = False) -> list[Argument]:
    """Collect the documented fields without changing the accepted input syntax."""
    from deepmd.train.input import (
        training_arguments,
    )

    sections = training_arguments(multi_task)
    for section in sections:
        _document_fields(section)
    return sections


def gen_args_multi_task() -> Argument:
    """Generate multi-task arguments."""
    from dargs import (
        Argument,
    )

    return Argument(
        "multi-task",
        dict,
        sub_fields=gen_args(multi_task=True),
        doc="Multi-task arguments.",
    )


def gen_preset_doc() -> str:
    """Describe model presets and overrides for online and offline references."""
    from deepmd.config.preset_data import (
        MODEL_PRESETS,
    )

    names = ", ".join(f"``{name}``" for name in MODEL_PRESETS)
    return (
        "Set ``model.preset`` to select an architecture by case-insensitive name. "
        "A preset supplies model settings only. Explicit lists, including "
        "``type_map``, replace entire lists. Override individual ``descriptor`` and "
        "``fitting_net`` fields by keeping the component type or using an alias "
        "of that type. Changing the type replaces the entire component. "
        "When a preset sets a per-block schedule such as ``l_schedule``, "
        "that schedule takes precedence over ``n_blocks`` and ``lmax``; "
        "override the schedule (and matching per-block lists) or set it to "
        "``null`` to change depth or degree. "
        "A preset beside ``model_dict`` supplies defaults for all tasks and for "
        "descriptors and fitting networks referenced in ``shared_dict``. "
        "Individual tasks can select their own presets. On restart, "
        "a task using a preset takes its defaults from the checkpoint, "
        "then applies explicit overrides from the input. "
        "Check ``out.json`` for the resolved settings. "
        f"Installed presets are {names}."
    )


def gen_doc(
    *,
    make_anchor: bool = True,
    make_link: bool = True,
    multi_task: bool = False,
    **kwargs: Any,
) -> str:
    """Render the input argument documentation as reStructuredText."""
    sections = (
        section.gen_doc(
            make_anchor=make_anchor or make_link, make_link=make_link, **kwargs
        )
        for section in gen_args(multi_task=multi_task)
    )
    return "\n\n".join((gen_preset_doc(), *sections))


def gen_json(multi_task: bool = False) -> str:
    """Serialize the training input definitions."""
    from dargs import (
        ArgumentEncoder,
    )

    return json.dumps(gen_args(multi_task=multi_task), cls=ArgumentEncoder)


def gen_json_schema(multi_task: bool = False) -> str:
    """Generate a JSON Schema that accepts unexpanded presets and data groups."""
    from dargs import (
        Argument,
    )
    from dargs.json_schema import (
        generate_json_schema,
    )

    from deepmd import (
        __version__,
    )
    from deepmd.config.schema import (
        with_loss_schema,
        with_model_presets,
        with_training_schema,
    )
    from deepmd.train.input import (
        training_arguments,
    )

    arg = Argument(
        "DeePMD-kit",
        dict,
        training_arguments(multi_task),
        doc=f"DeePMD-kit {__version__}",
    )
    schema = with_loss_schema(
        with_training_schema(generate_json_schema(arg), multi_task),
        multi_task,
    )
    model_schema = schema["properties"]["model"]
    if multi_task:
        model_schema = model_schema["properties"]["model_dict"]["items"]
    return json.dumps(with_model_presets(schema, model_schema, multi_task))
