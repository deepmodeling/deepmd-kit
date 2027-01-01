# SPDX-License-Identifier: LGPL-3.0-or-later
"""JSON Schema for training inputs before preset expansion."""

import json
import re
from typing import (
    Any,
)

from dargs import (
    Argument,
)
from dargs.json_schema import (
    generate_json_schema,
)

from deepmd import (
    __version__,
)
from deepmd.config.task_names import (
    RANDOM_HEAD,
)
from deepmd.dpmodel.assembly.sharing import (
    LONG_RANGE_COMPONENTS,
    MODEL_COMPONENTS,
    SHARED_COMPONENTS,
    SHARED_ENTRIES,
)
from deepmd.dpmodel.definition.constraints import (
    TASK_OPTIONS,
)
from deepmd.dpmodel.definition.names import (
    DPA4_DESCRIPTOR_TYPES,
)
from deepmd.dpmodel.definition.preset_data import (
    MODEL_PRESETS,
)
from deepmd.dpmodel.options.model.spin import (
    DEFAULT_SPIN_SCHEME,
)
from deepmd.train.options.loss import (
    ENERGY_LOSS_FUNCTIONS,
)
from deepmd.train.options.training import (
    EPOCH_ALIASES,
    STEP_ALIASES,
    ZERO_STAGES,
)


def training_schema(sections: list[Argument]) -> dict[str, Any]:
    """Build a JSON Schema from the single-task or multi-task training declarations."""
    root = Argument("DeePMD-kit", dict, sections, doc=f"DeePMD-kit {__version__}")
    schema = generate_json_schema(root)
    _section_schema(schema)
    fields = schema["properties"]
    fields["$schema"] = {"type": "string"}
    multi_task = "model_dict" in fields["model"]["properties"]
    _training_options(fields["training"], multi_task)
    _loss_options(fields, multi_task)
    _model_presets(schema, multi_task)
    return schema


def _section_schema(section: dict[str, Any], *, variant: bool = False) -> None:
    """Restrict each structured input to the fields of its selected variant.

    Variant clauses contribute fields to their parent object. Only that
    object can reject unevaluated keys. Mappings without declared fields
    hold user-defined names and remain open.
    """
    if not variant and section.get("properties"):
        section.update(patternProperties={"^_": {}}, unevaluatedProperties=False)
    for clause in section.get("allOf", ()):
        if "if" not in clause:
            continue
        condition = clause["if"]
        # When the tag is omitted, all spellings of the default choice
        # match. Group them so the default fields remain active.
        cases = condition.pop("oneOf")
        flag = next(iter(cases[0]["properties"]))
        tags = [case["properties"][flag]["const"] for case in cases]
        condition["properties"] = {flag: {"enum": tags}}
        _section_schema(clause["then"], variant=True)
    for field in section.get("properties", {}).values():
        _section_schema(field)
    # dargs can emit a repeated mapping's value under ``items``. A declaration
    # accepting both arrays and mappings shares one value schema.
    value = section.get("items", section.get("additionalProperties"))
    if value is not None:
        _section_schema(value)
        if "object" in section["type"]:
            section["additionalProperties"] = value
        if "array" not in section["type"]:
            section.pop("items", None)


def _training_options(training: dict[str, Any], multi_task: bool) -> None:
    """Describe scalar budgets, per-task values and training data groups."""
    options = training["properties"]
    options["zero_stage"].update(type="integer", enum=list(ZERO_STAGES))
    options["acc_freq"]["const"] = 1
    steps = ("numb_steps", *STEP_ALIASES)
    for key in steps:
        options[key].update(type="integer", minimum=0)
    if multi_task:
        options["model_prob"]["additionalProperties"] = {"type": "number", "minimum": 0}
        options["num_epoch_dict"]["additionalProperties"] = {
            "type": "number",
            "exclusiveMinimum": 0,
        }
        epochs = {
            "required": ["num_epoch_dict"],
            "properties": {"num_epoch_dict": {"minProperties": 1}},
        }
        training["if"] = epochs
        training["then"] = {"properties": {"model_prob": {"maxProperties": 0}}}
    else:
        names = ("numb_epoch", *EPOCH_ALIASES)
        for key in names:
            options[key]["exclusiveMinimum"] = 0
        epochs = {"anyOf": [{"required": [key]} for key in names]}
    # Equal spellings in the same budget group can coexist. Only resolution
    # compares their values, since JSON Schema cannot compare sibling fields.
    training["oneOf"] = [{"anyOf": [{"required": [key]} for key in steps]}, epochs]
    if multi_task:
        training = options["data_dict"]["additionalProperties"]
    data = training["properties"]["training_data"]
    data["items"] = {**data, "type": "object"}
    data["minItems"] = 1
    data["properties"]["prob"].update(minimum=0, maximum=1)
    for name in ("training_data", "validation_data"):
        section = training["properties"][name]
        section["properties"]["batch_size"].update(
            type=["integer", "string", "array"],
            minimum=1,
            minItems=1,
            items={"type": "integer", "minimum": 1},
        )


def _loss_options(sections: dict[str, Any], multi_task: bool) -> None:
    """Validate loss entries in single-task and keyed multi-task schemas."""
    if multi_task:
        loss_dict = sections["loss_dict"]
        loss_dict["minProperties"] = 1
        loss = loss_dict["additionalProperties"]
    else:
        loss = sections["loss"]
    for clause in loss["allOf"]:
        kind = clause["if"]["properties"]["type"]["enum"][0]
        if kind not in ENERGY_LOSS_FUNCTIONS:
            continue
        fields = clause["then"]["properties"]
        fields["loss_func"]["enum"] = list(ENERGY_LOSS_FUNCTIONS[kind])
        if "huber_delta" in fields:
            fields["huber_delta"].update(
                exclusiveMinimum=0,
                minItems=3,
                maxItems=3,
                items={"type": "number", "exclusiveMinimum": 0},
            )


def _name_pattern(names: list[str]) -> str:
    """Match complete names case-insensitively with ECMA-262 syntax."""
    alternatives = [
        "".join(
            f"[{char.lower()}{char.upper()}]"
            if char.isalpha()
            else f"[{re.escape(char)}]"
            for char in name
        )
        for name in names
    ]
    # Unlike '$', the final assertion also excludes a trailing newline.
    return "^(?:" + "|".join(alternatives) + r")(?![\s\S])"


def _reference_pattern(name: str) -> str:
    """Only shared components can specify a parameter sharing level."""
    level = r"(?::\d+)?" if name in SHARED_COMPONENTS else ""
    return r"^[^:]+" + level + r"(?![\s\S])"


def _allow_reference(field: dict[str, Any], name: str) -> dict[str, Any]:
    reference = {"type": "string", "pattern": _reference_pattern(name)}
    return {"anyOf": [field, reference]}


def _shared_child_schema(model: dict[str, Any]) -> None:
    """Allow named children in a task's hybrid descriptor and latent-charge term."""
    for variant in model["allOf"]:
        fields = variant.get("then", {}).get("properties", {})
        descriptor = fields.get("descriptor", {})
        for clause in descriptor.get("allOf", ()):
            if (
                "if" in clause
                and "hybrid" in clause["if"]["properties"]["type"]["enum"]
            ):
                children = clause["then"]["properties"]["list"]
                children["items"] = _allow_reference(children["items"], "descriptor")
        for clause in fields.get("long_range", {}).get("allOf", ()):
            if (
                "if" in clause
                and "latent_charge" in clause["if"]["properties"]["type"]["enum"]
            ):
                terms = clause["then"]["properties"]
                for name in LONG_RANGE_COMPONENTS:
                    terms[name] = _allow_reference(terms[name], f"long_range.{name}")


def _with_defaults(
    schema: dict[str, Any],
    defaults: dict[str, Any],
    ref: str,
    *,
    merge_regions: bool = True,
    multi_task: bool = False,
) -> dict[str, Any]:
    """Validate overrides while accounting for fields supplied by a preset.

    Model regions inherit missing fields; descriptor and fitting overrides
    merge one level only. Other nested objects retain their full contracts.
    Variant conditions use the inherited tag only when the input omits it.
    Unchanged field definitions are referenced to keep the schema compact.
    """
    result = {
        key: value
        for key, value in schema.items()
        if key not in ("properties", "required", "allOf")
    }
    properties = {}
    for name, field in schema.get("properties", {}).items():
        pointer = ref + "/properties/" + name.replace("~", "~0").replace("/", "~1")
        if merge_regions and name in ("descriptor", "fitting_net"):
            properties[name] = _with_defaults(
                field, defaults.get(name, {}), pointer, merge_regions=False
            )
        elif name == "type" and name in defaults:
            properties[name] = {**field, "default": defaults[name]}
        else:
            properties[name] = {"$ref": pointer}
        if multi_task and merge_regions and name in SHARED_ENTRIES:
            properties[name] = _allow_reference(properties[name], name)
    result["properties"] = properties
    result["required"] = [
        name for name in schema.get("required", []) if name not in defaults
    ]
    conditions = []
    for index, clause in enumerate(schema.get("allOf", [])):
        pointer = f"{ref}/allOf/{index}"
        if "if" in clause:
            condition = clause["if"]
            flag = next(iter(condition["properties"]))
            if flag in defaults:
                tags = condition["properties"][flag]["enum"]
                condition = {
                    **condition,
                    "required": [] if defaults[flag] in tags else [flag],
                }
            conditions.append(
                {
                    "if": condition,
                    "then": _with_defaults(
                        clause["then"],
                        defaults,
                        pointer + "/then",
                        merge_regions=merge_regions,
                        multi_task=multi_task,
                    ),
                }
            )
        elif not any(
            name in defaults
            for choice in clause["oneOf"]
            for name in choice["required"]
        ):
            conditions.append({"$ref": pointer})
    if conditions:
        result["allOf"] = conditions
    return result


def _when_preset(
    choices: list[tuple[list[str], dict[str, Any]]],
    fallback: dict[str, Any],
) -> dict[str, Any]:
    """Select the matching preset schema, or the caller's inherited default."""
    return {
        "if": {"required": ["preset"]},
        "then": {
            "allOf": [
                {
                    "if": {
                        "properties": {
                            "preset": {
                                "type": "string",
                                "pattern": _name_pattern(names),
                            }
                        }
                    },
                    "then": selected,
                }
                for names, selected in choices
            ]
        },
        "else": fallback,
    }


def _model_selector(
    choices: list[tuple[list[str], dict[str, Any]]],
    fallback: dict[str, Any],
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"preset": {"$ref": "#/$defs/model_preset_name"}},
        "patternProperties": {"^_": {}},
        "unevaluatedProperties": False,
        **_when_preset(choices, fallback),
    }


def _linear_model_schema(model: dict[str, Any]) -> None:
    """Close inline terms to their declared fields and require a summed bridge.

    dargs leaves unknown fields open in JSON Schema. The child variant
    evaluates the fields of the selected term, including its aliases.
    """
    clause = next(
        clause
        for clause in model["allOf"]
        if "models" in clause.get("then", {}).get("properties", {})
    )
    linear = clause["then"]
    fields = linear["properties"]
    terms = fields["models"]
    terms["minItems"] = 1
    terms["items"]["properties"]["type_map"] = model["properties"]["type_map"]
    # Task settings on a child apply only to the unique learned term.
    task_fields = {
        key: value for key, value in model["properties"].items() if key in TASK_OPTIONS
    }
    terms["items"].update(
        {
            "if": {"required": ["descriptor"]},
            "then": {"properties": task_fields},
        }
    )
    terms["if"] = {
        "contains": {"required": ["descriptor"]},
        "minContains": 2,
    }
    terms["then"] = {
        "items": {"not": {"anyOf": [{"required": [key]} for key in task_fields]}}
    }
    fields["weights"]["oneOf"] = [
        {"enum": ["sum", "mean"]},
        {"type": "array", "items": {"type": "number"}, "minItems": 1},
    ]
    linear["not"] = {
        "anyOf": [
            {"required": [key]} for key in ("shared_dict", "use_srtab", "long_range")
        ]
    }
    inner = {"required": ["type"], "properties": {"type": {"const": "inner_potential"}}}
    linear["if"] = {"properties": {"models": {"contains": inner}}}
    learned = {
        "required": ["descriptor"],
        "properties": {
            "descriptor": {
                "properties": {"type": {"enum": list(DPA4_DESCRIPTOR_TYPES)}}
            }
        },
    }
    linear["then"] = {
        "properties": {
            "weights": {"const": "sum"},
            "models": {"minItems": 2, "maxItems": 2, "contains": learned},
        }
    }


def _spin_offsets(model: dict[str, Any]) -> None:
    """Limit a hybrid-wide distance offset to virtual-site spin models."""
    hybrid = {
        "type": "object",
        "required": ["type", "env_protection"],
        "properties": {
            "type": {"const": "hybrid"},
        },
    }
    spin = {
        "type": "object",
        "properties": {"scheme": {"pattern": _name_pattern([DEFAULT_SPIN_SCHEME])}},
    }
    model["if"] = {
        "required": ["descriptor"],
        "properties": {"descriptor": hybrid},
    }
    model["then"] = {
        "required": ["spin"],
        "properties": {
            "spin": spin,
            "descriptor": {"properties": {"env_protection": {"minimum": 0}}},
        },
    }


def _model_presets(schema: dict[str, Any], multi_task: bool) -> None:
    """Accept preset names and partial overrides alongside ordinary models."""
    model = schema["properties"]["model"]
    model_schema = (
        model["properties"]["model_dict"]["additionalProperties"]
        if multi_task
        else model
    )
    # A model selector also evaluates the preset and inherited fields.
    # Check unknown fields on the selector, after those choices are made.
    base = {
        key: value
        for key, value in model_schema.items()
        if key not in ("patternProperties", "unevaluatedProperties")
    }
    reserved = {"pattern": _name_pattern([RANDOM_HEAD])}
    base["properties"]["type_map"].update(
        items={"type": "string"}, minItems=1, uniqueItems=True
    )
    base["properties"]["finetune_head"]["pattern"] = r"\S"
    _linear_model_schema(base)
    _spin_offsets(base)
    if multi_task:
        base["properties"]["model_branch_alias"].update(
            items={"type": "string", "pattern": r"\S", "not": reserved},
            uniqueItems=True,
        )
        _shared_child_schema(base)
        branches = {
            "type": "object",
            "minProperties": 1,
            "propertyNames": {"pattern": r"^[^.]*[^\s.][^.]*$", "not": reserved},
            "description": model["properties"]["model_dict"].get("description", ""),
        }
        model["properties"]["model_dict"] = branches
    else:
        base["properties"]["task"].update(
            {"pattern": r"\S", "not": {"type": "string", **reserved}}
        )

    names = sorted(MODEL_PRESETS)
    definitions = {
        "model": base,
        "model_preset_name": {
            "description": "Named model architecture. Explicit model fields override its defaults.",
            "type": "string",
            "anyOf": [{"enum": names}, {"pattern": _name_pattern(names)}],
        },
    }
    choices = []
    shared_schemas = {}
    for name in names:
        selected = _with_defaults(
            base, MODEL_PRESETS[name], "#/$defs/model", multi_task=multi_task
        )
        key = json.dumps(selected, sort_keys=True)
        if key not in shared_schemas:
            definition = f"model_preset_{len(choices)}"
            definitions[definition] = selected
            shared_schemas[key] = []
            choices.append((shared_schemas[key], {"$ref": f"#/$defs/{definition}"}))
        shared_schemas[key].append(name)
    schema["$defs"] = definitions

    if not multi_task:
        schema["properties"]["model"] = _model_selector(
            choices, {"$ref": "#/$defs/model"}
        )
        return

    # A task can inherit a whole field from the parent. Explicit components
    # retain their own variant constraints or name a shared component.
    defaults = {
        name: {}
        for clause in base["allOf"]
        for name in clause.get("then", {}).get("required", ())
    }

    plain = _with_defaults(base, defaults, "#/$defs/model", multi_task=True)
    definitions["model_task"] = plain
    model["properties"]["preset"] = {"$ref": "#/$defs/model_preset_name"}

    # Each definition selects a variant only for an explicit task type.
    # The surrounding selector supplies the omitted type from the parent,
    # the selected preset or the default, in that order.
    implicit = {}
    refs = ["#/$defs/model_task", *(item["$ref"] for _, item in choices)]
    for ref in refs:
        definition = definitions[ref.removeprefix("#/$defs/")]
        for index, clause in enumerate(definition["allOf"]):
            if not clause["if"]["required"]:
                implicit[ref] = index
                clause["if"] = {**clause["if"], "required": ["type"]}

    def select(ref: str, parent: int | None = None) -> dict[str, Any]:
        index = implicit[ref] if parent is None else parent
        return {
            "$ref": ref,
            "if": {"not": {"required": ["type"]}},
            "then": {"$ref": f"{ref}/allOf/{index}/then"},
        }

    def tasks(ref: str, parent: int | None) -> dict[str, Any]:
        local = [(names, select(item["$ref"], parent)) for names, item in choices]
        return {
            "properties": {
                "model_dict": {
                    "additionalProperties": _model_selector(local, select(ref, parent))
                }
            }
        }

    def branches_for(ref: str) -> dict[str, Any]:
        return {
            "if": {"required": ["type"]},
            "then": {
                "allOf": [
                    {"if": branch["if"], "then": tasks(ref, index)}
                    for index, branch in enumerate(plain["allOf"])
                ]
            },
            "else": tasks(ref, None),
        }

    inherited = [
        (group, {"allOf": [select(item["$ref"]), branches_for(item["$ref"])]})
        for group, item in choices
    ]
    # A parent component can supply defaults to multiple task variants.
    # Check references independently of the variant consuming the component.
    shared = {
        name: _allow_reference({"type": "object"}, name) for name in MODEL_COMPONENTS
    }
    inherited_fields = {
        name: {}
        for clause in base["allOf"]
        for name in clause.get("then", {}).get("properties", {})
    }
    fallback = {
        "properties": {**inherited_fields, **plain["properties"], **shared},
        **branches_for("#/$defs/model_task"),
    }
    model.update(_when_preset(inherited, fallback))
