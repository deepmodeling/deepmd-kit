# SPDX-License-Identifier: LGPL-3.0-or-later
"""Expansion of ``bridging_method`` into a linear energy composition.

A bridged model sums a learned energy and an analytical close-contact
potential. The corresponding ``linear_ener`` configuration is::

    "model": {
        "type": "linear_ener", "weights": "sum", "type_map": [...],
        "models": [
            {"type": "dpa4", "descriptor": {...}, "fitting_net": {...}},
            {"type": "inner_potential", "mode": "zbl",
             "truncation": 1.1, "clamp": 0.75, "support": 3}
        ]
    }

The learned descriptor uses the contact distances defined by
:mod:`deepmd.dpmodel.neighbor.contact_clamp`. With ``clamp`` set to
``null``, the descriptor uses the actual separation.
"""

import copy
import warnings

from deepmd.components import (
    DPA4_DESCRIPTOR_TYPES,
    DPA4_TYPES,
)
from deepmd.config.model import (
    TASK_OPTIONS,
    fitting_output_kind,
    fitting_type_of,
    has_bridging,
    learned_model_defaults,
)
from deepmd.dpmodel.atomic_model.inner_potential import (
    InnerPotential,
)
from deepmd.dpmodel.elements.type_map import (
    map_pair_exclude_types,
    type_indices,
)
from deepmd.dpmodel.neighbor.short_range import (
    DEFAULT_CLAMP,
    DEFAULT_SUPPORT,
    DEFAULT_TRUNCATION,
)

# Contact settings are consumed by the expansion itself.
BRIDGING_OPTIONS = (
    "bridging_method",
    "bridging_truncation",
    "bridging_clamp",
    "bridging_support",
)
# Explicit compositions may supply these options at either level. The
# descriptor, fitting and long-range network always belong to the learned term.
_INHERITED_OPTIONS = ("data_stat_protect", "preset_out_bias")
_LEARNED_DEFAULTS = learned_model_defaults()


def resolve_task_options(branch: dict) -> None:
    """Lift task settings from the unique learned term before selecting its source."""
    if branch.get("type") != "linear_ener":
        return
    children = branch.get("models", ())
    learned = [child for child in children if "descriptor" in child]
    for index, child in enumerate(children):
        # A normalized analytical term can carry the unused fitting default.
        if (
            "descriptor" not in child
            and child.get("data_stat_protect") == _LEARNED_DEFAULTS["data_stat_protect"]
        ):
            del child["data_stat_protect"]
        for key in TASK_OPTIONS:
            if key not in child:
                continue
            value = child.pop(key)
            if key in _LEARNED_DEFAULTS and value == _LEARNED_DEFAULTS[key]:
                continue
            if (
                len(learned) != 1
                or child is not learned[0]
                or (key in branch and branch[key] != value)
            ):
                raise ValueError(
                    f"Invalid linear_ener.models[{index}].{key}={value!r}. "
                    f"Set {key} once on the task."
                )
            branch[key] = value


def route_canonical_learned_options(composition: dict, learned: dict) -> None:
    """Assign shared configuration fields to the learned term in a bridge.

    Normalization can insert the same default into both terms. An explicit
    non-default value wins over the schema default at either level. Two
    different non-default values describe conflicting model definitions.
    """
    for key in _INHERITED_OPTIONS:
        if key not in composition:
            continue
        value = composition[key]
        default = _LEARNED_DEFAULTS[key]
        if key not in learned or learned[key] == default:
            learned[key] = copy.deepcopy(value)
        elif value != default and learned[key] != value:
            raise ValueError(
                f"`{key}` is set both on the linear_ener composition "
                f"({value!r}) and on its learned child ({learned[key]!r}) "
                "with different values. Set it on the learned child only."
            )


def concise_bridging_options(data: dict) -> dict:
    """Strip the bridging prefix and apply the analytical term's defaults."""
    return resolve_bridging_options(
        {
            key.removeprefix("bridging_"): data[key]
            for key in BRIDGING_OPTIONS
            if key in data
        }
    )


def contact_descriptor(descriptor: dict, options: dict) -> dict:
    """Bind one contact definition to the descriptor of every task."""
    result = descriptor.copy()
    for name in ("clamp", "support"):
        key = f"contact_{name}"
        if key in descriptor and descriptor[key] != options[name]:
            raise ValueError(
                f"descriptor.{key} conflicts with the model's bridging_{name}."
            )
        result[key] = options[name]
    return result


def composition_pairs_for_child(parent: dict, child: dict) -> list[list[int]]:
    """Express composition exclusions in the child type order for migration checks."""
    pairs = parent.get("pair_exclude_types") or []
    source = parent.get("type_map")
    target = child.get("type_map")
    if not pairs or not source or not target or source == target:
        return pairs
    indices = type_indices(source, target)
    return [list(pair) for pair in map_pair_exclude_types(pairs, indices)]


def resolve_sezm_pair_exclude_types(
    data: dict, *, composition_pairs: list[list[int]] | None = None
) -> list[list[int]]:
    """Return only model-wide exclusions and flag descriptor-only migration."""
    pairs = [list(pair) for pair in data.get("pair_exclude_types") or []]
    local = data.get("descriptor", {}).get("exclude_types")
    if local:
        shared = {frozenset(pair) for pair in pairs}
        shared.update(frozenset(pair) for pair in composition_pairs or [])
        if any(frozenset(pair) not in shared for pair in local):
            warnings.warn(
                "Using descriptor.exclude_types affects only the learned contribution. "
                "Use model.pair_exclude_types to exclude a pair from the entire "
                "model, including any analytical potential.",
                FutureWarning,
                stacklevel=3,
            )
    return pairs


def expand_bridging_method(
    data: dict,
    *,
    fitting_base: type | None = None,
) -> dict:
    """Resolve the contact geometry and optional analytical energy term.

    A config without an active ``bridging_method`` is returned unchanged
    (the same object, not a copy). A property head shares the same descriptor
    contacts as an energy head but has no analytical energy contribution.
    An energy model is rewritten to the canonical composition form: a
    ``linear_ener`` model with ``weights: "sum"`` over the learned
    sub-model and an ``inner_potential`` sub-model. The exclusion lists
    move to the composition level together with the ``spin`` section,
    task settings and model metadata. Network options stay on the learned child.

    Descriptor exclusions stay on the learned child.

    Parameters
    ----------
    data : dict
        The model section of a training config.
    fitting_base : type or None
        Optional fitting registry used to resolve ``output_kind``.

    Returns
    -------
    dict
        The canonical config; ``data`` itself when no expansion applies.

    Raises
    ------
    ValueError
        If ``bridging_method`` is set on a model type that does not
        support it.
    NotImplementedError
        If a property bridge is requested on a descriptor outside the
        DPA4/SeZM or DPA4C family.
    """
    if not has_bridging(data):
        return data
    method = str(data["bridging_method"])
    if method.upper() not in InnerPotential.SUPPORTED_MODES:
        raise ValueError(
            f"Unknown bridging_method {method!r}. Choose from {InnerPotential.SUPPORTED_MODES}."
        )
    model_type = str(data.get("type", "standard"))
    if model_type.lower() not in ("standard", *DPA4_TYPES):
        raise ValueError(
            "`bridging_method` is only supported on the 'standard' and "
            f"'dpa4'/'sezm' model types, but got type {model_type!r}. "
            'Spell the composition explicitly with `type: "linear_ener"` '
            "and an `inner_potential` sub-model instead."
        )
    output = fitting_output_kind(fitting_type_of(data), fitting_base=fitting_base)
    data = copy.deepcopy(data)
    options = concise_bridging_options(data)
    if output == "property":
        descriptor = data.get("descriptor")
        if descriptor is None and model_type in DPA4_TYPES:
            descriptor = {}
        if isinstance(descriptor, dict):
            default_descriptor = "dpa4" if model_type in DPA4_TYPES else None
            if descriptor.get("type", default_descriptor) not in DPA4_DESCRIPTOR_TYPES:
                raise NotImplementedError(
                    "Analytical bridging requires a DPA4/SeZM or DPA4C descriptor."
                )
            data["descriptor"] = contact_descriptor(descriptor, options)
        return {
            key: value for key, value in data.items() if key not in BRIDGING_OPTIONS
        }

    learned = {key: value for key, value in data.items() if key not in BRIDGING_OPTIONS}
    parent = {
        key: learned.pop(key)
        for key in ("spin", "info", *TASK_OPTIONS)
        if key in learned
    }
    parent["atom_exclude_types"] = learned.pop("atom_exclude_types", [])
    parent["pair_exclude_types"] = learned.pop("pair_exclude_types", None) or []
    learned["type"] = model_type
    return {
        **parent,
        "type": "linear_ener",
        "type_map": list(data["type_map"]),
        "weights": "sum",
        "models": [
            learned,
            {
                "type": "inner_potential",
                "mode": method,
                **options,
            },
        ],
    }


def resolve_bridging_options(inner_cfg: dict) -> dict:
    """Fill omitted contact settings while preserving an explicit null clamp."""
    clamp = inner_cfg.get("clamp", DEFAULT_CLAMP)
    return {
        "truncation": float(inner_cfg.get("truncation", DEFAULT_TRUNCATION)),
        "clamp": None if clamp is None else float(clamp),
        "support": int(inner_cfg.get("support", DEFAULT_SUPPORT)),
    }


def bridge_index(data: dict) -> int | None:
    """Validate an explicit bridge and return its analytical term's position."""
    children = data["models"]
    inner = [
        i for i, sub in enumerate(children) if sub.get("type") == "inner_potential"
    ]
    if not inner:
        return None
    if len(inner) > 1:
        raise ValueError(
            "A linear_ener composition supports at most one `inner_potential` sub-model."
        )
    index = inner[0]
    if "descriptor" in children[index]:
        raise ValueError(
            "An `inner_potential` sub-model must not carry a `descriptor`."
        )
    if len(children) != 2 or "descriptor" not in children[1 - index]:
        raise ValueError(
            "A bridged linear_ener model requires exactly one learned model and one inner_potential."
        )
    if data.get("weights", "mean") != "sum":
        raise ValueError('A bridged linear_ener composition requires `weights: "sum"`.')
    learned = children[1 - index]
    elements = data.get("type_map")
    if any(child.get("type_map", elements) != elements for child in children):
        raise ValueError(
            "A bridged linear_ener composition requires each child's type_map "
            "to match the composition type_map."
        )
    descriptor = learned["descriptor"]
    default_descriptor = "dpa4" if learned.get("type") in DPA4_TYPES else None
    if descriptor.get("type", default_descriptor) not in DPA4_DESCRIPTOR_TYPES:
        raise NotImplementedError(
            "Analytical bridging requires a DPA4/SeZM or DPA4C descriptor."
        )
    return index


def prepare_bridge(data: dict) -> tuple[int, dict] | None:
    """Bind contact geometry and inherited options to a private composition copy."""
    index = bridge_index(data)
    if index is None:
        return None
    learned = data["models"][1 - index]
    options = resolve_bridging_options(data["models"][index])
    learned["descriptor"] = contact_descriptor(learned["descriptor"], options)
    route_canonical_learned_options(data, learned)
    data["preset_out_bias"] = learned.get("preset_out_bias")
    return index, options
