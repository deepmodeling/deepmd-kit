# SPDX-License-Identifier: LGPL-3.0-or-later
"""Effective task options and persistent model definitions."""

from __future__ import (
    annotations,
)

from copy import (
    deepcopy,
)
from dataclasses import (
    dataclass,
)
from functools import (
    cache,
    partial,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.conditions.inputs import (
    frame_default_values,
)
from deepmd.dpmodel.definition.bridging import (
    expand_bridging_method,
)
from deepmd.dpmodel.definition.constraints import (
    fitting_type_of,
    has_bridging,
    validate_model_input,
    validate_srtab,
)
from deepmd.dpmodel.definition.names import (
    canonical_descriptor_type,
)
from deepmd.dpmodel.definition.presets import (
    expand_model_preset,
)
from deepmd.dpmodel.descriptor.dpa2.descriptor import (
    RepinitArgs,
)
from deepmd.dpmodel.descriptor.dpa3.descriptor import (
    RepFlowArgs,
)
from deepmd.dpmodel.elements.output_bias import (
    REFERENCE_CHARGE_SPIN_KEY,
    REFERENCE_SPIN_KEY,
    CanonicalBias,
    canonical_bias,
    remap_preset_out_bias,
)
from deepmd.dpmodel.options.model.fitting import (
    fitting_output_kind,
)
from deepmd.dpmodel.options.model.spin import (
    normalize_spin_scheme,
)
from deepmd.files.model_tables import (
    load_preset_out_bias_table,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    import torch

MODEL_VERSION = 4


def _resolve_tables(
    preset: dict[str, Any],
    read: Callable[[str], dict[str, Any]],
) -> dict[str, Any]:
    """Expand table references into independently owned element entries."""
    return {
        key: deepcopy(read(spec)) if isinstance(spec, str) else spec
        for key, spec in preset.items()
    }


def _restart_table(
    reference: dict[str, Any] | None,
    preset: dict[str, Any] | None,
    types: list[str] | None,
) -> dict[str, Any] | None:
    """Retain recorded values and check inline overrides in model order."""
    if not reference:
        if preset:
            raise ValueError(
                "Restart preset_out_bias differs from the checkpoint, which "
                "has no preset outputs."
            )
        return deepcopy(reference)
    if preset and types:
        # A canonical table stores charge and spin conditions separately
        # from its energy column. A path refers to the entire saved table.
        overrides = {
            key: spec
            for key, spec in preset.items()
            if not isinstance(spec, str) or key not in reference
        }
        # An inline override can name a condition within an energy entry.
        # Decode it independently of the archived per-type condition columns.
        if overrides:
            stored = canonical_bias(reference, types)
            for key, values in canonical_bias(overrides, types).items():
                expected = stored.get(key)
                if key in (REFERENCE_CHARGE_SPIN_KEY, REFERENCE_SPIN_KEY) and expected:
                    values = [
                        old if new is None else new
                        for new, old in zip(values, expected, strict=True)
                    ]
                if values != expected:
                    raise ValueError(
                        "Restart preset_out_bias differs from the checkpoint's "
                        f"isolated-atom reference values or conditions for {key!r}."
                    )
    return deepcopy(reference)


def resolve_preset_out_bias_tables(
    model_config: dict[str, Any],
    *,
    recorded: dict[str, Any] | None = None,
    files: set[str] | None = None,
    base: Path = Path("."),
) -> dict[str, Any]:
    """Embed named or file-based tables throughout one model configuration.

    Each distinct table is read once. Task branches and composition terms
    own independent copies. A string naming a shared preset is resolved by
    multi-task preprocessing, outside the output table itself. Restart uses
    the recorded values and isolated-atom conditions even if an external
    table has changed. Explicit entries must describe the same reference.
    """
    read = cache(partial(load_preset_out_bias_table, files=files, base=base))

    def resolve(
        model: dict[str, Any], saved: dict[str, Any], types: list[str] | None = None
    ) -> dict[str, Any]:
        types = model.get("type_map", saved.get("type_map", types))
        preset = model.get("preset_out_bias")
        reference = saved.get("preset_out_bias")
        if recorded is not None and (reference is not None or preset is not None):
            model = {
                **model,
                "preset_out_bias": _restart_table(reference, preset, types),
            }
        elif isinstance(preset, dict):
            model = {**model, "preset_out_bias": _resolve_tables(preset, read)}
        if "model_dict" in model:
            tasks = saved.get("model_dict", {})
            branches = {
                key: resolve(task, tasks.get(key, {}), types)
                for key, task in model["model_dict"].items()
            }
            model = {**model, "model_dict": branches}
        if "models" in model:
            terms = saved.get("models", ())
            models = [
                resolve(term, terms[i] if i < len(terms) else {}, types)
                for i, term in enumerate(model["models"])
            ]
            model = {**model, "models": models}
        return model

    return resolve(model_config, recorded or {})


def normalize_preset_out_bias(
    preset_out_bias: dict[str, Any] | None,
    type_map: list[str],
) -> CanonicalBias | None:
    """Resolve external table names and project their entries into model order."""
    if preset_out_bias is None:
        return None
    resolved = _resolve_tables(preset_out_bias, cache(load_preset_out_bias_table))
    return canonical_bias(resolved, type_map)


def expand_model_composition(data: dict) -> dict:
    """Expand presets and short-range bridging into canonical component order."""
    data = expand_model_preset(data)
    validate_srtab(data)
    return expand_bridging_method(data)


def component_records(
    params: dict[str, Any],
) -> Iterator[tuple[str, dict[str, Any], list[str] | None]]:
    """Visit task definitions in state-dictionary order with inherited type maps."""

    def visit(
        node: dict[str, Any], path: str, types: list[str] | None
    ) -> Iterator[tuple[str, dict[str, Any], list[str] | None]]:
        types = node.get("type_map", types)
        yield path, node, types
        # Energy bridges and switching models register the learned term
        # before the analytical potential. Property bridges add no term.
        if "use_srtab" in node or (
            has_bridging(node) and fitting_output_kind(fitting_type_of(node)) == "ener"
        ):
            path += "models.0."
        if isinstance(node.get("descriptor"), dict):
            yield from visit(node["descriptor"], f"{path}descriptor.", types)
            head = node.get("fitting_net", {})
            if isinstance(head, dict):
                yield from visit(head, f"{path}fitting_net.", types)
            interaction = node.get("long_range")
            if isinstance(interaction, dict):
                for field in ("charge_net", "kernel"):
                    component = interaction.get(field)
                    if isinstance(component, dict):
                        yield from visit(component, f"{path}long_range.{field}.", types)
        for key, attr in (("models", "models"), ("list", "descrpt_list")):
            for index, child in enumerate(node.get(key, ())):
                yield from visit(child, f"{path}{attr}.{index}.", types)

    yield from visit(params, "", None)


@dataclass(frozen=True)
class TaskDefinition:
    """Keep the task record separate from arrays needed only for construction.

    A spline grid or an element prior can determine a module's shape. These
    arrays belong to the persistent buffers, never to the saved JSON fields.
    """

    record: dict[str, Any]
    components: dict[str, Any]

    @classmethod
    def resolve(cls, data: dict[str, Any], *, recorded: bool = False) -> TaskDefinition:
        """Resolve one task while retaining unexpanded input paths and aliases."""
        components = expand_model_composition(data)
        # Historical compositions can refer to the last of several identically
        # named rows. New definitions must identify each row uniquely.
        if not recorded:
            validate_model_input(components)
        components = resolve_preset_out_bias_tables(components)
        return cls(deepcopy(components if "preset" in data else data), components)


def descriptor_options(child: dict[str, Any]) -> dict[str, Any]:
    """Resolve programmatic SE and DPA constructor defaults in v3 and v4 records.

    The input schema has independent training defaults. Historical records
    must retain their element indexing even when constructors evolve.
    """
    kind = canonical_descriptor_type(child.get("type", ""))
    if kind in ("se_e2_a", "se_e2_r", "se_e3", "se_e3_tebd", "se_atten", "se_atten_v2"):
        attention = kind in ("se_atten", "se_atten_v2")
        defaults = {
            "precision": "float64",
            "set_davg_zero": kind == "se_e3_tebd",
            "neuron": [25, 50, 100] if attention else [24, 48, 96],
        }
        if kind == "se_e3_tebd":
            defaults["neuron"] = [2, 4, 8]
        if attention or kind == "se_e3_tebd":
            defaults["use_tebd_bias"] = False
        if attention or kind == "se_e2_a":
            defaults["axis_neuron"] = 8
        if attention or kind in ("se_e2_a", "se_e2_r"):
            defaults["type_one_side"] = not attention
        if kind == "se_atten":
            defaults["smooth_type_embedding"] = True
        return {**defaults, **child}
    if kind == "dpa2":
        repinit = RepinitArgs.deserialize(child["repinit"], name="repinit")
        return {**child, "repinit": repinit.serialize()}
    if kind == "dpa3":
        repflow = RepFlowArgs.deserialize(child["repflow"], name="repflow")
        return {**child, "repflow": repflow.serialize()}
    return child


def _record_elements(
    config: dict[str, Any],
    atomic: torch.nn.Module,
    elements: list[str],
) -> dict[str, Any]:
    """Record physical rows only. DeepSpin derives its virtual sites on construction."""
    count = len(elements)
    options = dict(config)
    if "type_map" in config:
        options["type_map"] = list(elements)
    if config.get("preset_out_bias"):
        options["preset_out_bias"] = remap_preset_out_bias(
            atomic.preset_out_bias, list(range(count))
        )
    excluded = [i for i in atomic.atom_exclude_types if i < count]
    pairs = [[i, j] for i, j in atomic.pair_exclude_types if max(i, j) < count]
    if excluded or config.get("atom_exclude_types"):
        options["atom_exclude_types"] = excluded
    if pairs or config.get("pair_exclude_types"):
        options["pair_exclude_types"] = pairs
    return options


def _network_options(
    config: dict[str, Any], component: torch.nn.Module
) -> dict[str, Any]:
    """Retain expert slots in bank order, independently of the type rows."""
    options = dict(config)
    if config.get("moe") is not None:
        options["moe"] = deepcopy(component.expert_options()["moe"])
    return options


def _record_descriptor(
    config: dict[str, Any], descriptor: torch.nn.Module, inherited_pairs: int
) -> dict[str, Any]:
    """Record the active slot policy and the descriptor's own pair exclusions."""
    if config.get("type") == "hybrid":
        return {
            **config,
            "_slot_cutoff": descriptor.slot_cutoff,
            "list": [
                _record_descriptor(child, leaf, inherited_pairs)
                for child, leaf in zip(
                    config["list"], descriptor.descrpt_list, strict=True
                )
            ],
        }
    options = _network_options(descriptor_options(config), descriptor)
    default = descriptor.get_default_chg_spin()
    if default is not None or "default_chg_spin" in options:
        options["default_chg_spin"] = frame_default_values(default)
    # The persistent buffer supplies the prior, including its padding row.
    options.pop("periodic_prior", None)
    if config.get("exclude_types"):
        blocks = descriptor._environment_blocks()
        pairs = (blocks[0] if blocks else descriptor).exclude_types
        options["exclude_types"] = [list(pair) for pair in pairs[inherited_pairs:]]
    return options


def _record_learned(
    options: dict[str, Any], atomic: torch.nn.Module, *, virtual: bool = False
) -> None:
    """Record settings that follow the learned term, including its references."""
    inherited = len(atomic.pair_exclude_types) if virtual else 0
    options["descriptor"] = _record_descriptor(
        options["descriptor"], atomic.descriptor, inherited
    )
    fitting = atomic.fitting_net
    head = _network_options(options.get("fitting_net", {}), fitting)
    if fitting.output_kind == "property":
        head["distinguish_types"] = fitting.get_distinguish_types()
    if head.get("atom_ener"):
        head["atom_ener"] = fitting.atom_ener
        if fitting.zero_reference_mask and all(x is None for x in fitting.atom_ener):
            head["_zero_reference"] = True
    if head.get("scale") is not None:
        head["scale"] = to_numpy_array(fitting.scale).reshape(-1).tolist()
    if "vacuum_ref" in head or getattr(fitting, "vacuum_ref", False):
        head["vacuum_ref"] = fitting.vacuum_ref
    if head:
        options["fitting_net"] = head


def record_definition(model: torch.nn.Module, params: dict[str, Any]) -> dict[str, Any]:
    """Record the live task and each component in its own element order."""
    if "type_map" not in params:
        return params
    target = model.get_type_map()
    atomic = model.atomic_model
    params = _record_elements(params, atomic, target)
    if model.fixed_charge_spin is not None:
        params["_fixed_charge_spin"] = list(model.fixed_charge_spin)
    if params.get("spin"):
        spin = {**params["spin"], "use_spin": model.spin.use_spin.tolist()}
        if model.spin.virtual_scale is not None:
            spin["virtual_scale"] = model.spin.virtual_scale.tolist()
        params["spin"] = spin
        normalize_spin_scheme(params)
    info = params.get("info") or {}
    observed = atomic.observed_type
    if observed is None:
        observed = info.get("observed_type")
    if observed is not None:
        names = [name for name in observed if name in target]
        params["info"] = {**info, "observed_type": names}
    if "models" in params:
        children = []
        for config, child in zip(params["models"], atomic.models, strict=True):
            elements = child.get_type_map()
            config = _record_elements(config, child, elements)
            if elements != target:
                config["type_map"] = list(elements)
            if "descriptor" in config:
                _record_learned(config, child)
            children.append(config)
        params["models"] = children
    elif "descriptor" in params and hasattr(atomic, "models"):
        # Switches and short-range bridges keep the learned term first.
        learned, short_range = atomic.models
        if "use_srtab" in params and short_range.get_type_map() != target:
            params["_srtab_type_map"] = list(short_range.get_type_map())
        _record_learned(params, learned)
    elif "descriptor" in params:
        _record_learned(params, atomic, virtual=atomic.get_type_map() != target)
    return params
