# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select a pretrained task and project its components into a target element order."""

import copy

from deepmd.checkpoint.tasks import (
    TaskDirectory,
)
from deepmd.components import (
    FITTING_TYPE_ALIASES,
)
from deepmd.config.bridging import (
    BRIDGING_OPTIONS,
    bridge_index,
    resolve_bridging_options,
    route_canonical_learned_options,
)
from deepmd.config.output_bias import (
    normalize_preset_out_bias,
)
from deepmd.dpmodel.elements.output_bias import (
    remap_preset_out_bias,
)
from deepmd.dpmodel.elements.type_map import (
    map_atom_exclude_types,
    map_pair_exclude_types,
    source_rows_for_target_types,
)
from deepmd.dpmodel.options.common import (
    canonical_fields,
)
from deepmd.dpmodel.options.composition import (
    TASK_OPTIONS,
    descriptor_leaves,
)
from deepmd.dpmodel.options.fitting import (
    FITTING_FIELD_ALIASES,
)
from deepmd.options import (
    DEFAULT_TASK_KEY,
)
from deepmd.train.prepare.inheritance import (
    project_network,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)


def learned_model(params: dict) -> dict:
    """Express a supported bridge in the same form as a single DPA task.

    A shared descriptor requires a single learned component. Child-specific
    exclusions cannot be transferred to the whole model without changing
    the interactions of the other component.
    """
    if params.get("type") != "linear_ener":
        if "descriptor" not in params:
            raise ValueError("Adaptation requires a DPA descriptor.")
        return params

    children = params["models"]
    index = bridge_index(params)
    if index is None:
        raise ValueError("Adapting a linear_ener model requires a bridged potential.")
    if any(
        child.get("pair_exclude_types") or child.get("atom_exclude_types")
        for child in children
    ):
        raise ValueError(
            "Adapting a bridged model requires model-level exclusions on the composition."
        )
    inner = children[index]
    model = dict(children[1 - index])
    route_canonical_learned_options(params, model)
    for key in (
        "type_map",
        "pair_exclude_types",
        "atom_exclude_types",
        "spin",
        *TASK_OPTIONS,
    ):
        if key in params:
            model[key] = params[key]
    model["bridging_method"] = inner.get("mode", "zbl")
    options = resolve_bridging_options(inner)
    model.update({f"bridging_{key}": value for key, value in options.items()})
    return model


def select_source(path: str, branch: str | None) -> tuple[TrainingSource, dict, str]:
    """Select an adaptation source from a resolved fine-tuning path."""
    source = TrainingSource.load(finetune_model=path)
    assert source is not None
    directory = TaskDirectory(source.model_params)
    task = directory.resolve(branch)
    return source, learned_model(directory.definition(task)), task or DEFAULT_TASK_KEY


def project_backbone(
    params: dict, type_map: list[str], *, trainable: bool, seed: int | None = None
) -> tuple[dict, list[int] | None]:
    """Project shared geometry without inheriting a source task's output options."""
    source_types = params["type_map"]
    indices = None
    if source_types != type_map:
        indices = source_rows_for_target_types(source_types, type_map)
    descriptor = project_network(
        "descriptor",
        copy.deepcopy(params["descriptor"]),
        {},
        source_types,
        type_map,
        indices,
    )
    for component in descriptor_leaves(descriptor):
        component["trainable"] = trainable
        if seed is not None:
            component["seed"] = seed
    shared = {"descriptor": descriptor}
    if params.get("pair_exclude_types"):
        pairs = params["pair_exclude_types"]
        if indices is not None:
            pairs = map_pair_exclude_types(pairs, indices)
        shared["pair_exclude_types"] = [list(pair) for pair in pairs]
    shared.update({key: params[key] for key in BRIDGING_OPTIONS if key in params})
    return shared, indices


def _energy_settings(settings: dict, default_kind: str = "ener") -> dict:
    """Resolve energy head aliases before merging a source and overrides."""
    kind = settings.get("type", default_kind)
    if kind in FITTING_TYPE_ALIASES["dpa4_ener"]:
        kind = "dpa4_ener"
    if kind not in ("ener", "dpa4_ener"):
        raise ValueError(f"Energy transfer requires an energy fitting, got {kind!r}.")
    return canonical_fields(settings, FITTING_FIELD_ALIASES[kind])


def project_energy_head(
    params: dict,
    type_map: list[str],
    indices: list[int] | None,
    branch: str,
    overrides: dict,
) -> dict:
    """Project inherited energy references while keeping explicit target values."""
    if "use_srtab" in params and params["type_map"] != type_map:
        raise ValueError(
            "Transfer with use_srtab requires the checkpoint type_map in its original "
            "order because each table column represents a fixed element pair."
        )
    source = _energy_settings(params.get("fitting_net", {}))
    fitting = project_network(
        "fitting_net",
        copy.deepcopy(source),
        _energy_settings(overrides, source.get("type", "ener")),
        params["type_map"],
        type_map,
        indices,
    )

    # Preserve long-range and switched pair terms. The task identity and
    # observed species belong to the target data.
    head = {
        key: value
        for key, value in params.items()
        if key not in ("task", "model_branch_alias", "info")
    }
    head["finetune_head"] = branch
    head["fitting_net"] = fitting
    if indices is not None and params.get("atom_exclude_types"):
        head["atom_exclude_types"] = map_atom_exclude_types(
            params["atom_exclude_types"], indices
        )
    if indices is not None and params.get("preset_out_bias"):
        preset = normalize_preset_out_bias(
            params["preset_out_bias"], params["type_map"]
        )
        head["preset_out_bias"] = remap_preset_out_bias(preset, indices)
    return head
