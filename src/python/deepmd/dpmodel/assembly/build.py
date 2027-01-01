# SPDX-License-Identifier: LGPL-3.0-or-later
"""Construct physical models and assign their parameters by task."""

import copy
from typing import (
    Any,
)

import torch

from deepmd.atomistic.charge_state import (
    validate_charge_state,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
    assign_case_codes,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    BaseModel,
)
from deepmd.dpmodel.composition.models.spin_types import (
    SpinSelection,
    virtual_neighbor_slots,
    virtual_type_map,
)
from deepmd.dpmodel.composition.terms.inner_potential import (
    InnerPotentialAtomicModel,
)
from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.composition.terms.linear import (
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.composition.terms.pairtab import (
    PairTabAtomicModel,
)
from deepmd.dpmodel.definition.bridging import (
    prepare_bridge,
    warn_descriptor_exclusions,
)
from deepmd.dpmodel.definition.constraints import (
    descriptor_leaves,
    owns_vacuum_reference,
    protect_grid_centers,
    resolve_spin_protection,
    validate_component_precisions,
    validate_interaction_output,
    validate_linear_model,
)
from deepmd.dpmodel.definition.names import (
    DESCRIPTOR_TYPE_ALIASES,
    DPA4_ENERGY_FITTINGS,
    DPA4_TYPES,
    FITTING_FIELD_ALIASES,
    canonical_fields,
    model_components,
)
from deepmd.dpmodel.definition.presets import (
    resolve_model_input,
)
from deepmd.dpmodel.definition.records import (
    TaskDefinition,
)
from deepmd.dpmodel.descriptor.representation.backbone import (
    BaseDescriptor,
)
from deepmd.dpmodel.elements.output_bias import (
    project_preset_out_bias,
)
from deepmd.dpmodel.fitting.heads.dpa4_energy import (
    resolve_auto_neuron,
)
from deepmd.dpmodel.fitting.projection.readout import (
    BaseFitting,
)
from deepmd.dpmodel.long_range import (
    BaseLongRange,
)
from deepmd.dpmodel.options.model.fitting import (
    fitting_output_kind,
)
from deepmd.dpmodel.options.model.short_range import (
    DEFAULT_INNER_MODE,
    DEFAULT_SMIN_ALPHA,
)
from deepmd.dpmodel.options.model.spin import (
    spin_selection,
)
from deepmd.dpmodel.stats.moments import (
    DEFAULT_STAT_PROTECT,
)


def _spin_descriptor(data: dict, selection: SpinSelection) -> dict:
    """Index the spin gates with the element IDs consumed by this descriptor."""
    return {
        **data["descriptor"],
        "use_spin": selection.mask(data["type_map"]),
        "spin_mode": selection.mode,
    }


def _model_options(data: dict) -> dict:
    """Return the options owned by the output model and its neighbor graph."""
    return {
        "type_map": data["type_map"],
        "atom_exclude_types": data.get("atom_exclude_types", []),
        "pair_exclude_types": data.get("pair_exclude_types", []),
        "preset_out_bias": data.get("preset_out_bias"),
    }


def _compose(data: dict) -> BaseModel:
    """Construct a prepared model from live component definitions."""
    kind, descriptor = model_components(data)
    if descriptor is not data.get("descriptor"):
        data = {**data, "descriptor": descriptor}
    if kind == "standard":
        data = _prepare_learned(data)
    elif kind != "linear_ener":
        return BaseModel.get_class_by_type(kind).from_config(data)
    selection = spin_selection(data)
    if selection is not None:
        if selection.mode is not None:
            return _native_spin_model(data, selection)
        if kind == "linear_ener":
            raise NotImplementedError(
                "Spin linear_ener models require native:soc or native:nonsoc."
            )
        return _spin_model(data, selection)
    if kind == "linear_ener":
        atomic = _linear_atomic_model(data)
        return BaseModel.get_class_by_type(kind)(atomic_model_=atomic)
    if "use_srtab" in data:
        return _zbl_model(data)
    return _standard_model(data)


def _descriptor(options: dict, type_map: list[str]) -> BaseDescriptor:
    """Bind the element order to a private copy of the descriptor options."""
    kind = options.pop("type")
    descriptor_cls = BaseDescriptor.get_class_by_type(kind)
    if "use_spin" in options and not descriptor_cls.accepts_native_spin:
        raise NotImplementedError(f"Descriptor {kind!r} does not support native spin.")
    options.update(ntypes=len(type_map), type_map=list(type_map))
    return descriptor_cls(**options)


def _model_components(data: dict) -> tuple[BaseDescriptor, BaseFitting]:
    """Bind descriptor dimensions and conditioning to the fitting network."""
    if "type_embedding" in data:
        raise ValueError(
            "type_embedding is not at the model level. Set it within the descriptor."
        )
    if "fitting" in data:
        raise ValueError(
            "Training configurations use `fitting_net`. Load a portable model "
            "containing `fitting` with BaseModel.deserialize()."
        )
    validate_component_precisions(data)
    type_map = data["type_map"]
    fitting_data = copy.deepcopy(data.get("fitting_net", {}))
    fitting_type = fitting_data.pop("type", "ener")
    fitting_cls = BaseFitting.get_class_by_type(fitting_type)
    descriptor_data = copy.deepcopy(data["descriptor"])
    output = getattr(fitting_cls, "output_kind", None)
    validate_interaction_output(data, output)
    if output == "density":
        protect_grid_centers(descriptor_data)
    descriptor = _descriptor(descriptor_data, type_map)

    fitting_data.update(
        ntypes=descriptor.get_ntypes(),
        type_map=list(type_map),
        mixed_types=descriptor.mixed_types(),
        dim_descrpt=descriptor.get_dim_out(),
    )
    if fitting_cls.requires_rotation:
        width = descriptor.get_rotation_dim()
        if width <= 0:
            raise ValueError(
                f"The {fitting_type} fitting requires a rotation matrix, "
                f"which {type(descriptor).__name__} does not provide."
            )
        fitting_data["embedding_width"] = width
    zero_reference = fitting_data.pop("_zero_reference", False)
    fitting = fitting_cls(**fitting_data)
    if zero_reference:
        fitting.restore_zero_reference([True])
    return descriptor, fitting


def _learned_components(data: dict) -> dict:
    """Build the descriptor, fitting and any requested long-range contribution."""
    config = data.get("long_range")
    descriptor, fitting = _model_components(data)
    components = {
        "descriptor": descriptor,
        "fitting": fitting,
        "data_stat_protect": data.get("data_stat_protect", DEFAULT_STAT_PROTECT),
    }
    if "_vacuum_ref" in data:
        components["recorded_vacuum_ref"] = data["_vacuum_ref"]
    if config is not None:
        options = copy.deepcopy(config)
        module = BaseLongRange.get_class_by_type(options.pop("type"))
        components["long_range"] = module.from_config(
            options,
            descriptor,
            fitting,
            fitting_seed=data.get("fitting_net", {}).get("seed"),
        )
    return components


def _standard_model(data: dict) -> BaseModel:
    """Build a learned output model through the model registry."""
    components = _learned_components(data)
    model_cls = BaseModel.for_fitting(components["fitting"])
    return model_cls(**components, **_model_options(data))


def _learned_atomic_model(data: dict) -> DPAtomicModel:
    """Construct a learned child with its own exclusions and output statistics."""
    components = _learned_components(data)
    return DPAtomicModel(**components, **_model_options(data))


def _dpa4_config(data: dict) -> dict:
    """Bind the DPA4 family's descriptor and fitting defaults and constraints."""
    descriptor = data["descriptor"]
    fitting = {"type": "dpa4_ener", **data.get("fitting_net", {})}
    if descriptor["type"] not in DPA4_TYPES:
        raise ValueError(
            "Model type 'dpa4' requires a DPA4/SeZM descriptor, but got "
            f"descriptor type '{descriptor['type']}'."
        )
    fitting_type = fitting["type"]
    if (
        fitting_type not in DPA4_ENERGY_FITTINGS
        and fitting_output_kind(fitting_type) != "property"
    ):
        raise ValueError(
            "Model type 'dpa4' requires a 'dpa4_ener' or 'property' fitting, but "
            f"got fitting_net type '{fitting_type}'."
        )
    return {
        **data,
        "descriptor": descriptor,
        "fitting_net": fitting,
    }


def _prepare_learned(data: dict, *, parent: dict | None = None) -> dict:
    """Apply model-family rules and descriptor-level pair-exclusion checks."""
    if data.get("type") in DPA4_TYPES:
        data = _dpa4_config(data)
    if "descriptor" in data:
        warn_descriptor_exclusions(data, parent)
    return data


def _zbl_model(data: dict) -> BaseModel:
    """Switch a learned energy to the configured short-range pair table."""
    learned = DPAtomicModel(
        **_learned_components(data),
        type_map=data["type_map"],
        preset_out_bias=data.get("preset_out_bias"),
    )
    descriptor = learned.descriptor
    pairtab = PairTabAtomicModel(
        data["use_srtab"],
        descriptor.get_rcut(),
        descriptor.get_sel(),
        type_map=data.get("_srtab_type_map", data["type_map"]),
    )
    return BaseModel.get_class_by_type("zbl")(
        learned,
        pairtab,
        data["sw_rmin"],
        data["sw_rmax"],
        smin_alpha=data.get("smin_alpha", DEFAULT_SMIN_ALPHA),
        **_model_options(data),
    )


def _build_child(parent: dict, child: dict) -> DPAtomicModel | PairTabAtomicModel:
    """Construct one component that is independent of its siblings."""
    if child.get("type") == "pairtab":
        return PairTabAtomicModel(
            child["tab_file"],
            child["rcut"],
            child["sel"],
            **_model_options(child),
        )
    if "descriptor" not in child:
        raise ValueError(
            "A linear_ener sub-model requires a descriptor, a pairtab model "
            f"or an inner_potential model, but got {child.get('type')!r}."
        )
    if child.get("long_range") is not None:
        if child.get("pair_exclude_types"):
            raise ValueError(
                "A linear_ener sub-model with a long-range module takes "
                "`pair_exclude_types` from the composition."
            )
        if child.get("atom_exclude_types"):
            raise NotImplementedError(
                "`atom_exclude_types` is not supported with a long-range module."
            )
    child = _prepare_learned(child, parent=parent)
    if "data_stat_protect" in parent:
        child.setdefault("data_stat_protect", parent["data_stat_protect"])
    if not owns_vacuum_reference(child):
        child["preset_out_bias"] = project_preset_out_bias(
            parent.get("preset_out_bias"), parent["type_map"], child["type_map"]
        )
    return _learned_atomic_model(child)


def _linear_atomic_model(
    data: dict, *, spin: SpinSelection | None = None
) -> LinearEnergyAtomicModel:
    """Compose atomic energies in input order, deriving the contact geometry once."""
    validate_linear_model(data)
    data = {**data, "models": [dict(child) for child in data["models"]]}
    for child in data["models"]:
        child.setdefault("type_map", list(data["type_map"]))
        _, descriptor = model_components(child)
        if descriptor is not None:
            child["descriptor"] = descriptor
            if spin is not None:
                child["descriptor"] = _spin_descriptor(child, spin)
    bridge = prepare_bridge(data)
    # Build the learned model first to obtain the precision and cutoff
    # of the analytical term. Preserve the input order of both terms.
    models = [
        _build_child(data, child)
        for child in data["models"]
        if child.get("type") != "inner_potential"
    ]
    if bridge is not None:
        index, options = bridge
        descriptor = models[0].descriptor
        inner = InnerPotentialAtomicModel(
            **_model_options(data["models"][index]),
            mode=data["models"][index].get("mode", DEFAULT_INNER_MODE),
            precision=descriptor.precision,
            rcut=min(getattr(descriptor, "block_rcut", [descriptor.get_rcut()])),
            sel=descriptor.get_sel(),
            truncation=options["truncation"],
        )
        models.insert(index, inner)
    return LinearEnergyAtomicModel(
        models=models,
        weights=data.get("weights", "mean"),
        **_model_options(data),
    )


def _native_spin_model(data: dict, selection: SpinSelection) -> BaseModel:
    """Condition each learned descriptor and wrap the resulting atomic model."""
    if "models" in data:
        atomic = _linear_atomic_model(data, spin=selection)
    else:
        descriptor = _spin_descriptor(data, selection)
        atomic = _learned_atomic_model({**data, "descriptor": descriptor})
    if not atomic.supports_native_spin():
        raise NotImplementedError(
            "Native spin requires at least one learned model with spin support."
        )
    return BaseModel.get_class_by_type("native_spin")(
        atomic_model_=atomic, spin=selection.spin
    )


def _spin_model(data: dict, selection: SpinSelection) -> BaseModel:
    """Build a DeepSpin backbone with virtual types and pair exclusions."""
    spin = selection.spin
    data = copy.deepcopy(data)
    elements = data["type_map"]
    data["type_map"] = virtual_type_map(elements)
    data["preset_out_bias"] = project_preset_out_bias(
        data.get("preset_out_bias"), elements, data["type_map"]
    )
    pairs = spin.get_pair_exclude_types(exclude_types=data.get("pair_exclude_types"))
    data["pair_exclude_types"] = pairs
    # Each leaf owns its input statistics. SE-A allocates neighbor slots
    # per type, including one virtual type for each physical type.
    for leaf in descriptor_leaves(data["descriptor"]):
        leaf["exclude_types"] = [*pairs, *leaf.get("exclude_types", ())]
        if isinstance(leaf.get("sel"), list):
            leaf["sel"] = virtual_neighbor_slots(
                leaf["type"], leaf["sel"], spin.ntypes_real
            )
    data["atom_exclude_types"] = spin.get_atom_exclude_types(
        exclude_types=data.get("atom_exclude_types")
    )
    resolve_spin_protection(data)
    backbone = _standard_model(data)
    return BaseModel.get_class_by_type("spin_ener")(backbone_model=backbone, spin=spin)


def resolve_fitting_widths(
    source: dict, *, resolve_auto: bool = True
) -> list[int] | None:
    """Read the DPA4C energy widths, optionally resolving zeros before spin transfer.

    The source is a single learned term with its inherited type map. Other
    descriptors and fitting heads do not use this transfer rule.
    """
    descriptor = source.get("descriptor", {})
    fitting = source.get("fitting_net", {})
    if descriptor.get("type") not in ("dpa4c", *DESCRIPTOR_TYPE_ALIASES["dpa4c"]):
        return None
    if fitting.get("type") not in DPA4_ENERGY_FITTINGS:
        return None
    fitting = canonical_fields(fitting, FITTING_FIELD_ALIASES["dpa4_ener"])
    widths = fitting.get("neuron")
    widths = [0] if widths is None else list(widths)
    if not resolve_auto or 0 not in widths:
        return widths
    component = _descriptor(copy.deepcopy(descriptor), source["type_map"])
    return resolve_auto_neuron(dim_descrpt=component.get_dim_out(), **fitting)


def _build_task(definition: TaskDefinition) -> BaseModel:
    model = _compose(definition.components)
    model.definition = definition.record
    if "_fixed_charge_spin" in definition.components:
        model.fixed_charge_spin = tuple(
            validate_charge_state(definition.components["_fixed_charge_spin"])
        )
    return model


@torch.inference_mode(False)
def build(definition: dict[str, Any] | TaskDefinition) -> BaseModel | TaskModels:
    """Build a model or an ordered collection of named tasks.

    Parameters
    ----------
    definition
        Model options or one effective task definition, including any arrays
        that determine component shapes. No checkpoint weights are loaded.

    Returns
    -------
    BaseModel or TaskModels
        A live PyTorch module. A named input retains its task keys even for
        a single task. Explicit component references share parameter objects.
        The parameters support differentiation even if the caller constructs
        the model under inference mode.
    """
    if isinstance(definition, TaskDefinition):
        return _build_task(definition)
    if "model_dict" not in definition:
        return _build_task(TaskDefinition.resolve(definition))
    expanded, groups = resolve_model_input(definition)
    models = {
        key: _build_task(TaskDefinition.resolve(options))
        for key, options in expanded["model_dict"].items()
    }
    tasks = TaskModels(models, expanded)
    assign_case_codes(tasks.model, groups)
    if groups:
        tasks.bind_shared_components(groups)
    return tasks
