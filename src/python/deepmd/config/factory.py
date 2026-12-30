# SPDX-License-Identifier: LGPL-3.0-or-later
"""Construction of models from training configurations and component registries."""

import copy
from dataclasses import (
    dataclass,
)
from types import (
    ModuleType,
)
from typing import (
    Any,
)

from deepmd.components import (
    DESCRIPTOR_TYPE_ALIASES,
    DPA4_DESCRIPTOR_TYPES,
    DPA4_FITTINGS,
    DPA4_TYPES,
)
from deepmd.config.bridging import (
    composition_pairs_for_child,
    contact_descriptor,
    expand_bridging_method,
    resolve_bridging_options,
    resolve_sezm_pair_exclude_types,
    route_canonical_learned_options,
)
from deepmd.config.model import (
    descriptor_leaves,
    env_protection_descriptors,
    has_bridging,
    protect_grid_centers,
    validate_srtab,
)
from deepmd.config.output_bias import (
    resolve_preset_out_bias_tables,
)
from deepmd.config.presets import (
    expand_model_preset,
)
from deepmd.dpmodel import (
    atomic_model,
)
from deepmd.dpmodel.elements.output_bias import (
    project_preset_out_bias,
)
from deepmd.dpmodel.model import (
    BaseModel,
)
from deepmd.dpmodel.neighbor.short_range import (
    DEFAULT_INNER_MODE,
    DEFAULT_SMIN_ALPHA,
)
from deepmd.dpmodel.serialization import (
    deserialize_model,
    serialize_from_file,
)
from deepmd.dpmodel.spin import (
    DEFAULT_SPIN_SCHEME,
    Spin,
    SpinSelection,
    is_native_spin_scheme,
    normalize_spin_use_spin,
    spin_selection,
)
from deepmd.dpmodel.stats import (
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


def _prepare_bridge(data: dict) -> tuple[int, dict] | None:
    """Bind the analytical window and learned options to one learned sibling."""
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
            "An `inner_potential` sub-model bridges exactly one learned sibling."
        )
    if data.get("weights", "mean") != "sum":
        raise ValueError('A bridged linear_ener composition requires `weights: "sum"`.')
    learned = children[1 - index]
    if any(child["type_map"] != data["type_map"] for child in children):
        raise ValueError(
            "A bridged linear_ener composition requires each child's type_map "
            "to match the composition type_map."
        )
    descriptor = learned["descriptor"]
    if descriptor.get("type", "dpa4") not in DPA4_DESCRIPTOR_TYPES:
        raise NotImplementedError(
            "Analytical bridging requires a DPA4/SeZM or DPA4C descriptor."
        )
    options = resolve_bridging_options(children[index])
    learned["descriptor"] = contact_descriptor(descriptor, options)
    route_canonical_learned_options(data, learned)
    data["preset_out_bias"] = learned.get("preset_out_bias")
    return index, options


@dataclass(frozen=True)
class ModelFactory:
    """Bind component registries and constructors to the composition rules.

    The model registry selects learned and composite output types. The atomic
    constructors operate on live components, preserving training state
    and options that have no representation in a portable model record.
    """

    model_base: type
    atomic_models: ModuleType

    def get_model(self, data: dict) -> Any:
        """Construct a model from one training configuration without modifying it."""
        data = resolve_preset_out_bias_tables(expand_model_preset(data))
        validate_srtab(data)
        if data.get("lora") is not None:
            raise NotImplementedError("`lora` is not supported.")
        is_property = data.get("fitting_net", {}).get("type") == "property"
        data = expand_bridging_method(data, add_potential=not is_property)
        kind = data.get("type", "standard")
        if kind == "linear_ener":
            if "spin" in data:
                return self._native_spin_model(data)
            atomic = self._linear_atomic_model(data)
            return self.model_base.get_class_by_type(kind)(atomic_model_=atomic)
        if kind in DPA4_TYPES:
            data = self._dpa4_config(data)
        elif kind != "standard":
            return self.model_base.get_class_by_type(kind).get_model(data)
        if "spin" in data:
            if is_native_spin_scheme(data["spin"].get("scheme", DEFAULT_SPIN_SCHEME)):
                return self._native_spin_model(data)
            return self._spin_model(data)
        if "use_srtab" in data:
            return self._zbl_model(data)
        return self._standard_model(data)

    def _model_components(self, data: dict) -> tuple[Any, Any]:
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
        type_map = data["type_map"]
        fitting_data = copy.deepcopy(data.get("fitting_net", {}))
        fitting_type = fitting_data.pop("type", "ener")
        if "use_srtab" in data and fitting_type != "ener":
            raise ValueError(f"Unknown fitting type {fitting_type}")
        fitting_cls = self.model_base._fitting_base.get_class_by_type(fitting_type)
        descriptor_data = copy.deepcopy(data["descriptor"])
        if fitting_type == "density":
            protect_grid_centers(descriptor_data)
        descriptor_cls = self.model_base._descriptor_base.get_class_by_type(
            descriptor_data.pop("type")
        )
        descriptor_data.update(ntypes=len(type_map), type_map=list(type_map))
        try:
            descriptor = descriptor_cls(**descriptor_data)
        except TypeError as err:
            if "use_spin" not in descriptor_data or "use_spin" not in str(err):
                raise
            raise NotImplementedError(
                "The native spin scheme requires a descriptor with native spin "
                f"support. {data['descriptor']['type']!r} does not accept `use_spin`."
            ) from err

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
        fitting = fitting_cls(**fitting_data)
        return descriptor, fitting

    def _learned_components(self, data: dict) -> dict:
        """Build the descriptor, fitting and any requested long-range contribution."""
        config = data.get("long_range")
        descriptor, fitting = self._model_components(data)
        components = {
            "descriptor": descriptor,
            "fitting": fitting,
            "data_stat_protect": data.get("data_stat_protect", DEFAULT_STAT_PROTECT),
        }
        if config is not None:
            options = copy.deepcopy(config)
            long_range = self.atomic_models.DPAtomicModel.base_long_range_cls
            module = long_range.get_class_by_type(options.pop("type"))
            components["long_range"] = module.from_config(
                options,
                descriptor,
                fitting,
                fitting_seed=data.get("fitting_net", {}).get("seed"),
            )
        return components

    def _standard_model(self, data: dict) -> Any:
        """Build a learned output model through the model registry."""
        components = self._learned_components(data)
        model_cls = self.model_base.for_fitting(components["fitting"])
        return model_cls(**components, **_model_options(data))

    def _learned_atomic_model(self, data: dict) -> Any:
        """Construct a learned child with its own exclusions and output statistics."""
        components = self._learned_components(data)
        return self.atomic_models.DPAtomicModel(**components, **_model_options(data))

    @staticmethod
    def _dpa4_config(
        data: dict, *, composition_pairs: list[list[int]] | None = None
    ) -> dict:
        """Bind the DPA4 descriptor, fitting defaults and model-wide exclusions."""
        descriptor = {"type": "dpa4", **data.get("descriptor", {})}
        fitting = {"type": "dpa4_ener", **data.get("fitting_net", {})}
        if descriptor["type"] not in DPA4_TYPES:
            raise ValueError(
                "Model type 'dpa4' requires a DPA4/SeZM descriptor, but got "
                f"descriptor type '{descriptor['type']}'."
            )
        if fitting["type"] not in DPA4_FITTINGS:
            raise ValueError(
                "Model type 'dpa4' requires a 'dpa4_ener' or 'property' fitting, but "
                f"got fitting_net type '{fitting['type']}'."
            )
        return {
            **data,
            "descriptor": descriptor,
            "fitting_net": fitting,
            "pair_exclude_types": resolve_sezm_pair_exclude_types(
                data, composition_pairs=composition_pairs
            ),
        }

    def _zbl_model(self, data: dict) -> Any:
        """Switch a learned energy to the configured short-range pair table."""
        if data.get("long_range") is not None:
            raise NotImplementedError(
                "a long-range module is not supported with the tabulated ZBL "
                "potential (`use_srtab`)"
            )
        learned = self.atomic_models.DPAtomicModel(
            **self._learned_components(data), type_map=data["type_map"]
        )
        descriptor = learned.descriptor
        pairtab = self.atomic_models.PairTabAtomicModel(
            data["use_srtab"],
            descriptor.get_rcut(),
            descriptor.get_sel(),
            type_map=data["type_map"],
        )
        return self.model_base.get_class_by_type("zbl")(
            learned,
            pairtab,
            data["sw_rmin"],
            data["sw_rmax"],
            smin_alpha=data.get("smin_alpha", DEFAULT_SMIN_ALPHA),
            **_model_options(data),
        )

    def _build_child(self, parent: dict, child: dict) -> Any:
        """Construct one component that is independent of its siblings."""
        if child.get("type") == "pairtab":
            return self.atomic_models.PairTabAtomicModel(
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
        descriptor_type = child["descriptor"].get("type")
        if child.get("type") in DPA4_TYPES or descriptor_type in DPA4_TYPES:
            # A DPA4 child owns its reference, even when no preset is assigned.
            child = self._dpa4_config(
                child, composition_pairs=composition_pairs_for_child(parent, child)
            )
        else:
            # Standard fittings reference the composition's isolated atoms,
            # expressed in the child descriptor's element order.
            child["preset_out_bias"] = project_preset_out_bias(
                parent.get("preset_out_bias"), parent["type_map"], child["type_map"]
            )
        return self._learned_atomic_model(child)

    def _linear_atomic_model(
        self, data: dict, *, spin: SpinSelection | None = None
    ) -> Any:
        """Compose atomic energies in input order, deriving the contact geometry once."""
        if data.get("shared_dict"):
            raise NotImplementedError("`shared_dict` is not supported for linear_ener.")
        if data.get("long_range") is not None:
            raise ValueError("Set `long_range` on a learned linear_ener sub-model.")
        data = {**data, "models": [dict(child) for child in data["models"]]}
        for child in data["models"]:
            child.setdefault("type_map", list(data["type_map"]))
            if spin is not None and "descriptor" in child:
                child["descriptor"] = _spin_descriptor(child, spin)
            if has_bridging(child):
                raise ValueError(
                    "`bridging_method` is not supported on a linear_ener sub-model. "
                    "Add an `inner_potential` child to the composition."
                )
            for option in ("lora", "spin"):
                if child.get(option) is not None:
                    raise NotImplementedError(
                        f"`{option}` is not supported on a linear_ener sub-model."
                    )
        bridge = _prepare_bridge(data)
        # The learned sibling defines precision and cutoff for the analytical
        # term. Construct it first even if the analytical term is listed first.
        models = [
            self._build_child(data, child)
            for child in data["models"]
            if child.get("type") != "inner_potential"
        ]
        if bridge is not None:
            index, options = bridge
            descriptor = models[0].descriptor
            inner = self.atomic_models.InnerPotentialAtomicModel(
                **_model_options(data["models"][index]),
                mode=data["models"][index].get("mode", DEFAULT_INNER_MODE),
                precision=descriptor.precision,
                rcut=min(getattr(descriptor, "block_rcut", [descriptor.get_rcut()])),
                sel=descriptor.get_sel(),
                truncation=options["truncation"],
            )
            models.insert(index, inner)
        return self.atomic_models.LinearEnergyAtomicModel(
            models=models,
            weights=data.get("weights", "mean"),
            **_model_options(data),
        )

    def _native_spin_model(self, data: dict) -> Any:
        """Condition each learned descriptor and wrap the resulting atomic model."""
        config = data["spin"]
        selection = spin_selection(data)
        if selection is None or selection.mode is None:
            raise NotImplementedError(
                "Spin linear_ener models support only spin scheme 'native'."
            )
        spin = Spin(
            use_spin=selection.mask(data["type_map"]),
            virtual_scale=config.get("virtual_scale", 1.0)
            if "models" in data
            else None,
            allow_missing_label=config.get("allow_missing_label", False),
        )
        if "models" in data:
            atomic = self._linear_atomic_model(data, spin=selection)
        else:
            descriptor = _spin_descriptor(data, selection)
            atomic = self._learned_atomic_model({**data, "descriptor": descriptor})
        if not atomic.supports_native_spin():
            raise NotImplementedError(
                "spin scheme 'native' requires an atomic model declaring "
                "supports_native_spin()"
            )
        return self.model_base.get_class_by_type("native_spin")(
            atomic_model_=atomic, spin=spin
        )

    def _spin_model(self, data: dict) -> Any:
        """Build a DeepSpin backbone with virtual types and pair exclusions."""
        spin = Spin(
            use_spin=normalize_spin_use_spin(
                data["spin"]["use_spin"], data["type_map"]
            ),
            virtual_scale=data["spin"].get("virtual_scale"),
        )
        data = copy.deepcopy(data)
        elements = data["type_map"]
        data["type_map"] = elements + [item + "_spin" for item in elements]
        data["preset_out_bias"] = project_preset_out_bias(
            data.get("preset_out_bias"), elements, data["type_map"]
        )
        pairs = spin.get_pair_exclude_types(
            exclude_types=data.get("pair_exclude_types")
        )
        data["pair_exclude_types"] = pairs
        # Each leaf owns its input statistics. SE-A allocates neighbor slots
        # per type, including one virtual type for each physical type.
        for leaf in descriptor_leaves(data["descriptor"]):
            leaf["exclude_types"] = pairs
            if (
                leaf["type"] in ("se_e2_a", *DESCRIPTOR_TYPE_ALIASES["se_e2_a"])
                and len(leaf["sel"]) == spin.ntypes_real
            ):
                leaf["sel"] = leaf["sel"] * 2
        data["atom_exclude_types"] = spin.get_atom_exclude_types(
            exclude_types=data.get("atom_exclude_types")
        )
        for descriptor in env_protection_descriptors(data["descriptor"]):
            descriptor.setdefault("env_protection", 1e-6)
        backbone = self._standard_model(data)
        return self.model_base.get_class_by_type("spin_ener")(
            backbone_model=backbone, spin=spin
        )


_FACTORY = ModelFactory(BaseModel, atomic_model)


def get_model(data: dict) -> BaseModel:
    """Construct a reference model or open a portable model by filename."""
    if data.get("type") == "frozen":
        return deserialize_model(serialize_from_file(data["model_file"]))
    return _FACTORY.get_model(data)
