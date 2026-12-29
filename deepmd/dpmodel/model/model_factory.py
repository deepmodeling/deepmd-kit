# SPDX-License-Identifier: LGPL-3.0-or-later
"""Construction of models from training configurations and backend registries."""

import copy
from dataclasses import (
    dataclass,
)
from typing import (
    Any,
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
    DEFAULT_PROPERTY_NEURON,
    DESCRIPTOR_TYPE_ALIASES,
    FITTING_TYPE_ALIASES,
    NEURON_ALIAS,
)
from deepmd.config.presets import (
    expand_model_preset,
)
from deepmd.dpmodel.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.dpmodel.fitting.dpa4_ener import (
    _resolve_auto_neuron,
)
from deepmd.dpmodel.spin import (
    Spin,
    env_protection_descriptors,
    is_native_spin_scheme,
    normalize_spin_use_spin,
    parse_spin_scheme,
)

DPA4_TYPES = ("dpa4", *DESCRIPTOR_TYPE_ALIASES["dpa4"])
DPA4_DESCRIPTOR_TYPES = (*DPA4_TYPES, "dpa4c", *DESCRIPTOR_TYPE_ALIASES["dpa4c"])
_DPA4_FITTINGS = ("dpa4_ener", *FITTING_TYPE_ALIASES["dpa4_ener"])


def model_type_for_fitting(fitting_type: str) -> str:
    """Return the model registry key associated with a training fitting type."""
    return "ener" if fitting_type == "direct_force_ener" else fitting_type


def validate_descriptors(model: dict[str, Any]) -> None:
    """Check descriptor constraints on the leaves of a normalized model."""
    for child in model.get("models", ()):
        validate_descriptors(child)
    descriptor = model.get("descriptor")
    if not isinstance(descriptor, dict):
        return
    leaves = descriptor["list"] if descriptor.get("type") == "hybrid" else (descriptor,)
    for leaf in leaves:
        cls = BaseDescriptor.get_plugins().get(leaf.get("type"))
        if cls is not None:
            cls.validate_config(leaf)


def resolve_property_model(model: dict[str, Any]) -> dict[str, Any] | None:
    """Resolve an invariant property head when the descriptor supplies defaults.

    The property and energy tasks share the descriptor contact statistics.
    Only the energy model adds a pair potential. Explicit fitting settings
    take precedence over the defaults for newly constructed heads.
    """
    fitting = model.get("fitting_net")
    descriptor = model.get("descriptor")
    if not isinstance(fitting, dict) or fitting.get("type") != "property":
        return None
    if not isinstance(descriptor, dict):
        return None
    model_type = str(model.get("type", "standard")).lower()
    family = str(descriptor.get("type", model.get("type", ""))).lower()
    if model_type in ("dpa4", "sezm") and family not in ("dpa4", "sezm"):
        raise ValueError(f"Model type {model_type!r} requires a DPA4 descriptor.")
    desc_cls = BaseDescriptor.get_plugins().get(family)
    if desc_cls is None:
        return None
    defaults = desc_cls.property_head_defaults(descriptor)
    if defaults is None:
        return None
    if model_type not in ("standard", "dpa4", "sezm"):
        raise ValueError(
            "A graph property requires a descriptor and a property fitting."
        )
    method = str(model.get("bridging_method", "none")).lower()
    if method not in ("none", "", "nlh"):
        raise ValueError("A graph property accepts bridging_method 'nlh' or 'none'.")
    if model.get("spin") is not None:
        raise ValueError("A graph property does not support spin.")
    if fitting.get("vacuum_ref") or "energy" in (model.get("preset_out_bias") or {}):
        raise ValueError("A graph property cannot use vacuum energy or an energy bias.")
    if fitting.get("task_dim", 1) < 1:
        raise ValueError("A property model requires task_dim >= 1.")
    # A normalized branch already owns all of its explicit and default
    # settings. In particular a stored width must survive reconstruction.
    if (
        model_type == "standard"
        and "type" in descriptor
        and {"precision", "neuron", *defaults} <= fitting.keys()
    ):
        return None
    head = {"precision": descriptor.get("precision", "float32"), **defaults, **fitting}
    if NEURON_ALIAS in fitting and "neuron" not in fitting:
        head["neuron"] = head.pop(NEURON_ALIAS)
    head.setdefault("neuron", list(DEFAULT_PROPERTY_NEURON))
    return {
        **model,
        "type": "standard",
        "descriptor": {"type": family, **descriptor},
        "fitting_net": head,
    }


def _has_bridging(data: dict) -> bool:
    return str(data.get("bridging_method", "none")).lower() not in ("none", "")


def validate_srtab(data: dict) -> None:
    """Require a standalone switch for a short-range tabulated potential."""
    if data.get("type") == "linear_ener":
        if "use_srtab" in data or any(
            "use_srtab" in child for child in data.get("models", ())
        ):
            raise NotImplementedError(
                "`use_srtab` switching is not supported on linear_ener or its "
                "sub-models. An additive table is a separate `pairtab` sub-model."
            )
    elif "use_srtab" in data and ("spin" in data or _has_bridging(data)):
        raise NotImplementedError(
            "`use_srtab` switching cannot be combined with spin or bridging_method."
        )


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


@dataclass(frozen=True, kw_only=True)
class BackendModelFactory:
    """Bind a backend's registries and constructors to the composition rules.

    The model registry selects learned and composite output types. The atomic
    constructors operate on live backend objects, preserving training state
    and options that have no representation in a portable model record.
    """

    descriptor_base: type
    fitting_base: type
    model_base: type
    backend_name: str
    atomic_model: type
    pairtab_model: type
    zbl_model: type
    linear_atomic_model: type | None = None
    inner_potential_model: type | None = None
    spin_model: type | None = None
    long_range_base: type | None = None

    def _property_config(self, data: dict) -> dict:
        if _has_bridging(data):
            raise ValueError("Property fitting does not support analytical bridging.")
        return data

    def get_model(self, data: dict) -> Any:
        """Construct a model from one training configuration without modifying it."""
        if "preset" in data:
            data = expand_model_preset(data)
        validate_srtab(data)
        if data.get("lora") is not None:
            raise NotImplementedError(
                f"`lora` is not supported in the {self.backend_name} backend."
            )
        is_property = data.get("fitting_net", {}).get("type") == "property"
        if is_property:
            data = self._property_config(data)
        if _has_bridging(data):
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
            if is_native_spin_scheme(data["spin"].get("scheme", "deepspin")):
                return self._native_spin_model(data)
            if kind in DPA4_TYPES:
                raise NotImplementedError(
                    "DPA4/SeZM spin models require a native spin scheme."
                )
            return self._spin_model(data)
        if "use_srtab" in data:
            return self._zbl_model(data)
        return self._standard_model(data)

    def _model_components(self, data: dict) -> tuple[Any, Any, str]:
        """Bind descriptor dimensions and conditioning to the fitting network."""
        if "type_embedding" in data:
            raise ValueError(
                f"In the {self.backend_name} backend, type_embedding is not at the "
                "model level, but within the descriptor."
            )
        if "fitting" in data:
            raise ValueError(
                "Training configurations use `fitting_net`. Load a portable model "
                "containing `fitting` with BaseModel.deserialize()."
            )
        type_map = data["type_map"]
        fitting_data = copy.deepcopy(data.get("fitting_net", {}))
        fitting_type = fitting_data.pop("type", "ener")
        fitting_cls = self.fitting_base.get_class_by_type(fitting_type)
        descriptor_data = copy.deepcopy(data["descriptor"])
        descriptor_cls = self.descriptor_base.get_class_by_type(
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
        if fitting_type in {"dipole", "polar"}:
            width = descriptor.get_rotation_dim()
            if width <= 0:
                raise ValueError(
                    f"The {fitting_type} fitting requires a rotation matrix, "
                    f"which {type(descriptor).__name__} does not provide."
                )
            fitting_data["embedding_width"] = width
        if "direct" in fitting_type:
            fitting_data["out_dim"] = descriptor.get_dim_emb()
            if "ener" in fitting_type:
                fitting_data["return_energy"] = True
        if fitting_type == "property" and data.get("type") in DPA4_TYPES:
            fitting_data["neuron"] = _resolve_auto_neuron(
                fitting_data.get("neuron"),
                dim_descrpt=fitting_data["dim_descrpt"],
                numb_fparam=fitting_data.get("numb_fparam", 0),
                numb_aparam=fitting_data.get("numb_aparam", 0),
                dim_case_embd=fitting_data.get("dim_case_embd", 0),
                case_film_embd=False,
                use_aparam_as_mask=False,
            )
        fitting = fitting_cls(**fitting_data)
        return descriptor, fitting, fitting_type

    def _learned_components(self, data: dict) -> tuple[dict, str]:
        """Build the descriptor, fitting and any requested long-range contribution."""
        config = data.get("long_range")
        if config is not None and self.long_range_base is None:
            raise NotImplementedError(
                f"long-range modules are not supported in the {self.backend_name} backend"
            )
        descriptor, fitting, fitting_type = self._model_components(data)
        components = {"descriptor": descriptor, "fitting": fitting}
        if config is not None:
            options = copy.deepcopy(config)
            module = self.long_range_base.get_class_by_type(options.pop("type"))
            components["long_range"] = module.from_config(
                options,
                descriptor,
                fitting,
                fitting_seed=data.get("fitting_net", {}).get("seed"),
            )
        return components, fitting_type

    def _standard_model(self, data: dict) -> Any:
        """Build a learned output model through the backend model registry."""
        components, fitting_type = self._learned_components(data)
        model_type = model_type_for_fitting(fitting_type)
        model_cls = self.model_base.get_class_by_type(model_type)
        return model_cls(**components, **_model_options(data))

    def _learned_atomic_model(self, data: dict) -> Any:
        """Construct a learned child with its own exclusions and output statistics."""
        components, _ = self._learned_components(data)
        return self.atomic_model(**components, **_model_options(data))

    def _dpa4_config(
        self, data: dict, *, composition_pairs: list[list[int]] | None = None
    ) -> dict:
        """Bind the DPA4 descriptor, fitting defaults and model-wide exclusions."""
        if "dpa4_ener" not in self.model_base.get_plugins():
            raise NotImplementedError(
                f"The DPA4 model type is not supported in the {self.backend_name} backend."
            )
        descriptor = {"type": "dpa4", **data.get("descriptor", {})}
        fitting = {"type": "dpa4_ener", **data.get("fitting_net", {})}
        if descriptor["type"] not in DPA4_TYPES:
            raise ValueError(
                "Model type 'dpa4' requires a DPA4/SeZM descriptor, but got "
                f"descriptor type '{descriptor['type']}'."
            )
        if fitting["type"] not in _DPA4_FITTINGS and not (
            fitting["type"] == "property"
            and "dpa4_property" in self.model_base.get_plugins()
        ):
            raise ValueError(
                "Model type 'dpa4' requires the DPA4/SeZM energy fitting net, but "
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
        descriptor, fitting, fitting_type = self._model_components(data)
        if fitting_type != "ener":
            raise ValueError(f"Unknown fitting type {fitting_type}")
        learned = self.atomic_model(descriptor, fitting, type_map=data["type_map"])
        pairtab = self.pairtab_model(
            data["use_srtab"],
            descriptor.get_rcut(),
            descriptor.get_sel(),
            type_map=data["type_map"],
        )
        return self.zbl_model(
            learned,
            pairtab,
            data["sw_rmin"],
            data["sw_rmax"],
            smin_alpha=data.get("smin_alpha", 0.1),
            **_model_options(data),
        )

    def _build_child(self, parent: dict, child: dict) -> Any:
        """Construct one component that is independent of its siblings."""
        if child.get("type") == "pairtab":
            return self.pairtab_model(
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
            child = self._dpa4_config(
                child, composition_pairs=composition_pairs_for_child(parent, child)
            )
        else:
            # The composition fits the output statistics, so its preset
            # determines the vacuum reference of a standard fitting.
            child["preset_out_bias"] = parent.get("preset_out_bias")
        return self._learned_atomic_model(child)

    def _linear_atomic_model(
        self, data: dict, *, conditioning: dict | None = None
    ) -> Any:
        """Compose atomic energies in input order, deriving the contact geometry once."""
        if self.linear_atomic_model is None or self.inner_potential_model is None:
            raise NotImplementedError(
                f"linear_ener is not supported in the {self.backend_name} backend."
            )
        if data.get("shared_dict"):
            raise NotImplementedError(
                f"`shared_dict` is not supported for linear_ener in the "
                f"{self.backend_name} backend."
            )
        if data.get("long_range") is not None:
            raise ValueError("Set `long_range` on a learned linear_ener sub-model.")
        data = {**data, "models": [dict(child) for child in data["models"]]}
        for child in data["models"]:
            child.setdefault("type_map", list(data["type_map"]))
            if conditioning is not None and "descriptor" in child:
                child["descriptor"] = {**child["descriptor"], **conditioning}
            if _has_bridging(child):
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
            inner = self.inner_potential_model(
                **_model_options(data["models"][index]),
                mode=data["models"][index].get("mode", "zbl"),
                precision=descriptor.precision,
                rcut=min(getattr(descriptor, "block_rcut", [descriptor.get_rcut()])),
                sel=descriptor.get_sel(),
                truncation=options["truncation"],
            )
            models.insert(index, inner)
        return self.linear_atomic_model(
            models=models,
            weights=data.get("weights", "mean"),
            **_model_options(data),
        )

    def _native_spin_model(self, data: dict) -> Any:
        """Condition each learned descriptor and wrap the resulting atomic model."""
        if "native_spin" not in self.model_base.get_plugins():
            raise NotImplementedError(
                f"Native spin is not supported in the {self.backend_name} backend."
            )
        config = data["spin"]
        mode = parse_spin_scheme(config.get("scheme", "deepspin"))
        if mode is None:
            raise NotImplementedError(
                "Spin linear_ener models support only spin scheme 'native'."
            )
        use_spin = normalize_spin_use_spin(config["use_spin"], data["type_map"])
        spin = Spin(
            use_spin=use_spin,
            virtual_scale=config.get("virtual_scale", 1.0)
            if "models" in data
            else None,
            allow_missing_label=config.get("allow_missing_label", False),
        )
        conditioning = {"use_spin": use_spin, "spin_mode": mode}
        if "models" in data:
            atomic = self._linear_atomic_model(data, conditioning=conditioning)
        else:
            descriptor = {**data["descriptor"], **conditioning}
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
        if self.spin_model is None:
            raise NotImplementedError(
                f"Spin model is not supported in the {self.backend_name} backend."
            )
        spin = Spin(
            use_spin=normalize_spin_use_spin(
                data["spin"]["use_spin"], data["type_map"]
            ),
            virtual_scale=data["spin"]["virtual_scale"],
        )
        data = copy.deepcopy(data)
        data["type_map"] += [item + "_spin" for item in data["type_map"]]
        pairs = spin.get_pair_exclude_types(
            exclude_types=data.get("pair_exclude_types")
        )
        data["pair_exclude_types"] = pairs
        data["descriptor"]["exclude_types"] = pairs
        data["atom_exclude_types"] = spin.get_atom_exclude_types(
            exclude_types=data.get("atom_exclude_types")
        )
        for descriptor in env_protection_descriptors(data["descriptor"]):
            descriptor.setdefault("env_protection", 1e-6)
        if data["descriptor"]["type"] == "se_e2_a":
            data["descriptor"]["sel"] += data["descriptor"]["sel"]
        backbone = self._standard_model(data)
        return self.spin_model(backbone_model=backbone, spin=spin)
