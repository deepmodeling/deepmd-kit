# SPDX-License-Identifier: LGPL-3.0-or-later
"""Descriptor variant registry and hybrid composition."""

from typing import (
    Any,
)

from dargs import (
    Argument,
    Variant,
)

from deepmd.dpmodel.definition.names import (
    DESCRIPTOR_TYPE_ALIASES,
    DPA4_TYPES,
)
from deepmd.dpmodel.definition.registry import (
    installed_component,
)
from deepmd.dpmodel.options.layers.variants import (
    ComponentFields,
    ComponentVariant,
)

from .dpa1 import (
    descrpt_se_atten_args,
    descrpt_se_atten_v2_args,
)
from .dpa2 import (
    descrpt_dpa2_args,
)
from .dpa3 import (
    descrpt_dpa3_args,
)
from .dpa4 import (
    descrpt_se_zm_args,
    validate_dpa4_options,
)
from .dpa4c import (
    descrpt_dpa4c_args,
)
from .se import (
    descrpt_se_a_args,
    descrpt_se_e3_tebd_args,
    descrpt_se_r_args,
    descrpt_se_t_args,
)
from .unimol import (
    descrpt_unimol_args,
)

descriptor_fields = ComponentFields("descriptor")


def uses_mixed_neighbors(name: str) -> bool:
    """Return whether all neighbor species share a slot capacity."""
    canonical = descriptor_fields.canonical_name(name)
    if canonical is not None:
        return canonical not in ("se_e2_a", "se_e2_r", "se_e3")

    from deepmd.dpmodel import (
        lookup,
    )
    from deepmd.dpmodel.descriptor.se.embedding import (
        SpeciesSE,
    )

    return not issubclass(lookup("descriptor", name).constructor, SpeciesSE)


def validate_descriptor_options(config: dict[str, Any]) -> None:
    """Check the constraints of the selected descriptor before construction."""
    kind = config.get("type")
    if kind in DPA4_TYPES:
        validate_dpa4_options(config)
    elif kind:
        extension = installed_component("descriptor", kind)
        if extension is not None:
            extension.constructor.validate_config(config)


def descrpt_variant_type_args(exclude_hybrid: bool = False) -> Variant:
    return ComponentVariant(
        descriptor_fields,
        allowed=(lambda name: name != "hybrid") if exclude_hybrid else None,
        doc="Descriptor type.",
    )


def descrpt_hybrid_args() -> list[Argument]:
    return [
        Argument(
            "list",
            list,
            optional=False,
            doc="List descriptors in concatenation order. Nested hybrids are unsupported.",
            repeat=True,
            extra_check=bool,
            extra_check_errmsg="must contain at least one descriptor",
            sub_fields=[],
            sub_variants=[descrpt_variant_type_args(exclude_hybrid=True)],
            fold_subdoc=True,
        )
    ]


# Declaration order is the choice and documentation order for the descriptor variant.
descriptor_fields.register(
    "se_e2_a",
    alias=DESCRIPTOR_TYPE_ALIASES["se_e2_a"],
    doc="Smooth two-body descriptor with radial and directional features.",
)(descrpt_se_a_args)
descriptor_fields.register(
    "dpa4c",
    alias=DESCRIPTOR_TYPE_ALIASES["dpa4c"],
    doc="Compact DPA4 descriptor with per-degree channel widths and support for compression.",
)(descrpt_dpa4c_args)
descriptor_fields.register(
    "dpa4",
    alias=DESCRIPTOR_TYPE_ALIASES["dpa4"],
    doc="DPA4 (SeZM), an equivariant message-passing descriptor.",
)(descrpt_se_zm_args)
descriptor_fields.register(
    "se_e3",
    alias=DESCRIPTOR_TYPE_ALIASES["se_e3"],
    doc="Smooth three-body descriptor built from neighboring atom pairs.",
)(descrpt_se_t_args)
descriptor_fields.register(
    "se_e2_r",
    alias=DESCRIPTOR_TYPE_ALIASES["se_e2_r"],
    doc="Smooth two-body descriptor using only interatomic distances.",
)(descrpt_se_r_args)
descriptor_fields.register(
    "hybrid",
    doc="Concatenate features from several descriptors.",
)(descrpt_hybrid_args)
descriptor_fields.register(
    "se_atten",
    alias=DESCRIPTOR_TYPE_ALIASES["se_atten"],
    doc="DPA1 descriptor with attention over neighbors.",
)(descrpt_se_atten_args)
descriptor_fields.register(
    "se_e3_tebd",
    doc="Three-body descriptor with type embeddings.",
)(descrpt_se_e3_tebd_args)
descriptor_fields.register(
    "se_atten_v2",
    doc="DPA1 with a separate type embedding and a smooth attention cutoff.",
)(descrpt_se_atten_v2_args)
descriptor_fields.register(
    "dpa2",
    doc="DPA2 initializes atom features and refines them with Repformer.",
)(descrpt_dpa2_args)
descriptor_fields.register(
    "dpa3",
    doc="DPA3 updates atom and pair features, with optional angle updates.",
)(descrpt_dpa3_args)
descriptor_fields.register(
    "unimol",
    doc=(
        "Uni-Mol v1 transformer for molecular properties and self-supervised training. "
        "Every atom attends to every other atom. Periodic cells are unsupported."
    ),
)(descrpt_unimol_args)
