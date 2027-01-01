# SPDX-License-Identifier: LGPL-3.0-or-later
"""Descriptor variant registry and hybrid composition."""

from dargs import (
    Argument,
    Variant,
)

from deepmd.components import (
    DESCRIPTOR_TYPE_ALIASES,
)
from deepmd.dpmodel.descriptor import (
    BaseDescriptor,
)

from ..plugin import (
    ArgsPlugin,
    ComponentVariant,
)
from .dpa import (
    descrpt_dpa2_args,
    descrpt_dpa3_args,
)
from .dpa4 import (
    descrpt_dpa4c_args,
    descrpt_se_zm_args,
)
from .smooth import (
    descrpt_se_a_args,
    descrpt_se_atten_args,
    descrpt_se_atten_v2_args,
    descrpt_se_e3_tebd_args,
    descrpt_se_r_args,
    descrpt_se_t_args,
)
from .unimol import (
    descrpt_unimol_args,
)

descrpt_args_plugin = ArgsPlugin(BaseDescriptor)


def descrpt_variant_type_args(exclude_hybrid: bool = False) -> Variant:
    return ComponentVariant(
        descrpt_args_plugin,
        allowed=(lambda component: component.name != "hybrid")
        if exclude_hybrid
        else None,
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
descrpt_args_plugin.register(
    "se_e2_a",
    alias=DESCRIPTOR_TYPE_ALIASES["se_e2_a"],
    doc="Smooth two-body descriptor with radial and directional features.",
)(descrpt_se_a_args)
descrpt_args_plugin.register(
    "dpa4c",
    alias=DESCRIPTOR_TYPE_ALIASES["dpa4c"],
    doc="Compact DPA4 descriptor with per-degree channel widths and support for compression.",
)(descrpt_dpa4c_args)
descrpt_args_plugin.register(
    "dpa4",
    alias=DESCRIPTOR_TYPE_ALIASES["dpa4"],
    doc="DPA4 (SeZM), an equivariant message-passing descriptor.",
)(descrpt_se_zm_args)
descrpt_args_plugin.register(
    "se_e3",
    alias=DESCRIPTOR_TYPE_ALIASES["se_e3"],
    doc="Smooth three-body descriptor built from neighboring atom pairs.",
)(descrpt_se_t_args)
descrpt_args_plugin.register(
    "se_e2_r",
    alias=DESCRIPTOR_TYPE_ALIASES["se_e2_r"],
    doc="Smooth two-body descriptor using only interatomic distances.",
)(descrpt_se_r_args)
descrpt_args_plugin.register(
    "hybrid",
    doc="Concatenate features from several descriptors.",
)(descrpt_hybrid_args)
descrpt_args_plugin.register(
    "se_atten",
    alias=DESCRIPTOR_TYPE_ALIASES["se_atten"],
    doc="DPA1 descriptor with attention over neighbors.",
)(descrpt_se_atten_args)
descrpt_args_plugin.register(
    "se_e3_tebd",
    doc="Three-body descriptor with type embeddings.",
)(descrpt_se_e3_tebd_args)
descrpt_args_plugin.register(
    "se_atten_v2",
    doc="DPA1 with a separate type embedding and a smooth attention cutoff.",
)(descrpt_se_atten_v2_args)
descrpt_args_plugin.register(
    "dpa2",
    doc="DPA2 initializes atom features and refines them with Repformer.",
)(descrpt_dpa2_args)
descrpt_args_plugin.register(
    "dpa3",
    doc="DPA3 updates atom and pair features, with optional angle updates.",
)(descrpt_dpa3_args)
descrpt_args_plugin.register(
    "unimol",
    doc=(
        "Uni-Mol v1 transformer for molecular properties and self-supervised training. "
        "Every atom attends to every other atom. Periodic cells are unsupported."
    ),
)(descrpt_unimol_args)
