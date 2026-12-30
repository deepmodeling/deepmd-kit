# SPDX-License-Identifier: LGPL-3.0-or-later
"""Descriptor variant registry and hybrid composition."""

from dargs import (
    Argument,
    Variant,
)

from deepmd.config.model import (
    DESCRIPTOR_TYPE_ALIASES,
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

doc_se_e2_a = "Smooth two-body descriptor with radial and directional features."
doc_se_e2_r = "Smooth two-body descriptor using only interatomic distances."
doc_se_e3 = "Smooth three-body descriptor built from neighboring atom pairs."
doc_se_atten = "DPA1 descriptor with attention over neighbors."
doc_se_atten_v2 = "DPA1 with a separate type embedding and a smooth attention cutoff."
doc_hybrid = "Concatenate the features of a list of descriptors."
doc_se_zm = "DPA4 (SeZM), an equivariant message-passing descriptor."
doc_descrpt_unimol = (
    "Uni-Mol v1 transformer for molecular properties and self-supervised training. "
    "Every atom attends to every other atom. Periodic cells are unsupported."
)

descrpt_args_plugin = ArgsPlugin()


def descrpt_variant_type_args(exclude_hybrid: bool = False) -> Variant:
    doc_descrpt_type = "The type of the descriptor."

    return ComponentVariant(
        descrpt_args_plugin,
        exclude_hybrid=exclude_hybrid,
        doc=doc_descrpt_type,
    )


def descrpt_hybrid_args() -> list[Argument]:
    doc_list = "A list of descriptor definitions"

    return [
        Argument(
            "list",
            list,
            optional=False,
            doc=doc_list,
            repeat=True,
            sub_fields=[],
            sub_variants=[descrpt_variant_type_args(exclude_hybrid=True)],
            fold_subdoc=True,
        )
    ]


# Declaration order is the choice and documentation order for the descriptor variant.
descrpt_args_plugin.register(
    "se_e2_a",
    alias=DESCRIPTOR_TYPE_ALIASES["se_e2_a"],
    doc=doc_se_e2_a,
)(descrpt_se_a_args)
descrpt_args_plugin.register(
    "dpa4c",
    alias=DESCRIPTOR_TYPE_ALIASES["dpa4c"],
    doc="DPA4C is the compact and compressible degree-wise descriptor of the DPA4 family.",
)(descrpt_dpa4c_args)
descrpt_args_plugin.register(
    "dpa4",
    alias=DESCRIPTOR_TYPE_ALIASES["dpa4"],
    doc=doc_se_zm,
)(descrpt_se_zm_args)
descrpt_args_plugin.register(
    "se_e3",
    alias=DESCRIPTOR_TYPE_ALIASES["se_e3"],
    doc=doc_se_e3,
)(descrpt_se_t_args)
descrpt_args_plugin.register(
    "se_e2_r",
    alias=DESCRIPTOR_TYPE_ALIASES["se_e2_r"],
    doc=doc_se_e2_r,
)(descrpt_se_r_args)
descrpt_args_plugin.register(
    "hybrid",
    doc=doc_hybrid,
)(descrpt_hybrid_args)
descrpt_args_plugin.register(
    "se_atten",
    alias=DESCRIPTOR_TYPE_ALIASES["se_atten"],
    doc=doc_se_atten,
)(descrpt_se_atten_args)
descrpt_args_plugin.register("se_e3_tebd")(descrpt_se_e3_tebd_args)
descrpt_args_plugin.register(
    "se_atten_v2",
    doc=doc_se_atten_v2,
)(descrpt_se_atten_v2_args)
descrpt_args_plugin.register("dpa2")(descrpt_dpa2_args)
descrpt_args_plugin.register("dpa3")(descrpt_dpa3_args)
descrpt_args_plugin.register("unimol", doc=doc_descrpt_unimol)(descrpt_unimol_args)
