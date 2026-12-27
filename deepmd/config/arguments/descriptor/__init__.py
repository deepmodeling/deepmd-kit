# SPDX-License-Identifier: LGPL-3.0-or-later
"""Descriptor variant registry and hybrid composition."""

from dargs import (
    Argument,
    Variant,
)

from deepmd.config.model import (
    DESCRIPTOR_TYPE_ALIASES,
)

from ..common import (
    supported_backends,
)
from ..plugin import (
    ArgsPlugin,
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
    descrpt_local_frame_args,
    descrpt_se_a_args,
    descrpt_se_a_ebd_v2_args,
    descrpt_se_a_mask_args,
    descrpt_se_a_tpe_args,
    descrpt_se_atten_args,
    descrpt_se_atten_v2_args,
    descrpt_se_e3_tebd_args,
    descrpt_se_r_args,
    descrpt_se_t_args,
)
from .unimol import (
    descrpt_unimol_args,
)

doc_loc_frame = "Defines a local frame at each atom, and computes the descriptor as local coordinates under this frame."
doc_se_e2_a = "Used by the smooth edition of Deep Potential. The full relative coordinates are used to construct the descriptor."
doc_se_e2_r = "Used by the smooth edition of Deep Potential. Only the distance between atoms is used to construct the descriptor."
doc_se_e3 = "Used by the smooth edition of Deep Potential. The full relative coordinates are used to construct the descriptor. Three-body embedding will be used by this descriptor."
doc_se_a_tpe = "Used by the smooth edition of Deep Potential. The full relative coordinates are used to construct the descriptor. Type embedding will be used by this descriptor."
doc_se_atten = "Used by the smooth edition of Deep Potential. The full relative coordinates are used to construct the descriptor. Attention mechanism will be used by this descriptor."
doc_se_atten_v2 = "Used by the smooth edition of Deep Potential. The full relative coordinates are used to construct the descriptor. Attention mechanism with new modifications will be used by this descriptor."
doc_se_a_mask = "Used by the smooth edition of Deep Potential. It can accept a variable number of atoms in a frame (Non-PBC system). *aparam* are required as an indicator matrix for the real/virtual sign of input atoms."
doc_hybrid = "Concatenate of a list of descriptors as a new descriptor."
doc_se_zm = (
    "DPA4/SeZM descriptor implemented as the SeZM (Smooth Equivariant "
    "Zone-bridging Model) architecture."
)
doc_descrpt_unimol = (
    "The Uni-Mol v1 transformer backbone. Every atom attends to every other atom, so the "
    "descriptor is neither local nor extensive and does not support periodic boundaries; it is "
    "intended for molecular property and self-supervised pretraining work."
)

descrpt_args_plugin = ArgsPlugin()


def descrpt_variant_type_args(exclude_hybrid: bool = False) -> Variant:
    doc_descrpt_type = "The type of the descriptor."

    return Variant(
        "type",
        descrpt_args_plugin.get_all_argument(exclude_hybrid=exclude_hybrid),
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
descrpt_args_plugin.register("loc_frame", doc=supported_backends("tf") + doc_loc_frame)(
    descrpt_local_frame_args
)
descrpt_args_plugin.register(
    "se_e2_a",
    alias=DESCRIPTOR_TYPE_ALIASES["se_e2_a"],
    doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2") + doc_se_e2_a,
)(descrpt_se_a_args)
descrpt_args_plugin.register(
    "dpa4c",
    alias=DESCRIPTOR_TYPE_ALIASES["dpa4c"],
    doc=supported_backends("pt_expt")
    + "DPA4C is the compact and compressible degree-wise descriptor of the DPA4 family.",
)(descrpt_dpa4c_args)
descrpt_args_plugin.register(
    "dpa4",
    alias=DESCRIPTOR_TYPE_ALIASES["dpa4"],
    doc=supported_backends("pt", "jax", "pt_expt") + doc_se_zm,
)(descrpt_se_zm_args)
descrpt_args_plugin.register(
    "se_e3",
    alias=DESCRIPTOR_TYPE_ALIASES["se_e3"],
    doc=supported_backends("tf", "pt", "jax", "pt_expt", "tf2") + doc_se_e3,
)(descrpt_se_t_args)
descrpt_args_plugin.register(
    "se_a_tpe",
    alias=DESCRIPTOR_TYPE_ALIASES["se_a_tpe"],
    doc=supported_backends("tf") + doc_se_a_tpe,
)(descrpt_se_a_tpe_args)
descrpt_args_plugin.register(
    "se_e2_r",
    alias=DESCRIPTOR_TYPE_ALIASES["se_e2_r"],
    doc=supported_backends("tf", "pt", "jax", "pt_expt", "tf2") + doc_se_e2_r,
)(descrpt_se_r_args)
descrpt_args_plugin.register(
    "hybrid",
    doc=supported_backends("tf", "pt", "jax", "pt_expt", "tf2") + doc_hybrid,
)(descrpt_hybrid_args)
descrpt_args_plugin.register(
    "se_atten",
    alias=DESCRIPTOR_TYPE_ALIASES["se_atten"],
    doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2") + doc_se_atten,
)(descrpt_se_atten_args)
descrpt_args_plugin.register(
    "se_e3_tebd", doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
)(descrpt_se_e3_tebd_args)
descrpt_args_plugin.register(
    "se_atten_v2",
    doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2") + doc_se_atten_v2,
)(descrpt_se_atten_v2_args)
descrpt_args_plugin.register(
    "dpa2", doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
)(descrpt_dpa2_args)
descrpt_args_plugin.register(
    "dpa3", doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
)(descrpt_dpa3_args)
descrpt_args_plugin.register(
    "se_a_ebd_v2",
    alias=DESCRIPTOR_TYPE_ALIASES["se_a_ebd_v2"],
    doc=supported_backends("tf"),
)(descrpt_se_a_ebd_v2_args)
descrpt_args_plugin.register("se_a_mask", doc=supported_backends("tf") + doc_se_a_mask)(
    descrpt_se_a_mask_args
)
descrpt_args_plugin.register(
    "unimol", doc=supported_backends("pt_expt") + doc_descrpt_unimol
)(descrpt_unimol_args)
