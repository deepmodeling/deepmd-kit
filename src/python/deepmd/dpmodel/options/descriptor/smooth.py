# SPDX-License-Identifier: LGPL-3.0-or-later
"""Smooth descriptors and attention-based variants."""

from dargs import (
    Argument,
)

from deepmd.dpmodel.options.descriptor.fields import (
    DESCRIPTOR_FIELD_ALIASES,
)

from ..common import (
    ACTIVATION_CHOICES,
)
from . import (
    fields,
)

_ATTENTION_MEAN = (
    fields.SET_DAVG_ZERO
    + " For a continuous full-neighborhood cutoff, set this to true and "
    "``attn_layer`` to zero."
)
_RADIAL_EXCLUSIONS = (
    " With a nonzero radial mean, an excluded slot contributes zero after "
    "normalization but a vacant slot contributes the negative mean divided "
    "by the standard deviation. Energy can jump when an excluded pair crosses "
    "the cutoff. Set ``set_davg_zero`` to true to avoid this difference."
)


def _embedding(*, mixed_types: bool) -> list[Argument]:
    """Declare the input-level geometry and training widths of smooth models."""
    if mixed_types:
        selection = [int, list[int], str]
        doc_sel = (
            fields.MIXED_SEL
            + " An integer sets the count directly. For a list, only the sum is used. "
            "This limits bounded neighborhoods. With full neighborhoods, "
            "the count still sets the normalization."
        )
    else:
        selection = [list[int], str]
        doc_sel = (
            "Neighbor capacity for each atom type in ``type_map`` order. "
            "Automatic selection measures the maximum for each type separately. "
            + fields.AUTO_SEL
        )
    return [
        Argument("sel", selection, optional=True, default="auto", doc=doc_sel),
        Argument("rcut", float, optional=True, default=6.0, doc="Cutoff radius in Å."),
        Argument(
            "rcut_smth",
            float,
            optional=True,
            default=0.5,
            doc=fields.RCUT_SMTH,
        ),
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=[10, 20, 40],
            doc=fields.NEURON,
        ),
    ]


def _axis_neuron(kind: str) -> Argument:
    doc = fields.AXIS_NEURON
    if kind == "se_e2_a":
        doc += (
            " Use a value from 1 through ``neuron[-1]`` to retain geometric "
            "invariants. At zero, SE-A supplies only the rotation basis."
        )
    return Argument(
        "axis_neuron",
        int,
        optional=True,
        default=4,
        alias=[DESCRIPTOR_FIELD_ALIASES[kind]["axis_neuron"]],
        doc=doc,
    )


def _network() -> list[Argument]:
    return [
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=f"Embedding activation. Supported values are {ACTIVATION_CHOICES}",
        ),
        Argument("resnet_dt", bool, optional=True, default=False, doc=fields.RESNET_DT),
    ]


def descrpt_se_a_args() -> list[Argument]:
    return [
        *_embedding(mixed_types=False),
        _axis_neuron("se_e2_a"),
        *_network(),
        Argument(
            "type_one_side",
            bool,
            optional=True,
            default=False,
            doc=(
                "Select the embedding network by neighbor type alone. Otherwise "
                "the central and neighbor types select the network together."
            ),
        ),
        fields.precision(),
        *fields.initialization(),
        *fields.environment(exclusion_note=_RADIAL_EXCLUSIONS),
        Argument(
            "set_davg_zero",
            bool,
            optional=True,
            default=False,
            doc=fields.SET_DAVG_ZERO,
        ),
    ]


def descrpt_se_t_args() -> list[Argument]:
    return [
        *_embedding(mixed_types=False),
        *_network(),
        fields.precision(),
        *fields.initialization(),
        Argument(
            "set_davg_zero",
            bool,
            optional=True,
            default=False,
            doc=fields.SET_DAVG_ZERO,
        ),
        *fields.environment(),
    ]


def descrpt_se_r_args() -> list[Argument]:
    return [
        *_embedding(mixed_types=False),
        *_network(),
        Argument(
            "type_one_side",
            bool,
            optional=True,
            default=True,
            doc="Must be true. The radial descriptor selects the network by neighbor type.",
        ),
        fields.precision(),
        *fields.initialization(),
        *fields.environment(exclusion_note=_RADIAL_EXCLUSIONS),
        Argument(
            "set_davg_zero",
            bool,
            optional=True,
            default=False,
            doc=fields.SET_DAVG_ZERO,
        ),
    ]


def _attention(kind: str) -> list[Argument]:
    return [
        *_embedding(mixed_types=True),
        _axis_neuron(kind),
        Argument(
            "lmax",
            int,
            optional=True,
            doc="Maximum angular degree of the aggregated moments, from 1 through 4.",
        ),
        *_network(),
        Argument(
            "type_one_side",
            bool,
            optional=True,
            default=False,
            doc=fields.TYPE_ONE_SIDE,
        ),
        fields.precision(),
        *fields.initialization(),
        *fields.environment(),
        Argument(
            "attn",
            int,
            optional=True,
            default=128,
            doc="Hidden width of each attention layer.",
        ),
        Argument(
            "attn_layer",
            int,
            optional=True,
            default=2,
            doc=(
                "Number of attention layers. In strip mode, compression tabulates "
                "the type embedding for any layer count and the radial embedding "
                "only when ``attn_layer`` is zero."
            ),
        ),
        Argument(
            "attn_dotr",
            bool,
            optional=True,
            default=True,
            doc="Weight attention by the cosine of the bond angle.",
        ),
        Argument(
            "attn_mask",
            bool,
            optional=True,
            default=False,
            doc="Must be false. Masking the attention diagonal is unsupported.",
        ),
    ]


def _attention_embedding() -> list[Argument]:
    return [
        Argument(
            "trainable_ln",
            bool,
            optional=True,
            default=True,
            doc="Train the layer normalization shift and scale.",
        ),
        Argument(
            "ln_eps",
            float,
            optional=True,
            default=None,
            doc="Regularization constant for layer normalization.",
        ),
        Argument("tebd_dim", int, optional=True, default=8, doc=fields.TEBD_DIM),
        Argument(
            "use_econf_tebd", bool, optional=True, default=False, doc=fields.USE_ECONF
        ),
        Argument(
            "use_tebd_bias", bool, optional=True, default=False, doc=fields.TEBD_BIAS
        ),
    ]


def _attention_output() -> list[Argument]:
    return [
        Argument(
            "scaling_factor",
            float,
            optional=True,
            default=1.0,
            doc=(
                "Scale the query-key dot product by ``1 / sqrt(d * scaling_factor)``, "
                "where d is the width of one attention head."
            ),
        ),
        Argument(
            "normalize",
            bool,
            optional=True,
            default=True,
            doc="Normalize each query, key and value vector before computing attention.",
        ),
        Argument(
            "temperature",
            float,
            optional=True,
            doc="Override the query-key multiplier derived from ``scaling_factor``.",
        ),
        Argument(
            "concat_output_tebd",
            bool,
            optional=True,
            default=True,
            doc=fields.CONCAT_TEBD,
        ),
    ]


def descrpt_se_atten_args() -> list[Argument]:
    return [
        *_attention("se_atten"),
        Argument(
            "tebd_input_mode",
            str,
            optional=True,
            default="concat",
            doc=fields.TEBD_INPUT_MODE,
        ),
        Argument(
            "stripped_type_embedding",
            bool,
            optional=True,
            default=None,
            doc=(
                "Prefer ``tebd_input_mode``. A non-null value here overrides it. "
                "``true`` selects ``strip`` and ``false`` selects ``concat``."
            ),
        ),
        Argument(
            "smooth_type_embedding",
            bool,
            optional=True,
            default=False,
            alias=[DESCRIPTOR_FIELD_ALIASES["se_atten"]["smooth_type_embedding"]],
            doc="Apply the smooth cutoff to attention weights and stripped type embeddings.",
        ),
        Argument(
            "set_davg_zero", bool, optional=True, default=True, doc=_ATTENTION_MEAN
        ),
        *_attention_embedding(),
        *_attention_output(),
    ]


def descrpt_se_e3_tebd_args() -> list[Argument]:
    return [
        *_embedding(mixed_types=True),
        Argument("tebd_dim", int, optional=True, default=8, doc=fields.TEBD_DIM),
        Argument(
            "tebd_input_mode",
            str,
            optional=True,
            default="concat",
            doc=(
                "In ``concat`` mode the embedding network reads the bond angle and "
                "both neighbor type embeddings. In ``strip`` mode the type network "
                "modulates the angular embedding."
            ),
        ),
        *_network(),
        Argument(
            "set_davg_zero", bool, optional=True, default=True, doc=fields.SET_DAVG_ZERO
        ),
        *fields.environment(),
        Argument(
            "smooth",
            bool,
            optional=True,
            default=True,
            doc="Apply both neighbors' smooth cutoff factors to stripped type embeddings.",
        ),
        fields.precision(),
        *fields.initialization(),
        Argument(
            "concat_output_tebd",
            bool,
            optional=True,
            default=True,
            doc=fields.CONCAT_TEBD,
        ),
        Argument(
            "use_econf_tebd", bool, optional=True, default=False, doc=fields.USE_ECONF
        ),
        Argument(
            "use_tebd_bias", bool, optional=True, default=True, doc=fields.TEBD_BIAS
        ),
    ]


def descrpt_se_atten_v2_args() -> list[Argument]:
    return [
        *_attention("se_atten_v2"),
        Argument(
            "set_davg_zero", bool, optional=True, default=False, doc=_ATTENTION_MEAN
        ),
        *_attention_embedding(),
        *_attention_output(),
    ]
