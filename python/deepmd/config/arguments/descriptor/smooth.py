# SPDX-License-Identifier: LGPL-3.0-or-later
"""Smooth descriptors and attention-based variants."""

from collections.abc import (
    Callable,
)

from dargs import (
    Argument,
)

from deepmd.config.model import (
    DESCRIPTOR_FIELD_ALIASES,
)
from deepmd.dpmodel.descriptor import (
    DescrptDPA1,
    DescrptSeA,
    DescrptSeAttenV2,
    DescrptSeR,
    DescrptSeT,
    DescrptSeTTebd,
)

from ..common import (
    ACTIVATION_FN_DICT,
    PRECISION_DICT,
    component_field,
    list_to_doc,
)

_AUTO_SEL = (
    'Use "auto" or "auto:factor" to estimate the capacity from training data. '
    "The maximum neighbor count is multiplied by the factor and rounded up "
    'to a multiple of four. "auto" uses a factor of 1.1.'
)
_SET_DAVG_ZERO = (
    "Keep the mean of the environment matrix at zero during normalization. "
    "Enable this when specifying isolated-atom energies with `atom_ener`."
)
_TEBD_DIM = "Number of channels in each atom-type embedding."
_USE_ECONF = "Use electronic configurations in the atom-type embedding."
_TEBD_BIAS = "Include a bias in the atom-type embedding layer."
_CONCAT_TEBD = "Append the central atom's type embedding to its descriptor."


def _embedding(*, mixed_types: bool) -> list[Argument]:
    """Declare the input-level geometry and training widths of smooth models."""
    if mixed_types:
        selection = [int, list[int], str]
        doc_sel = (
            "Total neighbor capacity, shared across types. For a list of "
            "capacities in type-map order, only the sum is used. "
        )
    else:
        selection = [list[int], str]
        doc_sel = (
            "Neighbor capacity for each atom type, in type-map order. "
            "Choose enough slots for the largest neighborhood of each type. "
        )
    return [
        Argument(
            "sel", selection, optional=True, default="auto", doc=doc_sel + _AUTO_SEL
        ),
        Argument("rcut", float, optional=True, default=6.0, doc="Cutoff radius in Å."),
        Argument(
            "rcut_smth",
            float,
            optional=True,
            default=0.5,
            doc="Distance in Å where smoothing begins. The switch reaches zero at `rcut`.",
        ),
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=[10, 20, 40],
            doc="Embedding layer widths. Equal or doubled widths allow a skip connection.",
        ),
    ]


def _axis_neuron(kind: str) -> Argument:
    return Argument(
        "axis_neuron",
        int,
        optional=True,
        default=4,
        alias=[DESCRIPTOR_FIELD_ALIASES[kind]["axis_neuron"]],
        doc="Number of columns of the embedding matrix used to form the descriptor.",
    )


def _network(field: Callable[..., Argument]) -> list[Argument]:
    return [
        field(
            "activation_function",
            str,
            doc=f"Embedding activation. Supported values are {list_to_doc(ACTIVATION_FN_DICT)}",
        ),
        field("resnet_dt", bool, doc="Use a trainable step size for skip connections."),
    ]


def _parameters(field: Callable[..., Argument]) -> list[Argument]:
    return [
        Argument(
            "precision",
            str,
            optional=True,
            default="default",
            doc=f"Embedding parameter precision. Supported values are {list_to_doc(PRECISION_DICT)}",
        ),
        field("trainable", bool, doc="Train the embedding parameters."),
        Argument(
            "seed", [int, None], optional=True, doc="Parameter initialization seed."
        ),
    ]


def _environment(field: Callable[..., Argument]) -> list[Argument]:
    return [
        field(
            "exclude_types",
            list[list[int]],
            doc="Pairs of type indices excluded from the descriptor.",
        ),
        field(
            "env_protection",
            float,
            doc="Distance in Å added to the radial denominator to regularize coincident sites.",
        ),
    ]


def descrpt_se_a_args() -> list[Argument]:
    field = component_field(DescrptSeA)
    return [
        *_embedding(mixed_types=False),
        _axis_neuron("se_e2_a"),
        *_network(field),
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
        *_parameters(field),
        *_environment(field),
        field("set_davg_zero", bool, doc=_SET_DAVG_ZERO),
    ]


def descrpt_se_t_args() -> list[Argument]:
    field = component_field(DescrptSeT)
    return [
        *_embedding(mixed_types=False),
        *_network(field),
        *_parameters(field),
        field("set_davg_zero", bool, doc=_SET_DAVG_ZERO),
        *_environment(field),
    ]


def descrpt_se_r_args() -> list[Argument]:
    field = component_field(DescrptSeR)
    return [
        *_embedding(mixed_types=False),
        *_network(field),
        field(
            "type_one_side",
            bool,
            doc="Must be true. The radial descriptor selects the network by neighbor type.",
        ),
        *_parameters(field),
        *_environment(field),
        field("set_davg_zero", bool, doc=_SET_DAVG_ZERO),
    ]


def _attention(field: Callable[..., Argument], kind: str) -> list[Argument]:
    return [
        *_embedding(mixed_types=True),
        _axis_neuron(kind),
        Argument(
            "lmax",
            int,
            optional=True,
            doc="Maximum angular degree of the aggregated moments, from 1 through 4.",
        ),
        *_network(field),
        field(
            "type_one_side",
            bool,
            doc="Use only the neighbor type embedding, omitting the central type.",
        ),
        *_parameters(field),
        *_environment(field),
        field("attn", int, doc="Hidden width of each attention layer."),
        field(
            "attn_layer",
            int,
            doc=(
                "Number of attention layers. In strip mode, compression tabulates "
                "the type embedding for any layer count and the radial embedding "
                "only when `attn_layer` is zero."
            ),
        ),
        field(
            "attn_dotr", bool, doc="Weight attention by the cosine of the bond angle."
        ),
        field(
            "attn_mask",
            bool,
            doc="Must be false. Masking the attention diagonal is unsupported.",
        ),
    ]


def _attention_embedding(field: Callable[..., Argument]) -> list[Argument]:
    return [
        field(
            "trainable_ln", bool, doc="Train the layer normalization shift and scale."
        ),
        Argument(
            "ln_eps",
            float,
            optional=True,
            default=None,
            doc="Regularization constant for layer normalization.",
        ),
        field("tebd_dim", int, doc=_TEBD_DIM),
        field("use_econf_tebd", bool, doc=_USE_ECONF),
        field("use_tebd_bias", bool, doc=_TEBD_BIAS),
    ]


def _attention_output(field: Callable[..., Argument]) -> list[Argument]:
    return [
        field(
            "scaling_factor",
            float,
            doc=(
                "Scale the query-key dot product by ``1 / sqrt(d * scaling_factor)``, "
                "where d is the width of one attention head."
            ),
        ),
        field("normalize", bool, doc="Normalize hidden vectors in attention."),
        Argument(
            "temperature",
            float,
            optional=True,
            doc="Override the query-key multiplier derived from `scaling_factor`.",
        ),
        field("concat_output_tebd", bool, doc=_CONCAT_TEBD),
    ]


def descrpt_se_atten_args() -> list[Argument]:
    field = component_field(DescrptDPA1)
    return [
        *_attention(field, "se_atten"),
        field(
            "stripped_type_embedding",
            bool,
            doc=(
                "Select `strip` with true and `concat` with false. "
                "Leave unset to use `tebd_input_mode`."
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
            "set_davg_zero", bool, optional=True, default=True, doc=_SET_DAVG_ZERO
        ),
        *_attention_embedding(field),
        field(
            "tebd_input_mode",
            str,
            doc=(
                "In `concat` mode the network reads radial features and type "
                "embeddings together. In `strip` mode a separate network maps "
                "the type embeddings to multipliers for the radial features."
            ),
        ),
        *_attention_output(field),
    ]


def descrpt_se_e3_tebd_args() -> list[Argument]:
    field = component_field(DescrptSeTTebd)
    return [
        *_embedding(mixed_types=True),
        field("tebd_dim", int, doc=_TEBD_DIM),
        field(
            "tebd_input_mode",
            str,
            doc=(
                "In `concat` mode the embedding network reads the bond angle and "
                "both neighbor type embeddings. In `strip` mode the type network "
                "modulates the angular embedding."
            ),
        ),
        *_network(field),
        field("set_davg_zero", bool, doc=_SET_DAVG_ZERO),
        *_environment(field),
        field(
            "smooth",
            bool,
            doc="Apply both neighbors' smooth cutoff factors to stripped type embeddings.",
        ),
        *_parameters(field),
        field("concat_output_tebd", bool, doc=_CONCAT_TEBD),
        field("use_econf_tebd", bool, doc=_USE_ECONF),
        Argument("use_tebd_bias", bool, optional=True, default=True, doc=_TEBD_BIAS),
    ]


def descrpt_se_atten_v2_args() -> list[Argument]:
    field = component_field(DescrptSeAttenV2)
    return [
        *_attention(field, "se_atten_v2"),
        field("set_davg_zero", bool, doc=_SET_DAVG_ZERO),
        *_attention_embedding(field),
        *_attention_output(field),
    ]
