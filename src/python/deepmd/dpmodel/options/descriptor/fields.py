# SPDX-License-Identifier: LGPL-3.0-or-later
"""Input fields shared across descriptor families."""

from dargs import (
    Argument,
)

from deepmd.dpmodel.charge_state import (
    CHARGE_RANGE,
    MULTIPLICITY_RANGE,
    validate_charge_state,
)

from ..common import (
    PRECISION_CHOICES,
    valid_pairs,
)

_AXIS_ALIASES = {"axis_neuron": "n_axis_neuron"}
DESCRIPTOR_FIELD_ALIASES = {
    "se_e2_a": _AXIS_ALIASES,
    "se_atten": {**_AXIS_ALIASES, "smooth_type_embedding": "smooth_type_embdding"},
    "se_atten_v2": _AXIS_ALIASES,
    "dpa2": {"add_tebd_to_repinit_out": "repformer_add_type_ebd_to_seq"},
    "dpa4": {"mixing_layers": "so2_layers"},
}
REPFLOW_FIELD_ALIASES = {
    "edge_init_use_dist": "edge_use_dist",
    "use_exp_switch": "use_env_envelope",
}

AUTO_SEL = (
    "With ``auto:factor``, multiply the training maximum by a positive finite "
    "factor, discard the fractional part, then round up to a multiple of four. "
    "``auto`` uses a factor of 1.1. On restart, automatic selection reuses "
    "the saved capacity."
)
MIXED_SEL = "Total neighbor capacity per center across all atom types. " + AUTO_SEL
RCUT_SMTH = "Distance in Å where smoothing begins. The switch reaches zero at ``rcut``."
EXCLUDE_TYPES = (
    "Exclude both directions of each pair of type indices from the descriptor. "
    "Use ``model.pair_exclude_types`` to also exclude analytical interactions such as ZBL."
)
SET_DAVG_ZERO = (
    "Keep the mean of the environment matrix at zero during normalization. "
    "Enable this for zero-descriptor subtraction with ``atom_ener``."
)
NEURON = "Hidden layer widths. Equal or doubled widths allow a skip connection."
AXIS_NEURON = (
    "Number of leading columns of the aggregated feature matrix to pair "
    "with all columns when forming rotational invariants."
)
RESNET_DT = "Use a trainable step size for skip connections."
TEBD_DIM = "Number of channels in each atom-type embedding."
TEBD_INPUT_MODE = (
    "In ``concat`` mode the embedding network reads radial features and type "
    "embeddings together. In ``strip`` mode a separate type network modulates "
    "the radial network's output."
)
TYPE_ONE_SIDE = (
    "Use only the neighbor type embedding for each pair. When disabled, "
    "include both neighbor and center embeddings."
)
USE_ECONF = "Use electronic configurations in the atom-type embedding."
TEBD_BIAS = "Include a bias in the atom-type embedding layer."
CONCAT_TEBD = "Append the central atom's type embedding to its descriptor."
CHARGE_SPIN = (
    "Supply ``charge_spin`` with shape ``(nframes, 2)``. Each row contains an "
    f"integer total charge from {CHARGE_RANGE[0]} to {CHARGE_RANGE[1] - 1} in "
    "elementary charge units and an integer spin multiplicity index from "
    f"{MULTIPLICITY_RANGE[0]} to {MULTIPLICITY_RANGE[1] - 1}. These embedding "
    "indices are independent of per-atom magnetic moments."
)
PRECISION = (
    f"Descriptor parameter precision. Supported values are {PRECISION_CHOICES} "
    "The value ``default`` selects the interface precision."
)
TRAINABLE = "Train the descriptor parameters."
SEED = "Random seed for parameter initialization."


def precision() -> Argument:
    """Use the interface precision for an unspecified training input."""
    return Argument("precision", str, optional=True, default="default", doc=PRECISION)


def default_chg_spin(note: str = "") -> Argument:
    def check(pair: list[float] | None) -> bool:
        if pair is not None:
            validate_charge_state(pair)
        return True

    return Argument(
        "default_chg_spin",
        list[float],
        optional=True,
        default=None,
        extra_check=check,
        doc=(
            "With ``add_chg_spin_ebd`` enabled, use this ``[charge, multiplicity]`` "
            "pair for frames without ``charge_spin``. Fine-tuning inherits the "
            "pretrained default unless you supply a pair here. If the resolved "
            "default is ``null``, provide explicit frame conditions." + note
        ),
    )


def environment(*, exclusion_note: str = "") -> list[Argument]:
    return [
        Argument(
            "exclude_types",
            list[list[int]],
            optional=True,
            default=[],
            extra_check=valid_pairs,
            doc=EXCLUDE_TYPES + exclusion_note,
        ),
        Argument(
            "env_protection",
            float,
            optional=True,
            default=0.0,
            doc=(
                "Finite, nonnegative distance in Å added to the radial denominator. "
                "Zero disables protection against division by zero. DeepSpin uses "
                "1e-6 Å when the field is omitted."
            ),
        ),
    ]


def initialization(*, trainable_doc: str = TRAINABLE) -> list[Argument]:
    return [
        Argument("trainable", bool, optional=True, default=True, doc=trainable_doc),
        Argument("seed", [int, None], optional=True, doc=SEED),
    ]
