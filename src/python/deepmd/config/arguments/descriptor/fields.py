# SPDX-License-Identifier: LGPL-3.0-or-later
"""Input fields shared across descriptor families."""

from collections.abc import (
    Callable,
)

from dargs import (
    Argument,
)

from ..common import (
    PRECISION_CHOICES,
    valid_pairs,
)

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
    "Each row of ``charge_spin`` contains the total charge in elementary charge "
    "units and the spin multiplicity of one frame. The array has shape "
    "``(nframes, 2)``. This condition is separate from per-atom magnetic moments."
)
DEFAULT_CHG_SPIN = (
    "With ``add_chg_spin_ebd`` enabled, use this ``[charge, multiplicity]`` pair "
    "for frames without ``charge_spin``. Fine-tuning inherits the pretrained "
    "default unless you supply a pair here. If the resolved default is ``null``, "
    "provide explicit frame conditions."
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


def environment(field: Callable[..., Argument]) -> list[Argument]:
    return [
        field(
            "exclude_types", list[list[int]], extra_check=valid_pairs, doc=EXCLUDE_TYPES
        ),
        field(
            "env_protection",
            float,
            doc=(
                "Distance in Å added to the radial denominator to avoid division by "
                "zero. DeepSpin uses 1e-6 Å when the field is omitted."
            ),
        ),
    ]


def initialization(field: Callable[..., Argument]) -> list[Argument]:
    return [
        field("trainable", bool, doc=TRAINABLE),
        Argument("seed", [int, None], optional=True, doc=SEED),
    ]
