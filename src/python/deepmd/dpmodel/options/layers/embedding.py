# SPDX-License-Identifier: LGPL-3.0-or-later
"""Embedding widths, frame conditions and initialization fields."""

from dargs import (
    Argument,
)

from deepmd.atomistic.charge_state import (
    CHARGE_RANGE,
    MULTIPLICITY_RANGE,
    validate_charge_state,
)
from deepmd.dpmodel.definition.names import (
    DESCRIPTOR_FIELD_ALIASES,
)
from deepmd.dpmodel.options.layers import (
    environment,
)
from deepmd.dpmodel.options.layers.variants import (
    ACTIVATION_CHOICES,
    PRECISION_CHOICES,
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


def initialization(*, trainable_doc: str = TRAINABLE) -> list[Argument]:
    return [
        Argument("trainable", bool, optional=True, default=True, doc=trainable_doc),
        Argument("seed", [int, None], optional=True, doc=SEED),
    ]


def _embedding(*, mixed_types: bool) -> list[Argument]:
    """Declare the input-level geometry and training widths of smooth models."""
    if mixed_types:
        selection = [int, list[int], str]
        doc_sel = (
            environment.MIXED_SEL
            + " An integer sets the count directly. For a list, only the sum is used. "
            "This limits bounded neighborhoods. With full neighborhoods, "
            "the count still sets the normalization."
        )
    else:
        selection = [list[int], str]
        doc_sel = (
            "Neighbor capacity for each atom type in ``type_map`` order. "
            "Automatic selection measures the maximum for each type separately. "
            + environment.AUTO_SEL
        )
    return [
        Argument("sel", selection, optional=True, default="auto", doc=doc_sel),
        Argument("rcut", float, optional=True, default=6.0, doc="Cutoff radius in Å."),
        Argument(
            "rcut_smth",
            float,
            optional=True,
            default=0.5,
            doc=environment.RCUT_SMTH,
        ),
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=[10, 20, 40],
            doc=NEURON,
        ),
    ]


def _axis_neuron(kind: str) -> Argument:
    doc = AXIS_NEURON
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
        Argument("resnet_dt", bool, optional=True, default=False, doc=RESNET_DT),
    ]
