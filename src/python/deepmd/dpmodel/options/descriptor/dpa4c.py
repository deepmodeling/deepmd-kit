# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4C compact descriptor settings."""

from dargs import (
    Argument,
)

from deepmd.dpmodel.options.layers import (
    embedding,
    environment,
)
from deepmd.dpmodel.options.layers.environment import (
    valid_pairs,
)
from deepmd.dpmodel.options.layers.radial import (
    _DENSITY_FLOOR,
    _FULL_NEIGHBORS,
    _radial_basis,
)

SUPPORTED_CHANNELS = (8, 16, 32, 64, 128)
SUPPORTED_LMAX = (2, 3, 4)


def descrpt_dpa4c_args() -> list[Argument]:
    """Return the DPA4C descriptor arguments."""
    return [
        Argument("sel", str, optional=True, doc=_FULL_NEIGHBORS),
        Argument(
            "rcut",
            [float, list[float]],
            optional=True,
            default=6.0,
            doc=(
                "Supply one positive cutoff in Å for all blocks or a non-increasing "
                "list of ``n_blocks`` positive cutoffs in Å. The first cutoff sets "
                "the range of the neighbor graph and radial basis. Each block uses "
                "its own cutoff for messages."
            ),
        ),
        Argument(
            "channels",
            int,
            optional=True,
            default=32,
            doc=(
                "Width of scalar and edge features. For standard profiles, "
                f"choose from {', '.join(map(str, SUPPORTED_CHANNELS))}."
            ),
        ),
        Argument(
            "lmax",
            int,
            optional=True,
            default=2,
            doc=f"Maximum angular degree. Choose from {', '.join(map(str, SUPPORTED_LMAX))}.",
        ),
        *_radial_basis(),
        Argument(
            "radial_modes",
            int,
            optional=True,
            default=0,
            doc=(
                "Number of shared radial profiles that each ordered pair of atom "
                "types mixes with its own coefficients. At zero, each pair rescales "
                "one shared radial function."
            ),
        ),
        Argument(
            "n_blocks",
            int,
            optional=True,
            default=1,
            doc=(
                "Number of message-passing blocks, at least one. Each block adds "
                "one hop to the receptive field. Use ``rcut`` to set each hop's range."
            ),
        ),
        Argument(
            "exclude_types",
            list[list[int]],
            optional=True,
            default=[],
            extra_check=valid_pairs,
            doc=environment.EXCLUDE_TYPES,
        ),
        Argument(
            "precision", str, optional=True, default="float32", doc=embedding.PRECISION
        ),
        Argument(
            "trainable", bool, optional=True, default=True, doc=embedding.TRAINABLE
        ),
        Argument(
            "add_chg_spin_ebd",
            bool,
            optional=True,
            default=False,
            doc=(
                "Condition the central type embedding and the hidden state of "
                "the ordered type-pair encoder on the frame. " + embedding.CHARGE_SPIN
            ),
        ),
        embedding.default_chg_spin(
            " The default also applies to isolated atoms without an explicit "
            "reference condition. Compression requires a default and supports "
            "one condition per request.",
        ),
        Argument(
            "density_floor",
            float,
            optional=True,
            default=0.0,
            doc=_DENSITY_FLOOR + "Use zero for a fixed floor.",
        ),
        Argument(
            "degree_channels",
            [list[int], None],
            optional=True,
            default=None,
            doc=(
                "Supply 3 to 5 positive integer widths, one per degree starting "
                "at zero. The first sets ``channels`` and must be a multiple of 8. "
                "No width may exceed the first. The list length sets ``lmax`` to "
                "that length minus one. Omit ``degree_channels`` to use the standard "
                "profile derived from ``channels`` and ``lmax``, as required for native "
                "spin and compression."
            ),
        ),
        Argument(
            "swiglu_width_multiple",
            int,
            optional=True,
            default=8,
            doc=(
                "Round SwiGLU hidden widths up to a multiple of this positive "
                "integer in the radial and pair encoders and, when enabled, the "
                "charge and spin multiplicity embedding."
            ),
        ),
        Argument("seed", [int, None], optional=True, default=None, doc=embedding.SEED),
    ]
