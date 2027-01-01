# SPDX-License-Identifier: LGPL-3.0-or-later
"""Smooth two-body and three-body descriptor settings."""

from dargs import (
    Argument,
)

from deepmd.dpmodel.options.layers import (
    embedding,
    environment,
)
from deepmd.dpmodel.options.layers.embedding import (
    _axis_neuron,
    _embedding,
    _network,
)

_RADIAL_EXCLUSIONS = (
    " With a nonzero radial mean, an excluded slot contributes zero after "
    "normalization but a vacant slot contributes the negative mean divided "
    "by the standard deviation. Energy can jump when an excluded pair crosses "
    "the cutoff. Set ``set_davg_zero`` to true to avoid this difference."
)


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
        embedding.precision(),
        *embedding.initialization(),
        *environment.environment(exclusion_note=_RADIAL_EXCLUSIONS),
        Argument(
            "set_davg_zero",
            bool,
            optional=True,
            default=False,
            doc=environment.SET_DAVG_ZERO,
        ),
    ]


def descrpt_se_t_args() -> list[Argument]:
    return [
        *_embedding(mixed_types=False),
        *_network(),
        embedding.precision(),
        *embedding.initialization(),
        Argument(
            "set_davg_zero",
            bool,
            optional=True,
            default=False,
            doc=environment.SET_DAVG_ZERO,
        ),
        *environment.environment(),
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
        embedding.precision(),
        *embedding.initialization(),
        *environment.environment(exclusion_note=_RADIAL_EXCLUSIONS),
        Argument(
            "set_davg_zero",
            bool,
            optional=True,
            default=False,
            doc=environment.SET_DAVG_ZERO,
        ),
    ]


def descrpt_se_e3_tebd_args() -> list[Argument]:
    return [
        *_embedding(mixed_types=True),
        Argument("tebd_dim", int, optional=True, default=8, doc=embedding.TEBD_DIM),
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
            "set_davg_zero",
            bool,
            optional=True,
            default=True,
            doc=environment.SET_DAVG_ZERO,
        ),
        *environment.environment(),
        Argument(
            "smooth",
            bool,
            optional=True,
            default=True,
            doc="Apply both neighbors' smooth cutoff factors to stripped type embeddings.",
        ),
        embedding.precision(),
        *embedding.initialization(),
        Argument(
            "concat_output_tebd",
            bool,
            optional=True,
            default=True,
            doc=embedding.CONCAT_TEBD,
        ),
        Argument(
            "use_econf_tebd",
            bool,
            optional=True,
            default=False,
            doc=embedding.USE_ECONF,
        ),
        Argument(
            "use_tebd_bias", bool, optional=True, default=True, doc=embedding.TEBD_BIAS
        ),
    ]
