# SPDX-License-Identifier: LGPL-3.0-or-later
"""Residual updates for Repformer and RepFlow."""

from dargs import (
    Argument,
)

from deepmd.dpmodel.options.layers.variants import (
    ACTIVATION_CHOICES,
)

_ACTIVATION = f"Activation function. Supported values are {ACTIVATION_CHOICES}"


def _updates(style: str, residual: float, initialization: str) -> list[Argument]:
    """Declare how Repformer and RepFlow combine updates to each representation."""
    return [
        Argument(
            "update_style",
            str,
            optional=True,
            default=style,
            doc=(
                "For n updates, ``res_avg`` sums the representation and all updates "
                "and divides by ``sqrt(n + 1)``. ``res_incr`` divides the sum of the "
                "updates by ``sqrt(n)`` before adding it to the representation. "
                "``res_residual`` adds updates with learned residual weights."
            ),
        ),
        Argument(
            "update_residual",
            float,
            optional=True,
            default=residual,
            doc="Initial weight scale in ``res_residual`` mode. See ``update_residual_init``.",
        ),
        Argument(
            "update_residual_init",
            str,
            optional=True,
            default=initialization,
            doc=(
                "In ``res_residual`` mode, ``norm`` draws residual weights from a "
                "zero-mean normal distribution with standard deviation ``update_residual``. "
                "With ``const``, each weight starts at ``update_residual``. "
                "Frozen projections start with zero residual weights."
            ),
        ),
    ]
