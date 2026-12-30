# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

from deepmd.dpmodel.output_def import (
    FittingOutputDef,
)


def make_hessian_model(T_Model: type) -> type:
    """Make a model that can request Cartesian Hessians.

    The wrapper sets ``r_hessian`` on a private copy of the atomic output
    definition. A differentiable backend assembles both Cartesian axes
    in the input atom order.

    Parameters
    ----------
    T_Model
        The model. Should provide the ``atomic_output_def`` method.

    Returns
    -------
    The model that computes hessian.

    """

    class CM(T_Model):
        def __init__(
            self,
            *args: Any,
            **kwargs: Any,
        ) -> None:
            super().__init__(
                *args,
                **kwargs,
            )
            self.hess_fitting_def = super().atomic_output_def().copy()

        def requires_hessian(
            self,
            keys: str | list[str],
        ) -> None:
            """Set which output variable(s) requires hessian."""
            if isinstance(keys, str):
                keys = [keys]
            for kk in self.hess_fitting_def.keys():
                if kk in keys:
                    self.hess_fitting_def[kk].r_hessian = True

        def atomic_output_def(self) -> FittingOutputDef:
            """Get the fitting output def."""
            return self.hess_fitting_def

    return CM
