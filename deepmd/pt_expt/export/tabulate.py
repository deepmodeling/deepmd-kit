# SPDX-License-Identifier: LGPL-3.0-or-later
"""Build frozen tabulation parameters for PT-expt descriptors."""

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.compression.tables import DPTabulate as DPTabulateBase


class DPTabulate(DPTabulateBase):
    """Tabulation helper for pt_expt descriptors.

    The descriptor passed to this class must serialize to a dict with
    ``@variables`` (davg/dstd) and ``embeddings`` at the top level.
    For DPA2, pass the **repinit block** (not the full DPA2 descriptor)
    so that ``serialize()`` returns the correct structure directly.

    Parameters
    ----------
    descrpt
        The pt_expt descriptor (or sub-block) instance.
    neuron
        Number of neurons in each hidden layer of the embedding net.
    type_one_side
        Whether to use one-side type embedding.
    exclude_types
        Excluded type pairs.
    activation_fn_name
        Name of the activation function (e.g. "tanh", "gelu").
    """

    def __init__(
        self,
        descrpt: Any,
        neuron: list[int],
        type_one_side: bool = False,
        exclude_types: list[list[int]] | None = None,
        activation_fn_name: str = "tanh",
    ) -> None:
        super().__init__(
            descrpt,
            neuron,
            type_one_side,
            exclude_types,
            activation_fn_name=activation_fn_name,
        )

    def _table_keys(self) -> list[str | None]:
        """Return table names in the embedding network's checkpoint order."""
        if self.descrpt_type in ("Atten", "T_TEBD"):
            return ["filter_net"]
        if self.type_one_side:
            return [f"filter_-1_net_{j}" for j in range(self.ntypes)]
        # The first type varies fastest in NetworkCollection. SE-T retains
        # empty slots for the unused half of the symmetric type pairs.
        return [
            f"filter_{i}_net_{j}" if self.descrpt_type != "T" or i <= j else None
            for j in range(self.ntypes)
            for i in range(self.ntypes)
        ]

    def build_parameters(
        self,
        min_nbor_dist: float,
        extrapolate: float,
        stride_1: float,
        stride_2: float,
        check_frequency: int,
        *,
        dtype: torch.dtype,
        training: bool,
    ) -> tuple[torch.nn.ParameterList, torch.nn.ParameterList]:
        """Build spline coefficients and host grid metadata in descriptor order.

        Both lists keep their checkpoint keys and follow the owning descriptor's
        training mode. The parameters themselves remain frozen in either mode.
        """
        if self.descrpt_type in ("T", "T_TEBD"):
            # Angular embeddings use a tenfold grid spacing.
            stride_1 *= 10
            stride_2 *= 10
        lower, upper = self.build(min_nbor_dist, extrapolate, stride_1, stride_2)
        data = torch.nn.ParameterList()
        info = torch.nn.ParameterList()
        for key in self._table_keys():
            if key is None:
                coefficients = torch.empty(0, dtype=dtype, device="cpu")
                bounds = torch.zeros(6, dtype=dtype, device="cpu")
            else:
                coefficients = self.data[key].to(dtype=dtype)
                bounds = torch.as_tensor(
                    [
                        lower[key],
                        upper[key],
                        upper[key] * extrapolate,
                        stride_1,
                        stride_2,
                        check_frequency,
                    ],
                    dtype=dtype,
                    device="cpu",
                )
            data.append(torch.nn.Parameter(coefficients, requires_grad=False))
            info.append(torch.nn.Parameter(bounds, requires_grad=False))
        return data.train(training), info.train(training)

    def _get_math_backend_sample(self) -> Any:
        """Run shared tabulation math on the pt_expt torch device."""
        from deepmd.pt_expt.kernels.utils import (
            parameter_device,
        )

        return torch.empty((), dtype=torch.float64, device=parameter_device())

    def _convert_numpy_to_tensor(self) -> None:
        """Convert self.data from np.ndarray to torch.Tensor."""
        from deepmd.pt_expt.kernels.utils import (
            parameter_device,
        )

        for ii in self.data:
            self.data[ii] = torch.tensor(self.data[ii], device=parameter_device())  # pylint: disable=no-explicit-dtype
