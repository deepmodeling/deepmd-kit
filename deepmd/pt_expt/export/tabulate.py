# SPDX-License-Identifier: LGPL-3.0-or-later
"""Build frozen tabulation parameters for PyTorch descriptors."""

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.compression.tables import DPTabulate as DPTabulateBase


class DPTabulate(DPTabulateBase):
    """Build interpolation tables for a descriptor's embedding networks.

    Parameters
    ----------
    descrpt
        Descriptor or block whose serialized record contains statistics and
        embeddings. For DPA2, use the repinit block.
    neuron
        Number of neurons in each embedding layer.
    type_one_side
        Whether the embedding depends only on the neighbor type.
    activation_fn
        Name of the embedding network's activation function.
    """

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
        """Run shared tabulation math on the parameter device."""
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
