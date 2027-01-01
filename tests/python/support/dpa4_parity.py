# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 models with active projections and their inversion symmetry."""

import numpy as np
import torch

from deepmd.dpmodel.descriptor.dpa4 import (
    DescrptDPA4,
)
from deepmd.execution.runtime import (
    env,
)

from ...cases.data.neighbor_lists import (
    TestCaseSingleFrameWithNlist,
)
from ...cases.models.dpa4 import (
    jitter_zero_arrays,
)


class DPA4Frame(TestCaseSingleFrameWithNlist):
    """Two permutations of local atoms and a periodic image with its owner."""

    def setup_method(self) -> None:
        super().setUp()
        self.device = env.DEVICE

    def inputs(
        self, dtype: torch.dtype = torch.float64
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.coord_ext, dtype=dtype, device=self.device),
            torch.tensor(self.atype_ext, dtype=torch.int64, device=self.device),
            torch.tensor(self.nlist, dtype=torch.int64, device=self.device),
            torch.tensor(self.mapping, dtype=torch.int64, device=self.device),
        )


def message_sensitive_descriptor(
    descriptor: DescrptDPA4, seed: int = 99
) -> DescrptDPA4:
    """Perturb zero-initialized residuals so predictions respond to neighbor edges."""
    device = next(descriptor.parameters()).device
    data = jitter_zero_arrays(descriptor.serialize(), np.random.default_rng(seed))
    result = DescrptDPA4.deserialize(data).to(device).train(descriptor.training)
    return result


@torch.no_grad()
def perturb_parameters(model: torch.nn.Module, seed: int) -> None:
    """Give every projection a nonzero response at the model's working precision."""
    generator = torch.Generator(device=next(model.parameters()).device).manual_seed(
        seed
    )
    for parameter in model.parameters():
        parameter.add_(
            0.05
            * torch.randn(
                parameter.shape,
                generator=generator,
                dtype=parameter.dtype,
                device=parameter.device,
            )
        )


def check_inversion(
    original: dict[str, torch.Tensor],
    inverted: dict[str, torch.Tensor],
    energy_tol: float = 2e-9,
) -> None:
    """Spatial inversion reverses forces and preserves energies and virials."""
    assert original["force"].abs().max() > 1e-8
    for key, sign, tol in (
        ("energy", 1, energy_tol),
        ("force", -1, 2e-9),
        ("virial", 1, 2e-9),
    ):
        torch.testing.assert_close(
            inverted[key], sign * original[key], atol=tol, rtol=tol
        )
