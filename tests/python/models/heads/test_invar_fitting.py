# SPDX-License-Identifier: LGPL-3.0-or-later
"""Type selection and batched export for invariant fitting."""

import pytest
import torch

from deepmd.execution.heads import (
    InvarFitting,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)

from ....cases.models.fitting import (
    DIM_DESCRPT,
    fitting_inputs,
)
from ....cases.seed import (
    GLOBAL_SEED,
)
from ...export.export_helpers import (
    export_save_load_and_compare,
)


@pytest.mark.parametrize(("mixed_types", "excluded"), [(True, 1), (False, 0)])
def test_type_selection(mixed_types: bool, excluded: int) -> None:
    fitting = InvarFitting(
        "energy",
        2,
        DIM_DESCRPT,
        2,
        mixed_types=mixed_types,
        exclude_types=[excluded],
        seed=GLOBAL_SEED,
    ).to(DEVICE)
    restored = InvarFitting.deserialize(fitting.serialize()).to(DEVICE)
    assert set(restored.get_sel_type()) == {0, 1} - {excluded}
    descriptor, atype = (torch.as_tensor(x, device=DEVICE) for x in fitting_inputs())
    actual = restored(descriptor, atype)["energy"]
    torch.testing.assert_close(
        actual, fitting(descriptor, atype)["energy"], rtol=1e-7, atol=0
    )
    assert torch.count_nonzero(actual[atype == excluded]) == 0
    assert torch.count_nonzero(actual[atype != excluded]) > 0


def test_export_gradient() -> None:
    fitting = (
        InvarFitting(
            "energy",
            2,
            DIM_DESCRPT,
            1,
            numb_fparam=3,
            numb_aparam=4,
            mixed_types=True,
            precision="float64",
            seed=GLOBAL_SEED,
        )
        .to(DEVICE)
        .eval()
    )
    generator = torch.Generator(device=DEVICE).manual_seed(GLOBAL_SEED)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(
            *shape, generator=generator, dtype=torch.float64, device=DEVICE
        )

    features, types = fitting_inputs()
    descriptor = torch.as_tensor(features, device=DEVICE)
    atype = torch.as_tensor(types, device=DEVICE)
    nf, nloc = atype.shape

    def evaluate(
        descriptor: torch.Tensor,
        atype: torch.Tensor,
        fparam: torch.Tensor,
        aparam: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        descriptor = descriptor.detach().requires_grad_(True)
        output = fitting(descriptor, atype, fparam=fparam, aparam=aparam)
        energy = output["energy"]
        return energy, torch.autograd.grad(energy.sum(), descriptor)[0]

    inputs = (descriptor, atype, sample(nf, 3), sample(nf, nloc, 4))
    nframes = torch.export.Dim("nframes", min=1)
    export_save_load_and_compare(
        evaluate,
        inputs,
        evaluate(*inputs),
        tuple({0: nframes} for _ in inputs),
        extra_inputs=tuple(x[:1] for x in inputs),
        rtol=1e-10,
        atol=1e-10,
    )
