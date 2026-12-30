# SPDX-License-Identifier: LGPL-3.0-or-later
"""Type selection, input validation and batched export for invariant fitting."""

import pytest
import torch

from deepmd.execution.heads import (
    InvarFitting,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)

from ....cases.seed import (
    GLOBAL_SEED,
)
from ...export.export_helpers import (
    export_save_load_and_compare,
    make_fitting_dynamic_shapes,
)


@pytest.mark.parametrize(
    ("mixed_types", "out_dim", "exclude_types"),
    [(True, 1, []), (True, 2, [1]), (False, 2, [0])],
)
def test_type_selection(
    mixed_types: bool, out_dim: int, exclude_types: list[int]
) -> None:
    fitting = InvarFitting(
        "energy",
        2,
        12,
        out_dim,
        mixed_types=mixed_types,
        exclude_types=exclude_types,
        seed=GLOBAL_SEED,
    ).to(DEVICE)
    restored = InvarFitting.deserialize(fitting.serialize()).to(DEVICE)
    assert set(restored.get_sel_type()) == {0, 1} - set(exclude_types)
    atype = torch.tensor([[0, 0, 1], [1, 0, 0]], device=DEVICE)
    descriptor = torch.ones(2, 3, 12, dtype=torch.float64, device=DEVICE)
    actual = restored(descriptor, atype)["energy"]
    torch.testing.assert_close(
        actual, fitting(descriptor, atype)["energy"], rtol=1e-7, atol=0
    )
    for index in exclude_types:
        assert torch.count_nonzero(actual[atype == index]) == 0


class TestInvarFitting:
    def setup_method(self) -> None:
        self.fitting = (
            InvarFitting(
                "energy",
                2,
                12,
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

        self.descriptor = sample(2, 3, 12)
        self.atype = torch.tensor([[0, 0, 1], [1, 0, 0]], device=DEVICE)
        self.fparam = sample(2, 3)
        self.aparam = sample(2, 3, 4)

    def test_input_widths(self) -> None:
        inputs = {
            "descriptor": self.descriptor,
            "atype": self.atype,
            "fparam": self.fparam,
            "aparam": self.aparam,
        }
        for key, message in (
            ("descriptor", "Expected descriptor width 12, got 11"),
            ("fparam", "input fparam"),
            ("aparam", "input aparam"),
        ):
            with pytest.raises(ValueError, match=message):
                self.fitting(**{**inputs, key: inputs[key][..., :-1]})

    def test_export_gradient(self) -> None:
        def evaluate(
            descriptor: torch.Tensor,
            atype: torch.Tensor,
            fparam: torch.Tensor,
            aparam: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            descriptor = descriptor.detach().requires_grad_(True)
            output = self.fitting(descriptor, atype, fparam=fparam, aparam=aparam)
            energy = output["energy"]
            return energy, torch.autograd.grad(energy.sum(), descriptor)[0]

        inputs = (self.descriptor, self.atype, self.fparam, self.aparam)
        export_save_load_and_compare(
            evaluate,
            inputs,
            evaluate(*inputs),
            make_fitting_dynamic_shapes(has_fparam=True, has_aparam=True),
            rtol=1e-10,
            atol=1e-10,
        )
