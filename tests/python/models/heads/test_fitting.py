# SPDX-License-Identifier: LGPL-3.0-or-later
"""Conditioned fitting outputs and their gradients under symbolic tracing."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.execution.heads import (
    DipoleFitting,
    DOSFittingNet,
    EnergyFittingNet,
    PolarFitting,
    PropertyFittingNet,
    SeZMEnergyFittingNet,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)

from ....cases.seed import (
    GLOBAL_SEED,
)


@pytest.mark.parametrize(
    ("fitting", "kind", "key", "options"),
    [
        (EnergyFittingNet, "ener", "energy", {}),
        (SeZMEnergyFittingNet, "sezm_ener", "energy", {}),
        (DOSFittingNet, "dos", "dos", {"numb_dos": 10}),
        (PropertyFittingNet, "property", "property", {"task_dim": 3}),
        (DipoleFitting, "dipole", "dipole", {"embedding_width": 4}),
        (PolarFitting, "polar", "polarizability", {"embedding_width": 4}),
    ],
)
def test_fitting_roundtrip_and_gradient(
    fitting: type[torch.nn.Module], kind: str, key: str, options: dict
) -> None:
    """Frame and atom features survive serialization and tracing together."""
    model = (
        fitting(
            2,
            12,
            neuron=[8, 8],
            numb_fparam=3,
            numb_aparam=4,
            precision="float64",
            seed=GLOBAL_SEED,
            **options,
        )
        .to(DEVICE)
        .eval()
    )
    data = model.serialize()
    assert data["type"] == kind
    restored = fitting.deserialize(data).to(DEVICE).eval()
    generator = torch.Generator(device=DEVICE).manual_seed(GLOBAL_SEED)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(
            *shape, generator=generator, dtype=torch.float64, device=DEVICE
        )

    inputs = (
        sample(2, 3, 12),
        torch.tensor([[0, 0, 1], [1, 0, 0]], device=DEVICE),
        sample(2, 3, 4, 3) if "embedding_width" in options else None,
        sample(2, 3),
        sample(2, 3, 4),
    )

    def evaluate(
        descriptor: torch.Tensor,
        atype: torch.Tensor,
        gr: torch.Tensor | None,
        fparam: torch.Tensor,
        aparam: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        descriptor = descriptor.detach().requires_grad_(True)
        output = restored(descriptor, atype, gr=gr, fparam=fparam, aparam=aparam)[key]
        return output, torch.autograd.grad(output.sum(), descriptor)[0]

    descriptor, atype, gr, fparam, aparam = inputs
    reference = model(descriptor, atype, gr=gr, fparam=fparam, aparam=aparam)[key]
    eager = evaluate(*inputs)
    torch.testing.assert_close(eager[0], reference, rtol=1e-7, atol=0)
    # Graph features and conditions can retain a lower precision than the head.
    for count in (0, atype.numel()):
        flat = restored.call_graph(
            descriptor.flatten(0, 1)[:count].float(),
            atype.flatten()[:count],
            gr=None if gr is None else gr.flatten(0, 1)[:count].float(),
            fparam=fparam.repeat_interleave(atype.shape[1], dim=0)[:count].float(),
            aparam=aparam.flatten(0, 1)[:count].float(),
        )
        torch.testing.assert_close(
            flat[key], reference.flatten(0, 1)[:count], rtol=1e-5, atol=1e-6
        )
    traced = make_fx(evaluate, tracing_mode="symbolic", _allow_non_fake_inputs=True)(
        *inputs
    )
    frame = fparam.clone()
    frame[0] += 1.0
    site = aparam.clone()
    site[1, 2] += 1.0
    for fp, ap, affected in ((frame, aparam, 0), (fparam, site, (1, 2))):
        changed = descriptor, atype, gr, fp, ap
        conditioned = evaluate(*changed)
        expected = torch.zeros_like(atype, dtype=torch.bool)
        expected[affected] = True
        observed = (conditioned[0] != eager[0]).flatten(2).any(dim=2)
        torch.testing.assert_close(observed, expected)
        torch.testing.assert_close(
            traced(*changed), conditioned, rtol=1e-10, atol=1e-10
        )
