# SPDX-License-Identifier: LGPL-3.0-or-later
"""Element, condition and rotation dependence of fitting outputs and gradients."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.fitting.heads.dipole import (
    DipoleFitting,
)
from deepmd.dpmodel.fitting.heads.dos import (
    DOSFittingNet,
)
from deepmd.dpmodel.fitting.heads.dpa4_energy import (
    SeZMEnergyFittingNet,
)
from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.dpmodel.fitting.heads.polarizability import (
    PolarFitting,
)
from deepmd.dpmodel.fitting.heads.property import (
    PropertyFittingNet,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.python.models.assembly.construction.fitting_inputs import (
    make_fitting,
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
        .to(default_device())
        .eval()
    )
    data = model.serialize()
    assert data["type"] == kind
    restored = fitting.deserialize(data).to(default_device()).eval()
    generator = torch.Generator(device=default_device()).manual_seed(GLOBAL_SEED)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(
            *shape, generator=generator, dtype=torch.float64, device=default_device()
        )

    inputs = (
        sample(2, 3, 12),
        torch.tensor([[0, 0, 1], [1, 0, 0]], device=default_device()),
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


@pytest.mark.parametrize(
    ("head", "key"),
    [
        (EnergyFittingNet, "energy"),
        (DOSFittingNet, "dos"),
        (DipoleFitting, "dipole"),
        (PolarFitting, "polarizability"),
        (PropertyFittingNet, "band_prop"),
    ],
)
@pytest.mark.parametrize("mixed", [True, False], ids=["shared", "per-element"])
def test_element_order_and_exclusions(head: type, key: str, mixed: bool) -> None:
    """Reordering sites or element rows preserves biases and exclusions."""
    fitting = make_fitting(head, ["O", "H"], 5, mixed, 4).to(default_device())
    rng = torch.Generator(device=default_device()).manual_seed(GLOBAL_SEED)
    fitting.bias_atom_e.uniform_(generator=rng)
    types = torch.tensor([0, 0, 1], device=default_device())
    order = torch.tensor([2, 0, 1], device=default_device())
    types = torch.stack((types, types[order]))

    def features(*shape: int) -> torch.Tensor:
        data = torch.randn(
            3, *shape, generator=rng, dtype=torch.float64, device=default_device()
        )
        return torch.stack((data, data[order]))

    descriptor, basis = features(5), features(4, 3)
    expected = fitting(descriptor, types, gr=basis)[key]
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(expected[1], expected[0, order], rtol=1e-7, atol=0)
    restored = head.deserialize(fitting.serialize()).to(default_device())
    torch.testing.assert_close(
        restored(descriptor, types, gr=basis)[key], expected, rtol=1e-7, atol=0
    )
    for excluded in (0, 1):
        masked = expected.clone()
        masked[types == excluded] = 0
        restored.reinit_exclude([excluded])
        torch.testing.assert_close(
            restored(descriptor, types, gr=basis)[key], masked, rtol=1e-7, atol=0
        )
        if not mixed:
            continue
        for elements in (["H", "O"], ["C", "O", "H"], ["O", "H"]):
            restored.change_type_map(elements)
            indices = types.new_tensor([elements.index("O"), elements.index("H")])
            actual = restored(descriptor, indices[types], gr=basis)[key]
            torch.testing.assert_close(actual, masked, rtol=1e-7, atol=0)
    restored.reinit_exclude([])
    torch.testing.assert_close(
        restored(descriptor, types, gr=basis)[key], expected, rtol=1e-7, atol=0
    )


def test_polar_scale_and_shift() -> None:
    """Apply each element scale to both the projected tensor and the isotropic shift."""
    fitting = PolarFitting(
        2,
        2,
        embedding_width=2,
        neuron=[],
        precision="float64",
        mixed_types=True,
        fit_diag=True,
        scale=[1.5, 0.25],
        shift_diag=True,
        seed=20260717,
    ).to(default_device())
    features = torch.tensor(
        [[[2.0, 3.0], [5.0, 7.0]]], dtype=torch.float64, device=default_device()
    )
    types = torch.tensor([[0, 1]], device=default_device())
    basis = features.new_tensor([[[[1, 1, 0], [0, 1, 0]], [[0, 1, 0], [0, 0, 1]]]])
    with torch.no_grad():
        fitting.constant_matrix.copy_(features.new_tensor([0.75, -0.5]))
        layer = fitting.nets[0][0]
        layer.w.copy_(torch.eye(2, dtype=features.dtype, device=default_device()))
        layer.b.zero_()
    actual = fitting(features, types, gr=basis)["polarizability"]
    # With an identity projection each feature multiplies one basis outer product.
    expected = features.new_tensor(
        [
            [
                [[2.75, 2, 0], [2, 5.75, 0], [0, 0, 0.75]],
                [[-0.5, 0, 0], [0, 4.5, 0], [0, 0, 6.5]],
            ]
        ]
    )
    scale = features.new_tensor([1.5, 0.25])[:, None, None]
    torch.testing.assert_close(actual, expected * scale, rtol=0, atol=0)

    value = torch.zeros_like(actual, dtype=torch.float32)
    bias = (
        torch.eye(3, dtype=value.dtype, device=default_device())
        .repeat(2, 1, 1)
        .requires_grad_()
    )
    calibrated = fitting.calibrate_output(value, types, bias, bias)
    torch.testing.assert_close(calibrated, bias[None] * scale.float())
    (gradient,) = torch.autograd.grad(calibrated.sum(), bias)
    torch.testing.assert_close(gradient, bias * scale.float())
