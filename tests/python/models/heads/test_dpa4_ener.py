# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest
import torch

from deepmd.dpmodel.fitting.dpa4_ener import (
    SeZMEnergyFittingNet as SeZMEnergyFittingNetDP,
)
from deepmd.execution.heads.dpa4_ener import (
    CaseFiLMConditioner,
    GLUFittingNet,
    SeZMEnergyFittingNet,
)
from deepmd.execution.runtime import (
    env,
)

from ....cases.models.fitting import (
    DIM_DESCRPT,
    fitting_inputs,
)
from ....cases.seed import (
    GLOBAL_SEED,
)


def test_shared_descriptor_projection() -> None:
    """Sharing the first projection preserves values and gradients for both inputs."""
    net = GLUFittingNet(
        10, 2, [8, 8], precision="float64", descriptor_dim=7, seed=19
    ).to(env.DEVICE)
    rng = np.random.default_rng(5)
    static, left, right = (
        torch.tensor(rng.normal(size=(4, width)), device=env.DEVICE, requires_grad=True)
        for width in (7, 3, 3)
    )
    inputs = (static, left, right, *net.parameters())
    expected = sum(net(torch.cat([static, x], dim=-1)) for x in (left, right))
    projection = net.project_descriptor(static)
    actual = sum(
        net.call_last(net.call_until_last(x, projection=projection))
        for x in (left, right)
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.square().sum(), inputs),
        torch.autograd.grad(expected.square().sum(), inputs),
    )


def test_case_film_preserves_small_gain_under_autocast() -> None:
    """A sub-half-ULP case gain still modulates the FP32 fitting state."""
    film = CaseFiLMConditioner(
        dim_case_embd=1,
        dim_descrpt=1,
        target_dims=[1],
        activation_function="silu",
        precision="float32",
        seed=7,
        trainable=True,
    ).cpu()
    with torch.no_grad():
        film.projectors[0][0, 0] = 0.1
    code = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    state = torch.ones(2, 3, 1, dtype=torch.float32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        gain = (code @ film.projectors[0])[:, :1].tanh() * 0.01
        actual = film.modulate(state, code, 0)
    assert 0 < gain.item() < 2**-9
    torch.testing.assert_close(1 + gain, torch.ones_like(gain), atol=0, rtol=0)
    torch.testing.assert_close(actual, state + gain.float(), atol=0, rtol=0)


class TestSeZMEnergyFittingNet:
    def setup_method(self) -> None:
        self.descriptor, self.atype = fitting_inputs()
        self.device = env.DEVICE

    @pytest.mark.parametrize(
        ("numb_fparam", "mixed_types", "case_film_embd"),
        [
            (0, True, False),
            (0, True, True),
            (0, False, False),
            (2, True, True),
            (2, False, True),
        ],
    )
    def test_isolated_atom_gives_bias_and_matches_dpmodel(
        self, numb_fparam: int, mixed_types: bool, case_film_embd: bool
    ) -> None:
        rng = np.random.default_rng(GLOBAL_SEED + 1)
        vacuum = rng.normal(size=(2, DIM_DESCRPT))
        bias = rng.normal(size=(2, 1))
        ft = SeZMEnergyFittingNet(
            2,
            DIM_DESCRPT,
            neuron=[16],
            bias_atom_e=bias,
            numb_fparam=numb_fparam,
            dim_case_embd=2 if case_film_embd else 0,
            case_film_embd=case_film_embd,
            mixed_types=mixed_types,
            precision="float64",
            vacuum_ref=True,
            seed=GLOBAL_SEED,
        ).to(self.device)
        fparam = (
            rng.normal(size=(len(self.atype), numb_fparam)) if numb_fparam else None
        )
        fparam_t = None if fparam is None else torch.from_numpy(fparam).to(self.device)
        vacuum_t = torch.from_numpy(vacuum).to(self.device)
        atype_t = torch.from_numpy(self.atype).to(self.device)
        descriptor_t = torch.from_numpy(self.descriptor).to(self.device)
        conditions = {"fparam": fparam_t, "vacuum_descriptor": vacuum_t}
        if case_film_embd:
            with torch.no_grad():
                for net in ft.nets.networks:
                    for weight in net.case_film.projectors:
                        weight.copy_(torch.from_numpy(rng.normal(size=weight.shape)))
            ft.set_case_embd(0)
            other_case = ft(descriptor_t, atype_t, **conditions)["energy"]
            ft.set_case_embd(1)
        out = ft(descriptor_t, atype_t, **conditions)["energy"]
        if case_film_embd:
            assert (out - other_case).abs().max() > 1e-6
        ft_dp = SeZMEnergyFittingNetDP.deserialize(ft.serialize())
        assert ft_dp.vacuum_ref
        isolated = ft(vacuum_t[atype_t], atype_t, **conditions)["energy"]
        np.testing.assert_allclose(
            isolated.detach().cpu().numpy(),
            bias[self.atype],
            rtol=1e-12,
            atol=1e-12,
        )
        out_dp = ft_dp.call(
            self.descriptor, self.atype, fparam=fparam, vacuum_descriptor=vacuum
        )["energy"]
        np.testing.assert_allclose(
            out.detach().cpu().numpy(), out_dp, rtol=1e-12, atol=1e-14
        )
        if numb_fparam == 0:
            ft.fold_vacuum_reference(vacuum_t)
            assert not ft.vacuum_ref
            folded = ft(descriptor_t, atype_t)["energy"]
            torch.testing.assert_close(folded, out, rtol=1e-10, atol=1e-10)
