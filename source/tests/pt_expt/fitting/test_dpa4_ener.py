# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.fitting.dpa4_ener import (
    SeZMEnergyFittingNet as SeZMEnergyFittingNetDP,
)
from deepmd.pt_expt.fitting.dpa4_ener import (
    CaseFiLMConditioner,
    GLUFittingNet,
    SeZMEnergyFittingNet,
)
from deepmd.pt_expt.utils import (
    env,
)

from ...common.test_mixins import (
    TestCaseSingleFrameWithNlist,
)
from ...seed import (
    GLOBAL_SEED,
)

DIM_DESCRPT = 12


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
        actual = film.apply(state, code, 0)
    assert 0 < gain.item() < 2**-9
    torch.testing.assert_close(1 + gain, torch.ones_like(gain), atol=0, rtol=0)
    torch.testing.assert_close(actual, state + gain.float(), atol=0, rtol=0)


class TestSeZMEnergyFittingNet(TestCaseSingleFrameWithNlist):
    def setup_method(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)
        self.device = env.DEVICE
        rng = np.random.default_rng(GLOBAL_SEED)
        self.descriptor = rng.normal(size=(self.nf, self.nloc, DIM_DESCRPT))
        self.atype = self.atype_ext[:, : self.nloc]

    @pytest.mark.parametrize("neuron", [[0], [16, 16]])  # auto-width / hidden layers
    @pytest.mark.parametrize("mixed_types", [True, False])  # type-mixed branches
    def test_self_consistency_and_dpmodel(self, neuron, mixed_types) -> None:
        ft0 = SeZMEnergyFittingNet(
            self.nt,
            DIM_DESCRPT,
            neuron=neuron,
            mixed_types=mixed_types,
            precision="float64",
            seed=GLOBAL_SEED,
        ).to(self.device)
        ft1 = SeZMEnergyFittingNet.deserialize(ft0.serialize()).to(self.device)
        ft_dp = SeZMEnergyFittingNetDP.deserialize(ft0.serialize())

        descriptor_t = torch.from_numpy(self.descriptor).to(self.device)
        atype_t = torch.from_numpy(self.atype).to(self.device)
        ret0 = ft0(descriptor_t, atype_t)["energy"].detach().cpu().numpy()
        ret1 = ft1(descriptor_t, atype_t)["energy"].detach().cpu().numpy()
        ret_dp = ft_dp.call(self.descriptor, self.atype)["energy"]
        np.testing.assert_allclose(ret0, ret1, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(ret0, ret_dp, rtol=1e-12, atol=1e-14)

    @pytest.mark.parametrize("neuron", [[0], [16, 16]])  # auto-width / hidden layers
    def test_trainable_parameters(self, neuron) -> None:
        ft = SeZMEnergyFittingNet(
            self.nt,
            DIM_DESCRPT,
            neuron=neuron,
            precision="float64",
            seed=GLOBAL_SEED,
        ).to(self.device)
        params = list(ft.parameters())
        assert len(params) > 0
        names = [name for name, _ in ft.named_parameters()]
        assert any("hidden_layers" in name for name in names)
        assert any("output_layer" in name for name in names)

    def test_serialize_type(self) -> None:
        ft = SeZMEnergyFittingNet(
            self.nt, DIM_DESCRPT, neuron=[16], precision="float64", seed=GLOBAL_SEED
        ).to(self.device)
        assert ft.serialize()["type"] == "sezm_ener"

    def test_make_fx(self) -> None:
        ft = (
            SeZMEnergyFittingNet(
                self.nt,
                DIM_DESCRPT,
                neuron=[16, 16],
                precision="float64",
                seed=GLOBAL_SEED,
            )
            .to(self.device)
            .eval()
        )
        descriptor_t = torch.from_numpy(self.descriptor).to(self.device)
        atype_t = torch.from_numpy(self.atype).to(self.device)

        def fn(descriptor, atype):
            descriptor = descriptor.detach().requires_grad_(True)
            ret = ft(descriptor, atype)["energy"]
            grad = torch.autograd.grad(ret.sum(), descriptor, create_graph=False)[0]
            return ret, grad

        traced = make_fx(fn)(descriptor_t, atype_t)
        ret_t, grad_t = traced(descriptor_t, atype_t)
        ret_e, grad_e = fn(descriptor_t, atype_t)
        np.testing.assert_allclose(
            ret_t.detach().cpu().numpy(), ret_e.detach().cpu().numpy()
        )
        np.testing.assert_allclose(
            grad_t.detach().cpu().numpy(), grad_e.detach().cpu().numpy()
        )


class TestSeZMEnergyFittingNetVacuumRef(TestCaseSingleFrameWithNlist):
    """``vacuum_ref`` on the torch-backed SeZM fitting matches dpmodel."""

    def setup_method(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)
        self.device = env.DEVICE
        rng = np.random.default_rng(GLOBAL_SEED)
        self.descriptor = rng.normal(size=(self.nf, self.nloc, DIM_DESCRPT))
        self.vacuum = rng.normal(size=(self.nt, DIM_DESCRPT))
        self.atype = self.atype_ext[:, : self.nloc]
        self.bias = rng.normal(size=(self.nt, 1))

    @pytest.mark.parametrize("numb_fparam", [0, 2])  # per-type / per-atom references
    @pytest.mark.parametrize(
        ("mixed_types", "case_film_embd"),
        [(True, False), (True, True), (False, False)],
    )  # shared (with/without FiLM) vs per-type networks
    def test_isolated_atom_gives_bias_and_matches_dpmodel(
        self, numb_fparam, mixed_types, case_film_embd
    ) -> None:
        ft = SeZMEnergyFittingNet(
            self.nt,
            DIM_DESCRPT,
            neuron=[16],
            bias_atom_e=self.bias,
            numb_fparam=numb_fparam,
            dim_case_embd=2 if case_film_embd else 0,
            case_film_embd=case_film_embd,
            mixed_types=mixed_types,
            precision="float64",
            vacuum_ref=True,
            seed=GLOBAL_SEED,
        ).to(self.device)
        if case_film_embd:
            ft.set_case_embd(1)
        ft_dp = SeZMEnergyFittingNetDP.deserialize(ft.serialize())
        assert ft_dp.vacuum_ref
        rng = np.random.default_rng(GLOBAL_SEED + 1)
        fparam = rng.normal(size=(self.nf, numb_fparam)) if numb_fparam else None
        fparam_t = None if fparam is None else torch.from_numpy(fparam).to(self.device)
        vacuum_t = torch.from_numpy(self.vacuum).to(self.device)
        atype_t = torch.from_numpy(self.atype).to(self.device)

        isolated = ft(
            vacuum_t[atype_t], atype_t, fparam=fparam_t, vacuum_descriptor=vacuum_t
        )["energy"]
        np.testing.assert_allclose(
            isolated.detach().cpu().numpy(),
            self.bias[self.atype],
            rtol=1e-12,
            atol=1e-12,
        )
        descriptor_t = torch.from_numpy(self.descriptor).to(self.device)
        out = ft(
            descriptor_t,
            atype_t,
            fparam=fparam_t,
            vacuum_descriptor=vacuum_t,
        )["energy"]
        out_dp = ft_dp.call(
            self.descriptor, self.atype, fparam=fparam, vacuum_descriptor=self.vacuum
        )["energy"]
        np.testing.assert_allclose(
            out.detach().cpu().numpy(), out_dp, rtol=1e-12, atol=1e-14
        )
        if numb_fparam == 0:
            ft.fold_vacuum_reference(vacuum_t)
            assert not ft.vacuum_ref
            folded = ft(descriptor_t, atype_t)["energy"]
            torch.testing.assert_close(folded, out, rtol=1e-10, atol=1e-10)
