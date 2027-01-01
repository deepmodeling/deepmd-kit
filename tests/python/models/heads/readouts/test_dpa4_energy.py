# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest
import torch

from deepmd.dpmodel.fitting.heads.dpa4_energy import (
    CaseFiLMConditioner,
    GLUFittingNet,
    SeZMEnergyFittingNet,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.python.models.heads.readouts.features import (
    DIM_DESCRPT,
    fitting_inputs,
)


def test_shared_descriptor_projection() -> None:
    """Sharing the first projection preserves values and gradients for both inputs."""
    net = GLUFittingNet(
        10, 2, [8, 8], precision="float64", descriptor_dim=7, seed=19
    ).to(default_device())
    rng = np.random.default_rng(5)
    static, left, right = (
        torch.tensor(
            rng.normal(size=(4, width)), device=default_device(), requires_grad=True
        )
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
        self.device = default_device()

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
    def test_isolated_atom_gives_bias(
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
                for net in ft.nets:
                    for weight in net.case_film.projectors:
                        weight.copy_(torch.from_numpy(rng.normal(size=weight.shape)))
            ft.set_case_embd(0)
            other_case = ft(descriptor_t, atype_t, **conditions)["energy"]
            ft.set_case_embd(1)
        out = ft(descriptor_t, atype_t, **conditions)["energy"]
        if case_film_embd:
            assert (out - other_case).abs().max() > 1e-6
        isolated = ft(vacuum_t[atype_t], atype_t, **conditions)["energy"]
        np.testing.assert_allclose(
            isolated.detach().cpu().numpy(),
            bias[self.atype],
            rtol=1e-12,
            atol=1e-12,
        )
        if numb_fparam == 0:
            ft.fold_vacuum_reference(vacuum_t)
            assert not ft.vacuum_ref
            folded = ft(descriptor_t, atype_t)["energy"]
            torch.testing.assert_close(folded, out, rtol=1e-10, atol=1e-10)


def make_fitting(**overrides: object) -> SeZMEnergyFittingNet:
    kwargs = {
        "ntypes": 2,
        "dim_descrpt": DIM_DESCRPT,
        "neuron": [16],
        "precision": "float64",
        "seed": 7,
    }
    kwargs.update(overrides)
    return SeZMEnergyFittingNet(**kwargs)


class TestGuards:
    def test_case_film_without_case_dimension_is_inactive(self) -> None:
        fitting = make_fitting(case_film_embd=True)
        assert not fitting.case_film_embd

    def test_negative_neuron_raises(self) -> None:
        with pytest.raises(ValueError, match="neuron"):
            make_fitting(neuron=[-1])

    def test_network_collection_invalid_key(self) -> None:
        nets = make_fitting(mixed_types=False).nets
        assert nets[(0,)] is nets[0]
        with pytest.raises(KeyError, match="length"):
            nets[(0, 0)]
        for key in ((-1,), (2,)):
            with pytest.raises(KeyError, match="type indices"):
                nets[key]
        with pytest.raises(KeyError, match="maps to index"):
            nets[5]


def test_auto_neuron() -> None:
    """For effective input width d, a zero entry rounds 8d/3 up to a multiple of 32."""
    assert make_fitting(neuron=None).neuron == [32]
    assert make_fitting(neuron=[16, 0], numb_fparam=1).neuron == [16, 64]


class TestRoundtrip:
    @pytest.mark.parametrize("trainable", [False, True, [True, False], [False, True]])
    def test_glu_trainability_roundtrip(self, trainable: bool | list[bool]) -> None:
        """The serialized GLU policy controls every affine map."""
        net = GLUFittingNet(2, 1, [3], trainable=trainable, seed=3)
        expected = all(trainable) if isinstance(trainable, list) else trainable
        record = net.serialize()
        assert record["trainable"] is expected
        restored = GLUFittingNet.deserialize(record)
        assert all(
            layer.trainable is expected
            for layer in [*restored.hidden_layers, restored.output_layer]
        )

    def test_standalone_legacy_glu_defaults_to_trainable(self) -> None:
        """A standalone legacy record has no outer freeze policy to inherit."""
        record = GLUFittingNet(2, 1, [3], trainable=False, seed=3).serialize()
        record.pop("trainable")
        restored = GLUFittingNet.deserialize(record)
        assert restored.trainable

    @pytest.mark.parametrize("mixed_types", [False, True])
    def test_legacy_collection_inherits_freezing_without_mutating_record(
        self,
        mixed_types: bool,
    ) -> None:
        fitting = make_fitting(trainable=[True, False], mixed_types=mixed_types)
        record = fitting.serialize()
        for network in record["nets"]["networks"]:
            network.pop("trainable")
        restored = SeZMEnergyFittingNet.deserialize(record)
        assert all(not network.trainable for network in restored.nets)
        assert all("trainable" not in network for network in record["nets"]["networks"])

    @pytest.mark.parametrize("film", [False, True])
    def test_case_embedding_roundtrip(self, film: bool) -> None:
        fitting = make_fitting(dim_case_embd=2, case_film_embd=film)
        fitting.set_case_embd(1)
        descriptor, atype = (
            torch.from_numpy(value).to(default_device()) for value in fitting_inputs()
        )
        if film:
            # The projectors start at zero, where the modulation is the
            # identity; random projectors make the round trip carry them.
            plain = fitting(descriptor, atype)["energy"]
            random = np.random.default_rng(19)
            for weight in fitting.nets[()].case_film.projectors:
                with torch.no_grad():
                    weight.copy_(torch.from_numpy(random.normal(size=weight.shape)))
            assert (fitting(descriptor, atype)["energy"] - plain).abs().max() > 1e-6
        restored = SeZMEnergyFittingNet.deserialize(fitting.serialize())
        torch.testing.assert_close(
            fitting(descriptor, atype)["energy"],
            restored(descriptor, atype)["energy"],
            rtol=0,
            atol=0,
        )

    @pytest.mark.parametrize("film", [False, True])
    @pytest.mark.parametrize("neuron", [[], [8], [8, 4]])
    def test_fold_case_embedding_preserves_outputs(
        self, film: bool, neuron: list[int]
    ) -> None:
        fitting = make_fitting(dim_case_embd=2, case_film_embd=film, neuron=neuron)
        fitting.set_case_embd(1)
        if film:
            random = np.random.default_rng(17)
            for weight in fitting.nets[()].case_film.projectors:
                with torch.no_grad():
                    weight.copy_(torch.from_numpy(random.normal(size=weight.shape)))
        descriptor, atype = (
            torch.from_numpy(value).to(default_device()) for value in fitting_inputs()
        )
        expected = fitting(descriptor, atype)["energy"]
        fitting.fold_case_embedding()
        assert fitting.dim_case_embd == 0
        restored = SeZMEnergyFittingNet.deserialize(fitting.serialize())
        torch.testing.assert_close(
            restored(descriptor, atype)["energy"], expected, rtol=1e-12, atol=1e-12
        )

    @pytest.mark.parametrize(
        "neuron,bias_out,resnet_dt,mixed_types",
        [
            ([], False, False, True),
            ([], True, False, False),
            ([16], True, True, True),
            ([16, 16], False, True, False),
        ],
    )
    def test_serialize_roundtrip_exact(
        self,
        neuron: list[int],
        bias_out: bool,
        resnet_dt: bool,
        mixed_types: bool,
    ) -> None:
        fit = make_fitting(
            neuron=neuron,
            bias_out=bias_out,
            resnet_dt=resnet_dt,
            mixed_types=mixed_types,
        )
        data = fit.serialize()
        assert data["type"] == "sezm_ener"
        assert data["@class"] == "Fitting"
        fit2 = SeZMEnergyFittingNet.deserialize(data)
        assert fit2.resnet_dt is resnet_dt
        assert fit2.bias_out is bias_out
        assert all(net.bias_out is bias_out for net in fit2.nets)
        assert set(fit2.serialize()) == set(data)
        descriptor, atype = (
            torch.from_numpy(value).to(default_device()) for value in fitting_inputs()
        )
        out1 = fit(descriptor, atype)["energy"]
        out2 = fit2(descriptor, atype)["energy"]
        assert out1.shape == (2, 5, 1)
        torch.testing.assert_close(out1, out2, rtol=0, atol=0)

        flat = fit.call_graph(descriptor.reshape(-1, DIM_DESCRPT), atype.ravel())[
            "energy"
        ]
        torch.testing.assert_close(flat, out1.reshape(-1, 1), rtol=1e-12, atol=1e-14)

    @pytest.mark.parametrize("bias_out", [False, True])
    def test_glu_net_roundtrip_exact(self, bias_out: bool) -> None:
        net = GLUFittingNet(8, 1, [16], precision="float64", bias_out=bias_out, seed=3)
        record = net.serialize()
        expected = {
            "hidden_layers.0.linear.matrix",
            "hidden_layers.0.linear.bias",
            "output_layer.matrix",
        }
        if bias_out:
            expected.add("output_layer.bias")
        assert set(record["@variables"]) == expected
        restored = GLUFittingNet.deserialize(record)
        x = torch.from_numpy(np.random.default_rng(1).normal(size=(4, 8))).to(
            default_device()
        )
        torch.testing.assert_close(net(x), restored(x), rtol=0, atol=0)


class TestForward:
    def test_zero_film_is_an_identity_in_bfloat16(self) -> None:
        fitting = make_fitting(
            precision="bfloat16", dim_case_embd=2, case_film_embd=True
        )
        fitting.set_case_embd(1)
        descriptor, atype = (
            torch.from_numpy(value).to(default_device()) for value in fitting_inputs()
        )
        expected = fitting(descriptor, atype)["energy"]
        fitting.fold_case_embedding()
        actual = fitting(descriptor, atype)["energy"]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_bias_atom_e_added(self) -> None:
        fit = make_fitting()
        bias = torch.tensor(
            [[1.5], [-2.5]], dtype=torch.float64, device=default_device()
        )
        fit["bias_atom_e"] = bias
        descriptor, atype = (
            torch.from_numpy(value).to(default_device()) for value in fitting_inputs()
        )
        out0 = make_fitting()(descriptor, atype)["energy"]
        out1 = fit(descriptor, atype)["energy"]
        torch.testing.assert_close(out1 - out0, bias[atype], rtol=1e-12, atol=1e-14)

    def test_exclude_types_zeroed(self) -> None:
        fit = make_fitting(exclude_types=[0])
        descriptor, atype = (
            torch.from_numpy(value).to(default_device()) for value in fitting_inputs()
        )
        out = fit(descriptor, atype)["energy"]
        assert torch.all(out[atype == 0] == 0.0)
        assert torch.all(out[atype == 1] != 0.0)

    def test_default_fparam_matches_explicit(self) -> None:
        fit = make_fitting(numb_fparam=2, default_fparam=[0.25, -0.75])
        descriptor, atype = (
            torch.from_numpy(value).to(default_device()) for value in fitting_inputs()
        )
        out_default = fit(descriptor, atype)["energy"]
        fparam = torch.tensor(
            [[0.25, -0.75]], dtype=torch.float64, device=default_device()
        ).repeat(2, 1)
        out_explicit = fit(descriptor, atype, fparam=fparam)["energy"]
        torch.testing.assert_close(out_default, out_explicit, rtol=0, atol=0)
