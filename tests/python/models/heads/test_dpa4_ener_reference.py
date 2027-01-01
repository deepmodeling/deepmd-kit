# SPDX-License-Identifier: LGPL-3.0-or-later
"""Torch-free unit tests for the dpmodel DPA4 (SeZM) GLU energy fitting."""

import numpy as np
import pytest

from deepmd.dpmodel.fitting.dpa4_ener import (
    GLUFittingNet,
    SeZMEnergyFittingNet,
)

from ....cases.models.fitting import (
    DIM_DESCRPT,
    fitting_inputs,
)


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
        assert all(not network.trainable for network in restored.nets.networks)
        assert all("trainable" not in network for network in record["nets"]["networks"])

    @pytest.mark.parametrize("film", [False, True])
    def test_case_embedding_roundtrip(self, film: bool) -> None:
        fitting = make_fitting(dim_case_embd=2, case_film_embd=film)
        fitting.set_case_embd(1)
        descriptor, atype = fitting_inputs()
        if film:
            # The projectors start at zero, where the modulation is the
            # identity; random projectors make the round trip carry them.
            plain = fitting(descriptor, atype)["energy"]
            random = np.random.default_rng(19)
            for weight in fitting.nets[()].case_film.projectors:
                weight[:] = random.normal(size=weight.shape)
            assert np.abs(fitting(descriptor, atype)["energy"] - plain).max() > 1e-6
        restored = SeZMEnergyFittingNet.deserialize(fitting.serialize())
        np.testing.assert_array_equal(
            fitting(descriptor, atype)["energy"],
            restored(descriptor, atype)["energy"],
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
                weight[:] = random.normal(size=weight.shape)
        descriptor, atype = fitting_inputs()
        expected = fitting(descriptor, atype)["energy"]
        fitting.fold_case_embedding()
        assert fitting.dim_case_embd == 0
        restored = SeZMEnergyFittingNet.deserialize(fitting.serialize())
        np.testing.assert_allclose(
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
        assert all(net.bias_out is bias_out for net in fit2.nets.networks)
        assert set(fit2.serialize()) == set(data)
        descriptor, atype = fitting_inputs()
        out1 = fit.call(descriptor, atype)["energy"]
        out2 = fit2.call(descriptor, atype)["energy"]
        assert out1.shape == (2, 5, 1)
        np.testing.assert_array_equal(out1, out2)

        flat = fit.call_graph(descriptor.reshape(-1, DIM_DESCRPT), atype.ravel())[
            "energy"
        ]
        np.testing.assert_allclose(flat, out1.reshape(-1, 1), rtol=1e-12, atol=1e-14)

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
        x = np.random.default_rng(1).normal(size=(4, 8))
        np.testing.assert_array_equal(net(x), restored(x))


class TestForward:
    def test_zero_film_is_an_identity_in_bfloat16(self) -> None:
        fitting = make_fitting(
            precision="bfloat16", dim_case_embd=2, case_film_embd=True
        )
        fitting.set_case_embd(1)
        descriptor, atype = fitting_inputs()
        expected = fitting(descriptor, atype)["energy"]
        fitting.fold_case_embedding()
        actual = fitting(descriptor, atype)["energy"]
        np.testing.assert_array_equal(actual, expected, strict=True)

    def test_bias_atom_e_added(self) -> None:
        fit = make_fitting()
        bias = np.array([[1.5], [-2.5]])
        fit["bias_atom_e"] = bias
        descriptor, atype = fitting_inputs()
        out0 = make_fitting().call(descriptor, atype)["energy"]
        out1 = fit.call(descriptor, atype)["energy"]
        np.testing.assert_allclose(out1 - out0, bias[atype], rtol=1e-12, atol=1e-14)

    def test_exclude_types_zeroed(self) -> None:
        fit = make_fitting(exclude_types=[0])
        descriptor, atype = fitting_inputs()
        out = fit.call(descriptor, atype)["energy"]
        assert np.all(out[atype == 0] == 0.0)
        assert np.all(out[atype == 1] != 0.0)

    def test_default_fparam_matches_explicit(self) -> None:
        fit = make_fitting(numb_fparam=2, default_fparam=[0.25, -0.75])
        descriptor, atype = fitting_inputs()
        out_default = fit.call(descriptor, atype)["energy"]
        fparam = np.tile(np.array([[0.25, -0.75]]), (2, 1))
        out_explicit = fit.call(descriptor, atype, fparam=fparam)["energy"]
        np.testing.assert_array_equal(out_default, out_explicit)
