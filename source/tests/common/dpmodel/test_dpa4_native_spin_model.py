# SPDX-License-Identifier: LGPL-3.0-or-later
"""dpmodel tests for :class:`NativeSpinEnergyModel` (model-level native spin)."""

import copy

import numpy as np
import pytest

from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.model.model import (
    get_model,
)
from deepmd.dpmodel.model.native_spin_model import (
    NativeSpinEnergyModel,
)

from ...dpa4_fixtures import (
    jitter_zero_arrays,
)

NATIVE_SPIN_CONFIG = {
    "type_map": ["Ni", "O"],
    "descriptor": {
        "type": "dpa4",
        "rcut": 4.0,
        "sel": 8,
        "channels": 16,
        "n_radial": 8,
        "lmax": 2,
        "mmax": 1,
        "n_blocks": 2,
        "precision": "float64",
        "seed": 7,
        "random_gamma": False,
    },
    "fitting_net": {"type": "dpa4_ener", "neuron": [8, 8]},
    "spin": {"use_spin": [True, False], "scheme": "native"},
}


def _jittered_model(seed: int):
    """Build the native-spin model then jitter its zero-init residual arrays.

    A fresh DPA4 zero-initializes several residual projections, so it is
    architecturally edge/spin-independent (see
    ``dpa4_fixtures.jitter_zero_arrays`` docstring); serialize -> jitter ->
    deserialize makes the sensitivity/round-trip tests non-vacuous.
    """
    model = get_model(NATIVE_SPIN_CONFIG)
    data = model.serialize()
    data = jitter_zero_arrays(data, np.random.default_rng(seed))
    return BaseModel.deserialize(data)


class TestDPA4NativeSpinModel:
    def setup_method(self) -> None:
        self.model = _jittered_model(seed=11)
        rng = np.random.default_rng(5)
        self.nf, self.nloc = 1, 6
        self.coord = rng.uniform(0.5, 5.5, size=(self.nf, self.nloc, 3))
        self.atype = np.array([[0, 0, 1, 0, 1, 1]], dtype=np.int64)
        self.spin = rng.normal(size=(self.nf, self.nloc, 3))
        self.box = 8.0 * np.eye(3, dtype=np.float64)[None]

    def test_spin_outputs_and_registry_roundtrip(self) -> None:
        out = self.model.call(self.coord, self.atype, self.spin, box=self.box)
        assert out["energy"].shape == (self.nf, 1)
        assert out["atom_energy"].shape == (self.nf, self.nloc, 1)
        np.testing.assert_array_equal(out["mask_mag"][..., 0], self.atype == 0)
        out_def = self.model.translated_output_def()
        assert {"mask_mag", "force_mag", "energy", "force"} <= set(out_def)
        doubled = self.model.call(self.coord, self.atype, 2.0 * self.spin, box=self.box)
        assert not np.allclose(out["energy"], doubled["energy"])

        data = self.model.serialize()
        assert type(self.model) is NativeSpinEnergyModel
        assert data["type"] == "native_spin"
        assert "spin" in data
        assert "backbone_model" not in data
        restored = BaseModel.deserialize(data)
        assert type(restored) is NativeSpinEnergyModel
        actual = restored.call(self.coord, self.atype, self.spin, box=self.box)
        np.testing.assert_allclose(out["energy"], actual["energy"], rtol=1e-12)

    @pytest.mark.parametrize(
        "legacy_type",
        [
            "dpa4_native_spin",  # descriptor-specific pre-rename wire type
            "sezm_native_spin",  # pt backend's own wire type (pt payload layout differs)
        ],
    )
    def test_legacy_wire_types_fail_fast(self, legacy_type):
        # NativeSpinEnergyModel is descriptor-agnostic; mapping it to a
        # descriptor-specific wire string would be confusing, so the ONLY
        # registered type is "native_spin". Legacy strings raise the
        # registry's unknown-type error instead of silently dispatching.
        data = self.model.serialize()
        data["type"] = legacy_type
        with pytest.raises(RuntimeError, match=legacy_type):
            BaseModel.deserialize(data)

    def test_dense_route_spin_raises(self):
        # The model IS the standard model (is-a): call_common is its own.
        with pytest.raises(NotImplementedError, match="NeighborGraph"):
            self.model.call_common(
                self.coord,
                self.atype,
                self.box,
                spin=self.spin,
                neighbor_graph_method="legacy",
            )

    def test_output_bias_predictor_rejects_dense_spin_route(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        atomic = self.model.atomic_model
        monkeypatch.setattr(atomic, "uses_graph_lower", lambda: False)
        model_forward = atomic._get_forward_wrapper_func()

        with pytest.raises(NotImplementedError, match="NeighborGraph"):
            model_forward(
                self.coord,
                self.atype,
                self.box,
                spin=self.spin,
            )

    def test_add_chg_spin_ebd_combined_builds_and_conditions(self):
        # Combined public configuration (review 3638047227): charge-spin
        # FiLM together with native spin, as in pt's SeZMNativeSpinModel.
        cfg = copy.deepcopy(NATIVE_SPIN_CONFIG)
        cfg["descriptor"]["add_chg_spin_ebd"] = True
        model = get_model(cfg)
        assert model.has_chg_spin_ebd()
        assert model.has_spin()
        # Jitter: fresh DPA4 zero-init is architecturally input-independent.
        data = model.serialize()
        data = jitter_zero_arrays(data, np.random.default_rng(13))
        model = BaseModel.deserialize(data)
        dim_cs = model.get_dim_chg_spin()
        assert dim_cs > 0
        # charge_spin is CATEGORICAL: ChargeSpinEmbedding casts the frame
        # (charge, spin) pair to int64 lookup indices, so only integer-valued
        # changes condition the model (0.5 would truncate to 0 == baseline).
        cs0 = np.zeros((self.nf, dim_cs), dtype=np.float64)
        cs1 = np.array([[1.0, 2.0]], dtype=np.float64)
        out_base = model.call(
            self.coord, self.atype, self.spin, box=self.box, charge_spin=cs0
        )
        out_cs = model.call(
            self.coord, self.atype, self.spin, box=self.box, charge_spin=cs1
        )
        # charge_spin conditions the energy...
        assert not np.allclose(out_base["energy"], out_cs["energy"])
        # ...and spin still conditions it in the SAME combined model.
        out_spin = model.call(
            self.coord, self.atype, 2.0 * self.spin, box=self.box, charge_spin=cs0
        )
        assert not np.allclose(out_base["energy"], out_spin["energy"])


class TestNativeSpinConfigForms:
    """``spin.use_spin`` index/symbol forms and ``allow_missing_label``.

    The public schema accepts a per-type boolean list, a list of magnetic
    type indices, or a list of element symbols (expanded against
    ``type_map`` by ``normalize_spin_use_spin``); ``allow_missing_label``
    must be forwarded into the constructed :class:`Spin`.
    """

    def test_deepspin_scheme_with_dpa4_raises(self):
        cfg = {**NATIVE_SPIN_CONFIG, "spin": {"use_spin": [True, False]}}
        with pytest.raises(NotImplementedError):
            get_model(cfg)

    def test_non_native_spin_descriptor_raises(self):
        # The gate is the ``supports_native_spin()`` capability, not a
        # descriptor-type list.
        cfg = copy.deepcopy(NATIVE_SPIN_CONFIG)
        cfg["descriptor"] = {
            "type": "se_e2_a",
            "rcut": 4.0,
            "rcut_smth": 3.5,
            "sel": [8, 8],
        }
        with pytest.raises(NotImplementedError, match="native spin"):
            get_model(cfg)

    def test_unrelated_construction_error_propagates(self):
        # A bogus fitting kwarg must surface as the REAL TypeError, not be
        # masked as a native-spin capability failure (review 3644847676).
        cfg = copy.deepcopy(NATIVE_SPIN_CONFIG)
        cfg["fitting_net"] = {**cfg["fitting_net"], "bogus_option": 1}
        with pytest.raises(TypeError, match="bogus_option"):
            get_model(cfg)

    @pytest.mark.parametrize(
        ("use_spin_form", "expected"),
        [
            (["Ni"], [True, False]),  # element-symbol form
            ([0], [True, False]),  # type-index form
            ([0, 1], [True, True]),  # multiple type indices
            ([True, False], [True, False]),  # canonical boolean passthrough
        ],
    )
    def test_use_spin_forms(self, use_spin_form, expected):
        config = copy.deepcopy(NATIVE_SPIN_CONFIG)
        config["spin"] = {"use_spin": use_spin_form, "scheme": "native"}
        model = get_model(config)
        assert model.spin.use_spin.tolist() == expected
        # The descriptor consumes the SAME normalized boolean list.
        descriptor = model.atomic_model.descriptor
        assert [bool(flag) for flag in descriptor.use_spin] == expected

    def test_use_spin_unknown_symbol_raises(self):
        config = copy.deepcopy(NATIVE_SPIN_CONFIG)
        config["spin"] = {"use_spin": ["Fe"], "scheme": "native"}
        with pytest.raises(ValueError, match="absent from type_map"):
            get_model(config)

    def test_allow_missing_label_forwarded(self):
        config = copy.deepcopy(NATIVE_SPIN_CONFIG)
        config["spin"]["allow_missing_label"] = True
        model = get_model(config)
        assert model.spin.allow_missing_label is True

    def test_allow_missing_label_default_false(self):
        model = get_model(copy.deepcopy(NATIVE_SPIN_CONFIG))
        assert model.spin.allow_missing_label is False


def test_spin_free_replica_shares_common_layers() -> None:
    base = _jittered_model(seed=3)
    config = copy.deepcopy(NATIVE_SPIN_CONFIG)
    del config["spin"]
    # Native spin implies parity, which a spin-free replica sets explicitly.
    config["descriptor"]["parity"] = True
    replica = get_model(config)
    standalone = replica.atomic_model.descriptor.serialize()["@variables"]
    descriptor = replica.atomic_model.descriptor
    base_descriptor = base.atomic_model.descriptor
    descriptor.share_params(base_descriptor, 0)

    assert descriptor.spin_embedding is None
    assert descriptor.env_seed_embedding is not base_descriptor.env_seed_embedding
    assert (
        descriptor.env_seed_embedding.g_layer1
        is base_descriptor.env_seed_embedding.g_layer1
    )
    assert descriptor.blocks is base_descriptor.blocks
    assert descriptor.serialize()["@variables"].keys() == standalone.keys()
    with pytest.raises(ValueError, match="native-spin branch"):
        base_descriptor.share_params(get_model(config).atomic_model.descriptor, 0)
