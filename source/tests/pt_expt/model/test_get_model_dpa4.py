# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for the DPA4/SeZM model-type dispatch in pt_expt ``get_model``."""

import copy
import unittest
import warnings

import torch

from deepmd.pt_expt.model import (
    get_model,
)
from deepmd.pt_expt.model.ener_model import (
    EnergyModel,
)
from deepmd.pt_expt.utils import (
    env,
)
from deepmd.utils.argcheck import (
    normalize,
)
from deepmd.utils.compat import (
    update_deepmd_input,
)


def _make_raw_model_config(**model_overrides) -> dict:
    """Minimal (un-normalized) dpa4 model config; small dims for speed."""
    model = {
        "type": "dpa4",
        "type_map": ["O", "H"],
        "descriptor": {
            "sel": 20,
            "rcut": 4.0,
            "channels": 8,
            "n_radial": 4,
            "lmax": 1,
            "mmax": 1,
            "n_blocks": 1,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {
            "precision": "float64",
            "seed": 1,
        },
    }
    model.update(model_overrides)
    return model


def _normalize_model(model: dict) -> dict:
    config = {
        "model": model,
        "training": {"training_data": {"systems": ["dummy"]}, "numb_steps": 1},
        "loss": {"type": "ener"},
        "learning_rate": {"type": "exp", "start_lr": 1e-3},
    }
    config = update_deepmd_input(config, warning=False)
    config = normalize(config)
    return config["model"]


class TestGetModelDPA4(unittest.TestCase):
    def setUp(self) -> None:
        self.device = env.DEVICE

    def test_get_model_normalized_config(self) -> None:
        """Normalized argcheck config (type key present) builds an EnergyModel."""
        model_params = _normalize_model(_make_raw_model_config())
        self.assertEqual(model_params["type"], "dpa4")
        model = get_model(model_params).to(self.device)
        self.assertIsInstance(model, torch.nn.Module)
        self.assertIsInstance(model, EnergyModel)
        self.assertEqual(model.get_dim_fparam(), 0)
        self.assertEqual(model.get_type_map(), ["O", "H"])
        nparams = sum(p.numel() for p in model.parameters())
        self.assertGreater(nparams, 0)
        # forward smoke
        generator = torch.Generator(device=self.device).manual_seed(1)
        cell = 5.0 * torch.eye(3, dtype=torch.float64, device=self.device)
        coord = (
            torch.rand(
                [1, 5, 3],
                dtype=torch.float64,
                device=self.device,
                generator=generator,
            )
            @ cell
        ).requires_grad_(True)
        atype = torch.tensor([[0, 0, 0, 1, 1]], dtype=torch.int64, device=self.device)
        ret = model(coord, atype, cell.reshape(1, 9))
        self.assertEqual(ret["energy"].shape, (1, 1))
        self.assertEqual(ret["force"].shape, (1, 5, 3))

    def test_graph_hessian_preserves_charge_spin(self) -> None:
        """The Hessian is evaluated on the explicitly conditioned energy surface."""
        config = _make_raw_model_config()
        config["descriptor"]["add_chg_spin_ebd"] = True
        model = get_model(config).to(self.device).eval()
        model.enable_hessian()
        coord = torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]],
            dtype=torch.float64,
            device=self.device,
            requires_grad=True,
        )
        atype = torch.tensor([[0, 1]], dtype=torch.int64, device=self.device)
        box = (5.0 * torch.eye(3, dtype=torch.float64, device=self.device)).reshape(
            1, 9
        )
        charge_spin = torch.tensor(
            [[0.0, 1.0]], dtype=torch.float64, device=self.device
        )

        graph = model.call_common(coord, atype, box, charge_spin=charge_spin)
        dense = model.call_common(
            coord,
            atype,
            box,
            charge_spin=charge_spin,
            neighbor_graph_method="legacy",
        )

        graph_hessian = graph["energy_derv_r_derv_r"]
        self.assertEqual(graph_hessian.shape, (1, 1, 6, 6))
        torch.testing.assert_close(
            graph_hessian,
            dense["energy_derv_r_derv_r"],
            rtol=1e-10,
            atol=1e-10,
        )

    def test_get_model_type_aliases(self) -> None:
        """All model-type aliases route to the SeZM path."""
        for alias in ("dpa4", "DPA4", "sezm", "SeZM"):
            model_params = _make_raw_model_config(type=alias)
            model = get_model(model_params)
            self.assertIsInstance(model, EnergyModel, msg=f"alias={alias}")

    def test_serialize_deserialize_alias(self) -> None:
        """Round-trip locks the sezm_ener/dpa4_ener -> EnergyModel alias.

        Fast (no-AOTI) regression guard: the model-type alias is otherwise
        only exercised by the CI-skipped AOTI freeze test.
        """
        from deepmd.pt_expt.model.model import (
            BaseModel,
        )

        model = get_model(_make_raw_model_config()).to(self.device)
        data = model.serialize()
        # serialized layout: top-level "standard", fitting "sezm_ener"
        self.assertEqual(data["type"], "standard")
        self.assertEqual(data["fitting"]["type"], "sezm_ener")
        self.assertEqual(
            model.atomic_model.fitting_net.serialize()["type"], "sezm_ener"
        )
        # the alias resolution must not raise and must rebuild an EnergyModel
        model2 = BaseModel.deserialize(model.serialize())
        self.assertIsInstance(model2, EnergyModel)
        model2 = model2.to(self.device)
        # forward-smoke the deserialized model to prove the round-trip works
        generator = torch.Generator(device=self.device).manual_seed(1)
        cell = 5.0 * torch.eye(3, dtype=torch.float64, device=self.device)
        coord = (
            torch.rand(
                [1, 5, 3],
                dtype=torch.float64,
                device=self.device,
                generator=generator,
            )
            @ cell
        ).requires_grad_(True)
        atype = torch.tensor([[0, 0, 0, 1, 1]], dtype=torch.int64, device=self.device)
        ret0 = model(coord, atype, cell.reshape(1, 9))
        ret = model2(coord, atype, cell.reshape(1, 9))
        self.assertEqual(ret["energy"].shape, ret0["energy"].shape)

    def test_descriptor_fitting_type_defaults(self) -> None:
        """Descriptor/fitting type keys default to dpa4/dpa4_ener when absent."""
        raw = _make_raw_model_config()
        self.assertNotIn("type", raw["descriptor"])
        self.assertNotIn("type", raw["fitting_net"])
        model = get_model(raw)
        self.assertIsInstance(model, EnergyModel)

    def test_explicit_matching_component_types_ok(self) -> None:
        """Explicit dpa4/sezm descriptor and fitting types are accepted."""
        for desc_type, fit_type in (("dpa4", "dpa4_ener"), ("sezm", "sezm_ener")):
            raw = _make_raw_model_config()
            raw["descriptor"]["type"] = desc_type
            raw["fitting_net"]["type"] = fit_type
            model = get_model(raw)
            self.assertIsInstance(model, EnergyModel, msg=f"{desc_type}/{fit_type}")

    def test_explicit_mismatching_descriptor_type_raises(self) -> None:
        raw = _make_raw_model_config()
        raw["descriptor"]["type"] = "se_e2_a"
        with self.assertRaisesRegex(ValueError, "requires a DPA4/SeZM descriptor"):
            get_model(raw)

    def test_explicit_mismatching_fitting_type_raises(self) -> None:
        raw = _make_raw_model_config()
        raw["fitting_net"]["type"] = "ener"
        with self.assertRaisesRegex(ValueError, "energy fitting net"):
            get_model(raw)

    def test_pair_exclude_types_from_descriptor(self) -> None:
        """Descriptor exclusions stay local to the learned model."""
        raw = _make_raw_model_config()
        raw["descriptor"]["exclude_types"] = [[0, 1]]
        with self.assertWarnsRegex(FutureWarning, "pair_exclude_types"):
            model = get_model(raw)
        self.assertEqual(model.atomic_model.pair_exclude_types, [])
        self.assertEqual(model.atomic_model.descriptor.exclude_types, [[0, 1]])

    def test_pair_warning_with_default_filters(self) -> None:
        import json
        import os
        import subprocess
        import sys
        import tempfile
        from pathlib import (
            Path,
        )

        model = _make_raw_model_config(bridging_method="ZBL")
        model["descriptor"]["exclude_types"] = [[0, 1]]
        data = Path(__file__).resolve().parents[2] / "tf" / "init_frz_model" / "data"
        config = {
            "model": model,
            "training": {
                "training_data": {"systems": [str(data)], "batch_size": 1},
                "numb_steps": 1,
            },
            "loss": {"type": "ener"},
            "learning_rate": {"type": "exp", "start_lr": 1e-3},
        }
        env = os.environ.copy()
        env.pop("PYTHONWARNINGS", None)
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "input.json").write_text(json.dumps(config))
            result = subprocess.run(
                [sys.executable, "-m", "deepmd", "--pt-expt", "train", "input.json"],
                cwd=folder,
                env=env,
                text=True,
                capture_output=True,
                check=True,
            )
        self.assertIn("FutureWarning: Using descriptor.exclude_types", result.stderr)

    def test_normalized_long_range_pair_exclusions(self) -> None:
        """Local exclusions leave the long-range pair topology unchanged."""
        for method in ("none", "ZBL"):
            with self.subTest(bridging_method=method):
                raw = _make_raw_model_config(
                    bridging_method=method, long_range={"type": "latent_charge"}
                )
                raw["descriptor"]["exclude_types"] = [[0, 1]]
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", FutureWarning)
                    model = get_model(_normalize_model(copy.deepcopy(raw)))
                self.assertEqual(
                    sum(
                        "Using descriptor.exclude_types" in str(w.message)
                        for w in caught
                    ),
                    1,
                )
                self.assertEqual(model.atomic_model.get_pair_exclude_types(), [])
                raw["pair_exclude_types"] = []
                with self.assertWarnsRegex(FutureWarning, "pair_exclude_types"):
                    get_model(_normalize_model(raw))

    def test_linear_child_pair_exclusion_warning(self) -> None:
        for native_spin in (False, True):
            with self.subTest(native_spin=native_spin):
                child = _make_raw_model_config()
                if native_spin:
                    child["spin"] = {"use_spin": [True, False], "scheme": "native"}
                child["descriptor"]["exclude_types"] = [(0, 1), (1, 1)]
                model = {
                    "type": "linear_ener",
                    "type_map": child["type_map"],
                    "weights": "sum",
                    "models": [child],
                }
                with self.assertWarnsRegex(FutureWarning, "pair_exclude_types"):
                    get_model(copy.deepcopy(model))
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "error", "Using descriptor.exclude_types", FutureWarning
                    )
                    model["pair_exclude_types"] = [[0, 1], [1, 1]]
                    get_model(copy.deepcopy(model))
                    model["pair_exclude_types"] = [(1, 1), (1, 0)]
                    get_model(copy.deepcopy(model))

    def test_reordered_child_exclusion(self) -> None:
        child = _make_raw_model_config()
        child["type_map"] = ["O", "C", "H"]
        model = {
            "type": "linear_ener",
            "type_map": ["O", "H", "C"],
            "weights": "sum",
            "models": [child],
            "pair_exclude_types": [[0, 1]],
        }
        child["descriptor"]["exclude_types"] = [[0, 1]]
        with self.assertWarnsRegex(FutureWarning, "pair_exclude_types"):
            get_model(copy.deepcopy(model))
        child["descriptor"]["exclude_types"] = [[0, 2]]
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error", "Using descriptor.exclude_types", FutureWarning
            )
            get_model(copy.deepcopy(model))
            model["type_map"] = ["O", "H"]
            get_model(copy.deepcopy(model))

    def test_pair_exclude_types_consistent(self) -> None:
        """Matching pair_exclude_types and descriptor.exclude_types are accepted."""
        raw = _make_raw_model_config()
        raw["descriptor"]["exclude_types"] = [[0, 1]]
        raw["pair_exclude_types"] = [[1, 0]]
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error", "Using descriptor.exclude_types", FutureWarning
            )
            model = get_model(raw)
        self.assertEqual(model.atomic_model.pair_exclude_types, [[1, 0]])

    def test_independent_exclusion_scopes(self) -> None:
        raw = _make_raw_model_config()
        raw["descriptor"]["exclude_types"] = [[0, 1]]
        raw["pair_exclude_types"] = [[0, 0]]
        with self.assertWarnsRegex(FutureWarning, "pair_exclude_types"):
            model = get_model(raw)
        self.assertEqual(model.atomic_model.pair_exclude_types, [[0, 0]])
        self.assertEqual(model.atomic_model.descriptor.exclude_types, [[0, 1]])

    def test_unsupported_keys_raise(self) -> None:
        """pt-only SeZM model-level features fail fast with NotImplementedError.

        ``bridging_method`` is no longer in this list: it is supported as an
        atomic-model composition (see ``test_zbl_bridging.py``). Neither is
        ``use_compile``, which pt_expt relocated to ``training.enable_compile``
        and merely warns about.
        """
        cases = {
            "lora": ({"rank": 4}, "`lora` is not supported"),
        }
        for key, (value, msg_regex) in cases.items():
            raw = _make_raw_model_config()
            raw[key] = value
            with self.assertRaisesRegex(NotImplementedError, msg_regex):
                get_model(raw)

    def test_preset_out_bias_accepted(self) -> None:
        """A model-level ``preset_out_bias`` reaches the atomic model."""
        raw = _make_raw_model_config()
        raw["preset_out_bias"] = {"energy": [None, 1.0]}
        model = get_model(raw)
        self.assertEqual(model.atomic_model.preset_out_bias, {"energy": [None, [1.0]]})

    def test_spin_requires_native_scheme(self) -> None:
        """DPA4 aliases require an explicit native spin configuration."""
        for model_type in ("dpa4", "DPA4", "sezm", "SeZM"):
            for scheme in (None, "invalid"):
                with self.subTest(model_type=model_type, scheme=scheme):
                    raw = _make_raw_model_config(type=model_type)
                    raw["spin"] = {"use_spin": [True, False]}
                    if scheme is not None:
                        raw["spin"]["scheme"] = scheme
                    with self.assertRaisesRegex(NotImplementedError, "require"):
                        get_model(raw)

    def test_native_spin_capability_gate_standard_config(self) -> None:
        """The generic ``supports_native_spin()`` gate rejects a dense descriptor.

        Uses a complete ``type="standard"`` se_e2_a energy config so the
        DESCRIPTOR-AGNOSTIC capability gate is what fires -- not the
        dpa4-typed builder's descriptor contract (pinned separately below).
        """
        raw = {
            "type": "standard",
            "type_map": ["Ni", "O"],
            "descriptor": {
                "type": "se_e2_a",
                "rcut": 4.0,
                "rcut_smth": 3.5,
                "sel": [8, 8],
            },
            "fitting_net": {"type": "ener", "neuron": [8, 8]},
            "spin": {"use_spin": [True, False], "scheme": "native"},
        }
        with self.assertRaisesRegex(NotImplementedError, "native spin"):
            get_model(raw)

    def test_native_spin_non_dpa4_descriptor_raises(self) -> None:
        """A dpa4-typed config rejects a foreign descriptor (family contract).

        The dpa4-typed builder pins its descriptor/fitting contract before
        the generic capability gate is reached, so the mismatch surfaces as
        the family builder's ``ValueError``.
        """
        raw = _make_raw_model_config()
        raw["descriptor"] = {"type": "se_e2_a"}
        raw["spin"] = {"use_spin": [True, False], "scheme": "native"}
        with self.assertRaisesRegex(ValueError, "DPA4/SeZM descriptor"):
            get_model(raw)

    def test_native_spin_add_chg_spin_ebd_combined_builds(self) -> None:
        """Native-scheme spin combined with charge-spin FiLM is SUPPORTED.

        (Review 3638047227 lifted the old rejection; the combined model's
        behavior is pinned in ``test_dpa4_native_spin.py``.)
        """
        raw = _make_raw_model_config()
        raw["descriptor"]["add_chg_spin_ebd"] = True
        raw["spin"] = {"use_spin": [True, False], "scheme": "native"}
        model = get_model(raw)
        self.assertTrue(model.has_chg_spin_ebd())
        self.assertTrue(model.has_spin())

    def test_default_unsupported_values_pass(self) -> None:
        """Normalized defaults (bridging None, lora None, use_compile False) build."""
        model_params = _normalize_model(_make_raw_model_config())
        self.assertEqual(model_params["bridging_method"], "None")
        self.assertIsNone(model_params["lora"])
        self.assertFalse(model_params["use_compile"])
        self.assertIsNone(model_params.get("preset_out_bias"))
        model = get_model(copy.deepcopy(model_params))
        self.assertIsInstance(model, EnergyModel)


class TestNativeSpinErrorTranslation(unittest.TestCase):
    """Only the unexpected-``use_spin`` TypeError becomes the capability error."""

    def test_unrelated_construction_error_propagates(self) -> None:
        # A bogus fitting kwarg must surface as the REAL TypeError, not be
        # masked as a native-spin capability failure (review 3644847676).
        raw = _make_raw_model_config()
        raw["spin"] = {"use_spin": [True, False], "scheme": "native"}
        raw["fitting_net"]["bogus_option"] = 1
        with self.assertRaisesRegex(TypeError, "bogus_option"):
            get_model(raw)


class TestUseAmpSurvivesAssembly(unittest.TestCase):
    """``use_amp`` is runtime policy: it must survive model ASSEMBLY without
    entering the portable serialization record (which the JAX deserializer
    rejects for ``use_amp: true``). The wrapping of the atomic model must
    therefore not round-trip the constructed descriptor through
    ``serialize()``/``deserialize()``.
    """

    def test_get_model_keeps_use_amp_false(self) -> None:
        model = get_model(
            _make_raw_model_config(
                descriptor={
                    "sel": 20,
                    "rcut": 4.0,
                    "channels": 8,
                    "n_radial": 4,
                    "lmax": 1,
                    "mmax": 1,
                    "n_blocks": 1,
                    "precision": "float64",
                    "seed": 1,
                    "use_amp": False,
                }
            )
        )
        assert model.atomic_model.descriptor.use_amp is False

    def test_get_model_keeps_the_use_amp_default(self) -> None:
        model = get_model(_make_raw_model_config())
        assert model.atomic_model.descriptor.use_amp is True

    def test_standard_type_keeps_use_amp_false(self) -> None:
        """The plain `standard` route wraps through the same boundary."""
        cfg = _make_raw_model_config(
            descriptor={
                "type": "dpa4",
                "sel": 20,
                "rcut": 4.0,
                "channels": 8,
                "n_radial": 4,
                "lmax": 1,
                "mmax": 1,
                "n_blocks": 1,
                "precision": "float64",
                "seed": 1,
                "use_amp": False,
            },
            fitting_net={
                "type": "dpa4_ener",
                "precision": "float64",
                "seed": 1,
            },
        )
        del cfg["type"]
        model = get_model(cfg)
        assert model.atomic_model.descriptor.use_amp is False

    def test_bridged_composition_keeps_use_amp_false(self) -> None:
        """The ZBL composition path must be lossless too: the learned child
        is a live module, not a serialize round-trip rebuild.
        """
        model = get_model(
            _make_raw_model_config(
                descriptor={
                    "sel": 20,
                    "rcut": 4.0,
                    "channels": 8,
                    "n_radial": 4,
                    "lmax": 1,
                    "mmax": 1,
                    "n_blocks": 1,
                    "precision": "float64",
                    "seed": 1,
                    "use_amp": False,
                },
                bridging_method="ZBL",
            )
        )
        assert model.atomic_model.models[0].descriptor.use_amp is False

    def test_linear_ener_child_keeps_use_amp_false(self) -> None:
        """The explicit `linear_ener` route builds its children as wrapped
        modules directly -- same lossless rule as the bridged path.
        """
        base = _make_raw_model_config()
        child_descriptor = dict(base["descriptor"], type="dpa4", use_amp=False)
        child_fitting = dict(base["fitting_net"], type="dpa4_ener")
        model = get_model(
            {
                "type": "linear_ener",
                "type_map": base["type_map"],
                "models": [
                    {
                        "descriptor": child_descriptor,
                        "fitting_net": child_fitting,
                    }
                ],
            }
        )
        assert model.atomic_model.models[0].descriptor.use_amp is False


if __name__ == "__main__":
    unittest.main()
