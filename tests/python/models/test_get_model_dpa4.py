# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for the DPA4/SeZM model-type dispatch in PyTorch ``get_model``."""

import copy
import unittest
import warnings

import numpy as np
import torch

from deepmd.config.compat import (
    update_deepmd_input,
)
from deepmd.config.input import (
    normalize,
)
from deepmd.dpmodel.neighbor.graph import (
    build_neighbor_graph,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    BaseModel,
    EnergyModel,
)
from deepmd.execution.runtime import (
    env,
)

from ...cases.models.dpa4 import (
    jitter_zero_arrays,
)
from ...cases.paths import (
    DATA,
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
        """Direct and normalized presets preserve parameter order and predictions."""
        config = {
            "preset": "dpa4-nano-v20260911",
            "type_map": ["O", "H"],
            "descriptor": {"sel": 20, "so2_layers": 2, "seed": 1, "use_amp": False},
            "fitting_net": {"seed": 1},
            "bridging_method": "none",
        }
        direct = get_model(config).to(self.device).eval()
        model_params = _normalize_model(copy.deepcopy(config))
        self.assertEqual(model_params["type"], "dpa4")
        model = get_model(model_params).to(self.device).eval()
        self.assertIsInstance(model, EnergyModel)
        self.assertEqual(model.get_dim_fparam(), 0)
        self.assertEqual(model.get_type_map(), ["O", "H"])
        self.assertEqual(
            list(dict(direct.named_parameters())), list(dict(model.named_parameters()))
        )
        for left, right in zip(direct.parameters(), model.parameters(), strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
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
        expected = direct(coord, atype, cell.reshape(1, 9))
        data = model.serialize()
        self.assertEqual(data["type"], "standard")
        self.assertEqual(data["fitting"]["type"], "sezm_ener")
        restored = BaseModel.deserialize(data).to(self.device).eval()
        self.assertIsInstance(restored, EnergyModel)
        reloaded = restored(coord, atype, cell.reshape(1, 9))
        for key in ("energy", "force", "virial"):
            torch.testing.assert_close(ret[key], expected[key])
            torch.testing.assert_close(reloaded[key], expected[key])

    def test_graph_hessian_preserves_charge_spin(self) -> None:
        """The Hessian is evaluated on the explicitly conditioned energy surface."""
        config = _make_raw_model_config()
        config["descriptor"]["add_chg_spin_ebd"] = True
        model = get_model(config)
        data = jitter_zero_arrays(model.serialize(), np.random.default_rng(17))
        model = type(model).deserialize(data).to(self.device).eval()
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
            [[1.0, 2.0]], dtype=torch.float64, device=self.device
        )

        def energy(positions: torch.Tensor) -> torch.Tensor:
            neighbors = build_neighbor_graph(positions, atype, box, model.get_rcut())
            atomic = model.atomic_model.forward_common_atomic_graph(
                neighbors, atype.reshape(-1), charge_spin=charge_spin
            )
            return atomic["energy"].sum()

        graph = model.call_common(coord, atype, box, charge_spin=charge_spin)
        reference = torch.autograd.functional.hessian(energy, coord)
        graph_hessian = graph["energy_derv_r_derv_r"]
        self.assertEqual(graph_hessian.shape, (1, 1, 6, 6))
        self.assertGreater(graph_hessian.abs().max().item(), 1e-6)
        torch.testing.assert_close(
            graph_hessian,
            reference.reshape_as(graph_hessian),
            rtol=1e-10,
            atol=1e-10,
        )

    def test_model_and_component_aliases(self) -> None:
        """Aliases with explicit and inferred components construct an energy model."""
        for alias, component in (
            ("dpa4", None),
            ("DPA4", "dpa4"),
            ("sezm", None),
            ("SeZM", "sezm"),
        ):
            raw = _make_raw_model_config(type=alias)
            if component:
                raw["descriptor"]["type"] = component
                raw["fitting_net"]["type"] = f"{component}_ener"
            self.assertIsInstance(get_model(raw), EnergyModel, msg=alias)

    def test_explicit_mismatching_descriptor_type_raises(self) -> None:
        raw = _make_raw_model_config()
        raw["descriptor"]["type"] = "se_e2_a"
        with self.assertRaisesRegex(ValueError, "requires a DPA4/SeZM descriptor"):
            get_model(raw)

    def test_explicit_mismatching_fitting_type_raises(self) -> None:
        raw = _make_raw_model_config()
        raw["fitting_net"]["type"] = "ener"
        with self.assertRaisesRegex(ValueError, "'dpa4_ener' or 'property'"):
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
        data = DATA / "init_frz_model"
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
                [sys.executable, "-m", "deepmd", "train", "input.json"],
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
                child["descriptor"]["exclude_types"] = [(0, 1), (1, 1)]
                model = {
                    "type": "linear_ener",
                    "type_map": child["type_map"],
                    "weights": "sum",
                    "models": [child],
                }
                if native_spin:
                    model["spin"] = {"use_spin": [True, False], "scheme": "native"}
                with self.assertWarnsRegex(FutureWarning, "pair_exclude_types"):
                    built = get_model(copy.deepcopy(model))
                self.assertEqual(built.has_spin(), native_spin)
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "error", "Using descriptor.exclude_types", FutureWarning
                    )
                    model["pair_exclude_types"] = [[0, 1], [1, 1]]
                    get_model(copy.deepcopy(model))
                    model["pair_exclude_types"] = [(1, 1), (1, 0)]
                    get_model(copy.deepcopy(model))

    def test_reordered_child_exclusion(self) -> None:
        from ...cases.models.dpa4 import (
            check_reordered_child_exclusion,
        )

        check_reordered_child_exclusion(_make_raw_model_config(), get_model)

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
        """Model construction rejects unsupported LoRA parameters."""
        with self.assertRaisesRegex(NotImplementedError, "`lora` is not supported"):
            get_model(_make_raw_model_config(lora={"rank": 4}))

    def test_preset_out_bias_accepted(self) -> None:
        """A model-level ``preset_out_bias`` reaches the atomic model."""
        raw = _make_raw_model_config()
        raw["preset_out_bias"] = {"energy": [None, 1.0]}
        model = get_model(raw)
        self.assertEqual(model.atomic_model.preset_out_bias, {"energy": [None, [1.0]]})

    def test_spin_requires_native_scheme(self) -> None:
        """DPA4 aliases require an explicit native spin configuration."""
        for model_type, scheme in (("dpa4", None), ("SeZM", "invalid")):
            raw = _make_raw_model_config(type=model_type)
            raw["spin"] = {"use_spin": [True, False]}
            if scheme is not None:
                raw["spin"]["scheme"] = scheme
            with self.assertRaisesRegex(ValueError, "require a native spin model"):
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

    def test_unrelated_construction_error_propagates(self) -> None:
        """An invalid fitting option must retain its specific error."""
        raw = _make_raw_model_config()
        raw["spin"] = {"use_spin": [True, False], "scheme": "native"}
        raw["fitting_net"]["bogus_option"] = 1
        with self.assertRaisesRegex(TypeError, "bogus_option"):
            get_model(raw)


def test_amp_assembly() -> None:
    """The default precision policy can be overridden on each learned component."""
    raw = _make_raw_model_config()
    assert get_model(raw).atomic_model.descriptor.use_amp
    raw["descriptor"]["use_amp"] = False
    assert not get_model(raw).atomic_model.descriptor.use_amp
    bridged = get_model({**raw, "bridging_method": "ZBL"})
    assert not bridged.atomic_model.models[0].descriptor.use_amp
    del raw["type"]
    raw["descriptor"]["type"] = "dpa4"
    raw["fitting_net"]["type"] = "dpa4_ener"
    assert not get_model(raw).atomic_model.descriptor.use_amp
    linear = get_model(
        {"type": "linear_ener", "type_map": raw["type_map"], "models": [raw]}
    )
    assert not linear.atomic_model.models[0].descriptor.use_amp
