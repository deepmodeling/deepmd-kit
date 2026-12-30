# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import unittest
from unittest.mock import (
    Mock,
    patch,
)

import torch

from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.model import LinearEnergyModel as DPLinearEnergyModel
from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.neighbor.default import (
    DefaultNeighborList,
)
from deepmd.dpmodel.serialization import (
    model_constants,
)
from deepmd.execution.bindings.atomic_model import (
    InnerPotentialAtomicModel,
)
from deepmd.execution.bindings.atomic_model import (
    LinearEnergyAtomicModel as PTLinearEnergyAtomicModel,
)
from deepmd.execution.bindings.factory import (
    get_model,
    restore_model_state,
)
from deepmd.execution.bindings.models import (
    LinearEnergyModel,
)
from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.execution.neighbor.statistics import (
    UpdateSel,
)
from deepmd.execution.runtime import (
    env,
)

from ....cases.data.periodic import (
    periodic_geometry,
)
from ....cases.models.dpa4 import (
    dpa4_model_config,
)
from ....cases.models.dpa4c import _config as dpa4c_config
from ....cases.seed import (
    GLOBAL_SEED,
)
from ...export.export_helpers import (
    check_graph_export,
)
from ...support.model_parity import (
    attention_energy_config,
)
from .terms import (
    learned_term,
)


class TestLinearModel(unittest.TestCase):
    def setUp(self) -> None:
        self.device = env.DEVICE
        self.type_map = ["foo", "bar"]

    def _make_dp_linear_model(
        self, weights: str | list[float] = "mean"
    ) -> LinearEnergyAtomicModel:
        """Build a dpmodel LinearEnergyAtomicModel with two sub-models."""
        model1 = learned_term(self.type_map, seed=GLOBAL_SEED)
        model1.reinit_pair_exclude([(0, 1)])
        model1.out_bias[0, :, 0] = [0.75, -1.0]
        model2 = learned_term(self.type_map, seed=GLOBAL_SEED + 1)
        return LinearEnergyAtomicModel(
            models=[model1, model2],
            type_map=self.type_map,
            weights=weights,
        )

    def test_integer_mappings_are_buffers(self) -> None:
        """The type mappings of the children are buffers, not parameters.

        Every parameter is then floating point, which a sharded optimizer such
        as ``ZeroRedundancyOptimizer`` requires, while the state-dict keys of
        the mappings stay those of a list attribute.
        """
        md_pt = LinearEnergyModel.deserialize(
            self._make_dp_linear_model().serialize()
        ).to(self.device)
        self.assertTrue(all(p.is_floating_point() for p in md_pt.parameters()))
        mapping_list = md_pt.atomic_model.mapping_list
        self.assertEqual(len(mapping_list), 2)
        self.assertTrue(all(m.dtype == torch.int64 for m in mapping_list))
        state = md_pt.state_dict()
        self.assertIn("atomic_model.mapping_list.0", state)
        self.assertIn("atomic_model.mapping_list.1", state)

    def test_linear_model_serialize(self) -> None:
        """A round trip preserves outputs and isolates exported mutable records."""
        weights = [0.3, 0.7]
        atomic = self._make_dp_linear_model(weights=weights)
        model = LinearEnergyModel.deserialize(atomic.serialize()).to(self.device).eval()
        coord, atype, box = periodic_geometry([0, 0, 0, 1, 1], self.device)
        box = box.reshape(1, 9)
        expected = model(coord, atype, box)

        record = model.serialize()
        record["weights"][:] = [0.6, 1.4]
        edited = LinearEnergyModel.deserialize(record).to(self.device).eval()
        record["type_map"].reverse()
        self.assertEqual(model.get_type_map(), self.type_map)
        self.assertEqual(model.serialize()["weights"], weights)
        restored = (
            LinearEnergyModel.deserialize(model.serialize()).to(self.device).eval()
        )
        actual = restored(coord, atype, box)
        scaled = edited(coord, atype, box)
        for key in ("energy", "atom_energy", "force", "virial"):
            torch.testing.assert_close(
                actual[key], expected[key], rtol=1e-10, atol=1e-10
            )
            torch.testing.assert_close(
                scaled[key], 2.0 * expected[key], rtol=1e-10, atol=1e-10
            )

    def test_graph_export(self) -> None:
        atomic = self._make_dp_linear_model()
        atomic.models[0].descriptor.disable_graph_lower()
        model = LinearEnergyModel.deserialize(atomic.serialize()).to(self.device).eval()
        coord, atype, box = periodic_geometry([0, 0, 0, 1, 1], self.device)
        box = box.reshape(1, 9)
        program, inputs = check_graph_export(
            model,
            coord,
            atype,
            box,
            do_atomic_virial=True,
            output_keys=("energy", "atom_energy", "force", "virial", "atom_virial"),
        )
        reference = DPLinearEnergyModel(atomic_model_=atomic)
        expected = reference(
            coord.cpu().numpy(), atype.cpu().numpy(), box.cpu().numpy()
        )
        torch.testing.assert_close(
            program(*inputs.args)["atom_energy"].cpu(),
            torch.from_numpy(expected["atom_energy"][0]),
            rtol=1e-10,
            atol=1e-10,
        )


def _child(seed: int, sel: int | list[int] | str = 2) -> dict:
    config = attention_energy_config(seed)
    config["descriptor"].update(sel=sel, smooth_type_embedding=False)
    config["fitting_net"].pop("precision")
    return config


_type_map = ["O", "H"]


class TestLinearEnerWeights(unittest.TestCase):
    """Compare composed energies and derivatives with independent predictions."""

    def setUp(self) -> None:
        self.device = env.DEVICE

    def test_weighted_predictions(self) -> None:
        coord, atype, box = periodic_geometry([0, 0, 0, 1, 1, 1], self.device, seed=20)
        box = box.reshape(1, 9)
        children = [
            {**_child(1), "pair_exclude_types": [[0, 1]], "atom_exclude_types": [1]},
            _child(2),
        ]
        references = [
            get_model({**child, "type_map": _type_map}).to(self.device).eval()
            for child in children
        ]
        for model, bias in zip(references, ([0.75, -1.0], [0.5, 2.0]), strict=True):
            offset = model.atomic_model.out_bias
            offset[0, :, 0] = offset.new_tensor(bias)

        def evaluate(
            model: torch.nn.Module, builder: DefaultNeighborList | None
        ) -> dict[str, torch.Tensor]:
            return model(
                coord.clone().requires_grad_(),
                atype,
                box=box,
                neighbor_list=builder,
                do_atomic_virial=True,
            )

        config = {"type": "linear_ener", "type_map": _type_map, "models": children}
        cases = []
        for weights, a, b in (
            ("mean", 0.5, 0.5),
            ("sum", 1.0, 1.0),
            ([0.3, 0.7], 0.3, 0.7),
        ):
            params = {**config, "weights": weights}
            model = get_model(params).to(self.device).eval()
            for child, ref in zip(model.atomic_model.models, references, strict=True):
                child.load_state_dict(ref.atomic_model.state_dict())
            if isinstance(weights, list):
                state = ModelState(model, model_params=params).state_dict()
                model = restore_model_state(state).to(self.device).eval()
            cases.append((model, a, b))

        for builder in (None, DefaultNeighborList()):
            left, right = [evaluate(ref, builder) for ref in references]
            for model, a, b in cases:
                result = evaluate(model, builder)
                for key in ("energy", "atom_energy", "force", "virial", "atom_virial"):
                    torch.testing.assert_close(
                        result[key],
                        a * left[key] + b * right[key],
                        atol=1e-10,
                        rtol=1e-10,
                    )

    def test_child_with_additional_elements(self) -> None:
        """A prefix of a child's type map still has a shorter bias table."""
        child = get_model({**_child(1), "type_map": [*_type_map, "B"]}).eval()
        model = (
            LinearEnergyModel(
                models=[child.atomic_model], type_map=_type_map, weights="sum"
            )
            .to(self.device)
            .eval()
        )
        coord, atype, box = periodic_geometry([0, 0, 0, 1, 1, 1], self.device, seed=20)
        box = box.reshape(1, 9)
        expected = child(coord, atype, box=box)
        actual = model(coord, atype, box=box)
        for key in ("energy", "atom_energy", "force", "virial"):
            torch.testing.assert_close(
                actual[key], expected[key], rtol=1e-10, atol=1e-10
            )

    def test_selected_types_and_exclusions(self) -> None:
        """Map selected types before combining components and masking the parent."""
        child = (
            get_model({**_child(1), "type_map": ["H", "O"], "atom_exclude_types": [0]})
            .to(self.device)
            .eval()
        )
        model = (
            LinearEnergyModel(
                models=[child.atomic_model], type_map=_type_map, weights="sum"
            )
            .to(self.device)
            .eval()
        )
        self.assertEqual(model_constants(model)["sel_type"], [0])
        self.assertEqual(
            LinearEnergyModel.deserialize(model.serialize()).get_sel_type(), [0]
        )
        coord, atype, box = periodic_geometry([0, 1, 0, 1], self.device, seed=20)
        box = box.reshape(1, 9)
        actual = model(coord, atype, box)
        expected = child(coord, 1 - atype, box)
        for key in ("energy", "atom_energy", "force", "virial"):
            torch.testing.assert_close(
                actual[key], expected[key], rtol=1e-10, atol=1e-10
            )
        self.assertTrue(torch.all(actual["atom_energy"][atype == 1] == 0.0))
        self.assertTrue(torch.all(actual["atom_energy"][atype == 0] != 0.0))

        # Only B contributes to this nested term. Neither parent element does.
        extra = InnerPotentialAtomicModel(
            type_map=["B", "H", "O"], rcut=3.0, atom_exclude_types=[1, 2]
        )
        nested = PTLinearEnergyAtomicModel(models=[extra], type_map=_type_map)
        combined = LinearEnergyModel(
            models=[nested, child.atomic_model], type_map=_type_map
        )
        self.assertEqual(combined.get_sel_type(), [0])

        all_types = InnerPotentialAtomicModel(type_map=["H", "O"], rcut=3.0)
        masked = (
            LinearEnergyModel(
                models=[all_types, child.atomic_model],
                type_map=_type_map,
                weights="sum",
                atom_exclude_types=[0],
            )
            .to(self.device)
            .eval()
        )
        self.assertEqual(masked.get_sel_type(), [1])
        pair = torch.tensor(
            [[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]],
            device=self.device,
            dtype=env.GLOBAL_PT_FLOAT_PRECISION,
        )
        out = masked(pair, atype[:, :2])
        self.assertEqual(out["mask"].tolist(), [[0, 1]])
        self.assertEqual(out["atom_energy"][0, 0, 0].item(), 0.0)
        self.assertGreater(out["atom_energy"][0, 1, 0].item(), 0.0)
        masked.atomic_model.reinit_atom_exclude([])
        self.assertEqual(masked.get_sel_type(), [])

        # Exchange the excluded element in the child's reversed type order.
        child.atomic_model.reinit_atom_exclude([1])
        self.assertEqual(child.get_sel_type(), [0])
        self.assertEqual(model.get_sel_type(), [1])
        restored = (
            LinearEnergyModel.deserialize(model.serialize()).to(self.device).eval()
        )
        torch.testing.assert_close(
            model(coord, atype, box)["atom_energy"],
            restored(coord, atype, box)["atom_energy"],
        )
        restored.change_type_map(["O", "H", "B"])
        self.assertEqual(restored.get_sel_type(), [1, 2])
        child.atomic_model.reinit_atom_exclude([])
        self.assertEqual(combined.get_sel_type(), [0, 1])

    def test_ranked_child_neighborhoods(self) -> None:
        """Parent and child exclusions act on opposite sides of prefix selection."""
        types = ["O", "H", "B"]
        short = get_model(
            {
                **_child(1),
                "type_map": ["B", "O", "H"],
                "pair_exclude_types": [[0, 1]],
            }
        ).to(self.device)
        short.atomic_model.descriptor.disable_graph_lower()
        wide = get_model(
            {
                **_child(2, sel=4),
                "type_map": types,
            }
        ).to(self.device)
        model = LinearEnergyModel(
            models=[short.atomic_model, wide.atomic_model],
            type_map=types,
            pair_exclude_types=[(0, 1)],
            weights="sum",
        )
        model.to(self.device).eval()
        coord = torch.zeros(
            (1, 6, 3), device=self.device, dtype=env.GLOBAL_PT_FLOAT_PRECISION
        )
        coord[0, :, 0] = coord.new_tensor([0.0, 0.625, 0.875, 1.0, 1.125, 1.25])
        atype = torch.tensor([[0, 1, 2, 0, 0, 2]], device=self.device)
        # The central O selects H, B, O, O. Removing H leaves B, O, O.
        # The short child sees B, O and excludes the B in its own numbering.
        actual = model(coord, atype)["atom_energy"][0, 0]
        short_types = atype.new_tensor([[1, 1]])
        left = short(coord[:, [0, 3]], short_types)["atom_energy"][0, 0]
        keep = [0, 2, 3, 4]
        right = wide(coord[:, keep], atype[:, keep])["atom_energy"][0, 0]
        torch.testing.assert_close(actual, left + right, atol=1e-10, rtol=1e-10)

    def test_molecular_and_local_terms(self) -> None:
        """Only the local term separates a four-atom molecule into nearest pairs."""
        molecule = get_model(
            {
                **_child(1),
                "type_map": _type_map,
                "descriptor": {
                    "type": "unimol",
                    "encoder_layers": 1,
                    "encoder_embed_dim": 8,
                    "encoder_ffn_embed_dim": 8,
                    "encoder_attention_heads": 2,
                    "max_atoms": 4,
                    "single_precision_basis": False,
                    "seed": GLOBAL_SEED,
                },
            }
        ).eval()
        full = get_model(dpa4_model_config())
        with self.assertRaisesRegex(
            ValueError, r"complete molecular frames.*full neighbor"
        ):
            LinearEnergyModel(
                models=[full.atomic_model, molecule.atomic_model], type_map=_type_map
            )
        local = get_model(
            {
                **_child(2, sel=1),
                "type_map": _type_map[::-1],
            }
        ).eval()
        model = LinearEnergyModel(
            models=[molecule.atomic_model, local.atomic_model], type_map=_type_map
        )
        model.to(self.device).eval()
        self.assertTrue(model.atomic_model.requires_complete_frames())
        self.assertFalse(model.atomic_model.supports_edge_parallel())
        self.assertEqual(model.atomic_model.min_frame_size(), 2)
        self.assertTrue(model.atomic_model.uses_neighbor_slots)
        self.assertEqual(
            model.atomic_model.ranked_edge_precision(),
            local.atomic_model.ranked_edge_precision(),
        )

        coord = torch.zeros(
            (1, 4, 3), device=self.device, dtype=env.GLOBAL_PT_FLOAT_PRECISION
        )
        coord[0, :, 0] = coord.new_tensor([0.0, 0.75, 2.25, 3.25])
        types = torch.tensor([[0, 1, 0, 1]], device=self.device)
        whole = molecule(coord, types)
        pairs = local(coord.reshape(2, 2, 3), 1 - types.reshape(2, 2))
        actual = model(coord, types)
        for key in ("atom_energy", "force"):
            expected = 0.5 * (whole[key] + pairs[key].reshape_as(whole[key]))
            torch.testing.assert_close(actual[key], expected)


class TestLinearEnergyInputs(unittest.TestCase):
    def test_rejects_non_energy_fittings(self) -> None:
        """A scalar property named energy does not supply energy derivatives."""
        for fitting in (
            {"type": "dos", "numb_dos": 2},
            {"type": "property", "property_name": "energy", "task_dim": 1},
        ):
            child = {**_child(1), "fitting_net": fitting}
            with (
                self.subTest(fitting=fitting),
                self.assertRaisesRegex(ValueError, "energy fitting"),
            ):
                get_model(
                    {"type": "linear_ener", "type_map": _type_map, "models": [child]}
                )

    @patch("deepmd.execution.neighbor.statistics.NeighborStat.measure")
    def test_updated_sel_written_back(self, stats: Mock) -> None:
        """Keep the minimum across nested descriptors without modifying the input."""
        samples = {(4.0, True): (0.7, [10]), (5.0, False): (0.4, [20, 8])}
        stats.side_effect = lambda data, type_map, rcut, mixed_type: samples[
            rcut, mixed_type
        ]

        def hybrid(seed: int, smooth: str, sel: str | list[int]) -> dict:
            child = _child(seed, sel=sel)
            child["descriptor"] = {
                "type": "hybrid",
                "list": [
                    child["descriptor"],
                    {
                        "type": smooth,
                        "sel": "auto",
                        "rcut": 5.0,
                        "rcut_smth": 0.5,
                        "seed": seed,
                    },
                ],
            }
            return child

        reordered = hybrid(2, "se_e2_a", [4, 0, 8])
        reordered["type_map"] = ["H", "B", "O"]
        config = {
            "type": "linear_ener",
            "type_map": _type_map,
            "models": [hybrid(1, "se_e2_r", "auto"), reordered],
        }
        before = copy.deepcopy(config)
        reader = Mock()
        reader.return_value.get_type_map.return_value = _type_map
        selector = UpdateSel(reader, config["type_map"])
        result = LinearEnergyModel.update_sel(config, selector)
        first, second = [m["descriptor"] for m in result["models"]]
        self.assertEqual([d["sel"] for d in first["list"]], [12, [24, 8]])
        self.assertEqual(second["list"][1]["sel"], [8, 0, 24])
        self.assertTrue(model_uses_bounded_neighbors(get_model(result)))
        self.assertEqual(selector.min_nbor_dist, 0.4)
        self.assertCountEqual(
            [(c.args[2], c.kwargs["mixed_type"]) for c in stats.call_args_list],
            samples,
        )
        self.assertEqual(config, before)

        # A restart uses the checkpoint's slots even when the input asks
        # for automatic selection. Equal totals do not imply equal assignments.
        restart = UpdateSel(type_map=config["type_map"], recorded=result)
        self.assertEqual(LinearEnergyModel.update_sel(config, restart), result)
        changed = copy.deepcopy(config)
        changed["models"][1]["descriptor"]["list"][1]["sel"] = [24, 0, 8]
        with self.assertRaisesRegex(ValueError, "checkpoint requires sel"):
            LinearEnergyModel.update_sel(changed, restart)

    def test_full_neighbors_skip_selection(self) -> None:
        first = dpa4_model_config()
        first["descriptor"].update(sel="auto", rcut=[6.0, 4.0])
        second = dpa4c_config()
        second["type_map"] = _type_map
        config = {
            "type": "linear_ener",
            "type_map": _type_map,
            "models": [first, second],
        }
        before = copy.deepcopy(config)
        reader = Mock(side_effect=AssertionError("unexpected neighbor survey"))
        result = LinearEnergyModel.update_sel(config, UpdateSel(reader, _type_map))
        dpa4, dpa4c = [child["descriptor"] for child in result["models"]]
        self.assertEqual(dpa4["sel"], "auto")
        self.assertNotIn("sel", dpa4c)
        self.assertFalse(model_uses_bounded_neighbors(get_model(result)))
        self.assertEqual(config, before)
        reader.assert_not_called()


def test_children_reference_the_isolated_atoms_by_the_composition_preset() -> None:
    """A child's fitting references the isolated atoms by the composition preset.

    The composition computes the output bias, so a preset in the configuration
    of a child alone fixes nothing and leaves the reference off.
    """
    preset = {"energy": [-430.1, -13.6, -79.0]}
    child = dpa4c_config()
    child.pop("type_map")
    child["descriptor"].update(rcut=4.0, n_radial=8, lmax=2, radial_modes=2, seed=7)
    child["fitting_net"]["seed"] = 7
    child["fitting_net"]["vacuum_ref"] = True
    child["preset_out_bias"] = preset
    config = {
        "type": "linear_ener",
        "type_map": ["O", "H", "He"],
        "models": [child, copy.deepcopy(child)],
        "weights": "mean",
    }
    model = get_model(copy.deepcopy(config))
    assert not any(sub.fitting_net.vacuum_ref for sub in model.atomic_model.models)
    config["preset_out_bias"] = preset
    model = get_model(config)
    assert all(sub.fitting_net.vacuum_ref for sub in model.atomic_model.models)


if __name__ == "__main__":
    unittest.main()
