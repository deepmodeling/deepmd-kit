# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import tempfile
import unittest
from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
    patch,
)

import torch

from deepmd import (
    deploy,
    execution,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.checkpoint.tasks import (
    restore_task,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.dpmodel.composition.evaluation.model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    LinearEnergyModel,
)
from deepmd.dpmodel.stats.moments import (
    DEFAULT_STAT_PROTECT,
)
from deepmd.execution.geometry.candidates import (
    build_candidates,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.execution.search.dense import (
    DefaultNeighborList,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.tensors.dtypes import (
    interface_dtype,
)
from deepmd.train.prepare.neighbors import DeviceUpdateSel as UpdateSel
from tests.cases.data.periodic import (
    periodic_geometry,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
)
from tests.cases.model_inputs.dpa4c import _config as dpa4c_config
from tests.cases.training.config import (
    normalize_model,
)
from tests.python.models.composition.linear.terms import (
    learned_term,
)
from tests.python.models.outputs.reference.model_predictions import (
    assert_predictions,
)
from tests.python.models.outputs.reference.periodic_water import (
    attention_energy_config,
)
from tests.support.deployment.artifacts.responses import (
    ENERGY_OUTPUTS,
    assert_energy_response,
)


class TestLinearModel(unittest.TestCase):
    def setUp(self) -> None:
        self.device = default_device()
        self.type_map = ["foo", "bar"]

    def _make_model(self, weights: str | list[float] = "mean") -> LinearEnergyModel:
        model1 = learned_term(self.type_map, seed=GLOBAL_SEED)
        model1.reinit_pair_exclude([(0, 1)])
        model1.out_bias[0, :, 0] = model1.out_bias.new_tensor([0.75, -1.0])
        model2 = learned_term(self.type_map, seed=GLOBAL_SEED + 1)
        return LinearEnergyModel(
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
        model = self._make_model().to(self.device)
        self.assertTrue(all(p.is_floating_point() for p in model.parameters()))
        mapping_list = model.atomic_model.mapping_list
        self.assertEqual(len(mapping_list), 2)
        self.assertTrue(all(m.dtype == torch.int64 for m in mapping_list))
        state = model.state_dict()
        self.assertIn("atomic_model.mapping_list.0", state)
        self.assertIn("atomic_model.mapping_list.1", state)

    def test_linear_model_serialize(self) -> None:
        """A round trip preserves outputs and isolates exported mutable records."""
        weights = [0.3, 0.7]
        model = self._make_model(weights=weights).to(self.device).eval()
        coord, atype, box = periodic_geometry([0, 0, 0, 1, 1], self.device)
        box = box.reshape(1, 9)
        expected = forward_graph(model, coord, atype, box)

        record = model.serialize()
        record["weights"][:] = [0.6, 1.4]
        edited = LinearEnergyModel.deserialize(record).to(self.device).eval()
        record["type_map"].reverse()
        self.assertEqual(model.get_type_map(), self.type_map)
        self.assertEqual(model.serialize()["weights"], weights)
        restored = (
            LinearEnergyModel.deserialize(model.serialize()).to(self.device).eval()
        )
        actual = forward_graph(restored, coord, atype, box)
        scaled = forward_graph(edited, coord, atype, box)
        for key in ("energy", "atom_energy", "force", "virial"):
            torch.testing.assert_close(
                actual[key], expected[key], rtol=1e-10, atol=1e-10
            )
            torch.testing.assert_close(
                scaled[key], 2.0 * expected[key], rtol=1e-10, atol=1e-10
            )

    def test_graph_export(self) -> None:
        model = self._make_model().to(self.device).eval()
        model.atomic_model.models[0].descriptor.select_ranked_neighbors()
        # The recorded reference uses the CPU generator's fractional coordinates.
        frame = periodic_geometry([0, 0, 0, 1, 1], torch.device("cpu"))
        coord, atype, box = (tensor.to(self.device) for tensor in frame)
        frames = AtomicFrames(coord, atype, pbc=True, cell=box)
        directory = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(directory) / "ranked.pt2"
        deploy.freeze(model, path)
        evaluate = deploy.load(
            path,
            request=execution.Request(outputs=ENERGY_OUTPUTS),
            target=execution.Target(self.device, "candidates"),
        )
        offsets, source, shifts = build_candidates(frames, model.get_rcut())
        actual = evaluate(frames, offsets=offsets, source=source, image_shifts=shifts)
        expected = forward_graph(model, coord, atype, box, do_atomic_virial=True)
        assert_energy_response(actual, expected)
        assert_predictions(
            "linear-ranked", {"atom_energy": actual["atom_energy"].reshape(-1, 1)}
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
        self.device = default_device()

    def test_weighted_predictions(self) -> None:
        coord, atype, box = periodic_geometry([0, 0, 0, 1, 1, 1], self.device, seed=20)
        box = box.reshape(1, 9)
        children = [
            {**_child(1), "pair_exclude_types": [[0, 1]], "atom_exclude_types": [1]},
            _child(2),
        ]
        references = [
            build({**child, "type_map": _type_map}).to(self.device).eval()
            for child in children
        ]
        for model, bias in zip(references, ([0.75, -1.0], [0.5, 2.0]), strict=True):
            offset = model.atomic_model.out_bias
            offset[0, :, 0] = offset.new_tensor(bias)

        def evaluate(
            model: torch.nn.Module, builder: DefaultNeighborList | None
        ) -> dict[str, torch.Tensor]:
            if builder is not None:
                model.restore_neighborhood(True)
            return forward_graph(
                model,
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
            model = build(params).to(self.device).eval()
            for child, ref in zip(model.atomic_model.models, references, strict=True):
                child.load_state_dict(ref.atomic_model.state_dict())
            if isinstance(weights, list):
                state = TaskModels(model, model_params=params).state_dict()
                model = restore_task(state).to(self.device).eval()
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
        child = build({**_child(1), "type_map": [*_type_map, "B"]}).eval()
        model = (
            LinearEnergyModel(
                models=[child.atomic_model], type_map=_type_map, weights="sum"
            )
            .to(self.device)
            .eval()
        )
        coord, atype, box = periodic_geometry([0, 0, 0, 1, 1, 1], self.device, seed=20)
        box = box.reshape(1, 9)
        expected = forward_graph(child, coord, atype, box=box)
        actual = forward_graph(model, coord, atype, box=box)
        for key in ("energy", "atom_energy", "force", "virial"):
            torch.testing.assert_close(
                actual[key], expected[key], rtol=1e-10, atol=1e-10
            )

    def test_selected_types_and_exclusions(self) -> None:
        """Only parent exclusions suppress both the child and the output bias."""
        child = (
            build({**_child(1), "type_map": ["H", "O"], "atom_exclude_types": [0]})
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
        coord, atype, box = periodic_geometry([0, 1, 0, 1], self.device, seed=20)
        box = box.reshape(1, 9)
        expected = forward_graph(child, coord, 1 - atype, box)
        self.assertTrue(torch.all(expected["atom_energy"][atype == 1] == 0.0))
        self.assertTrue(torch.all(expected["atom_energy"][atype == 0] != 0.0))
        model.atomic_model.out_bias[0, 1, 0] = 2.0
        self.assertEqual(model.get_sel_type(), [])
        actual = forward_graph(model, coord, atype, box)
        self.assertTrue(torch.all(actual["mask"] == 1))
        torch.testing.assert_close(actual["energy"], expected["energy"] + 4.0)
        bias = 2.0 * atype[..., None].to(actual["atom_energy"])
        torch.testing.assert_close(
            actual["atom_energy"], expected["atom_energy"] + bias
        )
        model.atomic_model.reinit_atom_exclude([0])
        self.assertEqual(model.get_sel_type(), [1])
        torch.testing.assert_close(
            forward_graph(model, coord, atype, box)["atom_energy"], bias
        )

        model.atomic_model.reinit_atom_exclude([1])
        self.assertEqual(model.get_sel_type(), [0])
        restored = (
            LinearEnergyModel.deserialize(model.serialize()).to(self.device).eval()
        )
        restored.change_type_map(["H", "O", "B"])
        self.assertEqual(restored.get_sel_type(), [1, 2])
        masked = forward_graph(restored, coord, 1 - atype, box)
        for key in ("energy", "atom_energy", "force", "virial", "mask"):
            torch.testing.assert_close(
                masked[key], expected[key], rtol=1e-10, atol=1e-10
            )

    def test_ranked_child_neighborhoods(self) -> None:
        """Parent and child exclusions act on opposite sides of prefix selection."""
        types = ["O", "H", "B"]
        short = build(
            {
                **_child(1),
                "type_map": ["B", "O", "H"],
                "pair_exclude_types": [[0, 1]],
            }
        ).to(self.device)
        short.atomic_model.descriptor.select_ranked_neighbors()
        wide = build(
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
        coord = torch.zeros((1, 6, 3), device=self.device, dtype=interface_dtype(torch))
        coord[0, :, 0] = coord.new_tensor([0.0, 0.625, 0.875, 1.0, 1.125, 1.25])
        atype = torch.tensor([[0, 1, 2, 0, 0, 2]], device=self.device)
        # The central O selects H, B, O, O. Removing H leaves B, O, O.
        # The short child sees B, O and excludes the B in its own numbering.
        actual = forward_graph(model, coord, atype)["atom_energy"][0, 0]
        short_types = atype.new_tensor([[1, 1]])
        left = forward_graph(short, coord[:, [0, 3]], short_types)["atom_energy"][0, 0]
        keep = [0, 2, 3, 4]
        right = forward_graph(wide, coord[:, keep], atype[:, keep])["atom_energy"][0, 0]
        torch.testing.assert_close(actual, left + right, atol=1e-10, rtol=1e-10)

    def test_molecular_and_local_terms(self) -> None:
        """Only the local term separates a four-atom molecule into nearest pairs."""
        molecule = build(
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
        full = build(dpa4_model_config())
        with self.assertRaisesRegex(
            ValueError, r"complete molecular frames.*full neighbor"
        ):
            LinearEnergyModel(
                models=[full.atomic_model, molecule.atomic_model], type_map=_type_map
            )
        local = build(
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
        self.assertTrue(model.atomic_model.uses_ranked_neighbors())
        self.assertEqual(
            model.atomic_model.ranked_edge_precision(),
            local.atomic_model.ranked_edge_precision(),
        )

        coord = torch.zeros((1, 4, 3), device=self.device, dtype=interface_dtype(torch))
        coord[0, :, 0] = coord.new_tensor([0.0, 0.75, 2.25, 3.25])
        types = torch.tensor([[0, 1, 0, 1]], device=self.device)
        whole = forward_graph(molecule, coord, types)
        pairs = forward_graph(local, coord.reshape(2, 2, 3), 1 - types.reshape(2, 2))
        actual = forward_graph(model, coord, types)
        for key in ("atom_energy", "force"):
            expected = 0.5 * (whole[key] + pairs[key].reshape_as(whole[key]))
            torch.testing.assert_close(actual[key], expected)


class TestLinearEnergyInputs(unittest.TestCase):
    def test_component_parameter_scales(self) -> None:
        """Constant inputs distinguish inherited and explicit scale floors."""
        first = _child(1)
        first["fitting_net"]["numb_fparam"] = 1
        second = {**first, "data_stat_protect": DEFAULT_STAT_PROTECT}
        config = {
            "type": "linear_ener",
            "type_map": _type_map,
            "models": [first, second],
            "weights": "sum",
            "data_stat_protect": 0.125,
        }
        model = build(normalize_model(config)).atomic_model
        model.compute_fitting_input_stats(
            [{"fparam": torch.ones(2, 1), "find_fparam": 1.0}]
        )
        scales = (0.125, DEFAULT_STAT_PROTECT)
        for term, scale in zip(model.models, scales, strict=True):
            actual = term.fitting_net.fparam_inv_std
            torch.testing.assert_close(actual, torch.full_like(actual, 1 / scale))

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
                build({"type": "linear_ener", "type_map": _type_map, "models": [child]})

    @patch("deepmd.execution.geometry.statistics.NeighborStat.measure")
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
        self.assertTrue(model_uses_bounded_neighbors(build(result)))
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
        self.assertFalse(model_uses_bounded_neighbors(build(result)))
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
    model = build(copy.deepcopy(config))
    assert not any(sub.fitting_net.vacuum_ref for sub in model.atomic_model.models)
    config["preset_out_bias"] = preset
    model = build(config)
    assert all(sub.fitting_net.vacuum_ref for sub in model.atomic_model.models)


if __name__ == "__main__":
    unittest.main()
