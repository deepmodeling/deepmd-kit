# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import unittest
from unittest.mock import (
    Mock,
    patch,
)

import torch

from deepmd.dpmodel.atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.descriptor import DescrptDPA1 as DPDescrptDPA1
from deepmd.dpmodel.fitting import InvarFitting as DPInvarFitting
from deepmd.dpmodel.model import LinearEnergyModel as DPLinearEnergyModel
from deepmd.dpmodel.neighbor.default import (
    DefaultNeighborList,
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

from ....cases.models.dpa4 import (
    dpa4_model_config,
)
from ....cases.seed import (
    GLOBAL_SEED,
)
from ...export.export_helpers import (
    check_graph_export,
)


class TestLinearModel(unittest.TestCase):
    def setUp(self) -> None:
        self.device = env.DEVICE
        self.natoms = 5
        self.rcut = 4.0
        self.rcut_smth = 0.5
        self.sel = 20
        self.nt = 2
        self.type_map = ["foo", "bar"]

        generator = torch.Generator(device=self.device).manual_seed(GLOBAL_SEED)
        cell = torch.rand(
            [3, 3], dtype=torch.float64, device=self.device, generator=generator
        )
        cell = (cell + cell.T) + 5.0 * torch.eye(3, device=self.device)
        self.cell = cell.unsqueeze(0)
        coord = torch.rand(
            [self.natoms, 3],
            dtype=torch.float64,
            device=self.device,
            generator=generator,
        )
        coord = torch.matmul(coord, cell)
        self.coord = coord.unsqueeze(0).to(self.device)
        self.atype = torch.tensor(
            [[0, 0, 0, 1, 1]], dtype=torch.int64, device=self.device
        )

    def _make_dp_atomic_model(self, seed: int) -> DPAtomicModel:
        """Build a dpmodel DPAtomicModel with DPA1 descriptor (mixed type)."""
        ds = DPDescrptDPA1(
            rcut_smth=self.rcut_smth,
            rcut=self.rcut,
            sel=self.sel,
            ntypes=self.nt,
            neuron=[3, 6],
            axis_neuron=2,
            attn=4,
            attn_layer=2,
            attn_dotr=True,
            attn_mask=False,
            activation_function="tanh",
            set_davg_zero=True,
            type_one_side=True,
            seed=seed,
        )
        ft = DPInvarFitting(
            "energy",
            self.nt,
            ds.get_dim_out(),
            1,
            mixed_types=ds.mixed_types(),
            seed=seed,
        )
        return DPAtomicModel(ds, ft, type_map=self.type_map)

    def _make_dp_linear_model(self) -> LinearEnergyAtomicModel:
        """Build a dpmodel LinearEnergyAtomicModel with two sub-models."""
        model1 = self._make_dp_atomic_model(seed=GLOBAL_SEED)
        model1.reinit_pair_exclude([(0, 1)])
        model1.out_bias[0, :, 0] = [0.75, -1.0]
        model2 = self._make_dp_atomic_model(seed=GLOBAL_SEED + 1)
        return LinearEnergyAtomicModel(
            models=[model1, model2],
            type_map=self.type_map,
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
        """A round trip preserves atomic energies and their derivatives."""
        model = LinearEnergyModel.deserialize(self._make_dp_linear_model().serialize())
        model = model.to(self.device).eval()
        restored = (
            LinearEnergyModel.deserialize(model.serialize()).to(self.device).eval()
        )
        box = self.cell.reshape(1, 9)
        expected = model(self.coord.clone().requires_grad_(), self.atype, box)
        actual = restored(self.coord.clone().requires_grad_(), self.atype, box)
        for key in ("energy", "atom_energy", "force", "virial"):
            torch.testing.assert_close(
                actual[key], expected[key], rtol=1e-10, atol=1e-10
            )

    def test_graph_export(self) -> None:
        atomic = self._make_dp_linear_model()
        atomic.models[0].descriptor.disable_graph_lower()
        model = LinearEnergyModel.deserialize(atomic.serialize()).to(self.device).eval()
        box = self.cell.reshape(1, 9)
        program, inputs = check_graph_export(
            model,
            self.coord,
            self.atype,
            box,
            do_atomic_virial=True,
            output_keys=("energy", "atom_energy", "force", "virial", "atom_virial"),
        )
        reference = DPLinearEnergyModel(atomic_model_=atomic)
        expected = reference(
            self.coord.cpu().numpy(), self.atype.cpu().numpy(), box.cpu().numpy()
        )
        torch.testing.assert_close(
            program(*inputs.args)["atom_energy"].cpu(),
            torch.from_numpy(expected["atom_energy"][0]),
            rtol=1e-10,
            atol=1e-10,
        )


_sub_model_1 = {
    "descriptor": {
        "type": "se_atten",
        "sel": 2,
        "rcut_smth": 0.5,
        "rcut": 4.0,
        "neuron": [3, 6],
        "axis_neuron": 2,
        "attn": 8,
        "attn_layer": 2,
        "attn_dotr": True,
        "attn_mask": False,
        "activation_function": "tanh",
        "scaling_factor": 1.0,
        "normalize": False,
        "temperature": 1.0,
        "set_davg_zero": True,
        "type_one_side": True,
        "smooth_type_embedding": False,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [5, 5],
        "resnet_dt": True,
        "seed": 1,
    },
}
_sub_model_2 = copy.deepcopy(_sub_model_1)
_sub_model_2["descriptor"]["seed"] = 2
_sub_model_2["fitting_net"]["seed"] = 2

_type_map = ["O", "H"]


class TestLinearEnerWeights(unittest.TestCase):
    """Compare composed energies and derivatives with independent predictions."""

    def setUp(self) -> None:
        self.device = env.DEVICE
        generator = torch.Generator(device=self.device).manual_seed(20)
        cell = torch.rand(
            [3, 3], dtype=torch.float64, device=self.device, generator=generator
        )
        cell = (cell + cell.T) + 5.0 * torch.eye(
            3, dtype=torch.float64, device=self.device
        )
        self.cell = cell.unsqueeze(0)
        natoms = 6
        coord = torch.rand(
            [natoms, 3],
            dtype=torch.float64,
            device=self.device,
            generator=generator,
        )
        coord = torch.matmul(coord, cell)
        self.coord = coord.unsqueeze(0)
        self.atype = torch.tensor(
            [[0, 0, 0, 1, 1, 1]], dtype=torch.int64, device=self.device
        )
        self.box = self.cell.reshape(1, 9)

    def test_weighted_predictions(self) -> None:
        children = [
            {**_sub_model_1, "pair_exclude_types": [[0, 1]], "atom_exclude_types": [1]},
            _sub_model_2,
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
                self.coord.clone().requires_grad_(),
                self.atype,
                box=self.box,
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
        child = get_model({**_sub_model_1, "type_map": [*_type_map, "B"]}).eval()
        model = (
            LinearEnergyModel(
                models=[child.atomic_model], type_map=_type_map, weights="sum"
            )
            .to(self.device)
            .eval()
        )
        expected = child(self.coord, self.atype, box=self.box)
        actual = model(self.coord, self.atype, box=self.box)
        for key in ("energy", "atom_energy", "force", "virial"):
            torch.testing.assert_close(
                actual[key], expected[key], rtol=1e-10, atol=1e-10
            )

    def test_ranked_child_neighborhoods(self) -> None:
        """Parent and child exclusions act on opposite sides of prefix selection."""
        types = ["O", "H", "B"]
        short = get_model(
            {
                **_sub_model_1,
                "descriptor": {**_sub_model_1["descriptor"], "sel": 2},
                "type_map": ["B", "O", "H"],
                "pair_exclude_types": [[0, 1]],
            }
        ).to(self.device)
        short.atomic_model.descriptor.disable_graph_lower()
        wide = get_model(
            {
                **_sub_model_2,
                "descriptor": {**_sub_model_2["descriptor"], "sel": 4},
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
        coord = self.coord.new_zeros((1, 6, 3), dtype=env.GLOBAL_PT_FLOAT_PRECISION)
        coord[0, :, 0] = coord.new_tensor([0.0, 0.625, 0.875, 1.0, 1.125, 1.25])
        atype = self.atype.new_tensor([[0, 1, 2, 0, 0, 2]])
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
                **_sub_model_1,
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
                **_sub_model_2,
                "type_map": _type_map[::-1],
                "descriptor": {**_sub_model_2["descriptor"], "sel": 1},
            }
        ).eval()
        model = LinearEnergyModel(
            models=[molecule.atomic_model, local.atomic_model], type_map=_type_map
        )
        model.to(self.device).eval()
        self.assertTrue(model.atomic_model.requires_complete_frames())
        self.assertEqual(model.atomic_model.min_frame_size(), 2)
        self.assertTrue(model.atomic_model.uses_neighbor_slots)
        self.assertEqual(
            model.atomic_model.ranked_edge_precision(),
            local.atomic_model.ranked_edge_precision(),
        )

        coord = self.coord.new_zeros((1, 4, 3), dtype=env.GLOBAL_PT_FLOAT_PRECISION)
        coord[0, :, 0] = coord.new_tensor([0.0, 0.75, 2.25, 3.25])
        types = self.atype.new_tensor([[0, 1, 0, 1]])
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
            child = {**_sub_model_1, "fitting_net": fitting}
            with (
                self.subTest(fitting=fitting),
                self.assertRaisesRegex(ValueError, "energy fitting"),
            ):
                get_model(
                    {"type": "linear_ener", "type_map": _type_map, "models": [child]}
                )

    @patch("deepmd.execution.neighbor.statistics.UpdateSel.get_nbor_stat")
    def test_updated_sel_written_back(self, stats) -> None:
        """Keep the minimum across nested descriptors without modifying the input."""
        stats.side_effect = [(0.7, [10]), (0.4, [20, 8])]
        config = {
            "type_map": ["O", "H"],
            "models": [
                {
                    "descriptor": {
                        "type": "hybrid",
                        "list": [
                            {"type": "se_atten", "sel": "auto", "rcut": 4.0},
                            {"type": "se_e2_r", "sel": "auto", "rcut": 5.0},
                        ],
                    },
                },
                {
                    "type_map": ["H", "B", "O"],
                    "descriptor": {
                        "type": "hybrid",
                        "list": [
                            {"type": "se_atten", "sel": [4, 0, 8], "rcut": 4.0},
                            {"type": "se_e2_a", "sel": "auto", "rcut": 5.0},
                        ],
                    },
                },
                {
                    "type": "dpa4",
                    "descriptor": {"sel": "auto", "rcut": [6.0, 4.0]},
                },
                {"descriptor": {"type": "dpa4c", "rcut": 4.0}},
            ],
        }
        before = copy.deepcopy(config)
        selector = UpdateSel(Mock(), config["type_map"])
        result = LinearEnergyModel.update_sel(config, selector)
        hybrid, reordered, dpa4, dpa4c = [m["descriptor"] for m in result["models"]]
        self.assertEqual([d["sel"] for d in hybrid["list"]], [12, [24, 8]])
        self.assertEqual(reordered["list"][1]["sel"], [8, 0, 24])
        self.assertEqual(dpa4["sel"], "auto")
        self.assertNotIn("sel", dpa4c)
        self.assertEqual(selector.min_nbor_dist, 0.4)
        self.assertEqual([call.args[2] for call in stats.call_args_list], [4.0, 5.0])
        self.assertEqual(config, before)

        # A restart uses the checkpoint's slots even when the input asks
        # for automatic selection. Equal totals do not imply equal assignments.
        restart = UpdateSel(type_map=config["type_map"], recorded=result)
        self.assertEqual(LinearEnergyModel.update_sel(config, restart), result)
        changed = copy.deepcopy(config)
        changed["models"][1]["descriptor"]["list"][1]["sel"] = [24, 0, 8]
        with self.assertRaisesRegex(ValueError, "checkpoint requires sel"):
            LinearEnergyModel.update_sel(changed, restart)


if __name__ == "__main__":
    unittest.main()
