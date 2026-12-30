# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
    ClassVar,
)

import numpy as np

from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.model.ener_model import EnergyModel as EnergyModelDP
from deepmd.dpmodel.model.model import get_model as get_model_dp
from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
)
from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.utils.argcheck import (
    model_args,
)

from ...common.dpmodel.graph_cases import (
    FixedNeighbors,
)
from ..common import (
    INSTALLED_PT_EXPT,
    parameterized_cases,
)
from .common import (
    MODEL_STAT_CURATED_CASES,
    ModelTest,
    StandardModelAPITest,
    StandardModelStatTest,
    _water_inputs,
)

if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.common import (
        to_torch_array,
    )
    from deepmd.pt_expt.model import EnergyModel as EnergyModelPTExpt
else:
    EnergyModelPTExpt = None


MODEL_EXCLUSION_CURATED_CASES = (
    ([], []),
    ([], [1]),
    ([[0, 1]], []),
    ([[0, 1]], [1]),
)

ENER_CHG_SPIN_EBD_FPARAM_CURATED_CASES = (
    ("no_chg_spin",),
    ("explicit_chg_spin",),
    ("default_chg_spin",),
)


class EnergyCase(ModelTest):
    @property
    def data(self) -> dict:
        pair_exclude_types, atom_exclude_types = self.param
        return {
            "type_map": ["O", "H"],
            "pair_exclude_types": pair_exclude_types,
            "atom_exclude_types": atom_exclude_types,
            "descriptor": {
                "type": "se_e2_a",
                "sel": [20, 20],
                "rcut_smth": 0.50,
                "rcut": 6.00,
                "neuron": [
                    3,
                    6,
                ],
                "resnet_dt": False,
                "axis_neuron": 2,
                "precision": "float64",
                "type_one_side": True,
                "seed": 1,
            },
            "fitting_net": {
                "neuron": [
                    5,
                    5,
                ],
                "resnet_dt": True,
                "precision": "float64",
                "seed": 1,
            },
        }

    dp_class = EnergyModelDP
    pt_expt_class = EnergyModelPTExpt
    args = model_args()


@parameterized_cases(*MODEL_EXCLUSION_CURATED_CASES)
class TestEner(EnergyCase, unittest.TestCase):
    """Check exclusions on complete frames."""


@parameterized_cases(*MODEL_EXCLUSION_CURATED_CASES)
class TestEnerExternalNeighbors(EnergyCase, unittest.TestCase):
    """Check exclusions on an explicitly extended neighborhood."""

    def setUp(self) -> None:
        super().setUp()
        descriptor = self.data["descriptor"]
        pairs = [tuple(pair) for pair in self.data["pair_exclude_types"]]
        coord, atype, mapping, nlist = extend_input_and_build_neighbor_list(
            self.coords,
            self.atype,
            descriptor["rcut"],
            descriptor["sel"],
            box=self.box,
            pair_excl=PairExcludeMask(len(self.data["type_map"]), pairs)
            if pairs
            else None,
        )
        self.neighbors = FixedNeighbors(coord, atype, nlist, mapping)

    def eval_dp(self, model: Any) -> dict:
        return model(self.coords, self.atype, self.box, neighbor_list=self.neighbors)

    def eval_pt_expt(self, model: Any) -> dict:
        from deepmd.pt_expt.execution.graph import (
            GraphInputs,
        )

        # Keep each periodic image on its own row until derivatives are taken.
        # Only local centers contribute to the differentiated frame energy.
        nloc = self.atype.shape[1]
        nall = self.neighbors.types.shape[1]
        images = FixedNeighbors(
            self.neighbors.positions,
            self.neighbors.types,
            np.pad(
                self.neighbors.slots,
                ((0, 0), (0, nall - nloc), (0, 0)),
                constant_values=-1,
            ),
            np.arange(nall)[None],
        )
        graph, types = images.graph(model.atomic_model, to_torch_array)
        inputs = GraphInputs.from_graph(graph, types, n_local=types.new_tensor([nloc]))
        result = inputs.evaluate(model, {}, do_atomic_virial=True)
        output = {name: to_numpy_array(value) for name, value in result.items()}
        output["atom_energy"] = output["atom_energy"][None, :nloc]
        return output


class _EnerHead:
    pt_expt_class = EnergyModelPTExpt
    output_name = "energy"
    output_size = 1
    output_keys = ("energy", "atom_energy")
    fitting: ClassVar[dict] = {}


@unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
class TestEnerModelAPIs(_EnerHead, StandardModelAPITest, unittest.TestCase):
    has_grad = True
    descriptor: ClassVar[dict] = {
        "rcut_smth": 0.5,
        "neuron": [3, 6],
        "axis_neuron": 2,
    }
    fitting: ClassVar[dict] = {"neuron": [5, 5]}

    def test_change_type_map_new_type(self) -> None:
        """Types without donor statistics receive zero bias and unit scale."""
        large_tm = ["H", "X1", "X2", "O", "B"]
        dp_model = self._type_map_model(["O", "H"], seed=1)

        # Set non-zero out_bias so the remap is non-trivial
        dp_bias_orig = to_numpy_array(dp_model.get_out_bias()).copy()
        new_bias = dp_bias_orig.copy()
        new_bias[:, 0, :] = 1.5  # type 0 ("O")
        new_bias[:, 1, :] = -3.7  # type 1 ("H")
        dp_model.set_out_bias(new_bias)

        # Snapshot out_std before change_type_map for remap verification
        dp_std_before = to_numpy_array(dp_model.atomic_model.out_std).copy()

        pt_expt_model = EnergyModelPTExpt.deserialize(dp_model.serialize())

        # Extend type map with new types (no model_with_new_type_stat)
        dp_model.change_type_map(large_tm)
        pt_expt_model.change_type_map(large_tm)

        # All should have the new type_map
        self.assertEqual(dp_model.get_type_map(), large_tm)
        self.assertEqual(pt_expt_model.get_type_map(), large_tm)

        dp_bias_new = to_numpy_array(dp_model.get_out_bias())
        pt_expt_bias_new = to_numpy_array(pt_expt_model.get_out_bias())

        np.testing.assert_allclose(
            dp_bias_new,
            pt_expt_bias_new,
            rtol=1e-10,
            atol=1e-10,
            err_msg="dp vs pt_expt out_bias mismatch after change_type_map with new types",
        )

        # Verify remap correctness:
        # large_tm = ["H", "X1", "X2", "O", "B"]
        # old "O" (index 0) -> new index 3
        # old "H" (index 1) -> new index 0
        # new types X1(1), X2(2), B(4) -> bias should be 0
        np.testing.assert_allclose(
            dp_bias_new[:, 3, :],
            new_bias[:, 0, :],  # O
            rtol=1e-10,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            dp_bias_new[:, 0, :],
            new_bias[:, 1, :],  # H
            rtol=1e-10,
            atol=1e-10,
        )
        for idx in [1, 2, 4]:  # X1, X2, B
            np.testing.assert_allclose(
                dp_bias_new[:, idx, :],
                0.0,
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"new type at index {idx} should have zero bias",
            )

        # Out_std for new types should be 1.0 (default)
        dp_std_new = to_numpy_array(dp_model.atomic_model.out_std)
        pt_expt_std_new = to_numpy_array(pt_expt_model.atomic_model.out_std)

        np.testing.assert_allclose(
            dp_std_new,
            pt_expt_std_new,
            rtol=1e-10,
            atol=1e-10,
            err_msg="dp vs pt_expt out_std mismatch after change_type_map with new types",
        )
        # Verify old types' std was remapped correctly
        # old "O" (index 0) -> new index 3, old "H" (index 1) -> new index 0
        np.testing.assert_allclose(
            dp_std_new[:, 3, :],
            dp_std_before[:, 0, :],  # O
            rtol=1e-10,
            atol=1e-10,
            err_msg="out_std for O should be remapped from old index 0",
        )
        np.testing.assert_allclose(
            dp_std_new[:, 0, :],
            dp_std_before[:, 1, :],  # H
            rtol=1e-10,
            atol=1e-10,
            err_msg="out_std for H should be remapped from old index 1",
        )
        for idx in [1, 2, 4]:  # X1, X2, B
            np.testing.assert_allclose(
                dp_std_new[:, idx, :],
                1.0,
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"new type at index {idx} should have unit std",
            )


@parameterized_cases(*MODEL_STAT_CURATED_CASES)
@unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
class TestEnerComputeOrLoadStat(_EnerHead, StandardModelStatTest, unittest.TestCase):
    """Check DPA3 statistics with the ener fitting network."""


@parameterized_cases(*ENER_CHG_SPIN_EBD_FPARAM_CURATED_CASES)
@unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
class TestEnerChgSpinEbdFparam(unittest.TestCase):
    """Check DPA3 predictions with absent, explicit and default charge and spin."""

    def setUp(self) -> None:
        (self.cs_mode,) = self.param

        add_chg_spin_ebd = self.cs_mode != "no_chg_spin"
        fitting_cfg: dict[str, Any] = {
            "neuron": [10, 10],
            "precision": "float64",
            "seed": 1,
        }
        descriptor_cfg: dict[str, Any] = {
            "type": "dpa3",
            "repflow": {
                "n_dim": 20,
                "e_dim": 10,
                "a_dim": 8,
                "nlayers": 3,
                "e_rcut": 6.0,
                "e_rcut_smth": 5.0,
                "e_sel": 10,
                "a_rcut": 4.0,
                "a_rcut_smth": 3.5,
                "a_sel": 8,
                "axis_neuron": 4,
                "update_angle": True,
                "update_style": "res_residual",
                "update_residual": 0.1,
                "update_residual_init": "const",
            },
            "precision": "float64",
            "seed": 1,
            "add_chg_spin_ebd": add_chg_spin_ebd,
        }
        if self.cs_mode == "default_chg_spin":
            descriptor_cfg["default_chg_spin"] = [5.0, 1.0]

        data = model_args().normalize_value(
            {
                "type_map": ["O", "H"],
                "descriptor": descriptor_cfg,
                "fitting_net": fitting_cfg,
            },
            trim_pattern="_*",
        )

        self.dp_model = get_model_dp(data)
        serialized = self.dp_model.serialize()
        self.pt_expt_model = EnergyModelPTExpt.deserialize(serialized)

        self.coords, self.atype, self.box = _water_inputs()
        if self.cs_mode == "explicit_chg_spin":
            self.charge_spin_np = np.array([[5, 1]], dtype=GLOBAL_NP_FLOAT_PRECISION)
        else:
            self.charge_spin_np = None

    def test_forward_consistency(self) -> None:
        dp_ret = self.dp_model(
            self.coords, self.atype, box=self.box, charge_spin=self.charge_spin_np
        )
        coord_t = to_torch_array(self.coords)
        coord_t.requires_grad_(True)
        pe_ret = {
            k: v.detach().cpu().numpy()
            for k, v in self.pt_expt_model(
                coord_t,
                to_torch_array(self.atype),
                box=to_torch_array(self.box),
                charge_spin=to_torch_array(self.charge_spin_np),
                do_atomic_virial=True,
            ).items()
        }
        for key in ("energy", "atom_energy"):
            np.testing.assert_allclose(
                dp_ret[key],
                pe_ret[key],
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"dp vs pt_expt mismatch in {key} (mode={self.cs_mode})",
            )
