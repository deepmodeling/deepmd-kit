# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
    ClassVar,
)

import numpy as np

from deepmd.config.arguments.model import (
    model_args,
)
from deepmd.config.factory import get_model as get_model_dp
from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.model.ener_model import EnergyModel as EnergyModelDP
from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
)
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)

from ...cases.data.graphs import (
    FixedNeighbors,
)
from ..support.model_parity import (
    ModelTest,
    StandardModelAPITest,
    StandardModelStatTest,
    _water_inputs,
    standard_model_config,
)
from ..support.serialization import (
    INSTALLED_TORCH,
    parameterized_cases,
)

if INSTALLED_TORCH:
    from deepmd.execution.bindings.models import EnergyModel as EnergyModelTorch
    from deepmd.execution.runtime.tensor import (
        to_torch_tensor,
    )
else:
    EnergyModelTorch = None


ENER_CHG_SPIN_EBD_FPARAM_CURATED_CASES = (
    ("no_chg_spin",),
    ("explicit_chg_spin",),
    ("default_chg_spin",),
)


class EnergyCase(ModelTest):
    @property
    def data(self) -> dict:
        pair_exclude_types, atom_exclude_types = self.param
        config = standard_model_config(
            {"neuron": [5, 5]},
            {"rcut_smth": 0.5, "neuron": [3, 6], "axis_neuron": 2},
        )
        config.update(
            pair_exclude_types=pair_exclude_types,
            atom_exclude_types=atom_exclude_types,
        )
        return config

    dp_class = EnergyModelDP
    torch_class = EnergyModelTorch
    args = model_args()


@parameterized_cases(([], [1]), ([[0, 1]], []))
class TestEner(EnergyCase, unittest.TestCase):
    """Check exclusions on complete frames."""


@parameterized_cases(([], []), ([[0, 1]], [1]))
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

    def eval_torch(self, model: Any) -> dict:
        from deepmd.execution.graph import (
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
        graph, types = images.graph(model.atomic_model, to_torch_tensor)
        inputs = GraphInputs.from_graph(graph, types, n_local=types.new_tensor([nloc]))
        result = inputs.evaluate(model, {}, do_atomic_virial=True)
        output = {name: to_numpy_array(value) for name, value in result.items()}
        output["atom_energy"] = output["atom_energy"][None, :nloc]
        return output


class _EnerHead:
    torch_class = EnergyModelTorch
    output_name = "energy"
    output_size = 1
    output_keys = ("energy", "atom_energy")
    fitting: ClassVar[dict] = {}


@unittest.skipUnless(INSTALLED_TORCH, "PyTorch is not installed")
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
        original = self._type_map_model(["O", "H"], seed=1)
        original.set_out_bias(np.array([[[1.5], [-3.7]]]))
        original.atomic_model.out_std[0, :, 0] = [2.0, 3.0]
        elements = ["H", "X1", "X2", "O", "B"]
        for model in (original, EnergyModelTorch.deserialize(original.serialize())):
            model.change_type_map(elements)
            self.assertEqual(model.get_type_map(), elements)
            np.testing.assert_allclose(
                to_numpy_array(model.get_out_bias())[0, :, 0],
                [-3.7, 0.0, 0.0, 1.5, 0.0],
                rtol=1e-10,
                atol=1e-10,
            )
            np.testing.assert_allclose(
                to_numpy_array(model.atomic_model.out_std)[0, :, 0],
                [3.0, 1.0, 1.0, 2.0, 1.0],
                rtol=1e-10,
                atol=1e-10,
            )


@parameterized_cases(([], [], True), ([[0, 1]], [1], False))
@unittest.skipUnless(INSTALLED_TORCH, "PyTorch is not installed")
class TestEnerComputeOrLoadStat(_EnerHead, StandardModelStatTest, unittest.TestCase):
    """Check DPA3 statistics with the ener fitting network."""


@parameterized_cases(*ENER_CHG_SPIN_EBD_FPARAM_CURATED_CASES)
@unittest.skipUnless(INSTALLED_TORCH, "PyTorch is not installed")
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
        self.torch_model = EnergyModelTorch.deserialize(serialized)

        self.coords, self.atype, self.box = _water_inputs()
        if self.cs_mode == "explicit_chg_spin":
            self.charge_spin_np = np.array([[5, 1]], dtype=GLOBAL_NP_FLOAT_PRECISION)
        else:
            self.charge_spin_np = None

    def test_forward_consistency(self) -> None:
        dp_ret = self.dp_model(
            self.coords, self.atype, box=self.box, charge_spin=self.charge_spin_np
        )
        coord_t = to_torch_tensor(self.coords)
        coord_t.requires_grad_(True)
        pe_ret = {
            k: v.detach().cpu().numpy()
            for k, v in self.torch_model(
                coord_t,
                to_torch_tensor(self.atype),
                box=to_torch_tensor(self.box),
                charge_spin=to_torch_tensor(self.charge_spin_np),
                do_atomic_virial=True,
            ).items()
        }
        for key in ("energy", "atom_energy"):
            np.testing.assert_allclose(
                dp_ret[key],
                pe_ret[key],
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"dp vs torch mismatch in {key} (mode={self.cs_mode})",
            )
