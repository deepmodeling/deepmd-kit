# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from collections.abc import (
    Callable,
)
from typing import (
    Any,
    ClassVar,
)

import numpy as np

from deepmd.config.arguments.model import (
    model_args,
)
from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.model.ener_model import EnergyModel as EnergyModelDP
from deepmd.dpmodel.neighbor.exclusions import (
    PairExclusions,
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
    dpa3_descriptor_config,
    standard_model_config,
)
from ..support.parameterized import (
    parameterized_cases,
)
from ..support.serialization import (
    INSTALLED_TORCH,
)

if INSTALLED_TORCH:
    from deepmd.execution.bindings.models import EnergyModel as EnergyModelTorch
    from deepmd.execution.runtime.tensor import (
        to_torch_tensor,
    )
else:
    EnergyModelTorch = None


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
            pair_excl=PairExclusions(len(self.data["type_map"]), pairs)
            if pairs
            else None,
        )
        self.neighbors = FixedNeighbors(coord, atype, nlist, mapping)

    def eval_dp(self, model: Any) -> dict:
        return model(self.coords, self.atype, self.box, neighbor_list=self.neighbors)

    def eval_torch(self, model: Any) -> dict:
        from deepmd.execution.programs.graph import (
            GraphInputs,
        )

        # Each image has its own row, but only local centers contribute energy.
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
        result = inputs.evaluate(model, {}, request=frozenset(self.output_keys))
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


@parameterized_cases((True,), (False,))
class TestEnerChargeSpin(ModelTest, unittest.TestCase):
    """Compare both readers on the same weights and electronic conditions."""

    dp_class = EnergyModelDP
    torch_class = EnergyModelTorch
    args = model_args()

    def setUp(self) -> None:
        super().setUp()
        (self.conditioned,) = self.param
        descriptor = dpa3_descriptor_config()
        descriptor["add_chg_spin_ebd"] = self.conditioned
        if self.conditioned:
            descriptor["default_chg_spin"] = [5.0, 1.0]
        self.data = {
            "type_map": ["O", "H"],
            "descriptor": descriptor,
            "fitting_net": {"neuron": [10, 10], "precision": "float64", "seed": 1},
        }

    def eval_dp(self, model: Any) -> dict:
        return self._predictions(model, np.asarray)

    def eval_torch(self, model: Any) -> dict:
        return self._predictions(
            model, to_torch_tensor, request=frozenset(self.output_keys)
        )

    def _predictions(self, model: Any, convert: Callable, **options: Any) -> dict:
        inputs = tuple(convert(x) for x in (self.coords, self.atype, self.box))

        def evaluate(condition: list[float] | None = None) -> dict:
            fields = {}
            if condition is not None:
                fields["charge_spin"] = convert(
                    np.array([condition], dtype=GLOBAL_NP_FLOAT_PRECISION)
                )
            result = model(*inputs, **fields, **options)
            return {key: to_numpy_array(result[key]) for key in self.output_keys}

        default = evaluate()
        if not self.conditioned:
            return default
        self._compare(default, evaluate([5.0, 1.0]))
        changed = evaluate([1.0, 2.0])
        assert not np.allclose(
            default["energy"], changed["energy"], rtol=1e-10, atol=1e-10
        )
        return {key: (default[key], changed[key]) for key in self.output_keys}
