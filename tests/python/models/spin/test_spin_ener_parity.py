# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import unittest
from typing import (
    Any,
)

import numpy as np

from deepmd.config.arguments.model import (
    model_args,
)
from deepmd.config.factory import get_model as get_model_dp
from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.model.spin_graph import (
    build_spin_graph,
)
from deepmd.dpmodel.model.spin_model import SpinModel as SpinModelDP
from deepmd.dpmodel.neighbor.nlist import (
    extend_coord_with_ghosts,
)
from deepmd.dpmodel.neighbor.region import (
    normalize_coord,
)
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)

from ....cases.data.water import (
    water_inputs,
)
from ....cases.models.virtual_spin import (
    SPIN_DATA,
)
from ...support.model_parity import (
    ModelAPITest,
    ModelStatTest,
    ModelTest,
    _torch_sample,
)
from ...support.serialization import (
    INSTALLED_TORCH,
)

if INSTALLED_TORCH:
    from deepmd.execution.bindings.models import SpinModel as SpinModelTorch
    from deepmd.execution.runtime.tensor import (
        to_torch_tensor,
    )
else:
    SpinModelTorch = None


def _conditioned_config() -> dict:
    config = copy.deepcopy(SPIN_DATA)
    config["fitting_net"].update(numb_fparam=2, numb_aparam=3)
    return config


def _conditions(
    config: dict, atype: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    head = config["fitting_net"]
    frame = rng.normal(size=(len(atype), head["numb_fparam"]))
    atom = rng.normal(size=(*atype.shape, head["numb_aparam"]))
    return frame.astype(GLOBAL_NP_FLOAT_PRECISION), atom.astype(
        GLOBAL_NP_FLOAT_PRECISION
    )


def _spin_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    coords, _, box = water_inputs()
    atype = np.array([[0, 0, 1, 0, 1, 1]], dtype=np.int32)
    spin = np.array(
        [
            [0.50, 0.30, 0.20],
            [0.40, 0.25, 0.15],
            [0.10, 0.05, 0.08],
            [0.12, 0.07, 0.09],
            [0.45, 0.35, 0.28],
            [0.11, 0.06, 0.03],
        ],
        dtype=GLOBAL_NP_FLOAT_PRECISION,
    )
    return coords, atype, box, spin[None]


class _SpinEner(ModelTest):
    @property
    def data(self) -> dict:
        return _conditioned_config()

    dp_class = SpinModelDP
    torch_class = SpinModelTorch
    args = model_args()

    def setUp(self) -> None:
        self.ntypes = 3
        self.coords, self.atype, self.box, self.spin = _spin_inputs()
        self.fparam, self.aparam = _conditions(
            self.data, self.atype, np.random.default_rng(42)
        )

    def eval_dp(self, dp_obj: Any) -> Any:
        return dp_obj(
            self.coords,
            self.atype,
            self.spin,
            box=self.box,
            fparam=self.fparam,
            aparam=self.aparam.reshape(len(self.atype), -1),
        )

    def eval_torch(self, torch_obj: Any) -> Any:
        inputs = {
            "coord": self.coords,
            "atype": self.atype,
            "spin": self.spin,
            "box": self.box,
            "fparam": self.fparam,
            "aparam": self.aparam,
        }
        output = torch_obj(**_torch_sample(inputs))
        return {key: to_numpy_array(output[key]) for key in self.output_keys}

    output_keys = ("energy", "atom_energy", "mask_mag")


class TestSpinEner(_SpinEner, unittest.TestCase):
    """Compare predictions of the restored model on a periodic frame."""


class TestSpinEnerLower(_SpinEner, unittest.TestCase):
    """Compare physical outputs after expanding external candidates into sites."""

    def setUp(self) -> None:
        super().setUp()
        self.coords[0, 1] = self.coords[0, 0] - [4.10, 0.0, 0.0]
        self.spin[0, 1] = [1.0, 0.0, 0.0]
        centers = normalize_coord(self.coords, self.box.reshape(-1, 3, 3))
        # A physical pair outside the cutoff may contribute a displaced site.
        config = self.data
        scale = np.abs(config["spin"]["virtual_scale"]).max()
        radius = (
            config["descriptor"]["rcut"]
            + 2 * scale * np.linalg.norm(self.spin, axis=-1).max()
        )
        coord, types, owner = extend_coord_with_ghosts(
            centers, self.atype, self.box, radius
        )
        self.images = coord.reshape(-1, 3)
        self.types = types[0]
        self.owner = owner[0]
        distance = np.linalg.norm(self.images - centers[0, :, None], axis=-1)
        dst, src = np.nonzero(distance <= radius)
        self.edges = np.stack((src, dst))
        self.edge_mask = np.ones(len(src), dtype=bool)
        self.moments = self.spin[0, self.owner]
        self.atom_params = self.aparam[0, self.owner]

    def eval_dp(self, model: SpinModelDP) -> dict:
        graph, types = build_spin_graph(
            model,
            self.images,
            self.types,
            self.moments,
            np.array([len(self.types)]),
            np.array([self.atype.shape[1]]),
            self.edges,
            self.edge_mask,
        )
        # Atom 1 is outside the 4 Å cutoff, but its virtual site moves
        # 0.314 Å toward atom 0 and contributes to its environment.
        src, dst = graph.edge_index
        pair = (dst == 0) & (src == self.atype.shape[1] + 1) & graph.edge_mask
        np.testing.assert_allclose(graph.edge_vec[pair], [[-3.786, 0, 0]], atol=1e-6)
        raw = model.call_lower_graph(
            types,
            graph.n_node,
            graph.edge_index,
            graph.edge_vec,
            graph.edge_mask,
            n_local=graph.n_local,
            selection=graph.selection,
            spin=self.moments,
            fparam=self.fparam,
            aparam=self.atom_params,
        )
        output = model._translate_eager_call(raw, self.types)
        direct = super().eval_dp(model)
        np.testing.assert_allclose(
            output["atom_energy"][: self.atype.shape[1]],
            direct["atom_energy"][0],
            rtol=self.rtol,
            atol=self.atol,
        )
        return output

    def eval_torch(self, model: Any) -> dict:
        from deepmd.execution.geometry.spin import build_spin_graph as build_torch_graph
        from deepmd.execution.programs.graph import (
            GraphInputs,
        )

        atype = to_torch_tensor(self.types)
        nloc = self.atype.shape[1]
        spin = to_torch_tensor(self.moments)
        batch = build_torch_graph(
            model,
            to_torch_tensor(self.images),
            atype,
            spin,
            atype.new_tensor([atype.numel()]),
            atype.new_tensor([nloc]),
            to_torch_tensor(self.edges),
            to_torch_tensor(self.edge_mask),
        )
        inputs = GraphInputs.from_graph(
            batch.graph,
            batch.atype,
            n_local=batch.graph.n_local,
            spin=spin,
            fparam=to_torch_tensor(self.fparam),
            aparam=to_torch_tensor(self.atom_params),
        )
        output = inputs.evaluate(model, {})
        return {name: to_numpy_array(value) for name, value in output.items()}


@unittest.skipUnless(INSTALLED_TORCH, "PyTorch is not installed")
class TestSpinEnerComputeOrLoadStat(ModelStatTest, unittest.TestCase):
    """Check saved statistics for spin models with frame and atom parameters."""

    def setUp(self) -> None:
        data = model_args().normalize_value(
            _conditioned_config(),
            trim_pattern="_*",
        )

        self._build_models(data, SpinModelTorch)

        self.coords, self.atype, self.box, self.spin = _spin_inputs()

        natoms = self.atype.shape[1]
        nframes = 3
        rng = np.random.default_rng(42)
        coords_stat = rng.normal(size=(nframes, natoms, 3)).astype(
            GLOBAL_NP_FLOAT_PRECISION
        )
        atype_stat = np.repeat(self.atype, nframes, axis=0)
        box_stat = np.tile(
            np.eye(3, dtype=GLOBAL_NP_FLOAT_PRECISION).reshape(1, 3, 3) * 13.0,
            (nframes, 1, 1),
        )
        # natoms: [total, real, type0_count, type1_count, type2_count]
        natoms_stat = np.array([[natoms, natoms, 3, 3, 0]] * nframes, dtype=np.int32)
        energy_stat = rng.normal(size=(nframes, 1)).astype(GLOBAL_NP_FLOAT_PRECISION)
        spin_stat = rng.normal(size=(nframes, natoms, 3)).astype(
            GLOBAL_NP_FLOAT_PRECISION
        )
        fparam_stat, aparam_stat = _conditions(data, atype_stat, rng)
        np_sample = {
            "coord": coords_stat,
            "atype": atype_stat,
            "atype_ext": atype_stat,
            "box": box_stat,
            "natoms": natoms_stat,
            "energy": energy_stat,
            "find_energy": np.float32(1.0),
            "spin": spin_stat,
            "fparam": fparam_stat,
            "find_fparam": np.float32(1.0),
            "aparam": aparam_stat,
            "find_aparam": np.float32(1.0),
        }
        self.np_sample = np_sample
        self.pt_sample = _torch_sample(np_sample)

        self.fparam, self.aparam = _conditions(data, self.atype, rng)

    def test_compute_stat(self) -> None:
        inputs = {
            "coord": self.coords,
            "atype": self.atype,
            "spin": self.spin,
            "box": self.box,
            "fparam": self.fparam,
            "aparam": self.aparam,
        }
        self._check_statistics(self.np_sample, self.pt_sample, inputs)


@unittest.skipUnless(INSTALLED_TORCH, "PyTorch is not installed")
class TestSpinEnerModelAPIs(ModelAPITest, unittest.TestCase):
    """Check metadata for a magnetic model restored from NumPy weights."""

    def setUp(self) -> None:
        data = model_args().normalize_value(
            _conditioned_config(),
            trim_pattern="_*",
        )
        self.dp_model = get_model_dp(data)
        serialized = self.dp_model.serialize()
        self.torch_model = SpinModelTorch.deserialize(serialized)

    output_keys = ("energy", "atom_energy", "mask_mag")
