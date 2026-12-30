# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical labels and virtual-site inputs during spin-model fine-tuning."""

import copy
import unittest

import numpy as np

from deepmd.dpmodel.descriptor import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting import (
    InvarFitting,
)
from deepmd.dpmodel.model.spin_model import (
    SpinModel,
)
from deepmd.dpmodel.spin import (
    Spin,
)

from ...seed import (
    GLOBAL_SEED,
)


def _make_spin_model(
    type_map: list[str],
    use_spin: list[bool],
    virtual_scale: list[float],
    sel: list[int],
    rcut: float = 4.0,
    rcut_smth: float = 0.5,
    numb_fparam: int = 0,
    default_fparam: list[float] | None = None,
) -> SpinModel:
    """Create a dpmodel SpinModel for testing."""
    # The backbone model sees both real and virtual types
    ntypes_real = len(type_map)
    type_map_backbone = type_map + [t + "_spin" for t in type_map]
    # sel needs to be doubled for virtual types
    sel_backbone = sel + sel

    descriptor = DescrptSeA(
        rcut=rcut,
        rcut_smth=rcut_smth,
        sel=sel_backbone,
        seed=GLOBAL_SEED,
    )
    fitting = InvarFitting(
        "energy",
        ntypes_real * 2,  # backbone sees real + virtual types
        descriptor.get_dim_out(),
        1,
        mixed_types=descriptor.mixed_types(),
        seed=GLOBAL_SEED,
        numb_fparam=numb_fparam,
        default_fparam=default_fparam,
    )

    from deepmd.dpmodel.atomic_model.dp_atomic_model import (
        DPAtomicModel,
    )
    from deepmd.dpmodel.common import (
        NativeOP,
    )
    from deepmd.dpmodel.model.base_model import (
        BaseModel,
    )
    from deepmd.dpmodel.model.make_model import (
        make_model,
    )

    CM = make_model(DPAtomicModel, T_Bases=(NativeOP, BaseModel))
    spin = Spin(use_spin=use_spin, virtual_scale=virtual_scale)
    backbone = CM(
        descriptor,
        fitting,
        type_map=type_map_backbone,
        pair_exclude_types=spin.get_pair_exclude_types(),
        atom_exclude_types=spin.get_atom_exclude_types(),
    )
    return SpinModel(backbone_model=backbone, spin=spin)


def _make_sample_data(
    nframes: int,
    nloc: int,
    ntypes: int,
    rng: np.random.RandomState,
) -> list[dict]:
    """Create fake sample data for testing."""
    atype = rng.randint(0, ntypes, size=(nframes, nloc)).astype(np.int64)
    coord = rng.randn(nframes, nloc, 3).astype(np.float64)
    spin = 0.5 * rng.randn(nframes, nloc, 3).astype(np.float64)
    energy = rng.randn(nframes, 1).astype(np.float64)
    natoms_count = np.zeros((nframes, 2 + ntypes), dtype=np.int32)
    natoms_count[:, 0] = nloc
    natoms_count[:, 1] = nloc
    for i in range(nframes):
        for t in range(ntypes):
            natoms_count[i, 2 + t] = np.sum(atype[i] == t)
    return [
        {
            "coord": coord,
            "atype": atype,
            "spin": spin,
            "energy": energy,
            "natoms": natoms_count,
            "find_energy": np.float32(1.0),
            "find_fparam": np.float32(0.0),
        }
    ]


class TestSpinModelChangeOutBias(unittest.TestCase):
    """Test change_out_bias for dpmodel SpinModel."""

    def setUp(self) -> None:
        self.type_map = ["Ni", "O"]
        self.model = _make_spin_model(
            type_map=self.type_map,
            use_spin=[True, False],
            virtual_scale=[0.3140],
            sel=[10, 10],
        )
        self.rng = np.random.RandomState(GLOBAL_SEED)

    def test_coord_values(self) -> None:
        """Site partners inherit the type and displacement of their owners."""
        sample = _make_sample_data(1, 4, 2, self.rng)[0]
        coord, atype, spin = sample["coord"], sample["atype"], sample["spin"]
        sites, types = self.model.process_spin_input(coord, atype, spin)
        np.testing.assert_array_equal(types, np.concatenate((atype, atype + 2), axis=1))
        np.testing.assert_array_equal(sites[:, :4], coord)
        expected = coord + spin * np.where(atype == 0, 0.314, 0.0)[..., None]
        np.testing.assert_allclose(sites[:, 4:], expected, atol=1e-12)

    def test_change_out_bias(self) -> None:
        """Initial statistics and recalibration count only physical atoms."""
        sampled = _make_sample_data(2, 6, 2, self.rng)
        original = copy.deepcopy(sampled[0])
        expected = np.linalg.lstsq(
            original["natoms"][:, 2:], original["energy"], rcond=None
        )[0]
        for source in (sampled, lambda: sampled):
            self.model.change_out_bias(source, bias_adjust_mode="set-by-statistic")
            bias = self.model.get_out_bias()[0]
            np.testing.assert_allclose(bias[:2], expected)
            np.testing.assert_array_equal(bias[2:], 0.0)
        self.model.compute_or_load_stat(lambda: sampled)
        np.testing.assert_allclose(self.model.get_out_bias()[0], bias)
        self.assertEqual(set(sampled[0]), set(original))
        for name, value in original.items():
            np.testing.assert_array_equal(sampled[0][name], value)


class TestSpinModelChangeTypeMap(unittest.TestCase):
    """Test change_type_map for dpmodel SpinModel."""

    def setUp(self) -> None:
        self.type_map = ["Ni", "O"]
        self.model = _make_spin_model(
            type_map=self.type_map,
            use_spin=[True, False],
            virtual_scale=[0.3140],
            sel=[10, 10],
        )

    def test_change_type_map(self) -> None:
        """The spin model propagates the descriptor's type-map restriction."""
        new_type_map = ["O", "Ni"]
        with self.assertRaises(NotImplementedError):
            self.model.change_type_map(new_type_map)


class TestSpinModelWithDefaultFparam(unittest.TestCase):
    """Spin-model calibration with default frame parameters."""

    def setUp(self) -> None:
        self.type_map = ["Ni", "O"]
        self.default_fparam = [0.5, 1.0]
        self.model = _make_spin_model(
            type_map=self.type_map,
            use_spin=[True, False],
            virtual_scale=[0.3140],
            sel=[10, 10],
            numb_fparam=2,
            default_fparam=self.default_fparam,
        )
        self.rng = np.random.RandomState(GLOBAL_SEED)

    def test_fparam_injected(self) -> None:
        """A missing frame condition predicts the configured default during fitting."""
        sampled = _make_sample_data(2, 6, 2, self.rng)
        row = sampled[0]
        row["energy"] = self.model(
            row["coord"],
            row["atype"],
            row["spin"],
            fparam=np.tile(self.default_fparam, (2, 1)),
        )["energy"]
        self.model.change_out_bias(lambda: sampled)
        np.testing.assert_allclose(self.model.get_out_bias(), 0.0, atol=1e-12)
        self.assertNotIn("fparam", row)


if __name__ == "__main__":
    unittest.main()
