# SPDX-License-Identifier: LGPL-3.0-or-later
import tempfile
import unittest
from unittest.mock import (
    MagicMock,
    patch,
)

import numpy as np

from deepmd.data.paths import (
    DPPath,
)
from deepmd.dpmodel.atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    DPZBLLinearEnergyAtomicModel,
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.atomic_model.pairtab_atomic_model import (
    PairTabAtomicModel,
)
from deepmd.dpmodel.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.fitting.invar_fitting import (
    InvarFitting,
)
from deepmd.dpmodel.neighbor.graph import (
    build_neighbor_graph,
)

from ....cases.data.graphs import (
    FixedNeighbors,
)
from ....cases.data.neighbor_lists import (
    TestCaseSingleFrameWithNlist,
)


def _energy_model(
    type_map: list[str],
    pairs: tuple[tuple[int, int], ...] = (),
    *,
    descriptor_pairs: tuple[tuple[int, int], ...] = (),
    rcut: float = 3.0,
    seed: int = 1,
) -> DPAtomicModel:
    descriptor = DescrptDPA1(
        rcut,
        0.5,
        4,
        len(type_map),
        type_map=type_map,
        attn_layer=0,
        exclude_types=list(descriptor_pairs),
        seed=seed,
    )
    fitting = InvarFitting(
        "energy",
        len(type_map),
        descriptor.get_dim_out(),
        1,
        type_map=type_map,
        mixed_types=True,
        seed=seed + 1,
    )
    return DPAtomicModel(
        descriptor, fitting, type_map=type_map, pair_exclude_types=list(pairs)
    )


class TestWeightCalculation(unittest.TestCase):
    @patch("numpy.loadtxt")
    def test_pairwise(self, mock_loadtxt) -> None:
        file_path = "dummy_path"
        mock_loadtxt.return_value = np.array(
            [
                [0.05, 1.0, 2.0, 3.0],
                [0.1, 0.8, 1.6, 2.4],
                [0.15, 0.5, 1.0, 1.5],
                [0.2, 0.25, 0.4, 0.75],
                [0.25, 0.0, 0.0, 0.0],
            ]
        )
        extended_atype = np.array([[0, 0]])
        nlist = np.array([[[1], [-1]]])

        ds = DescrptDPA1(
            rcut_smth=0.3,
            rcut=0.4,
            sel=[3],
            ntypes=2,
        )
        ft = InvarFitting(
            "energy",
            2,
            ds.get_dim_out(),
            1,
            mixed_types=ds.mixed_types(),
        )

        type_map = ["foo", "bar"]
        zbl_model = PairTabAtomicModel(
            tab_file=file_path, rcut=0.3, sel=2, type_map=type_map
        )
        dp_model = DPAtomicModel(ds, ft, type_map=type_map)

        wgt_model = DPZBLLinearEnergyAtomicModel(
            dp_model,
            zbl_model,
            sw_rmin=0.1,
            sw_rmax=0.25,
            type_map=type_map,
        )
        wgt_res = []
        for dist in np.linspace(0.05, 0.3, 10):
            extended_coord = np.array(
                [
                    [
                        [0.0, 0.0, 0.0],
                        [0.0, dist, 0.0],
                    ],
                ]
            )

            wgt_model.forward_atomic(extended_coord, extended_atype, nlist)

            wgt_res.append(wgt_model.zbl_weight)
        results = np.stack(wgt_res).reshape(10, 2)
        excepted_res = np.array(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.9995, 0.0],
                [0.9236, 0.0],
                [0.6697, 0.0],
                [0.3303, 0.0],
                [0.0764, 0.0],
                [0.0005, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
        )
        np.testing.assert_allclose(results, excepted_res, rtol=0.0001, atol=0.0001)


class TestIntegration(unittest.TestCase, TestCaseSingleFrameWithNlist):
    def setUp(self) -> None:
        TestCaseSingleFrameWithNlist.setUp(self)

    @patch("numpy.loadtxt")
    def test_self_consistency(self, mock_loadtxt: MagicMock) -> None:
        file_path = "dummy_path"
        mock_loadtxt.return_value = np.array(
            [
                [0.005, 1.0, 2.0, 3.0],
                [0.01, 0.8, 1.6, 2.4],
                [0.015, 0.5, 1.0, 1.5],
                [0.02, 0.25, 0.4, 0.75],
            ]
        )
        ds = DescrptDPA1(
            self.rcut,
            self.rcut_smth,
            sum(self.sel),
            self.nt,
        )
        ft = InvarFitting(
            "energy",
            self.nt,
            ds.get_dim_out(),
            1,
            mixed_types=ds.mixed_types(),
        )
        type_map = ["foo", "bar"]
        dp_model = DPAtomicModel(ds, ft, type_map=type_map)
        zbl_model = PairTabAtomicModel(
            file_path, self.rcut, sum(self.sel), type_map=type_map
        )
        model = DPZBLLinearEnergyAtomicModel(
            dp_model,
            zbl_model,
            sw_rmin=0.1,
            sw_rmax=0.25,
            type_map=type_map,
        )
        restored = DPZBLLinearEnergyAtomicModel.deserialize(model.serialize())
        ret0 = model.forward_atomic(self.coord_ext, self.atype_ext, self.nlist)
        ret1 = restored.forward_atomic(self.coord_ext, self.atype_ext, self.nlist)
        np.testing.assert_allclose(
            ret0["energy"],
            ret1["energy"],
        )

    def test_linear_weights(self) -> None:
        from deepmd.dpmodel.model.dp_linear_model import (
            LinearEnergyModel,
        )

        type_map = ["foo", "bar"]
        inputs = self.coord_ext, self.atype_ext, self.nlist
        models = []
        for seed in (1, 2):
            ds = DescrptDPA1(
                self.rcut, self.rcut_smth, sum(self.sel), self.nt, seed=seed
            )
            ft = InvarFitting(
                "energy",
                self.nt,
                ds.get_dim_out(),
                1,
                mixed_types=ds.mixed_types(),
                seed=seed,
            )
            models.append(DPAtomicModel(ds, ft, type_map=type_map))
        first, second = [model.forward_atomic(*inputs)["energy"] for model in models]
        for weights, expected in (
            ("mean", (first + second) / 2),
            ("sum", first + second),
            ([0.3, 0.7], 0.3 * first + 0.7 * second),
        ):
            atomic = LinearEnergyAtomicModel(
                models=models, type_map=type_map, weights=weights
            )
            np.testing.assert_allclose(
                atomic.forward_atomic(*inputs)["energy"], expected
            )
            if weights == "sum":
                provider = FixedNeighbors(*inputs, self.mapping)
                lower = LinearEnergyModel(atomic_model_=atomic)(
                    self.coord_ext.reshape(self.nf, self.nall, 3)[:, : self.nloc],
                    self.atype_ext[:, : self.nloc],
                    neighbor_list=provider,
                )
                np.testing.assert_allclose(lower["atom_energy"], expected)
                np.testing.assert_allclose(lower["energy"], expected.sum(axis=1))

    def test_full_graph_child_cutoffs(self) -> None:
        """Each term must see the same edges as a search at its own cutoff."""
        type_map = ["O", "H"]
        short = _energy_model(type_map, rcut=1.2)
        long = _energy_model(type_map, rcut=3.5, seed=2)
        for model in (short, long):
            # A zero switching function alone cannot remove a normalized edge.
            model.descriptor.se_atten.mean[..., 0] = 0.3
        total = LinearEnergyAtomicModel([short, long], type_map=type_map, weights="sum")
        coord = np.array([[[0.0, 0, 0], [1.0, 0, 0], [2.5, 0, 0]]])
        atype = np.array([[0, 1, 0]])

        def energy(model: DPAtomicModel | LinearEnergyAtomicModel) -> np.ndarray:
            graph = build_neighbor_graph(coord, atype, None, model.get_rcut())
            return model.forward_common_atomic_graph(graph, atype.ravel())["energy"]

        np.testing.assert_allclose(
            energy(total), energy(short) + energy(long), rtol=1e-12, atol=1e-12
        )

    def test_child_statistics(self) -> None:
        """A shared cache distinguishes pair masks and type orders."""
        type_map = ["O", "H"]
        parent = LinearEnergyAtomicModel(
            [
                _energy_model(type_map, ((0, 1),)),
                _energy_model(type_map),
                _energy_model(type_map, descriptor_pairs=((0, 1),)),
                _energy_model(["H", "O"]),
            ],
            type_map=type_map,
            pair_exclude_types=[(1, 1)],
        )
        references = [
            _energy_model(type_map, ((0, 1), (1, 1))),
            _energy_model(type_map, ((1, 1),)),
            _energy_model(type_map, ((0, 1), (1, 1))),
            _energy_model(["H", "O"], ((0, 0),)),
        ]

        def sample() -> list[dict]:
            return [
                {
                    "coord": np.array([[[0.0, 0, 0], [1.2, 0, 0], [0.0, 1.4, 0]]]),
                    "atype": np.array([[0, 1, 1]]),
                }
            ]

        with tempfile.TemporaryDirectory() as directory:
            parent.compute_or_load_stat(
                sample,
                DPPath(directory, "a"),
                compute_or_load_out_stat=False,
                preset_observed_type=type_map,
            )
        for child, ref in zip(parent.models, references, strict=True):
            rows = sample()
            if ref.get_type_map() != type_map:
                rows[0]["atype"] = 1 - rows[0]["atype"]
            ref.compute_or_load_stat(
                lambda rows=rows: rows,
                compute_or_load_out_stat=False,
                preset_observed_type=type_map,
            )
            np.testing.assert_allclose(
                child.descriptor.get_stat_mean_and_stddev(),
                ref.descriptor.get_stat_mean_and_stddev(),
            )


class TestChangeTypeMap(unittest.TestCase):
    def test_missing_submodel_type_raises_validation_error(self) -> None:
        """Unsupported common types should produce an actionable ValueError."""
        with self.assertRaisesRegex(
            ValueError,
            r"contains types \['bar'\].*not supported by submodel type_map \['foo'\]",
        ):
            LinearEnergyAtomicModel(
                models=[_energy_model(["foo"])],
                type_map=["foo", "bar"],
                weights="sum",
            )

    def test_rebuilds_submodel_type_mappings(self) -> None:
        """Runtime type IDs must follow the submodels after a map change."""
        submodels = [
            _energy_model(["bar", "foo"]),
            _energy_model(["bar", "foo"]),
        ]
        model = LinearEnergyAtomicModel(
            models=submodels,
            type_map=["foo", "bar"],
            weights="sum",
        )

        # Reorder existing species and add a third species.
        new_type_map = ["bar", "foo", "baz"]
        model.change_type_map(new_type_map)
        coord = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
        atype = np.array([[0, 1, 2]], dtype=np.int64)
        nlist = np.full((1, 3, model.get_nsel()), -1, dtype=np.int64)
        nlist[0, :, 0] = [1, 0, 1]

        actual = model.forward_atomic(coord, atype, nlist)["energy"]
        expected = sum(
            child.forward_common_atomic(coord, atype, nlist)["energy"]
            for child in submodels
        )
        np.testing.assert_allclose(actual, expected)


if __name__ == "__main__":
    unittest.main(warnings="ignore")
