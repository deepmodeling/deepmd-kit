# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import tempfile
import unittest
from pathlib import (
    Path,
)

import numpy as np

from deepmd.dpmodel.compression.tables import (
    DPTabulate,
)
from deepmd.dpmodel.compression.tabulate import (
    tabulate_points,
)
from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.se import (
    se_graph_sum,
)
from deepmd.dpmodel.descriptor.se_e2_a import (
    DescrptSeA,
)
from deepmd.dpmodel.descriptor.se_r import (
    DescrptSeR,
)
from deepmd.dpmodel.descriptor.se_t import (
    DescrptSeT,
)
from deepmd.dpmodel.descriptor.se_t_tebd import (
    DescrptSeTTebd,
)
from deepmd.dpmodel.entrypoints.compress import (
    enable_compression,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.model.model import (
    get_model,
)
from deepmd.dpmodel.neighbor.graph import (
    graph_from_dense_quartet,
)
from deepmd.dpmodel.serialization import (
    deserialize_model,
    load_dp_model,
    save_dp_model,
)
from deepmd.main import (
    main,
)


class TestDPModelCompression(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = np.array(
            [
                [
                    [0.0, 0.0, 0.0],
                    [1.2, 0.1, 0.0],
                    [0.1, 1.4, 0.0],
                    [1.5, 1.5, 0.1],
                ]
            ],
            dtype=np.float64,
        )
        self.atype = np.array([[0, 0, 1, 1]], dtype=np.int32)
        self.nlist = np.array([[[1, 2], [0, 2], [0, 3], [0, 2]]], dtype=np.int64)

    def _make_descriptor(
        self,
        type_one_side: bool = True,
        exclude_types: list[list[int]] | None = None,
    ) -> DescrptSeA:
        return DescrptSeA(
            rcut=4.0,
            rcut_smth=3.5,
            sel=[1, 1],
            neuron=[4, 8],
            axis_neuron=2,
            resnet_dt=False,
            type_one_side=type_one_side,
            exclude_types=[] if exclude_types is None else exclude_types,
            precision="float64",
            seed=1234,
        )

    @staticmethod
    def _poly5(coeff: np.ndarray, xx: np.ndarray | float) -> np.ndarray:
        return (
            coeff[..., 0]
            + (
                coeff[..., 1]
                + (
                    coeff[..., 2]
                    + (coeff[..., 3] + (coeff[..., 4] + coeff[..., 5] * xx) * xx) * xx
                )
                * xx
            )
            * xx
        )

    @staticmethod
    def _poly5_grad(coeff: np.ndarray, xx: np.ndarray | float) -> np.ndarray:
        return (
            coeff[..., 1]
            + (
                2 * coeff[..., 2]
                + (
                    3 * coeff[..., 3]
                    + (4 * coeff[..., 4] + 5 * coeff[..., 5] * xx) * xx
                )
                * xx
            )
            * xx
        )

    def _make_c1_tabulation_case(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        table_info = np.array([1.0, 3.0, 5.0, 1.0, 1.0, -1.0], dtype=np.float64)
        coeff = np.array(
            [
                [
                    [1.0, 0.5, 0.25, -0.10, 0.03, 0.02],
                    [2.0, -0.4, 0.20, 0.05, -0.02, 0.01],
                ],
                [
                    [3.0, -0.2, 0.40, 0.15, -0.03, 0.02],
                    [4.0, 0.3, -0.10, 0.07, 0.04, -0.01],
                ],
                [
                    [5.0, 0.7, -0.20, 0.12, 0.01, -0.04],
                    [6.0, -0.6, 0.30, -0.05, 0.02, 0.03],
                ],
                [
                    [7.0, 1.1, -0.35, 0.25, 0.08, -0.02],
                    [8.0, -0.9, 0.45, -0.15, 0.06, 0.01],
                ],
            ],
            dtype=np.float64,
        )
        xx = np.array([[0.5, 1.0, 1.5, 3.25, 5.0, 5.5]], dtype=np.float64)
        expected = self._expected_c1_tabulation(coeff, table_info, xx[0])
        table = np.reshape(coeff, (coeff.shape[0], -1))
        return table, coeff, table_info, xx, expected

    def _expected_c1_tabulation(
        self,
        coeff: np.ndarray,
        table_info: np.ndarray,
        xx: np.ndarray,
    ) -> np.ndarray:
        lower, upper, table_max, stride0, stride1 = table_info[:5]
        first_stride = int(np.floor((upper - lower) / stride0))
        values = []
        for value in xx:
            delta = 0.0
            if value < lower:
                table_idx = 0
                dx = 0.0
                delta = value - lower
            elif value < upper:
                table_idx = int(np.floor((value - lower) / stride0))
                dx = value - (table_idx * stride0 + lower)
            elif value < table_max:
                table_idx = first_stride + int(np.floor((value - upper) / stride1))
                dx = value - ((table_idx - first_stride) * stride1 + upper)
            else:
                table_idx = coeff.shape[0] - 1
                dx = table_max - ((table_idx - first_stride) * stride1 + upper)
                delta = value - table_max
            values.append(
                self._poly5(coeff[table_idx], dx)
                + self._poly5_grad(coeff[table_idx], dx) * delta
            )
        return np.asarray(values, dtype=np.float64)

    def test_tabulate_fusion_se_r_c1_extrapolates_outside_table(self) -> None:
        table, coeff, table_info, xx, expected = self._make_c1_tabulation_case()
        descriptor = DescrptSeR(
            rcut=4.0,
            rcut_smth=3.5,
            sel=[1, 1],
            neuron=[4, 2],
            resnet_dt=False,
            precision="float64",
            seed=1234,
        )

        actual = descriptor._tabulate_fusion_se_r(
            table,
            table_info,
            xx[:, :, None],
            expected.shape[-1],
        )

        np.testing.assert_allclose(actual[0], expected, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(
            actual[0, 1] - actual[0, 0],
            0.5 * self._poly5_grad(coeff[0], 0.0),
            rtol=0.0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            actual[0, 5] - actual[0, 4],
            0.5 * self._poly5_grad(coeff[-1], 1.0),
            rtol=0.0,
            atol=1e-12,
        )

    def test_tabulate_fusion_se_a_c1_extrapolates_outside_table(self) -> None:
        table, _, table_info, xx, expected = self._make_c1_tabulation_case()
        descriptor = self._make_descriptor()
        em = np.zeros((1, xx.shape[1], 4), dtype=np.float64)
        em[:, :, 0] = 1.0
        expected_out = np.zeros((1, 4, expected.shape[-1]), dtype=np.float64)
        expected_out[:, 0, :] = np.sum(expected, axis=0)

        actual = descriptor._tabulate_fusion_se_a(
            table,
            table_info,
            xx[:, :, None],
            em,
            expected.shape[-1],
        )

        np.testing.assert_allclose(actual, expected_out, rtol=0.0, atol=1e-12)

    def test_tabulate_fusion_se_atten_c1_extrapolates_outside_table(self) -> None:
        table, _, table_info, xx, expected = self._make_c1_tabulation_case()
        descriptor = DescrptDPA1(
            rcut=4.0,
            rcut_smth=3.5,
            sel=2,
            ntypes=2,
            neuron=[4, 2],
            axis_neuron=2,
            tebd_dim=4,
            tebd_input_mode="strip",
            resnet_dt=False,
            attn_layer=0,
            precision="float64",
            seed=1234,
        )
        em = np.zeros((1, xx.shape[1], 4), dtype=np.float64)
        em[:, :, 0] = 1.0
        two_embed = np.full_like(expected[None, :, :], 0.5)
        expected_out = np.zeros((1, 4, expected.shape[-1]), dtype=np.float64)
        expected_out[:, 0, :] = np.sum(expected * (1.0 + two_embed[0]), axis=0)

        actual = descriptor.se_atten._tabulate_fusion_se_atten(
            table,
            table_info,
            xx[:, :, None],
            em,
            two_embed,
            expected.shape[-1],
        )

        np.testing.assert_allclose(actual, expected_out, rtol=0.0, atol=1e-12)

    def test_angular_tables_cover_all_center_types(self) -> None:
        """Every angular table covers all centers and keeps the origin on the grid."""
        neuron = [4, 8]
        se_t = DescrptSeT(
            4.0, 3.5, [1, 1], neuron=neuron, precision="float32", seed=1234
        )
        tebd = DescrptSeTTebd(
            4.0, 3.5, 2, 2, neuron=neuron, tebd_input_mode="strip", seed=1234
        )
        for descriptor, key, network in (
            (se_t, "filter_0_net_0", se_t.embeddings[(0, 0)]),
            (tebd, "filter_net", tebd.se_ttebd.embeddings[0]),
        ):
            with self.subTest(descriptor=type(descriptor).__name__):
                mean, std = descriptor.get_stat_mean_and_stddev()
                std[..., 0] = 0.1
                # A unit vector along z in the second slot of a type-1
                # center has normalized length (1 + 0.25) / 0.25 = 5.
                mean[1, 1, 3] = -0.25
                std[1, 1, 3] = 0.25
                tables = DPTabulate(descriptor, neuron, type_one_side=False)
                lower, upper = tables.build(1.0, 5, 0.1, 1.0)
                self.assertEqual(set(lower.values()), {-25})
                self.assertEqual(set(upper.values()), {25})
                info = np.array([-25, 25, 125, 0.1, 1.0, -1], dtype=std.dtype)
                points = np.array([[0.0], [1.0], [25.0]], dtype=std.dtype)
                actual = tabulate_points(
                    [tables.data[key]], [info], points, angular=True
                )
                np.testing.assert_allclose(actual, network.call(points), atol=1e-6)

    def test_angular_interpolation_at_grid_transitions(self) -> None:
        """Fine and coarse knots agree even when strides do not divide the range."""
        descriptor = DescrptSeT(4.0, 3.5, [1], neuron=[4, 8], seed=1234)
        key = "filter_0_net_0"
        # Sample interval midpoints on the dense grid and exact knots on
        # wider grids to distinguish misplaced rows from interpolation error.
        for fine, coarse, offset in (
            (0.01, 0.1, 0.5),
            (0.3, 3.0, 1.0),
            (0.16, 1.6, 1.0),
            (0.08, 0.5, 1.0),
        ):
            with self.subTest(fine=fine, coarse=coarse):
                tables = DPTabulate(descriptor, descriptor.neuron, type_one_side=False)
                lower, upper = tables.build(1.0, 5, fine, coarse)
                lo, hi = lower[key], upper[key]
                info = np.array([lo, hi, 5 * hi, fine, coarse, -1])
                points = np.array(
                    [
                        [lo - offset * coarse],
                        [lo + offset * fine],
                        [0.0],
                        [hi - offset * fine],
                        [hi + offset * coarse],
                    ]
                )
                expected = descriptor.embeddings[(0, 0)].call(points)
                actual = tabulate_points(
                    [tables.data[key]], [info], points, angular=True
                )
                np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-9)

    def test_se_e2_a_enable_compression(self) -> None:
        for type_one_side, exclude_types in (
            (True, []),
            (False, []),
            (True, [[0, 1]]),
            (False, [[0, 1]]),
        ):
            with self.subTest(type_one_side=type_one_side, exclude_types=exclude_types):
                descriptor = self._make_descriptor(type_one_side, exclude_types)
                expected = descriptor.call(self.coord, self.atype, self.nlist)

                compressed = DescrptSeA.deserialize(
                    copy.deepcopy(descriptor.serialize())
                )
                compressed.enable_compression(1.0, 5, 0.001, 0.01, -1)
                actual = compressed.call(self.coord, self.atype, self.nlist)

                self.assertTrue(compressed.compress)
                serialized = compressed.serialize()
                self.assertEqual(serialized["@version"], 3)
                self.assertIn("compress", serialized)
                reloaded = DescrptSeA.deserialize(copy.deepcopy(serialized))
                reloaded_actual = reloaded.call(self.coord, self.atype, self.nlist)

                for expected_item, actual_item, reloaded_item in zip(
                    expected, actual, reloaded_actual, strict=True
                ):
                    if expected_item is None:
                        self.assertIsNone(actual_item)
                        self.assertIsNone(reloaded_item)
                    else:
                        np.testing.assert_allclose(
                            actual_item, expected_item, rtol=0.0, atol=1e-10
                        )
                        np.testing.assert_allclose(
                            reloaded_item, expected_item, rtol=0.0, atol=1e-10
                        )

    def test_se_a_graph_vacancies(self) -> None:
        """An empty slot is normalized, while an excluded pair is masked."""
        descriptor = self._make_descriptor(type_one_side=False, exclude_types=[[0, 1]])
        descriptor.davg[..., 0] = 0.25
        nlist = self.nlist.copy()
        nlist[0, 0] = -1
        graph, types = graph_from_dense_quartet(self.coord, self.atype, nlist, None)
        expected = descriptor.call(self.coord, self.atype, nlist)
        for compressed in (False, True):
            if compressed:
                descriptor.enable_compression(1.0)
            rows = se_graph_sum(descriptor, graph, types, radial_only=False)
            actual = descriptor._contract(rows, self.atype.shape)
            for value, reference in zip(actual, expected[:2], strict=True):
                np.testing.assert_allclose(value, reference, rtol=0.0, atol=1e-10)

    def test_se_r_compression_with_excluded_species(self) -> None:
        """Tables cover normalized vacant slots and zero-valued excluded pairs."""
        nlist = self.nlist[..., :1].copy()
        nlist[:, 0, :] = -1
        graph, types = graph_from_dense_quartet(self.coord, self.atype, nlist, None)
        for mean in (0.25, -2.0, 3.0):
            with self.subTest(mean=mean):
                descriptor = DescrptSeR(
                    4.0,
                    3.5,
                    [1, 0],
                    neuron=[4, 8],
                    exclude_types=[(0, 0), (0, 1)],
                    seed=1234,
                )
                descriptor.davg[...] = mean
                expected = descriptor.call(self.coord, self.atype, nlist)[0]
                descriptor.enable_compression(1.0)
                actual = descriptor.call(self.coord, self.atype, nlist)[0]
                np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-10)
                rows = se_graph_sum(descriptor, graph, types, radial_only=True)
                np.testing.assert_allclose(
                    rows.reshape(expected.shape) * descriptor._rescale,
                    expected,
                    rtol=0.0,
                    atol=1e-10,
                )

    def test_se_e2_r_enable_compression(self) -> None:
        descriptor = DescrptSeR(
            rcut=4.0,
            rcut_smth=3.5,
            sel=[1, 1],
            neuron=[4, 8],
            resnet_dt=False,
            precision="float64",
            seed=1234,
        )
        expected = descriptor.call(self.coord, self.atype, self.nlist)

        compressed = DescrptSeR.deserialize(copy.deepcopy(descriptor.serialize()))
        compressed.enable_compression(1.0, 5, 0.001, 0.01, -1)
        actual = compressed.call(self.coord, self.atype, self.nlist)

        self.assertTrue(compressed.compress)
        serialized = compressed.serialize()
        self.assertEqual(serialized["@version"], 3)
        self.assertIn("compress", serialized)
        reloaded = DescrptSeR.deserialize(copy.deepcopy(serialized))
        reloaded_actual = reloaded.call(self.coord, self.atype, self.nlist)

        for expected_item, actual_item, reloaded_item in zip(
            expected, actual, reloaded_actual, strict=True
        ):
            if expected_item is None:
                self.assertIsNone(actual_item)
                self.assertIsNone(reloaded_item)
            else:
                np.testing.assert_allclose(
                    actual_item, expected_item, rtol=0.0, atol=1e-10
                )
                np.testing.assert_allclose(
                    reloaded_item, expected_item, rtol=0.0, atol=1e-10
                )

    def test_se_atten_enable_compression(self) -> None:
        for type_one_side in (True, False):
            with self.subTest(type_one_side=type_one_side):
                descriptor = DescrptDPA1(
                    rcut=4.0,
                    rcut_smth=3.5,
                    sel=2,
                    ntypes=2,
                    neuron=[4, 8],
                    axis_neuron=2,
                    tebd_dim=4,
                    tebd_input_mode="strip",
                    resnet_dt=False,
                    attn_layer=0,
                    type_one_side=type_one_side,
                    precision="float64",
                    seed=1234,
                )
                expected = descriptor.call(self.coord, self.atype, self.nlist)

                compressed = DescrptDPA1.deserialize(
                    copy.deepcopy(descriptor.serialize())
                )
                compressed.enable_compression(1.0, 5, 0.001, 0.01, -1)
                actual = compressed.call(self.coord, self.atype, self.nlist)

                self.assertTrue(compressed.compress)
                self.assertTrue(compressed.geo_compress)
                self.assertTrue(compressed.get_geo_compress())
                self.assertFalse(descriptor.get_geo_compress())
                serialized = compressed.serialize()
                self.assertEqual(serialized["@version"], 3)
                self.assertIn("compress", serialized)
                reloaded = DescrptDPA1.deserialize(copy.deepcopy(serialized))
                reloaded_actual = reloaded.call(self.coord, self.atype, self.nlist)

                for expected_item, actual_item, reloaded_item in zip(
                    expected, actual, reloaded_actual, strict=True
                ):
                    if expected_item is None:
                        self.assertIsNone(actual_item)
                        self.assertIsNone(reloaded_item)
                    else:
                        np.testing.assert_allclose(
                            actual_item, expected_item, rtol=0.0, atol=1e-10
                        )
                        np.testing.assert_allclose(
                            reloaded_item, expected_item, rtol=0.0, atol=1e-10
                        )

    def test_dpmodel_compress_entrypoint(self) -> None:
        model_data = {
            "type": "standard",
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "se_e2_a",
                "rcut": 4.0,
                "rcut_smth": 3.5,
                "sel": [1, 1],
                "neuron": [4, 8],
                "axis_neuron": 2,
                "resnet_dt": False,
                "type_one_side": True,
                "precision": "float64",
                "seed": 1234,
            },
            "fitting_net": {
                "type": "ener",
                "neuron": [8],
                "resnet_dt": False,
                "precision": "float64",
                "seed": 5678,
            },
        }
        model = get_model(model_data)
        expected_output = model.call(self.coord, self.atype)

        with tempfile.TemporaryDirectory() as tmpdir:
            input_file = Path(tmpdir) / "model.dp"
            output_file = Path(tmpdir) / "model-compressed.dp"
            save_dp_model(
                str(input_file),
                {
                    "model": model.serialize(),
                    "model_def_script": model_data,
                    "@variables": {"min_nbor_dist": np.array(1.0)},
                },
            )

            prefix = str(input_file.with_suffix(""))
            main(["compress", "-i", prefix, "-o", str(output_file.with_suffix(""))])
            input_file.with_suffix(".pt2").touch()
            with self.assertRaisesRegex(ValueError, "Ambiguous model prefix"):
                main(["compress", "-i", prefix, "-o", str(output_file)])

            compressed = load_dp_model(str(output_file))
            descriptor = compressed["model"]["descriptor"]
            self.assertEqual(descriptor["@version"], 3)
            self.assertIn("compress", descriptor)
            self.assertEqual(compressed["min_nbor_dist"], 1.0)

            reloaded_model = deserialize_model(compressed)
            actual_output = reloaded_model.call(self.coord, self.atype)
            self.assertEqual(actual_output.keys(), expected_output.keys())
            for key, expected_value in expected_output.items():
                np.testing.assert_allclose(
                    actual_output[key], expected_value, rtol=0.0, atol=1e-10
                )

    def _attention_model(self, attn_layer: int) -> BaseModel:
        return get_model(
            {
                "type_map": ["O", "H"],
                "descriptor": {
                    "type": "se_atten",
                    "rcut": 4.0,
                    "rcut_smth": 0.5,
                    "sel": 2,
                    "neuron": [4, 8],
                    "axis_neuron": 2,
                    "tebd_input_mode": "strip",
                    "attn": 4,
                    "attn_layer": attn_layer,
                    "seed": 3,
                },
                "fitting_net": {"type": "ener", "neuron": [8, 8], "seed": 3},
            }
        )

    def test_missing_radial_distance_is_retryable(self) -> None:
        """A missing table domain leaves the embedding networks intact."""
        model = self._attention_model(0)
        reference = model.call(self.coord, self.atype)
        with self.assertRaisesRegex(ValueError, "min_nbor_dist"):
            model.enable_compression()
        self.assertNotIn("compress", model.serialize()["descriptor"])
        model.min_nbor_dist = 0.5
        model.enable_compression()
        observed = model.call(self.coord, self.atype)
        np.testing.assert_allclose(
            observed["energy"], reference["energy"], rtol=0.0, atol=1e-10
        )

    def test_compression_preserves_full_neighborhood(self) -> None:
        """Precomputed gates retain all three keys without a radial statistic."""
        model = self._attention_model(2)
        full = model.call_common(self.coord, self.atype, neighbor_graph_method="dense")
        bounded = model.call(self.coord, self.atype)
        self.assertFalse(np.allclose(full["energy_redu"], bounded["energy"]))
        record = {"model": model.serialize(), "lower_input_kind": "graph"}
        live = deserialize_model({**record, "bounded_neighbors": False})
        live.enable_compression()
        direct = live.call(self.coord, self.atype)
        np.testing.assert_array_equal(direct["energy"], full["energy_redu"])
        with tempfile.TemporaryDirectory() as folder:
            source = str(Path(folder) / "model.dp")
            target = str(Path(folder) / "compressed.dp")
            save_dp_model(source, record)
            enable_compression(source, target)
            record = load_dp_model(target)
            self.assertIn("compress", record["model"]["descriptor"])
            restored = deserialize_model(record)
        observed = restored.call(self.coord, self.atype)
        np.testing.assert_array_equal(observed["energy"], full["energy_redu"])
        # Changing the stored gates must affect full-neighborhood predictions.
        restored.get_descriptor().type_embd_data.fill(0.0)
        perturbed = restored.call(self.coord, self.atype)
        self.assertFalse(np.allclose(perturbed["energy"], observed["energy"]))


if __name__ == "__main__":
    unittest.main()
