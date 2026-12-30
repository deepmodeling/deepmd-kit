# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import tempfile
import unittest
from pathlib import (
    Path,
)

import numpy as np
from numpy.polynomial import (
    Polynomial,
)

from deepmd.cli.main import (
    main,
)
from deepmd.config.factory import (
    get_model,
)
from deepmd.dpmodel.compression.tables import (
    build_tables,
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
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.neighbor.graph import (
    graph_from_dense_quartet,
)
from deepmd.dpmodel.serialization import (
    deserialize_model,
    load_dp_model,
    save_dp_model,
)
from deepmd.export.compress import (
    compress_file,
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

    def test_radial_extrapolation_follows_both_endpoint_tangents(self) -> None:
        """Two quintics joined at x=2 use distinct fine and coarse intervals."""
        table = []
        for origin in (1.0, 1.5, 2.0, 3.0):
            x = Polynomial([origin, 1.0])
            polynomial = (1 + x / 4) ** 5
            if origin >= 2:
                polynomial -= (x - 2) ** 3
            table.append(np.concatenate((polynomial.coef, -2 * polynomial.coef)))
        info = np.array([1.0, 2.0, 4.0, 0.5, 1.0, -1.0])
        points = np.array([0.5, 1.0, 1.25, 1.75, 2.25, 3.25, 4.0, 4.5])
        bounded = np.clip(points, 1.0, 4.0)
        tail = np.maximum(bounded - 2, 0.0)
        values = (1 + bounded / 4) ** 5 - tail**3
        slopes = 1.25 * (1 + bounded / 4) ** 4 - 3 * tail**2
        expected = values + (points - bounded) * slopes
        actual = tabulate_points([np.asarray(table)], [info], points)
        np.testing.assert_allclose(
            actual, np.stack((expected, -2 * expected), axis=-1), rtol=0.0, atol=1e-12
        )

    def test_angular_tables_cover_all_center_types(self) -> None:
        """Every angular table covers all centers and keeps the origin on the grid."""
        neuron = [4, 8]
        se_t = DescrptSeT(
            4.0, 3.5, [1, 1], neuron=neuron, precision="float32", seed=1234
        )
        tebd = DescrptSeTTebd(
            4.0, 3.5, 2, 2, neuron=neuron, tebd_input_mode="strip", seed=1234
        )
        for descriptor, block, network in (
            (se_t, se_t, se_t.embeddings[(0, 0)]),
            (tebd, tebd.se_ttebd, tebd.se_ttebd.embeddings[0]),
        ):
            with self.subTest(descriptor=type(descriptor).__name__):
                mean, std = descriptor.get_stat_mean_and_stddev()
                std[..., 0] = 0.1
                # A unit vector along z in the second slot of a type-1
                # center has normalized length (1 + 0.25) / 0.25 = 5.
                mean[1, 1, 3] = -0.25
                std[1, 1, 3] = 0.25
                tables, info = build_tables(block, 1.0, 5, 0.01, 0.1, -1, angular=True)
                for coeff, bounds in zip(tables, info, strict=True):
                    if coeff.size:
                        np.testing.assert_array_equal(bounds[:3], [-25, 25, 125])
                points = np.array([[0.0], [1.0], [25.0]], dtype=std.dtype)
                actual = tabulate_points(tables, info, points, angular=True)
                np.testing.assert_allclose(actual, network.call(points), atol=1e-6)

    def test_angular_interpolation_at_grid_transitions(self) -> None:
        """Fine and coarse knots agree even when strides do not divide the range."""
        descriptor = DescrptSeT(4.0, 3.5, [1], neuron=[4, 8], seed=1234)
        # Sample interval midpoints on the dense grid and exact knots on
        # wider grids to distinguish misplaced rows from interpolation error.
        for fine, coarse, offset in (
            (0.01, 0.1, 0.5),
            (0.3, 3.0, 1.0),
            (0.16, 1.6, 1.0),
            (0.08, 0.5, 1.0),
        ):
            with self.subTest(fine=fine, coarse=coarse):
                tables, info = build_tables(
                    descriptor, 1.0, 5, fine / 10, coarse / 10, -1, angular=True
                )
                lo, hi = info[0][:2]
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
                actual = tabulate_points(tables, info, points, angular=True)
                np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-9)

    def test_radial_tables_preserve_embedding_at_fine_boundary(self) -> None:
        """Residual scaling and partial intervals apply on both sides of the boundary."""
        for extrapolate, step, resnet_dt in ((1, 0.01, False), (5, 0.03, True)):
            descriptor = DescrptSeR(
                4.0, 3.5, [1], neuron=[2, 4], resnet_dt=resnet_dt, seed=11
            )
            descriptor.enable_compression(1.0, extrapolate, step, 10 * step)
            tables, info = descriptor.compress_data, descriptor.compress_info
            points = np.array([[0.0], [0.5], [0.995], [1.0], [info[0][1]]])
            np.testing.assert_allclose(
                tabulate_points(tables, info, points),
                descriptor.embeddings[0](points),
                rtol=0.0,
                atol=1e-10,
            )

    def test_radial_descriptor_round_trip(self) -> None:
        """Every output survives tabulation and a portable weight round trip."""
        cases = [
            self._make_descriptor(),
            self._make_descriptor(exclude_types=[[0, 1]]),
            self._make_descriptor(type_one_side=False),
            self._make_descriptor(type_one_side=False, exclude_types=[[0, 1]]),
            DescrptSeR(4.0, 3.5, [1, 1], neuron=[4, 8], seed=1234),
        ]
        for one_side in (True, False):
            cases.append(
                DescrptDPA1(
                    4.0,
                    3.5,
                    sel=2,
                    ntypes=2,
                    neuron=[4, 8],
                    axis_neuron=2,
                    tebd_dim=4,
                    tebd_input_mode="strip",
                    attn_layer=0,
                    type_one_side=one_side,
                    precision="float64",
                    seed=1234,
                )
            )

        for descriptor in cases:
            cls = type(descriptor)
            with self.subTest(descriptor=cls.__name__):
                expected = descriptor.call(self.coord, self.atype, self.nlist)
                compressed = cls.deserialize(copy.deepcopy(descriptor.serialize()))
                compressed.enable_compression(1.0, 5, 0.001, 0.01, -1)
                self.assertTrue(compressed.compress)
                if isinstance(descriptor, DescrptDPA1):
                    self.assertTrue(compressed.geo_compress)
                    self.assertFalse(descriptor.geo_compress)
                serialized = compressed.serialize()
                self.assertEqual(serialized["@version"], 3)
                self.assertIn("compress", serialized)
                reloaded = cls.deserialize(copy.deepcopy(serialized))
                for model in (compressed, reloaded):
                    actual = model.call(self.coord, self.atype, self.nlist)
                    for value, ref in zip(actual, expected, strict=True):
                        if ref is None:
                            self.assertIsNone(value)
                        else:
                            np.testing.assert_allclose(value, ref, rtol=0.0, atol=1e-10)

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
            compress_file(source, target)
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
