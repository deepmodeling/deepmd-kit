# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import tempfile
import unittest
from pathlib import (
    Path,
)

import numpy as np

from deepmd.cli.main import (
    main,
)
from deepmd.config.factory import (
    get_model,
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
            record = descriptor.serialize()
            with self.subTest(
                descriptor=cls.__name__,
                type_one_side=record.get("type_one_side"),
                exclude_types=record.get("exclude_types"),
            ):
                expected = descriptor.call(self.coord, self.atype, self.nlist)
                compressed = cls.deserialize(copy.deepcopy(record))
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
