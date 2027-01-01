# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from pathlib import (
    Path,
)

import ase.neighborlist
import numpy as np
import pytest

from deepmd.config.factory import (
    get_model,
)
from deepmd.dpmodel.serialization import (
    save_dp_model,
    serialize_model,
)
from deepmd.infer import (
    DeepEval,
    DeepPot,
)

from ...cases.deployment.case import (
    get_cases,
)
from ...cases.deployment.generators.gen_common import (
    read_weights,
)
from ...cases.models.bounded_descriptors import (
    se_e2_a_child,
)
from ..support.parameterized import (
    parameterized_cases,
)
from ..support.serialization import (
    INSTALLED_TORCH,
)


@unittest.skipUnless(INSTALLED_TORCH, "Exported inference requires Torch")
class DeepPotTestMixin:
    """Shared potential checks for native and external neighbor lists."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.extension, cls.external = cls.param
        cls.case = get_cases()[cls.key]
        cls.places = cls.case.places
        cls.model_name = cls.case.get_model(cls.extension)
        cls.dp = DeepEval(cls.model_name, neighbor_list=cls._neighbor_list())
        cls.addClassCleanup(cls.dp.close)

    @classmethod
    def _neighbor_list(cls) -> ase.neighborlist.NewPrimitiveNeighborList | None:
        if cls.external:
            return ase.neighborlist.NewPrimitiveNeighborList(
                cutoffs=cls.case.rcut, bothways=True
            )
        return None

    def test_attrs(self) -> None:
        assert isinstance(self.dp, DeepPot)
        if self.extension == ".pte":
            import torch

            model = self.dp.get_model()
            self.assertIsInstance(model, torch.nn.Module)
            self.assertIs(self.dp.get_model(), model)
        self.assertEqual(self.dp.get_ntypes(), self.case.ntypes)
        self.assertAlmostEqual(self.dp.get_rcut(), self.case.rcut, places=self.places)
        self.assertEqual(self.dp.get_type_map(), self.case.type_map)
        self.assertEqual(self.dp.get_dim_fparam(), self.case.dim_fparam)
        self.assertEqual(self.dp.get_dim_aparam(), self.case.dim_aparam)

        if self.case.model_def_script is not None:
            self.assertDictEqual(
                self.case.model_def_script, self.dp.get_model_def_script()
            )

    def test_predictions(self) -> None:
        """Keep every frame and atom in order under shared input conditions."""
        for index, result in enumerate(self.case.results):
            params = {"fparam": result.fparam, "aparam": result.aparam}
            first = (
                result.energy,
                result.force,
                result.virial,
                result.atomic_energy,
                result.atomic_virial,
            )
            shifted = result.coord.copy()
            shifted[0, 0] += 0.05
            second = self.dp.eval(
                shifted, result.box, result.atype, atomic=True, **params
            )
            assert not np.allclose(
                first[1], second[1][0], rtol=0, atol=10**-self.places
            )
            for frames, atomic in ((1, False), (1, True), (2, True)):
                coords = np.stack((result.coord, shifted))[:frames]
                cells = (
                    None
                    if result.box is None
                    else np.repeat(result.box[None], frames, axis=0)
                )
                outputs = self.dp.eval(
                    coords, cells, result.atype, atomic=atomic, **params
                )
                expected = tuple(
                    np.concatenate((reference[None], other))[:frames]
                    for reference, other in zip(first, second, strict=True)
                )
                if not atomic:
                    expected = expected[:3]
                for actual, reference in zip(outputs, expected, strict=True):
                    self.assertEqual(actual.shape, reference.shape)
                    np.testing.assert_almost_equal(
                        actual,
                        reference,
                        self.places,
                        err_msg=f"Result {index}, frames={frames}, atomic={atomic}",
                    )

            # Repeated feature requests must not change the loaded model.
            for evaluate, feature in (
                (self.dp.eval_descriptor, result.descriptor),
                (self.dp.eval_fitting_last_layer, result.fit_ll),
            ):
                if feature is None:
                    continue
                for _ in range(2):
                    actual = evaluate(
                        result.coord,
                        result.box,
                        result.atype,
                        fparam=result.fparam,
                        aparam=result.aparam,
                    )
                    np.testing.assert_almost_equal(
                        actual.ravel(), feature.ravel(), self.case.feature_places
                    )

    def test_zero_input(self) -> None:
        nframes = 1
        for box in [np.eye(3, dtype=np.float64).reshape(1, 3, 3), None]:
            ee, ff, vv = self.dp.eval(
                np.zeros([nframes, 0, 3], dtype=np.float64),
                box,
                np.zeros([0], dtype=int),
                atomic=False,
                fparam=np.zeros([self.case.dim_fparam], dtype=np.float64)
                if self.case.dim_fparam
                else None,
                aparam=np.zeros([0, self.case.dim_aparam], dtype=np.float64)
                if self.case.dim_aparam
                else None,
            )
            natoms = 0
            self.assertEqual(ee.shape, (nframes, 1))
            self.assertEqual(ff.shape, (nframes, natoms, 3))
            self.assertEqual(vv.shape, (nframes, 9))
            np.testing.assert_almost_equal(ee.ravel(), 0, self.places)
            np.testing.assert_almost_equal(vv.ravel(), 0, self.places)


@parameterized_cases((".pte", False), (".pt2", False), (".pte", True))
class TestWater(DeepPotTestMixin, unittest.TestCase):
    """Evaluate water with native and external neighbor lists."""

    key = "se_e2_a"


@parameterized_cases((".pte", False), (".pt2", False))
class TestParameterizedWater(DeepPotTestMixin, unittest.TestCase):
    """Frame and atomic parameters must reach both exported programs."""

    key = "fparam_aparam"


def test_live_model_identity() -> None:
    """Repeated access returns the loaded model with its original metadata."""
    case = get_cases()["se_e2_a"]
    with DeepEval(read_weights(case.filename)) as evaluator:
        model = evaluator.get_model()
        assert evaluator.get_model() is model
        assert model.get_type_map() == case.type_map
        assert model.get_rcut() == case.rcut


def test_molecular_neighbor_list(tmp_path: Path) -> None:
    """Only a local term of a molecular model consumes the ASE rows."""
    molecule = {
        "type": "unimol",
        "encoder_layers": 1,
        "encoder_embed_dim": 8,
        "encoder_ffn_embed_dim": 8,
        "encoder_attention_heads": 2,
        "seed": 3,
    }
    local = se_e2_a_child()

    def sources(descriptor: dict) -> tuple[Path | dict, ...]:
        config = {"type_map": ["C", "N"], "fitting_net": {"neuron": [4], "seed": 5}}
        model = get_model({**config, "descriptor": descriptor})
        record = serialize_model(model)
        path = tmp_path / f"{descriptor['type']}.dp"
        save_dp_model(str(path), record)
        return (path, record) if INSTALLED_TORCH else (path,)

    for source in sources(molecule):
        neighbors = ase.neighborlist.NewPrimitiveNeighborList(local["rcut"])
        with pytest.raises(ValueError, match="neighbor_list"):
            DeepPot(source, neighbor_list=neighbors)

    coord = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0]])
    for source in sources({"type": "hybrid", "list": [molecule, local]}):
        neighbors = ase.neighborlist.NewPrimitiveNeighborList(local["rcut"])
        with DeepPot(source, neighbor_list=neighbors) as dp:
            actual = dp.predict(coord, None, [0, 1, 0], output="energy")
        assert neighbors.nupdates > 0
        with DeepPot(source) as native:
            expected = native.predict(coord, None, [0, 1, 0], output="energy")
        np.testing.assert_allclose(actual["energy"], expected["energy"])
