# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import ase.neighborlist
import dpdata
import numpy as np

from deepmd.infer.deep_eval import (
    DeepEval,
)
from deepmd.infer.deep_pot import (
    DeepPot,
)

from ..consistent.common import (
    INSTALLED_PT_EXPT,
    parameterized_cases,
)
from .case import (
    get_cases,
)

# The parameterized water reference has a measured fp64 difference of
# 1.8e-8. The unconditioned model agrees to machine precision.
_PLACES = {"se_e2_a": 12, "fparam_aparam": 7}


@unittest.skipUnless(INSTALLED_PT_EXPT, "Exported inference requires Torch")
class DeepPotTestMixin:
    """Shared DeepPotential checks for native and external neighbor lists."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.extension, cls.external = cls.param
        cls.places = _PLACES[cls.key]
        cls.case = get_cases()[cls.key]
        cls.model_name = cls.case.get_model(cls.extension)
        cls.dp = DeepEval(cls.model_name, neighbor_list=cls._neighbor_list())

    @classmethod
    def _neighbor_list(cls) -> ase.neighborlist.NewPrimitiveNeighborList | None:
        if cls.external:
            return ase.neighborlist.NewPrimitiveNeighborList(
                cutoffs=cls.case.rcut, bothways=True
            )
        return None

    @classmethod
    def tearDownClass(cls) -> None:
        cls.dp.close()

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

    def test_1frame(self) -> None:
        """Check total and per-atom values for every reference geometry."""
        for ii, result in enumerate(self.case.results):
            expected = (
                result.energy,
                result.force,
                result.virial,
                result.atomic_energy,
                result.atomic_virial,
            )
            for atomic in (False, True):
                outputs = self.dp.eval(
                    result.coord,
                    result.box,
                    result.atype,
                    atomic=atomic,
                    fparam=result.fparam,
                    aparam=result.aparam,
                )
                size = 5 if atomic else 3
                for index, reference in enumerate(expected[:size]):
                    actual = outputs[index]
                    self.assertEqual(actual.shape, (1, *reference.shape))
                    np.testing.assert_almost_equal(
                        actual[0],
                        reference,
                        self.places,
                        err_msg=f"Result {ii}, atomic={atomic}, output {index}",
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
                        actual.ravel(), feature.ravel(), self.places
                    )

    def test_2frame_atm(self) -> None:
        for ii, result in enumerate(self.case.results):
            outputs = self.dp.eval(
                np.concatenate((result.coord, result.coord)),
                None
                if result.box is None
                else np.concatenate((result.box, result.box)),
                result.atype,
                atomic=True,
                fparam=result.fparam,
                aparam=result.aparam,
            )
            expected = (
                result.energy,
                result.force,
                result.virial,
                result.atomic_energy,
                result.atomic_virial,
            )
            for index, reference in enumerate(expected):
                actual = outputs[index]
                self.assertEqual(actual.shape, (2, *reference.shape))
                np.testing.assert_almost_equal(
                    actual,
                    np.stack((reference, reference)),
                    self.places,
                    err_msg=f"Result {ii}, output {index}",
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
            )[:3]
            # check shape of the returns
            natoms = 0
            self.assertEqual(ee.shape, (nframes, 1))
            self.assertEqual(ff.shape, (nframes, natoms, 3))
            self.assertEqual(vv.shape, (nframes, 9))
            # check values
            np.testing.assert_almost_equal(ee.ravel(), 0, self.places)
            np.testing.assert_almost_equal(vv.ravel(), 0, self.places)

    def test_ase(self) -> None:
        from ase import (
            Atoms,
        )

        from deepmd.calculator import (
            DP,
        )

        calculator = DP(self.model_name, neighbor_list=self._neighbor_list())
        for ii, result in enumerate(self.case.results):
            water = Atoms(
                np.array(self.case.type_map)[result.atype].tolist(),
                positions=result.coord.reshape((-1, 3)),
                cell=result.box.reshape((3, 3)) if result.box is not None else None,
                calculator=calculator,
                info={"fparam": result.fparam, "aparam": result.aparam},
                pbc=result.box is not None,
            )
            ee = water.get_potential_energy()
            ff = water.get_forces()
            np.testing.assert_almost_equal(
                ff.ravel(),
                result.force.ravel(),
                self.places,
                err_msg=f"Result {ii} force",
            )
            np.testing.assert_almost_equal(
                ee.ravel(),
                result.energy,
                self.places,
                err_msg=f"Result {ii} energy",
            )


@parameterized_cases((".pte", False), (".pt2", False), (".pte", True))
class TestWater(DeepPotTestMixin, unittest.TestCase):
    """Evaluate water with native and external neighbor lists."""

    key = "se_e2_a"

    def test_dpdata_driver(self) -> None:
        for ii, result in enumerate(self.case.results):
            nframes = 1
            # infer atom_numbs from atype
            atom_numbs = np.bincount(result.atype).tolist()
            system = dpdata.System(
                data={
                    "coords": result.coord.reshape((nframes, result.nloc, 3)),
                    "cells": np.zeros((nframes, 3, 3))
                    if result.box is None
                    else result.box.reshape((nframes, 3, 3)),
                    "atom_types": np.array(result.atype),
                    "orig": np.zeros((3,)),
                    "atom_names": self.case.type_map,
                    "atom_numbs": atom_numbs,
                    "nopbc": result.box is None,
                }
            )
            system_predicted = system.predict(self.dp, driver="dp")
            np.testing.assert_almost_equal(
                system_predicted["forces"].ravel(),
                result.force.ravel(),
                self.places,
                err_msg=f"Result {ii} force",
            )
            np.testing.assert_almost_equal(
                system_predicted["energies"].ravel(),
                result.energy,
                self.places,
                err_msg=f"Result {ii} energy",
            )
            np.testing.assert_almost_equal(
                system_predicted["virials"].ravel(),
                result.virial,
                self.places,
                err_msg=f"Result {ii} virial",
            )


@parameterized_cases((".pte", False), (".pt2", False))
class TestParameterizedWater(DeepPotTestMixin, unittest.TestCase):
    """Frame and atomic parameters must reach both exported programs."""

    key = "fparam_aparam"
