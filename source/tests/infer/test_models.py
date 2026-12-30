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

# Per-key tolerance.  Keys whose cross-backend (TF ↔ PyTorch) outputs
# happen to land within fp64 round-off get `STRICT_PLACES`; keys where
# the TF kernel reorders ops enough to drift at ~1e-8 (observed for
# `fparam_aparam`: 1-type se_e2_a with fparam/aparam plumbing) stay at
# `default_places`.  Without per-key tolerance, tightening uniformly
# would either let real conversion regressions hide behind 1e-7 (too
# loose) or break legitimate cross-backend cases at 1e-12 (too strict).
default_places = 7
STRICT_PLACES = 12
STRICT_KEYS = frozenset(("se_e2_a", "se_e2_r"))


class DeepPotTestMixin:
    """Shared DeepPotential checks for native and external neighbor lists."""

    @classmethod
    def setUpClass(cls) -> None:
        key, extension = cls.param
        if extension in (".pte", ".pt2") and not INSTALLED_PT_EXPT:
            raise unittest.SkipTest("pt_expt backend not installed")
        cls.places = STRICT_PLACES if key in STRICT_KEYS else default_places
        cls.case = get_cases()[key]
        cls.model_name = cls.case.get_model(extension)
        cls.dp = DeepEval(cls.model_name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.dp = None

    def test_attrs(self) -> None:
        assert isinstance(self.dp, DeepPot)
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

            # Consecutive feature calls on one model must remain stable (#4533).
            _, extension = self.param
            if extension not in (".pb", ".pth"):
                continue
            features = [(self.dp.eval_descriptor, result.descriptor)]
            if extension == ".pth":
                features.append((self.dp.eval_fitting_last_layer, result.fit_ll))
            for evaluate, feature in features:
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
            if result.fparam is not None:
                system.data["fparam"] = result.fparam[None, :]
            if result.aparam is not None:
                system.data["aparam"] = result.aparam[None, :, :]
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


@parameterized_cases(
    *(
        (key, extension)
        for key in ("se_e2_a", "fparam_aparam")
        for extension in (".pb", ".pth", ".pte", ".pt2")
    ),
    # Only TensorFlow supports the radial fixture's two-sided types.
    ("se_e2_r", ".pb"),
)
class TestDeepPot(DeepPotTestMixin, unittest.TestCase):
    """Run the inference checks with native neighbor construction."""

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
        _, extension = self.param
        if extension == ".pb":
            from deepmd.tf.env import (
                tf,
            )

            if tf.test.is_gpu_available():
                self.skipTest("Segfault in GPUs")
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

        if self.case.dim_fparam or self.case.dim_aparam:
            self.skipTest("fparam and aparam not supported")

        calculator = DP(self.model_name)
        for ii, result in enumerate(self.case.results):
            water = Atoms(
                np.array(self.case.type_map)[result.atype].tolist(),
                positions=result.coord.reshape((-1, 3)),
                cell=result.box.reshape((3, 3)) if result.box is not None else None,
                calculator=calculator,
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


@parameterized_cases(("se_e2_a", ".pb"))
class TestDeepPotNeighborList(DeepPotTestMixin, unittest.TestCase):
    """Run the common inference checks with an external ASE neighbor list."""

    @classmethod
    def setUpClass(cls) -> None:
        key, extension = cls.param
        cls.places = STRICT_PLACES if key in STRICT_KEYS else default_places
        cls.case = get_cases()[key]
        cls.model_name = cls.case.get_model(extension)
        cls.dp = DeepEval(
            cls.model_name,
            neighbor_list=ase.neighborlist.NewPrimitiveNeighborList(
                cutoffs=cls.case.rcut, bothways=True
            ),
        )
