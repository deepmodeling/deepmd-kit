# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from collections.abc import (
    Callable,
)
from copy import (
    deepcopy,
)
from typing import (
    Any,
)

import numpy as np
import pytest

from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
)
from deepmd.dpmodel.output_def import (
    check_deriv,
)

from .....seed import (
    GLOBAL_SEED,
)
from .....utils import (
    CI,
    TEST_DEVICE,
)


class ModelTestCase:
    """Common test case for model."""

    expected_type_map: list[str]
    """Expected type map."""
    expected_rcut: float
    """Expected cut-off radius."""
    expected_dim_fparam: int
    """Expected number (dimension) of frame parameters."""
    expected_dim_aparam: int
    """Expected number (dimension) of atomic parameters."""
    expected_sel_type: list[int]
    """Expected selected atom types."""
    expected_aparam_nall: bool
    """Expected shape of atomic parameters."""
    expected_model_output_type: list[str]
    """Expected output type for the model."""
    model_output_equivariant: list[str]
    """Outputs that are equivariant to the input rotation."""
    expected_sel: list[int]
    """Expected number of neighbors."""
    expected_has_message_passing: bool
    """Expected whether having message passing."""
    forward_wrapper: Callable[[Any], Any]
    """Class wrapper for forward method."""
    forward_wrapper_cpu_ref: Callable[[Any], Any]
    """Convert model to CPU method."""
    aprec_dict: dict[str, float | None]
    """Dictionary of absolute precision in each test."""
    rprec_dict: dict[str, float | None]
    """Dictionary of relative precision in each test."""
    epsilon_dict: dict[str, float | None]
    """Dictionary of epsilons in each test."""

    @pytest.mark.cpu_ci
    def test_metadata(self) -> None:
        """Model metadata survives serialization and supported JIT conversion."""
        for module in self.modules_to_test:
            self.assertEqual(module.get_type_map(), self.expected_type_map)
            self.assertAlmostEqual(module.get_rcut(), self.expected_rcut)
            self.assertEqual(module.get_dim_fparam(), self.expected_dim_fparam)
            self.assertEqual(module.get_dim_aparam(), self.expected_dim_aparam)
            self.assertEqual(module.get_sel_type(), self.expected_sel_type)
            self.assertEqual(module.is_aparam_nall(), self.expected_aparam_nall)
            self.assertEqual(
                module.model_output_type(), self.expected_model_output_type
            )
            self.assertEqual(module.get_nnei(), sum(self.expected_sel))
            self.assertEqual(module.get_ntypes(), len(self.expected_type_map))
            self.assertEqual(
                module.has_message_passing(), self.expected_has_message_passing
            )

        # Some capability methods are only available on the Python model.
        expected = getattr(self, "test_spin", False)
        self.assertEqual(self.module.has_spin(), expected)

        assert isinstance(self.module.has_chg_spin_ebd(), bool)
        assert isinstance(self.module.get_dim_chg_spin(), int)
        dcs = self.module.get_default_chg_spin()
        # Backend-agnostic: dpmodel returns a list, frozen pt returns a
        # torch.Tensor -- pin the shape contract, not the container type.
        assert dcs is None or len(dcs) == self.module.get_dim_chg_spin()

        vn = self.module.get_var_name()
        assert vn is None or isinstance(vn, str)
        assert isinstance(self.module.get_intensive(), bool)
        if vn is None:
            with self.assertRaises(NotImplementedError):
                self.module.get_task_dim()
        else:
            assert isinstance(self.module.get_task_dim(), int)

    def test_forward(self) -> None:
        """Test forward and forward_lower."""
        test_spin = getattr(self, "test_spin", False)
        nf = 2
        natoms = 5
        aprec = (
            0
            if self.aprec_dict.get("test_forward", None) is None
            else self.aprec_dict["test_forward"]
        )
        rng = np.random.default_rng(GLOBAL_SEED)
        coord = 4.0 * rng.random([1, natoms, 3]).repeat(nf, 0).reshape([nf, -1])
        atype = np.array([[0, 0, 0, 1, 1] * nf], dtype=int).reshape([nf, -1])
        spin = 0.5 * rng.random([1, natoms, 3]).repeat(nf, 0).reshape([nf, -1])
        cell = 6.0 * np.repeat(np.eye(3)[None, ...], nf, axis=0).reshape([nf, 9])
        coord_ext, atype_ext, mapping, nlist = extend_input_and_build_neighbor_list(
            coord,
            atype,
            self.expected_rcut + 1.0 if test_spin else self.expected_rcut,
            self.expected_sel,
            mixed_types=self.module.mixed_types(),
            box=cell,
        )
        spin_ext = np.take_along_axis(
            spin.reshape(nf, -1, 3),
            np.repeat(np.expand_dims(mapping, axis=-1), 3, axis=-1),
            axis=1,
        )
        aparam = None
        fparam = None
        if self.module.get_dim_aparam() > 0:
            aparam = rng.random([1, natoms, self.module.get_dim_aparam()]).repeat(nf, 0)
        if self.module.get_dim_fparam() > 0:
            fparam = rng.random([1, self.module.get_dim_fparam()]).repeat(nf, 0)
        ret = []
        ret_lower = []
        for module in self.modules_to_test:
            module = self.forward_wrapper(module)
            input_dict = {
                "coord": coord,
                "atype": atype,
                "box": cell,
                "aparam": aparam,
                "fparam": fparam,
            }
            if test_spin:
                input_dict["spin"] = spin
            ret.append(module(**input_dict))

            input_dict_lower = {
                "extended_coord": coord_ext,
                "extended_atype": atype_ext,
                "nlist": nlist,
                "mapping": mapping,
                "aparam": aparam,
                "fparam": fparam,
            }
            if test_spin:
                input_dict_lower["extended_spin"] = spin_ext

            ret_lower.append(module.forward_lower(**input_dict_lower))

            # use shuffled nlist, simulating the lammps interface
            rng.shuffle(input_dict_lower["nlist"], axis=-1)
            ret_lower.append(module.forward_lower(**input_dict_lower))

        for kk in ret[0]:
            # ensure the first frame and the second frame are the same
            if ret[0][kk] is not None:
                np.testing.assert_allclose(
                    ret[0][kk][0],
                    ret[0][kk][1],
                    err_msg=f"compare {kk} between frame 0 and 1",
                    atol=aprec,
                )

            subret = []
            for rr in ret:
                if rr is not None:
                    subret.append(rr[kk])
            if len(subret):
                for ii, rr in enumerate(subret[1:]):
                    if subret[0] is None:
                        assert rr is None
                    else:
                        np.testing.assert_allclose(
                            subret[0],
                            rr,
                            err_msg=f"compare {kk} between 0 and {ii}",
                            atol=aprec,
                        )
        for kk in ret_lower[0].keys():
            subret = []
            for rr in ret_lower:
                if rr is not None:
                    subret.append(rr[kk])
            if len(subret):
                for ii, rr in enumerate(subret[1:]):
                    if subret[0] is None:
                        assert rr is None
                    else:
                        np.testing.assert_allclose(
                            subret[0],
                            rr,
                            err_msg=f"compare {kk} between 0 and {ii}",
                            atol=aprec,
                        )
        same_keys = set(ret[0].keys()) & set(ret_lower[0].keys())
        self.assertTrue(same_keys)
        for key in same_keys:
            for rr in ret:
                if rr[key] is not None:
                    rr1 = rr[key]
                    break
            else:
                continue
            for rr in ret_lower:
                if rr[key] is not None:
                    rr2 = rr[key]
                    break
            else:
                continue
            np.testing.assert_allclose(rr1, rr2, atol=aprec)

    def test_zero_forward(self) -> None:
        test_spin = getattr(self, "test_spin", False)
        nf = 1
        natoms = 0
        aprec = (
            0
            if self.aprec_dict.get("test_forward", None) is None
            else self.aprec_dict["test_forward"]
        )
        rng = np.random.default_rng(GLOBAL_SEED)
        coord = np.zeros((nf, 0, 3), dtype=np.float64)
        atype = np.zeros([nf, 0], dtype=int)
        spin = np.zeros([nf, 0], dtype=np.float64)
        cell = 6.0 * np.eye(3, dtype=np.float64).reshape([nf, 9])
        coord_ext, atype_ext, mapping, nlist = extend_input_and_build_neighbor_list(
            coord,
            atype,
            self.expected_rcut + 1.0 if test_spin else self.expected_rcut,
            self.expected_sel,
            mixed_types=self.module.mixed_types(),
            box=cell,
        )
        spin_ext = np.take_along_axis(
            spin.reshape(nf, -1, 3),
            np.repeat(np.expand_dims(mapping, axis=-1), 3, axis=-1),
            axis=1,
        )
        aparam = None
        fparam = None
        if self.module.get_dim_aparam() > 0:
            aparam = rng.random([nf, natoms, self.module.get_dim_aparam()])
        if self.module.get_dim_fparam() > 0:
            fparam = rng.random([nf, self.module.get_dim_fparam()])
        ret = []
        ret_lower = []
        for module in self.modules_to_test:
            module = self.forward_wrapper(module)
            input_dict = {
                "coord": coord,
                "atype": atype,
                "box": cell,
                "aparam": aparam,
                "fparam": fparam,
            }
            if test_spin:
                input_dict["spin"] = spin
            ret.append(module(**input_dict))

            input_dict_lower = {
                "extended_coord": coord_ext,
                "extended_atype": atype_ext,
                "nlist": nlist,
                "mapping": mapping,
                "aparam": aparam,
                "fparam": fparam,
            }
            if test_spin:
                input_dict_lower["extended_spin"] = spin_ext

            ret_lower.append(module.forward_lower(**input_dict_lower))
        for kk in ret[0]:
            subret = []
            for rr in ret:
                if rr is not None:
                    subret.append(rr[kk])
            if len(subret):
                for ii, rr in enumerate(subret[1:]):
                    if subret[0] is None:
                        assert rr is None
                    else:
                        np.testing.assert_allclose(
                            subret[0],
                            rr,
                            err_msg=f"compare {kk} between 0 and {ii}",
                            atol=aprec,
                        )
        for kk in ret_lower[0]:
            subret = []
            for rr in ret_lower:
                if rr is not None:
                    subret.append(rr[kk])
            if len(subret):
                for ii, rr in enumerate(subret[1:]):
                    if subret[0] is None:
                        assert rr is None
                    else:
                        np.testing.assert_allclose(
                            subret[0],
                            rr,
                            err_msg=f"compare {kk} between 0 and {ii}",
                            atol=aprec,
                        )
        same_keys = set(ret[0].keys()) & set(ret_lower[0].keys())
        self.assertTrue(same_keys)
        for key in same_keys:
            for rr in ret:
                if rr[key] is not None:
                    rr1 = rr[key]
                    break
            else:
                continue
            for rr in ret_lower:
                if rr[key] is not None:
                    rr2 = rr[key]
                    break
            else:
                continue
            np.testing.assert_allclose(rr1, rr2, atol=aprec)

    def _frame(
        self, rng: np.random.Generator, *, isolated: bool = False
    ) -> dict[str, np.ndarray]:
        """Build a single frame with explicit frame, atom and Cartesian axes."""
        atype = np.array([[0, 0, 0, 1, 1]])
        if isolated:
            cell = 10.0 * np.eye(3)
            coord = 4.0 + 2.0 * rng.random((*atype.shape, 3))
        else:
            cell = rng.random((3, 3))
            cell = cell + cell.T + 5.0 * np.eye(3)
            coord = rng.random((*atype.shape, 3)) @ cell

        inputs = {"coord": coord, "box": cell[None], "atype": atype}
        if getattr(self, "test_spin", False):
            inputs["spin"] = 0.1 * rng.random(coord.shape)
        if self.expected_dim_aparam:
            inputs["aparam"] = rng.random((*atype.shape, self.expected_dim_aparam))
        if self.expected_dim_fparam:
            inputs["fparam"] = rng.random((1, self.expected_dim_fparam))
        return inputs

    def test_symmetry(self) -> None:
        """Check each symmetry against the untransformed frame."""
        from scipy.stats import (
            special_ortho_group,
        )

        rng = np.random.default_rng(GLOBAL_SEED)
        rmat = special_ortho_group.rvs(3, random_state=GLOBAL_SEED)
        module = self.forward_wrapper(self.module)
        for isolated in (True, False):
            inputs = self._frame(rng, isolated=isolated)
            original = module(**inputs)
            rotated = inputs.copy()
            if isolated:
                # Rotate the cluster within the fixed box.
                rotated["coord"] = (inputs["coord"] - 4.0) @ rmat + 4.0
            else:
                self._assert_permutation_and_translation(module, inputs, original)
                rotated["coord"] = inputs["coord"] @ rmat
                rotated["box"] = inputs["box"] @ rmat
            if "spin" in inputs:
                rotated["spin"] = inputs["spin"] @ rmat
            self._assert_rotated(original, module(**rotated), rmat)

    def _assert_permutation_and_translation(
        self,
        module: Callable[..., dict[str, np.ndarray | None]],
        inputs: dict[str, np.ndarray],
        original: dict[str, np.ndarray | None],
    ) -> None:
        """Permute all atom inputs together and independently wrap a half-cell shift."""
        perm = [1, 0, 4, 3, 2]
        reordered = inputs.copy()
        for key in ("coord", "atype", "spin", "aparam"):
            if key in inputs:
                reordered[key] = inputs[key][:, perm]
        permuted = module(**reordered)

        cell = inputs["box"]
        fractional = inputs["coord"] @ np.linalg.inv(cell)
        shifted = np.remainder(fractional + 0.5, 1.0) @ cell
        translated = module(**(inputs | {"coord": shifted}))

        for key, value in original.items():
            output = self.output_def[key]
            if value is None:
                assert permuted[key] is None
                assert translated[key] is None
                continue
            np.testing.assert_allclose(
                value[:, perm] if output.atomic else value,
                permuted[key],
                err_msg=f"compare {key} before and after permutation",
                rtol=1e-10,
                equal_nan=False,
                atol=self.aprec_dict.get("permutation", 0.0),
            )
            np.testing.assert_allclose(
                value,
                translated[key],
                err_msg=f"compare {key} before and after translation",
                rtol=1e-7,
                equal_nan=False,
                atol=self.aprec_dict.get("translation", 0.0),
            )

    def _assert_rotated(
        self,
        original: dict[str, np.ndarray | None],
        result: dict[str, np.ndarray | None],
        rmat: np.ndarray,
    ) -> None:
        for key, value in original.items():
            output = self.output_def[key]
            rotated = result[key]
            if value is None:
                assert rotated is None
                continue
            if check_deriv(output) or key in self.model_output_equivariant:
                if output.size == 3:
                    value = value @ rmat
                elif output.size == 9:
                    tensor = value.reshape(-1, 3, 3)
                    value = (rmat.T @ tensor @ rmat).reshape(value.shape)
                elif output.size == 27:
                    # The dipole derivative carries one vector and two cell axes.
                    tensor = value.reshape(-1, 3, 3, 3)
                    value = np.einsum(
                        "nijk,ia,jb,kc->nabc", tensor, rmat, rmat, rmat
                    ).reshape(value.shape)
                else:
                    raise AssertionError(
                        f"Unknown rotation for {key} of size {output.size}"
                    )
            np.testing.assert_allclose(
                value,
                rotated,
                err_msg=f"compare {key} before and after rotation",
                rtol=1e-10,
                equal_nan=False,
                atol=self.aprec_dict.get("rotation", 0.0),
            )

    @unittest.skipIf(TEST_DEVICE != "cpu" and CI, "Only test on CPU.")
    def test_smooth(self) -> None:
        """Test smooth."""
        test_spin = getattr(self, "test_spin", False)
        rng = np.random.default_rng(GLOBAL_SEED)
        epsilon = (
            1e-5
            if self.epsilon_dict.get("test_smooth", None) is None
            else self.epsilon_dict["test_smooth"]
        )
        # required prec.
        rprec = (
            1e-5
            if self.rprec_dict.get("test_smooth", None) is None
            else self.rprec_dict["test_smooth"]
        )
        aprec = (
            1e-5
            if self.aprec_dict.get("test_smooth", None) is None
            else self.aprec_dict["test_smooth"]
        )
        natoms = 10
        nf = 1
        cell = 10.0 * np.eye(3)
        atype0 = np.arange(2)
        atype1 = rng.integers(0, 2, size=natoms - 2)
        atype = np.concatenate([atype0, atype1]).reshape(natoms)
        spin = 0.1 * rng.random([natoms, 3])
        coord0 = np.array(
            [
                0.0,
                0.0,
                0.0,
                self.expected_rcut - 0.5 * epsilon,
                0.0,
                0.0,
                0.0,
                self.expected_rcut - 0.5 * epsilon,
                0.0,
                self.expected_rcut / 2 - 0.5 * epsilon,
                0.0,
                0.0,
                0.0,
                self.expected_rcut / 2 - 0.5 * epsilon,
                0.0,
            ]
        ).reshape(-1, 3)  # to test descriptors with two rcuts, e.g. DPA2/3
        coord1 = rng.random([natoms - coord0.shape[0], 3])
        coord1 = np.matmul(coord1, cell)
        coord = np.concatenate([coord0, coord1], axis=0)

        coord0 = deepcopy(coord)
        coord1 = deepcopy(coord)
        coord1[1][0] += epsilon
        coord1[3][0] += epsilon
        coord2 = deepcopy(coord)
        coord2[2][1] += epsilon
        coord2[4][1] += epsilon
        coord3 = deepcopy(coord)
        coord3[1][0] += epsilon
        coord1[3][0] += epsilon
        coord3[2][1] += epsilon
        coord2[4][1] += epsilon

        # reshape for input
        coord0 = coord0.reshape([nf, -1])
        coord1 = coord1.reshape([nf, -1])
        coord2 = coord2.reshape([nf, -1])
        coord3 = coord3.reshape([nf, -1])
        spin = spin.reshape([nf, -1])
        atype = atype.reshape([nf, -1])
        cell = cell.reshape([nf, 9])

        aparam = None
        fparam = None
        if self.module.get_dim_aparam() > 0:
            aparam = rng.random([nf, natoms, self.module.get_dim_aparam()])
        if self.module.get_dim_fparam() > 0:
            fparam = rng.random([nf, self.module.get_dim_fparam()])

        ret = []
        module = self.forward_wrapper(self.module)
        input_dict = {"atype": atype, "box": cell, "aparam": aparam, "fparam": fparam}
        if test_spin:
            input_dict["spin"] = spin
        # coord0
        input_dict["coord"] = coord0
        ret.append(module(**input_dict))
        # coord1
        input_dict["coord"] = coord1
        ret.append(module(**input_dict))
        # coord2
        input_dict["coord"] = coord2
        ret.append(module(**input_dict))
        # coord3
        input_dict["coord"] = coord3
        ret.append(module(**input_dict))

        for kk in ret[0]:
            if kk in self.output_def:
                if ret[0][kk] is None:
                    for ii in range(len(ret) - 1):
                        assert ret[ii + 1][kk] is None
                    continue
                for ii in range(len(ret) - 1):
                    np.testing.assert_allclose(
                        ret[0][kk],
                        ret[ii + 1][kk],
                        err_msg=f"compare {kk} before and after transform",
                        atol=aprec,
                        rtol=rprec,
                    )
            else:
                raise RuntimeError(f"Unknown output key: {kk}")


def _finite_difference(
    energy: Callable[[np.ndarray], float], x: np.ndarray, delta: float
) -> np.ndarray:
    """Compute the central difference of the frame energy along each input axis."""
    gradient = np.empty_like(x)
    for index in np.ndindex(x.shape):
        step = np.zeros_like(x)
        step[index] = delta
        gradient[index] = (energy(x + step) - energy(x - step)) / (2.0 * delta)
    return gradient


class AutodiffTest:
    """Test forces and virial against energy derivatives."""

    def test_autodiff(self) -> None:
        """Differentiate the energy with respect to coordinates, spins and cell."""
        inputs = self._frame(np.random.default_rng(GLOBAL_SEED))
        module = self.forward_wrapper(self.module)
        result = module(**inputs)

        def energy(**changes: np.ndarray) -> float:
            return module(**(inputs | changes))["energy"].item()

        force = -_finite_difference(lambda x: energy(coord=x), inputs["coord"], 1e-5)
        np.testing.assert_almost_equal(force, result["force"], decimal=5)
        if "spin" in inputs:
            magnetic = -_finite_difference(
                lambda s: energy(spin=s), inputs["spin"], 1e-5
            )
            np.testing.assert_almost_equal(magnetic, result["force_mag"], decimal=5)

        # V = -(dE/dh)^T h for row cell vectors. Perturb every entry of h
        # independently, including shear, at fixed fractional positions and spins.
        cell = inputs["box"]
        fractional = inputs["coord"] @ np.linalg.inv(cell)
        gradient = _finite_difference(
            lambda h: energy(box=h, coord=fractional @ h), cell, 1e-4
        )
        virial = -gradient.swapaxes(-1, -2) @ cell
        np.testing.assert_almost_equal(
            virial.reshape(1, 9), result["virial"], decimal=5
        )


class DeviceTest:
    """Compare GPU and CPU inference."""

    @unittest.skipIf(TEST_DEVICE == "cpu", "Requires a second device.")
    def test_device_consistence(self) -> None:
        """Test forward consistency between devices."""
        test_spin = getattr(self, "test_spin", False)
        nf = 1
        natoms = 5
        rng = np.random.default_rng(GLOBAL_SEED)
        coord = 4.0 * rng.random([natoms, 3]).reshape([nf, -1])
        atype = np.array([0, 0, 0, 1, 1], dtype=int).reshape([nf, -1])
        spin = 0.5 * rng.random([natoms, 3]).reshape([nf, -1])
        cell = 6.0 * np.eye(3).reshape([nf, 9])
        aparam = None
        fparam = None
        if self.module.get_dim_aparam() > 0:
            aparam = rng.random([nf, natoms, self.module.get_dim_aparam()])
        if self.module.get_dim_fparam() > 0:
            fparam = rng.random([nf, self.module.get_dim_fparam()])
        ret = []
        device_module = self.forward_wrapper(self.module)
        ref_module = self.forward_wrapper_cpu_ref(deepcopy(self.module))

        for module in [device_module, ref_module]:
            input_dict = {
                "coord": coord,
                "atype": atype,
                "box": cell,
                "aparam": aparam,
                "fparam": fparam,
            }
            if test_spin:
                input_dict["spin"] = spin
            ret.append(module(**input_dict))
        for kk in ret[0]:
            subret = []
            for rr in ret:
                if rr is not None:
                    subret.append(rr[kk])
            if len(subret):
                for ii, rr in enumerate(subret[1:]):
                    if subret[0] is None:
                        assert rr is None
                    else:
                        np.testing.assert_allclose(
                            subret[0],
                            rr,
                            err_msg=f"compare {kk} between 0 and {ii}",
                            atol=1e-10,
                        )
