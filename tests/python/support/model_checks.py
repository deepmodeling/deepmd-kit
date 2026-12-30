# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import numpy as np
import pytest

from deepmd.dpmodel.neighbor.default import (
    DefaultNeighborList,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
)
from deepmd.dpmodel.output_def import (
    check_deriv,
)

from ...cases.data.graphs import (
    FixedNeighbors,
)
from ...cases.seed import (
    GLOBAL_SEED,
)


class ModelTestCase:
    """Physical output and geometry checks shared by full models."""

    expected_type_map: list[str]
    expected_rcut: float
    expected_dim_fparam: int
    expected_dim_aparam: int
    expected_sel_type: list[int]
    expected_aparam_nall: bool
    expected_model_output_type: list[str]
    model_output_equivariant: list[str]
    expected_sel: list[int]
    expected_has_message_passing: bool
    forward_wrapper: Callable[[Any], Any]
    aprec_dict: dict[str, float]
    rprec_dict: dict[str, float]
    epsilon_dict: dict[str, float]
    test_spin = False

    @pytest.mark.cpu_ci
    def test_metadata(self) -> None:
        """Model metadata survives serialization."""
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

            self.assertEqual(module.has_spin(), self.test_spin)

        assert isinstance(self.module.has_chg_spin_ebd(), bool)
        assert isinstance(self.module.get_dim_chg_spin(), int)
        dcs = self.module.get_default_chg_spin()
        assert dcs is None or len(dcs) == self.module.get_dim_chg_spin()

        vn = self.module.get_var_name()
        assert vn is None or isinstance(vn, str)
        assert isinstance(self.module.get_intensive(), bool)
        if vn is None:
            with self.assertRaises(NotImplementedError):
                self.module.get_task_dim()
        else:
            assert isinstance(self.module.get_task_dim(), int)

    def _batch(
        self, rng: np.random.Generator, nframes: int, *, empty: bool = False
    ) -> dict[str, np.ndarray]:
        """Repeat a periodic frame with matching atomic and frame parameters."""
        atype = np.array([[0, 0, 0, 1, 1]], dtype=int)
        if empty:
            atype = atype[:, :0]
        natoms = atype.shape[1]
        coord = 4.0 * rng.random((1, natoms, 3))
        spin = 0.5 * rng.random((1, natoms * 3))
        inputs = {
            "coord": coord if empty else coord.reshape(1, -1),
            "atype": atype,
            "box": 6.0 * np.eye(3).reshape(1, 9),
        }
        if self.test_spin:
            inputs["spin"] = spin
        if self.expected_dim_aparam:
            inputs["aparam"] = rng.random((1, natoms, self.expected_dim_aparam))
        if self.expected_dim_fparam:
            inputs["fparam"] = rng.random((1, self.expected_dim_fparam))
        return {key: value.repeat(nframes, axis=0) for key, value in inputs.items()}

    def test_forward(self) -> None:
        """Keep the first and last frames equal around a displaced middle frame."""
        self._check_forward(empty=False)

    def test_zero_forward(self) -> None:
        """Preserve the frame axis when there are no local or extended atoms."""
        self._check_forward(empty=True)

    def _external_prediction(
        self, model: Any, inputs: dict[str, Any], neighbors: FixedNeighbors
    ) -> dict[str, np.ndarray]:
        return self.forward_wrapper(model)(**inputs, neighbor_list=neighbors)

    def _check_forward(self, *, empty: bool) -> None:
        nframes = 1 if empty else 3
        rng = np.random.default_rng(GLOBAL_SEED)
        inputs = self._batch(rng, nframes, empty=empty)
        if not empty:
            inputs["coord"][1, 0] += 0.75
        coord, atype, mapping, nlist = extend_input_and_build_neighbor_list(
            inputs["coord"],
            inputs["atype"],
            self.expected_rcut + 1.0 if "spin" in inputs else self.expected_rcut,
            self.expected_sel,
            mixed_types=self.module.mixed_types(),
            box=inputs["box"],
        )
        options = {} if "spin" in inputs else {"neighbor_list": DefaultNeighborList()}
        atol = self.aprec_dict.get("test_forward", 0.0)
        model, restored = self.modules_to_test
        predict = self.forward_wrapper(model)
        expected = predict(**inputs, **options)
        for key, value in expected.items():
            if value is None:
                continue
            leading = (nframes,)
            if self.output_def[key].atomic:
                leading += (inputs["atype"].shape[1],)
            self.assertEqual(value.shape[: len(leading)], leading, key)
            if not empty:
                np.testing.assert_allclose(
                    value[0], value[2], atol=atol, err_msg=f"repeated frames: {key}"
                )
        if not empty:
            self.assertTrue(
                any(
                    not np.allclose(value[0], value[1], rtol=1e-10, atol=1e-12)
                    for value in expected.values()
                    if value is not None
                ),
                "The displaced frame must change a physical prediction",
            )
            single = predict(**{k: v[1:2] for k, v in inputs.items()}, **options)
            middle = {k: None if v is None else v[1:2] for k, v in expected.items()}
            self._assert_predictions(single, middle, atol)
            nlist = rng.permutation(nlist, axis=-1)

        # The restored model builds its own neighborhood. The original evaluates
        # the same periodic images in a different slot order.
        self._assert_predictions(
            expected, self.forward_wrapper(restored)(**inputs, **options), atol
        )
        neighbors = FixedNeighbors(coord, atype, nlist, mapping)
        self._assert_predictions(
            expected, self._external_prediction(model, inputs, neighbors), atol
        )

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
        if self.test_spin:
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

    @pytest.mark.cpu_ci
    def test_smooth(self) -> None:
        """Cross the outer and inner cutoffs along each axis and both together."""
        rng = np.random.default_rng(GLOBAL_SEED)
        epsilon = self.epsilon_dict.get("test_smooth", 1e-5)
        natoms = 10
        atype = np.concatenate((np.arange(2), rng.integers(0, 2, size=natoms - 2)))
        spin = 0.1 * rng.random((natoms, 3))
        cell = 10.0 * np.eye(3)
        coord = np.zeros((4, natoms, 3))
        coord[:, 5:] = rng.random((natoms - 5, 3)) @ cell
        # Rows 1 and 3 move along x, rows 2 and 4 along y. DPA2 and DPA3
        # use distinct cutoffs for the two neighborhoods.
        radii = np.array([self.expected_rcut, self.expected_rcut / 2])
        for frame, (dx, dy) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
            coord[frame, [1, 3], 0] = radii + (dx - 0.5) * epsilon
            coord[frame, [2, 4], 1] = radii + (dy - 0.5) * epsilon

        inputs = {"atype": atype[None], "box": cell.reshape(1, 9)}
        if self.test_spin:
            inputs["spin"] = spin.reshape(1, -1)
        if self.expected_dim_aparam:
            inputs["aparam"] = rng.random((1, natoms, self.expected_dim_aparam))
        if self.expected_dim_fparam:
            inputs["fparam"] = rng.random((1, self.expected_dim_fparam))

        batch = {key: value.repeat(4, axis=0) for key, value in inputs.items()}
        output = self.forward_wrapper(self.module)(coord=coord.reshape(4, -1), **batch)
        for key, value in output.items():
            self.assertIn(key, self.output_def)
            if value is not None:
                np.testing.assert_allclose(
                    value[1:],
                    np.broadcast_to(value[0], value[1:].shape),
                    err_msg=f"Discontinuity at cutoff in {key}",
                    atol=self.aprec_dict.get("test_smooth", 1e-5),
                    rtol=self.rprec_dict.get("test_smooth", 1e-5),
                    equal_nan=False,
                )


def _finite_difference(
    energy: Callable[[np.ndarray], np.ndarray], x: np.ndarray, delta: float
) -> np.ndarray:
    """Batch all positive and negative displacements of a single frame."""
    step = np.eye(x.size, dtype=x.dtype).reshape(-1, *x.shape[1:]) * delta
    plus, minus = np.split(energy(np.concatenate((x + step, x - step))), 2)
    return ((plus - minus) / (2.0 * delta)).reshape(x.shape)


class AutodiffTest:
    """Test forces and virial against energy derivatives."""

    def test_autodiff(self) -> None:
        """Differentiate the energy with respect to coordinates, spins and cell."""
        inputs = self._frame(np.random.default_rng(GLOBAL_SEED))
        module = self.forward_wrapper(self.module)
        result = module(**inputs)

        def energy(**changes: np.ndarray) -> np.ndarray:
            nframes = len(next(iter(changes.values())))
            repeated = {
                key: value.repeat(nframes, axis=0)
                for key, value in inputs.items()
                if key not in changes
            }
            return module(**repeated, **changes, request=frozenset({"energy"}))[
                "energy"
            ]

        def check_derivative(key: str, reference: np.ndarray) -> None:
            # The signal must exceed the absolute finite-difference tolerance
            # so a disconnected branch cannot pass with an all-zero derivative.
            atol = 1e-6
            self.assertGreater(np.max(np.abs(reference)), atol, key)
            np.testing.assert_allclose(
                reference, result[key], rtol=0, atol=atol, equal_nan=False, err_msg=key
            )

        force = -_finite_difference(lambda x: energy(coord=x), inputs["coord"], 1e-5)
        check_derivative("force", force)
        if "spin" in inputs:

            def magnetic_force(step: float) -> np.ndarray:
                return -_finite_difference(
                    lambda s: energy(spin=s), inputs["spin"], step
                )

            # The energy can vary sharply with spin for closely spaced real
            # and virtual sites. Richardson extrapolation cancels the leading
            # quadratic truncation error in the central difference.
            step = 1e-5
            magnetic = (4 * magnetic_force(step / 2) - magnetic_force(step)) / 3
            check_derivative("force_mag", magnetic)

        # V = -(dE/dh)^T h for row cell vectors. Perturb every entry of h
        # independently, including shear, at fixed fractional positions and spins.
        cell = inputs["box"]
        fractional = inputs["coord"] @ np.linalg.inv(cell)
        gradient = _finite_difference(
            lambda h: energy(box=h, coord=fractional @ h), cell, 1e-4
        )
        virial = -gradient.swapaxes(-1, -2) @ cell
        check_derivative("virial", virial.reshape(1, 9))
