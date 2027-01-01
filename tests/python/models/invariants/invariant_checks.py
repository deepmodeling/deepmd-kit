# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from functools import (
    partial,
)
from typing import (
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.fitting.projection.site_outputs import (
    check_deriv,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.execution.search.dense import (
    DefaultNeighborList,
    extend_input_and_build_neighbor_list,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.tensors.transfer import (
    to_torch_tensor,
)
from tests.cases.data.graphs import (
    FixedNeighbors,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.support.numerics.derivatives import (
    _finite_difference,
    assert_derivative,
)


def predict(
    module: torch.nn.Module, device: torch.device, **inputs: Any
) -> dict[str, np.ndarray | None]:
    tensors = {
        name: to_torch_tensor(value, device=device)
        if isinstance(value, np.ndarray)
        else value
        for name, value in inputs.items()
    }
    output = forward_graph(module, **tensors)
    return {name: to_numpy_array(value) for name, value in output.items()}


class ModelChecks:
    """Check model metadata, geometry and physical symmetries."""

    module: torch.nn.Module
    restored: torch.nn.Module
    expected_model_output_type: list[str]
    model_output_equivariant: list[str]
    aprec_dict: dict[str, float]
    epsilon_dict: dict[str, float]
    has_spin = False

    @staticmethod
    def _assert_predictions(
        expected: dict[str, np.ndarray | None],
        actual: dict[str, np.ndarray | None],
        atol: float = 0.0,
    ) -> None:
        assert expected.keys() == actual.keys()
        for key, value in expected.items():
            if value is None:
                assert actual[key] is None, key
            else:
                assert np.isfinite(value).all(), key
                np.testing.assert_allclose(
                    value,
                    actual[key],
                    atol=atol,
                    equal_nan=False,
                    strict=True,
                    err_msg=key,
                )

    @pytest.mark.cpu_ci
    def test_metadata(self) -> None:
        options = self.param[2]
        has_charge = options.get("add_chg_spin_ebd", False)
        for module in (self.module, self.restored):
            assert module.get_type_map() == self.expected_type_map
            assert module.get_rcut() == self.expected_rcut
            assert module.get_dim_fparam() == self.expected_dim_fparam
            assert module.get_dim_aparam() == self.expected_dim_aparam
            assert module.get_sel_type() == self.expected_sel_type
            assert module.is_aparam_nall() == self.expected_aparam_nall
            assert module.get_nnei() == sum(self.expected_sel)
            assert module.get_ntypes() == len(self.expected_type_map)
            assert module.has_message_passing() == self.expected_has_message_passing
            assert module.model_output_type() == self.expected_model_output_type
            assert module.has_spin() == self.has_spin
            assert module.has_chg_spin_ebd() is has_charge
            assert module.get_dim_chg_spin() == (2 if has_charge else 0)
            assert module.get_default_chg_spin() == options.get("default_chg_spin")
            assert module.get_intensive() is False
            if "band_prop" in self.expected_model_output_type:
                assert module.get_var_name() == "band_prop"
                assert module.get_task_dim() == 3
            else:
                assert module.get_var_name() is None
                with pytest.raises(NotImplementedError):
                    module.get_task_dim()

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
        if self.has_spin:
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
        return predict(model, default_device(), **inputs, neighbor_list=neighbors)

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
        options = {}
        if "spin" not in inputs:
            self.module.restore_neighborhood(True)
            self.restored.restore_neighborhood(True)
            options["neighbor_list"] = DefaultNeighborList()
        atol = self.aprec_dict.get("test_forward", 0.0)
        evaluate = partial(predict, self.module, default_device())
        expected = evaluate(**inputs, **options)
        for key, value in expected.items():
            if value is None:
                continue
            leading = (nframes,)
            if self.output_def[key].atomic:
                leading += (inputs["atype"].shape[1],)
            assert value.shape[: len(leading)] == leading, key
            if not empty:
                np.testing.assert_allclose(
                    value[0], value[2], atol=atol, err_msg=f"repeated frames: {key}"
                )
        if not empty:
            assert any(
                not np.allclose(value[0], value[1], rtol=1e-10, atol=1e-12)
                for value in expected.values()
                if value is not None
            ), "The displaced frame must change a physical prediction"
            single = evaluate(**{k: v[1:2] for k, v in inputs.items()}, **options)
            middle = {k: None if v is None else v[1:2] for k, v in expected.items()}
            self._assert_predictions(single, middle, atol)
            nlist = rng.permutation(nlist, axis=-1)

        # The restored model builds its own neighborhood. The original
        # ranks the same physical images from shuffled candidate rows.
        self._assert_predictions(
            expected,
            predict(self.restored, default_device(), **inputs, **options),
            atol,
        )
        neighbors = FixedNeighbors(coord, atype, nlist, mapping, selected=False)
        self._assert_predictions(
            expected, self._external_prediction(self.module, inputs, neighbors), atol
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
            if not self.has_spin:
                cell = cell + cell.T
            cell = cell + 5.0 * np.eye(3)
            coord = rng.random((*atype.shape, 3)) @ cell

        inputs = {"coord": coord, "box": cell[None], "atype": atype}
        if self.has_spin:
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
        module = partial(predict, self.module, default_device())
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
        # Like-species pairs remain active when unlike pairs are excluded.
        atype = np.array([0, 0, 0, 0, 0, 1, 0, 0, 1, 0])
        natoms = len(atype)
        spin = 0.1 * rng.random((natoms, 3))
        # The opposite image must stay outside as the direct pair leaves.
        cell = (2 * self.expected_rcut + 2.0) * np.eye(3)
        coord = np.zeros((4, natoms, 3))
        coord[:, 5:] = rng.random((natoms - 5, 3)) @ cell
        # Rows 1 and 3 move along x, rows 2 and 4 along y. DPA2 and DPA3
        # use distinct cutoffs for the two neighborhoods.
        radii = np.array([self.expected_rcut, self.expected_rcut / 2])
        for frame, (dx, dy) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
            coord[frame, [1, 3], 0] = radii + (dx - 0.5) * epsilon
            coord[frame, [2, 4], 1] = radii + (dy - 0.5) * epsilon

        inputs = {"atype": atype[None], "box": cell.reshape(1, 9)}
        if self.has_spin:
            inputs["spin"] = spin.reshape(1, -1)
        if self.expected_dim_aparam:
            inputs["aparam"] = rng.random((1, natoms, self.expected_dim_aparam))
        if self.expected_dim_fparam:
            inputs["fparam"] = rng.random((1, self.expected_dim_fparam))

        batch = {key: value.repeat(4, axis=0) for key, value in inputs.items()}
        output = predict(
            self.module, default_device(), coord=coord.reshape(4, -1), **batch
        )
        for key, value in output.items():
            assert key in self.output_def
            if value is not None:
                np.testing.assert_allclose(
                    value[1:],
                    np.broadcast_to(value[0], value[1:].shape),
                    err_msg=f"Discontinuity at cutoff in {key}",
                    atol=self.aprec_dict.get("test_smooth", 1e-5),
                    rtol=1e-5,
                    equal_nan=False,
                )


class AutodiffTest:
    """Test forces and virial against energy derivatives."""

    def test_autodiff(self) -> None:
        """Differentiate the energy with respect to coordinates, spins and cell."""
        inputs = self._frame(np.random.default_rng(GLOBAL_SEED))
        module = partial(predict, self.module, default_device())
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

        force = -_finite_difference(lambda x: energy(coord=x), inputs["coord"], 1e-5)
        assert_derivative("force", result["force"], force, atol=1e-6)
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
            assert_derivative("force_mag", result["force_mag"], magnetic, atol=1e-6)

        # V = -(dE/dh)^T h for row cell vectors. Perturb every entry of h
        # independently, including shear, at fixed fractional positions and spins.
        cell = inputs["box"]
        fractional = inputs["coord"] @ np.linalg.inv(cell)
        gradient = _finite_difference(
            lambda h: energy(box=h, coord=fractional @ h), cell, 1e-4
        )
        virial = -gradient.swapaxes(-1, -2) @ cell
        assert_derivative("virial", result["virial"], virial.reshape(1, 9), atol=1e-6)
