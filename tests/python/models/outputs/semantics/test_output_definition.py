# SPDX-License-Identifier: LGPL-3.0-or-later
"""Output requests and axis conventions across physical heads."""

import numpy as np
import pytest

from deepmd.dpmodel.fitting.projection.site_outputs import (
    FittingOutputDef,
    ModelOutputDef,
    OutputVariableCategory,
    OutputVariableDef,
    translate_output,
)


def test_spin_energy_responses() -> None:
    """Spin and positions share one cell response and distinct vector fields."""
    fitting = FittingOutputDef(
        [
            OutputVariableDef(
                "energy",
                [1],
                reducible=True,
                r_differentiable=True,
                c_differentiable=True,
                magnetic=True,
            )
        ]
    )
    model = ModelOutputDef(fitting)
    prediction = model.translated("ener", hessian=True)
    assert prediction["force_mag"].category == OutputVariableCategory.DERV_R_MAG
    assert {key for key, field in prediction.items() if field.is_frame_output()} == {
        "energy",
        "force",
        "force_mag",
        "virial",
        "mask_mag",
        "hessian",
    }
    assert prediction["hessian"].inference_shape(2, 4, 0) == [2, 12, 12]
    assert not prediction["hessian"].atomic
    assert "hessian" not in model.translated("ener")
    request = fitting.request(frozenset({"force_mag"}), "ener", magnetic=True)
    assert request.magnetic and request.needs_reduction and not request.spatial
    atoms = fitting.request(frozenset({"atom_energy"}), "ener")
    assert atoms.atomic and not atoms.needs_reduction
    curvature = fitting.request(frozenset({"hvp"}), "ener", second_derivatives=True)
    assert curvature.second and curvature.spatial and not curvature.force
    assert not fitting.request(frozenset({"hvp"}), "ener").spatial


def test_tensor_derivative_axes() -> None:
    """A single atom and a single frame retain both axes of a vector derivative."""
    fitting = FittingOutputDef(
        [
            OutputVariableDef(
                "dipole",
                [3],
                reducible=True,
                r_differentiable=True,
                c_differentiable=True,
            )
        ]
    )
    model = ModelOutputDef(fitting)
    values = np.arange(9).reshape(1, 1, 3, 3)
    prediction = translate_output(
        model,
        {"dipole_derv_r": values, "dipole_redu": values.sum(axis=(1, 2))},
        "dipole",
    )
    np.testing.assert_array_equal(prediction["force"], values)
    assert prediction["global_dipole"].shape == (1, 3)
    assert model.translated("dipole")["atom_virial"].inference_shape(2, 5, 0) == [
        2,
        5,
        3,
        9,
    ]
    assert fitting.request(frozenset({"global_dipole"}), "dipole").reduced
    assert fitting.request(frozenset({"dipole"}), "property").reduced


def test_query_axes() -> None:
    """A scalar density and its mask follow the grid independently of atom count."""
    fields = ModelOutputDef(
        FittingOutputDef([OutputVariableDef("density", [1], query=True)])
    ).translated("density")
    for name in ("density", "mask"):
        assert fields[name].inference_shape(2, 4, 7) == [2, 7]


def test_variable_requirements() -> None:
    for options, message in (
        ({"c_differentiable": True}, "requires r_differentiable"),
        ({"reducible": True, "atomic": False}, "should be atomic"),
        ({"intensive": True}, "should be reducible"),
        ({"r_hessian": True, "r_differentiable": True}, "only for reducible"),
        ({"r_hessian": True, "reducible": True}, "requires r_differentiable"),
    ):
        with pytest.raises(ValueError, match=message):
            OutputVariableDef("energy", [1], **options)


def test_fitting_components() -> None:
    """Dynamic trailing widths leave preceding components and rank constrained."""
    fitting = FittingOutputDef([OutputVariableDef("feature", [2, -1])])
    fitting.check_output({"feature": np.zeros((2, 3, 2, 8))})
    with pytest.raises(ValueError, match=r"2 leading axes.*feature.*\(2, 3, 2, 8, 6\)"):
        fitting.check_output({"feature": np.zeros((2, 3, 2, 8, 6))})
    with pytest.raises(ValueError, match=r"shape \[2, -1\] for feature, got \[4, 5\]"):
        fitting.check_output({"feature": np.zeros((2, 3, 4, 5))})
