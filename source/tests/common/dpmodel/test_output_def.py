# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np

from deepmd.dpmodel import (
    FittingOutputDef,
    ModelOutputDef,
    NativeOP,
    OutputVariableDef,
    fitting_check_output,
    model_check_output,
)
from deepmd.dpmodel.output_def import (
    OutputVariableCategory,
    OutputVariableOperation,
    apply_operation,
    check_var,
)


class TestDef(unittest.TestCase):
    def test_magnetic_cell_derivative_uses_cell_bucket(self) -> None:
        """Magnetic cell derivatives must participate in virial reduction."""
        model_def = ModelOutputDef(
            FittingOutputDef(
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
        )

        self.assertIn("energy_derv_c_mag", model_def.keys_derv_c())
        self.assertNotIn("energy_derv_c_mag", model_def.keys_derv_r())
        self.assertIn("energy_derv_c_mag_redu", model_def.keys_derv_c_redu())
        self.assertEqual(
            model_def.public_keys("ener")["energy_derv_c_mag_redu"][0],
            "virial_mag",
        )
        reduced_def = model_def["energy_derv_c_mag_redu"]
        self.assertEqual(reduced_def.shape, [1, 9])
        self.assertFalse(reduced_def.atomic)

    def test_model_output_def(self) -> None:
        energy = {
            "reducible": True,
            "r_differentiable": True,
            "c_differentiable": True,
        }
        fitting = FittingOutputDef(
            [
                OutputVariableDef("energy", [1], **energy),
                OutputVariableDef("energy2", [1], r_hessian=True, **energy),
                OutputVariableDef("energy3", [1], magnetic=True, **energy),
                OutputVariableDef("dos", [10], reducible=True),
                OutputVariableDef("foo", [3]),
                OutputVariableDef("gap", [13], reducible=True, intensive=True),
            ]
        )
        model = ModelOutputDef(fitting)
        energies = {"energy", "energy2", "energy3"}
        widths = dict.fromkeys(energies, 1)
        widths.update(dos=10, foo=3, gap=13)
        self.assertEqual(set(fitting.keys()), set(widths))
        for name, width in widths.items():
            for field in (fitting[name], model[name]):
                self.assertEqual(field.shape, [width])
                self.assertTrue(field.atomic)
                self.assertEqual(field.reducible, name != "foo")
                self.assertEqual(field.r_differentiable, name in energies)
                self.assertEqual(field.c_differentiable, name in energies)
                self.assertEqual(field.r_hessian, name == "energy2")
                self.assertEqual(field.magnetic, name == "energy3")
                self.assertEqual(field.intensive, name == "gap")

        category = OutputVariableCategory
        op = OutputVariableOperation
        expected = {name: ([width], category.OUT) for name, width in widths.items()}
        expected["mask"] = expected["mask_mag"] = ([1], category.OUT)
        for name in widths.keys() - {"foo"}:
            expected[f"{name}_redu"] = ([widths[name]], category.REDU)
        for name in energies:
            expected[f"{name}_derv_r"] = ([1, 3], category.DERV_R)
            expected[f"{name}_derv_c"] = ([1, 9], category.DERV_C)
            expected[f"{name}_derv_c_redu"] = ([1, 9], category.DERV_C_REDU)
        expected["energy2_derv_r_derv_r"] = ([1, 3, 3], category.DERV_R_DERV_R)
        expected["energy3_derv_r_mag"] = ([1, 3], category.DERV_R)
        expected["energy3_derv_c_mag"] = ([1, 9], category.DERV_C)
        expected["energy3_derv_c_mag_redu"] = ([1, 9], category.DERV_C_REDU)
        self.assertEqual(set(model.keys()), set(expected))
        for name, (shape, kind) in expected.items():
            with self.subTest(name=name):
                field = model[name]
                self.assertEqual(field.name, name)
                self.assertEqual(field.shape, shape)
                self.assertEqual(field.atomic, not name.endswith("_redu"))
                self.assertEqual(field.category, kind)
                self.assertEqual(bool(field.category & op.REDU), name.endswith("_redu"))
                self.assertEqual(bool(field.category & op.DERV_R), "_derv_r" in name)
                self.assertEqual(bool(field.category & op.DERV_C), "_derv_c" in name)
                self.assertEqual(
                    bool(field.category & op._SEC_DERV_R),
                    name.endswith("_derv_r_derv_r"),
                )

        # A coordinate derivative can be taken twice. Cell derivatives and
        # reductions can only be applied once, including on magnetic channels.
        for name in energies:
            self.assertEqual(apply_operation(model[name], op.REDU), category.REDU)
            for suffix in ("", "_mag") if name == "energy3" else ("",):
                dr = model[f"{name}_derv_r{suffix}"]
                dc = model[f"{name}_derv_c{suffix}"]
                self.assertEqual(apply_operation(model[name], op.DERV_R), dr.category)
                self.assertEqual(apply_operation(model[name], op.DERV_C), dc.category)
                self.assertEqual(apply_operation(dc, op.REDU), category.DERV_C_REDU)
                self.assertEqual(apply_operation(dr, op.DERV_R), category.DERV_R_DERV_R)
        for name, (_, kind) in expected.items():
            if kind in (category.REDU, category.DERV_C_REDU):
                with self.assertRaisesRegex(ValueError, "has been applied"):
                    apply_operation(model[name], op.REDU)
            if kind == category.DERV_C:
                with self.assertRaisesRegex(ValueError, "has been applied"):
                    apply_operation(model[name], op.DERV_C)
        with self.assertRaisesRegex(ValueError, "applied twice"):
            apply_operation(model["energy2_derv_r_derv_r"], op.DERV_R)

    def test_variable_requirements(self) -> None:
        field = OutputVariableDef("energy", [1], r_differentiable=True)
        self.assertTrue(field.r_differentiable)
        self.assertFalse(field.reducible)
        for options, message in (
            ({"c_differentiable": True}, "requires r_differentiable"),
            ({"reducible": True, "atomic": False}, "should be atomic"),
            ({"intensive": True}, "should be reducible"),
            ({"r_hessian": True, "r_differentiable": True}, "only reducible"),
            ({"r_hessian": True, "reducible": True}, "only r_differentiable"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                OutputVariableDef("energy", [1], **options)

    def test_model_decorator(self) -> None:
        class Model(NativeOP):
            def output_def(self) -> ModelOutputDef:
                energy = OutputVariableDef(
                    "energy",
                    [1],
                    reducible=True,
                    r_differentiable=True,
                    c_differentiable=True,
                )
                return ModelOutputDef(FittingOutputDef([energy]))

            def call(self, outputs: dict) -> dict:
                return outputs

        nf, nloc, nall = 2, 3, 4
        outputs = {
            "energy": np.zeros((nf, nloc, 1)),
            "energy_redu": np.zeros((nf, 1)),
            "energy_derv_r": np.zeros((nf, nall, 1, 3)),
            "energy_derv_c": np.zeros((nf, nall, 1, 9)),
        }
        checked = model_check_output(Model)
        self.assertIs(checked, Model)
        model = checked()
        self.assertIs(model(outputs), outputs)
        for key, shape in (
            ("energy_redu", (nf, nloc, 1)),
            ("energy_redu", (nf, 2)),
            ("energy_derv_r", (nf, nloc, 1)),
            ("energy_derv_r", (nf, nloc, 1, 3, 3)),
            ("energy_derv_r", (nf, nloc, 1, 4)),
            ("energy_derv_c", (nf, nall, 1, 3)),
        ):
            with self.assertRaisesRegex(ValueError, "not matching"):
                model({**outputs, key: np.zeros(shape)})
        del outputs["energy_derv_r"]
        with self.assertRaisesRegex(KeyError, "energy_derv_r"):
            model(outputs)

    def test_fitting_decorator(self) -> None:
        class Fitting(NativeOP):
            def output_def(self) -> FittingOutputDef:
                return FittingOutputDef([OutputVariableDef("energy", [1])])

            def call(self, energy: np.ndarray) -> dict:
                return {"energy": energy}

        checked = fitting_check_output(Fitting)
        self.assertIs(checked, Fitting)
        fitting = checked()
        energy = np.zeros((2, 3, 1))
        self.assertIs(fitting(energy)["energy"], energy)
        for shape in ((2, 1), (2, 3, 2)):
            with self.assertRaisesRegex(ValueError, "not matching"):
                fitting(np.zeros(shape))

    def test_check_var(self) -> None:
        for atomic, prefix in ((True, (2, 3)), (False, (2,))):
            for width, actual in ((3, 3), (-1, 8)):
                definition = OutputVariableDef("foo", [2, width], atomic=atomic)
                check_var(np.zeros((*prefix, 2, actual)), definition)
                with self.assertRaisesRegex(ValueError, "length not matching"):
                    check_var(np.zeros((*prefix, 4, 5, 6)), definition)
                with self.assertRaisesRegex(ValueError, "shape not matching"):
                    check_var(np.zeros((*prefix, 4, 5)), definition)

    def test_squeeze(self) -> None:
        for shape, expected in (
            ([], []),
            ([1], []),
            ([1, 1], [1]),
            ([1, 3], [3]),
            ([3, 3], [3, 3]),
        ):
            field = OutputVariableDef("foo", shape)
            field.squeeze(0)
            self.assertEqual(field.shape, expected)
