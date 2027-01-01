# SPDX-License-Identifier: LGPL-3.0-or-later
import itertools
import unittest

import numpy as np

from deepmd.dpmodel.fitting import (
    InvarFitting,
)

from ....cases.models.fitting import (
    DIM_DESCRPT,
    fitting_inputs,
)
from ....cases.seed import (
    GLOBAL_SEED,
)


class TestInvarFitting(unittest.TestCase):
    def test_roundtrip_and_type_mask(self) -> None:
        rng = np.random.default_rng(GLOBAL_SEED)
        descriptor, atype = fitting_inputs()
        nf, nloc = atype.shape
        for mixed, width, nfp, nap, excluded in (
            (True, 1, 0, 0, []),
            (True, 2, 0, 0, [1]),
            (False, 2, 3, 0, [0]),
            (True, 1, 0, 4, [0]),
            (False, 1, 3, 4, [1]),
            (True, 2, 3, 4, []),
        ):
            fitting = InvarFitting(
                "energy",
                2,
                DIM_DESCRPT,
                width,
                neuron=[6, 6],
                numb_fparam=nfp,
                numb_aparam=nap,
                mixed_types=mixed,
                exclude_types=excluded,
                seed=GLOBAL_SEED,
            )
            restored = InvarFitting.deserialize(fitting.serialize())
            params = {
                "fparam": rng.normal(size=(nf, nfp)) if nfp else None,
                "aparam": rng.normal(size=(nf, nloc, nap)) if nap else None,
            }
            expected = fitting(descriptor, atype, **params)["energy"]
            actual = restored(descriptor, atype, **params)["energy"]
            self.assertEqual(actual.shape, (*atype.shape, width))
            np.testing.assert_allclose(actual, expected)
            self.assertEqual(set(restored.get_sel_type()), {0, 1} - set(excluded))
            if excluded:
                np.testing.assert_allclose(actual[np.isin(atype, excluded)], 0.0)

    def test_input_configuration(self) -> None:
        for options, field in (
            ({"neuron": [4, 0, 4]}, "neuron"),
            ({"default_fparam": [1.0]}, "default_fparam"),
            ({"numb_fparam": 1, "default_fparam": [[1.0]]}, "default_fparam"),
            ({"numb_fparam": 2, "default_fparam": [1.0, np.bool_(False)]}, "real"),
            ({"numb_fparam": 1, "default_fparam": [np.complex64(1j)]}, "real"),
            ({"numb_fparam": 1, "default_fparam": [1e7]}, "finite in float16"),
            ({"bias_atom": np.zeros((2, 2))}, "bias_atom_e"),
        ):
            with self.assertRaisesRegex(ValueError, field):
                InvarFitting("energy", 2, 5, 1, precision="float16", **options)
        linear = InvarFitting("energy", 2, 5, 1, neuron=[], default_fparam=[])
        self.assertEqual(linear.get_default_fparam(), [])

    def test_input_dimensions(self) -> None:
        fitting = InvarFitting(
            "energy", 2, 5, 1, numb_fparam=3, numb_aparam=4, seed=GLOBAL_SEED
        )
        atype = np.array([[0, 1]])
        descriptor = np.ones((*atype.shape, 5))
        fparam = np.ones((1, 3))
        aparam = np.ones((*atype.shape, 4))
        with self.assertRaisesRegex(ValueError, "Expected descriptor width 5, got 4"):
            fitting(descriptor[..., :-1], atype, fparam=fparam, aparam=aparam)
        with self.assertRaisesRegex(ValueError, "input fparam"):
            fitting(descriptor, atype, fparam=fparam[..., :-1], aparam=aparam)
        with self.assertRaisesRegex(ValueError, "input aparam"):
            fitting(descriptor, atype, fparam=fparam, aparam=aparam[..., :-1])


# Shared and per-type networks can reference a static table, a per-frame
# reference, or per-atom inputs. Mask-only aparam leaves the table static.
VACUUM_CONDITIONING = [
    (True, 0, 0, 0, False),
    (False, 0, 0, 2, False),
    (True, 2, 0, 2, False),
    (False, 2, 0, 0, False),
    (True, 0, 1, 0, False),
    (False, 0, 1, 2, False),
    (True, 2, 1, 2, False),
    (False, 2, 1, 0, False),
    (True, 0, 1, 2, True),
    (False, 2, 1, 0, True),
]


class TestVacuumRef(unittest.TestCase):
    """``vacuum_ref`` references every atom to the isolated atom of its type."""

    ntypes, nd, nf, nloc = 3, 8, 2, 5

    def setUp(self) -> None:
        self.rng = np.random.default_rng(GLOBAL_SEED)
        self.descriptor = self.rng.normal(size=(self.nf, self.nloc, self.nd))
        self.vacuum = self.rng.normal(size=(self.ntypes, self.nd))
        self.atype = self.rng.integers(0, self.ntypes, size=(self.nf, self.nloc))
        self.atype[0, : self.ntypes] = np.arange(self.ntypes)
        self.bias = self.rng.normal(size=(self.ntypes, 1))

    def build(self, vacuum_ref: bool, **kwargs) -> InvarFitting:
        ft = InvarFitting(
            "energy",
            self.ntypes,
            self.nd,
            1,
            neuron=[6, 6],
            bias_atom=self.bias,
            vacuum_ref=vacuum_ref,
            seed=GLOBAL_SEED,
            **kwargs,
        )
        if ft.dim_case_embd > 0:
            ft.set_case_embd(1)
        return ft

    def params(self, nfp: int, nap: int) -> dict:
        return {
            "fparam": self.rng.normal(size=(self.nf, nfp)) if nfp else None,
            "aparam": self.rng.normal(size=(self.nf, self.nloc, nap)) if nap else None,
        }

    def test_isolated_atom_bias_and_reference_subtraction(self) -> None:
        for mixed_types, nfp, nap, ncase, mask in VACUUM_CONDITIONING:
            ft_ref = self.build(
                False,
                mixed_types=mixed_types,
                numb_fparam=nfp,
                numb_aparam=nap,
                dim_case_embd=ncase,
                use_aparam_as_mask=mask,
            )
            ft_vac = InvarFitting.deserialize(
                {**ft_ref.serialize(), "vacuum_ref": True}
            )
            params = self.params(nfp, nap)
            if nap and nfp and not mask:
                isolated_inputs = self.rng.normal(size=self.descriptor.shape)
                vacuum = isolated_inputs
            else:
                isolated_inputs = self.vacuum[self.atype]
                vacuum = self.vacuum
            isolated = ft_vac(
                isolated_inputs,
                self.atype,
                vacuum_descriptor=vacuum,
                **params,
            )["energy"]
            np.testing.assert_allclose(
                isolated, self.bias[self.atype], rtol=1e-10, atol=1e-10
            )
            out = ft_vac(
                self.descriptor, self.atype, vacuum_descriptor=vacuum, **params
            )["energy"]
            expected = (
                ft_ref(self.descriptor, self.atype, **params)["energy"]
                - ft_ref(isolated_inputs, self.atype, **params)["energy"]
                + self.bias[self.atype]
            )
            np.testing.assert_allclose(out, expected, rtol=1e-10, atol=1e-10)
            if mask:
                params["aparam"] = np.zeros_like(params["aparam"])
                np.testing.assert_array_equal(
                    ft_vac(
                        self.descriptor, self.atype, vacuum_descriptor=vacuum, **params
                    )["energy"],
                    out,
                )

    def test_vacuum_descriptor_required(self) -> None:
        ft = self.build(True)
        with self.assertRaises(ValueError):
            ft(self.descriptor, self.atype)
        with self.assertRaises(ValueError):
            ft(self.descriptor, self.atype, vacuum_descriptor=self.vacuum[:, :-1])

    def test_fold_vacuum_reference(self) -> None:
        for mixed_types, ncase in itertools.product([True, False], [0, 2]):
            ft = self.build(True, mixed_types=mixed_types, dim_case_embd=ncase)
            expected = ft(self.descriptor, self.atype, vacuum_descriptor=self.vacuum)
            ft.fold_vacuum_reference(self.vacuum)
            self.assertFalse(ft.vacuum_ref)
            np.testing.assert_allclose(
                ft(self.descriptor, self.atype)["energy"],
                expected["energy"],
                rtol=1e-10,
                atol=1e-10,
            )
        # a conditioned fitting stores the table and references from it; the
        # table is a deployment constant that serialization leaves out and a
        # type-map change drops
        ft = self.build(True, numb_aparam=1, type_map=["O", "H", "B"])
        aparam = self.rng.normal(size=(self.nf, self.nloc, 1))
        expected = ft(
            self.descriptor, self.atype, aparam=aparam, vacuum_descriptor=self.vacuum
        )
        ft.fold_vacuum_reference(self.vacuum)
        self.assertTrue(ft.vacuum_ref)
        self.assertFalse(ft.needs_vacuum_descriptor())
        np.testing.assert_allclose(
            ft(self.descriptor, self.atype, aparam=aparam)["energy"],
            expected["energy"],
            rtol=1e-10,
            atol=1e-10,
        )
        restored = InvarFitting.deserialize(ft.serialize())
        self.assertTrue(restored.needs_vacuum_descriptor())
        np.testing.assert_allclose(
            restored(
                self.descriptor,
                self.atype,
                aparam=aparam,
                vacuum_descriptor=self.vacuum,
            )["energy"],
            expected["energy"],
            rtol=1e-10,
            atol=1e-10,
        )
        ft.change_type_map(["B", "O", "H"])
        self.assertTrue(ft.needs_vacuum_descriptor())

    def test_serialization(self) -> None:
        data = self.build(True).serialize()
        self.assertTrue(data["vacuum_ref"])
        self.assertTrue(InvarFitting.deserialize(data).vacuum_ref)
        # a dictionary of the previous version carries no key
        older = {k: v for k, v in data.items() if k != "vacuum_ref"}
        self.assertFalse(InvarFitting.deserialize({**older, "@version": 4}).vacuum_ref)

    def test_atom_ener_is_exclusive(self) -> None:
        self.assertTrue(self.build(True, atom_ener=[None] * self.ntypes).vacuum_ref)
        with self.assertRaises(ValueError):
            self.build(True, atom_ener=[1.0] + [None] * (self.ntypes - 1))
