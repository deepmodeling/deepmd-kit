# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for the shared dpmodel-driven model factory dispatch."""

import copy
import unittest

from deepmd.dpmodel.model.model_factory import (
    BackendModelFactory,
)


class _RegisteredModel:
    @classmethod
    def get_model(cls, data: dict) -> tuple[str, dict]:
        return "registered", data


class _Descriptor:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    def get_ntypes(self) -> int:
        return self.kwargs["ntypes"]

    def mixed_types(self) -> bool:
        return True

    def get_dim_emb(self) -> int:
        return 13

    def get_rotation_dim(self) -> int:
        return 7

    def get_dim_out(self) -> int:
        return 11

    def get_rcut(self) -> float:
        return 5.0

    def get_sel(self) -> list[int]:
        return [4, 8]


class _DescriptorBase:
    @classmethod
    def get_class_by_type(cls, descriptor_type: str) -> type[_Descriptor]:
        if descriptor_type != "descriptor":
            raise KeyError(descriptor_type)
        return _Descriptor


class _Fitting:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs


class _FittingBase:
    @classmethod
    def get_class_by_type(cls, fitting_type: str) -> type[_Fitting]:
        if fitting_type not in {"dipole", "ener"}:
            raise KeyError(fitting_type)
        return _Fitting


class _StandardModel:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs


class _ModelBase:
    @classmethod
    def get_class_by_type(cls, model_type: str) -> type:
        return cls.get_plugins()[model_type]

    @classmethod
    def get_plugins(cls) -> dict[str, type]:
        return {"dipole": _StandardModel, "registered": _RegisteredModel}


class _AtomicModel:
    def __init__(self, descriptor, fitting, **kwargs) -> None:
        self.descriptor = descriptor
        self.fitting = fitting
        self.kwargs = kwargs


class _PairTabModel:
    def __init__(self, table, rcut, sel, **kwargs) -> None:
        self.table = table
        self.rcut = rcut
        self.sel = sel
        self.kwargs = kwargs


class _ZBLModel:
    def __init__(self, dp_model, pairtab, sw_rmin, sw_rmax, **kwargs) -> None:
        self.dp_model = dp_model
        self.pairtab = pairtab
        self.sw_rmin = sw_rmin
        self.sw_rmax = sw_rmax
        self.kwargs = kwargs


class TestModelFactory(unittest.TestCase):
    """Verify constructor injection and backend support through get_model."""

    factory = BackendModelFactory(
        descriptor_base=_DescriptorBase,
        fitting_base=_FittingBase,
        model_base=_ModelBase,
        backend_name="test",
        atomic_model=_AtomicModel,
        pairtab_model=_PairTabModel,
        zbl_model=_ZBLModel,
    )

    def test_registry_fallback(self) -> None:
        data = {"type": "registered"}
        self.assertEqual(self.factory.get_model(data), ("registered", data))

    def test_unsupported_variants(self) -> None:
        for data, reason in (
            ({"spin": {}}, "Spin"),
            ({"spin": {"scheme": "native"}}, "Native spin"),
            ({"long_range": {"type": "latent_charge"}}, "long-range"),
            ({"type": "linear_ener"}, "linear_ener"),
        ):
            with (
                self.subTest(data=data),
                self.assertRaisesRegex(NotImplementedError, reason),
            ):
                self.factory.get_model(data)

    def test_standard_construction_is_shared_and_non_mutating(self) -> None:
        data = {
            "type_map": ["O", "H"],
            "descriptor": {"type": "descriptor", "custom": 3},
            "fitting_net": {"type": "dipole", "custom": 5},
            "atom_exclude_types": [1],
            "pair_exclude_types": [[0, 1]],
            "preset_out_bias": {"dipole": {"H": [0.0, 1.0, 2.0]}},
        }
        expected = copy.deepcopy(data)
        model = self.factory.get_model(data)
        self.assertEqual(data, expected)
        self.assertEqual(model.kwargs["descriptor"].kwargs["ntypes"], 2)
        self.assertEqual(model.kwargs["descriptor"].kwargs["type_map"], ["O", "H"])
        self.assertEqual(model.kwargs["fitting"].kwargs["ntypes"], 2)
        self.assertEqual(model.kwargs["fitting"].kwargs["dim_descrpt"], 11)
        self.assertEqual(model.kwargs["fitting"].kwargs["embedding_width"], 7)
        self.assertEqual(model.kwargs["atom_exclude_types"], [1])
        self.assertEqual(model.kwargs["pair_exclude_types"], [[0, 1]])
        self.assertEqual(
            model.kwargs["preset_out_bias"], {"dipole": {"H": [0.0, 1.0, 2.0]}}
        )

    def test_model_level_type_embedding_is_rejected(self) -> None:
        """Cover the shared validation used by every dpmodel-driven backend."""
        with self.assertRaisesRegex(ValueError, "type_embedding is not at the model"):
            self.factory.get_model(
                {
                    "type_map": ["O", "H"],
                    "type_embedding": {},
                    "descriptor": {"type": "descriptor"},
                    "fitting_net": {"type": "dipole"},
                }
            )

    def test_zbl_rejects_non_energy_fitting(self) -> None:
        """ZBL construction accepts only an energy fitting network."""
        with self.assertRaisesRegex(ValueError, "Unknown fitting type dipole"):
            self.factory.get_model(
                {
                    "type_map": ["O", "H"],
                    "descriptor": {"type": "descriptor"},
                    "fitting_net": {"type": "dipole"},
                    "use_srtab": "table",
                    "sw_rmin": 0.2,
                    "sw_rmax": 4.0,
                }
            )

    def test_zbl_forwards_nondefault_softmin_and_descriptor_cutoff(self) -> None:
        """Preserve configured softmin values and normalized descriptor geometry."""
        model = self.factory.get_model(
            {
                "type_map": ["O", "H"],
                "descriptor": {"type": "descriptor"},
                "fitting_net": {"type": "ener"},
                "use_srtab": "table",
                "sw_rmin": 0.2,
                "sw_rmax": 4.0,
                "smin_alpha": 0.37,
                "preset_out_bias": {"energy": [None, 1.0]},
            }
        )

        self.assertEqual(model.kwargs["smin_alpha"], 0.37)
        self.assertEqual(model.pairtab.rcut, 5.0)
        self.assertEqual(model.pairtab.sel, [4, 8])
        # the composition computes the bias and therefore owns the preset
        self.assertEqual(model.kwargs["preset_out_bias"], {"energy": [None, 1.0]})
        self.assertNotIn("preset_out_bias", model.dp_model.kwargs)


if __name__ == "__main__":
    unittest.main()
