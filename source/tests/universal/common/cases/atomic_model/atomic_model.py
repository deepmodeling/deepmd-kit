# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import (
    Path,
)
from types import (
    ModuleType,
)
from typing import (
    ClassVar,
)

from ..descriptor.descriptor import (
    DescriptorParamDPA1,
    DescriptorParamDPA2,
    DescriptorParamHybrid,
    DescriptorParamHybridMixedTTebd,
    DescriptorParamSeA,
)
from ..fitting.fitting import (
    FittingParamDipole,
    FittingParamDos,
    FittingParamEnergy,
    FittingParamPolar,
    FittingParamProperty,
)
from .utils import (
    AtomicModelTestCase,
)

ZBL_TABLE = str(
    Path(__file__).parents[1] / "data" / "zbl_tab_potential" / "H2O_tab_potential.txt"
)


def atomic_cases(
    descriptor: ModuleType, fitting: ModuleType, dipole: type, polar: type
) -> tuple:
    """Pair fitting heads with representative neighbor and exclusion layouts."""
    se_a = (descriptor.DescrptSeA, DescriptorParamSeA)
    dpa1 = (descriptor.DescrptDPA1, DescriptorParamDPA1)
    dpa2 = (descriptor.DescrptDPA2, DescriptorParamDPA2)
    hybrid = (descriptor.DescrptHybrid, DescriptorParamHybrid)
    mixed = (descriptor.DescrptHybrid, DescriptorParamHybridMixedTTebd)
    energy = (fitting.EnergyFittingNet, FittingParamEnergy)
    dos = (fitting.DOSFittingNet, FittingParamDos)
    prop = (fitting.PropertyFittingNet, FittingParamProperty)
    # The last two fields specify the parameter dimension and excluded atom types.
    return (
        (*se_a, *energy, 0, []),
        (*se_a, *energy, 2, [0]),
        (*dpa1, *energy, 2, []),
        (*dpa2, *energy, 0, [0]),
        (*hybrid, *energy, 0, []),
        (*mixed, *energy, 0, []),
        (*se_a, *dos, 0, []),
        (*dpa1, *dos, 2, [0]),
        (*se_a, dipole, FittingParamDipole, 0, []),
        (*dpa1, dipole, FittingParamDipole, 2, [0]),
        (*se_a, polar, FittingParamPolar, 0, []),
        (*dpa2, polar, FittingParamPolar, 2, [0]),
        (*se_a, *prop, 0, []),
        (*dpa1, *prop, 2, [0]),
    )


class AtomicModelTest(AtomicModelTestCase):
    """Test atomic outputs for typed and mixed descriptors, with and without masks."""

    expected_rcut = 5.0
    expected_aparam_nall = False

    @classmethod
    def setUpClass(cls) -> None:
        descriptor, params, fitting, fitting_params, numb_param, excluded = cls.param
        cls.expected_type_map = ["O", "H"]
        cls.expected_sel = [46, 92]
        ds = descriptor(
            **params(
                2,
                cls.expected_rcut,
                cls.expected_rcut / 2,
                cls.expected_sel,
                cls.expected_type_map,
            )
        )
        ft = fitting(
            **fitting_params(
                ntypes=2,
                dim_descrpt=ds.get_dim_out(),
                mixed_types=ds.mixed_types(),
                type_map=cls.expected_type_map,
                embedding_width=ds.get_dim_emb()
                if fitting_params in (FittingParamDipole, FittingParamPolar)
                else None,
                numb_param=numb_param,
            )
        )
        cls.module = cls.model_class(
            ds, ft, type_map=cls.expected_type_map, atom_exclude_types=excluded
        )
        cls.expected_has_message_passing = ds.has_message_passing()
        cls.expected_sel_type = [i for i in range(2) if i not in excluded]
        cls.expected_dim_fparam = numb_param
        cls.expected_dim_aparam = numb_param


class ZBLAtomicModelTest(AtomicModelTestCase):
    expected_type_map: ClassVar[list[str]] = ["O", "H", "B"]
    expected_sel: ClassVar[list[int]] = [46, 92, 10]
    expected_sel_type: ClassVar[list[int]] = []
    expected_rcut = 5.0
    expected_aparam_nall = False

    @classmethod
    def setUpClass(cls) -> None:
        descriptor, params, numb_param = cls.param
        ds = descriptor(
            **params(
                3,
                cls.expected_rcut,
                cls.expected_rcut / 2,
                cls.expected_sel,
                cls.expected_type_map,
            )
        )
        ft = cls.fitting_class(
            **FittingParamEnergy(
                ntypes=3,
                dim_descrpt=ds.get_dim_out(),
                mixed_types=ds.mixed_types(),
                type_map=cls.expected_type_map,
                numb_param=numb_param,
            )
        )
        model = cls.atomic_model.DPAtomicModel(ds, ft, type_map=cls.expected_type_map)
        pair_model = cls.atomic_model.PairTabAtomicModel(
            ZBL_TABLE,
            cls.expected_rcut,
            cls.expected_sel,
            type_map=cls.expected_type_map,
        )
        cls.module = cls.atomic_model.DPZBLLinearEnergyAtomicModel(
            model,
            pair_model,
            sw_rmin=0.2,
            sw_rmax=4.0,
            smin_alpha=0.1,
            type_map=cls.expected_type_map,
        )
        cls.expected_has_message_passing = ds.has_message_passing()
        cls.expected_dim_fparam = numb_param
        cls.expected_dim_aparam = numb_param
