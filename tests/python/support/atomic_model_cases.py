# SPDX-License-Identifier: LGPL-3.0-or-later
from types import (
    ModuleType,
)
from typing import (
    ClassVar,
)

from ...cases.paths import (
    SYNTHETIC_THREE_TYPE_TABLE,
)
from .atomic_model_checks import (
    AtomicModelTestCase,
)
from .descriptor_cases import (
    dpa1,
    dpa2,
    hybrid,
    se_pair,
)
from .fitting_cases import (
    make_components,
)


def atomic_cases(descriptor: ModuleType, fitting: ModuleType) -> tuple:
    """Pair fitting heads with representative neighbor and exclusion layouts."""
    se_a = (descriptor.DescrptSeA, se_pair)
    attention = (descriptor.DescrptDPA1, dpa1)
    messages = (descriptor.DescrptDPA2, dpa2)
    combined = (descriptor.DescrptHybrid, hybrid)
    # The last two fields specify the parameter dimension and excluded atom types.
    return (
        (*se_a, fitting.EnergyFittingNet, 2, [0]),
        (*combined, fitting.EnergyFittingNet, 0, []),
        (*attention, fitting.DOSFittingNet, 2, [0]),
        (*se_a, fitting.DipoleFitting, 0, []),
        (*messages, fitting.PolarFitting, 2, [0]),
        (*attention, fitting.PropertyFittingNet, 2, [0]),
    )


class AtomicModelTest(AtomicModelTestCase):
    """Test atomic outputs for typed and mixed descriptors, with and without masks."""

    expected_rcut = 5.0
    expected_aparam_nall = False

    @classmethod
    def setUpClass(cls) -> None:
        descriptor, params, fitting, numb_param, excluded = cls.param
        cls.expected_type_map = ["O", "H"]
        cls.expected_sel = [46, 92]
        ds, ft = make_components(
            descriptor,
            params,
            fitting,
            cls.expected_rcut,
            cls.expected_sel,
            cls.expected_type_map,
            numb_param=numb_param,
        )
        cls.prepare_models(
            cls.model_class(
                ds, ft, type_map=cls.expected_type_map, atom_exclude_types=excluded
            )
        )
        cls.expected_has_message_passing = ds.has_message_passing()
        cls.expected_sel_type = [
            i for i in range(len(cls.expected_type_map)) if i not in excluded
        ]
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
        ds, ft = make_components(
            descriptor,
            params,
            cls.fitting_class,
            cls.expected_rcut,
            cls.expected_sel,
            cls.expected_type_map,
            numb_param=numb_param,
        )
        model = cls.model_class(ds, ft, type_map=cls.expected_type_map)
        pair_model = cls.pair_class(
            SYNTHETIC_THREE_TYPE_TABLE,
            cls.expected_rcut,
            cls.expected_sel,
            type_map=cls.expected_type_map,
        )
        combined = cls.zbl_class(
            model,
            pair_model,
            sw_rmin=0.2,
            sw_rmax=4.0,
            smin_alpha=0.1,
            type_map=cls.expected_type_map,
        )
        cls.prepare_models(combined)
        cls.expected_has_message_passing = ds.has_message_passing()
        cls.expected_dim_fparam = numb_param
        cls.expected_dim_aparam = numb_param
