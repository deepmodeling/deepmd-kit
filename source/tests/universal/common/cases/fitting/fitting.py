# SPDX-License-Identifier: LGPL-3.0-or-later
from types import (
    ModuleType,
)

from .....seed import (
    GLOBAL_SEED,
)
from .utils import (
    FittingTestCase,
)


def FittingParamEnergy(
    ntypes,
    dim_descrpt,
    mixed_types,
    type_map,
    exclude_types=[],
    precision="float64",
    embedding_width=None,
    numb_param=0,  # test numb_fparam, numb_aparam and dim_case_embd together
):
    input_dict = {
        "ntypes": ntypes,
        "dim_descrpt": dim_descrpt,
        "mixed_types": mixed_types,
        "type_map": type_map,
        "exclude_types": exclude_types,
        "seed": GLOBAL_SEED,
        "precision": precision,
        "numb_fparam": numb_param,
        "numb_aparam": numb_param,
        "dim_case_embd": numb_param,
        "default_fparam": [1.0] * numb_param if numb_param > 0 else None,
    }
    return input_dict


def FittingParamDos(
    ntypes,
    dim_descrpt,
    mixed_types,
    type_map,
    exclude_types=[],
    precision="float64",
    embedding_width=None,
    numb_param=0,  # test numb_fparam, numb_aparam and dim_case_embd together
):
    input_dict = {
        "ntypes": ntypes,
        "dim_descrpt": dim_descrpt,
        "mixed_types": mixed_types,
        "type_map": type_map,
        "exclude_types": exclude_types,
        "seed": GLOBAL_SEED,
        "precision": precision,
        "numb_fparam": numb_param,
        "numb_aparam": numb_param,
        "dim_case_embd": numb_param,
    }
    return input_dict


def FittingParamDipole(
    ntypes,
    dim_descrpt,
    mixed_types,
    type_map,
    exclude_types=[],
    precision="float64",
    embedding_width=None,
    numb_param=0,  # test numb_fparam, numb_aparam and dim_case_embd together
):
    assert embedding_width is not None, (
        "embedding_width for dipole fitting is required."
    )
    input_dict = {
        "ntypes": ntypes,
        "dim_descrpt": dim_descrpt,
        "mixed_types": mixed_types,
        "embedding_width": embedding_width,
        "type_map": type_map,
        "exclude_types": exclude_types,
        "seed": GLOBAL_SEED,
        "precision": precision,
        "numb_fparam": numb_param,
        "numb_aparam": numb_param,
        "dim_case_embd": numb_param,
    }
    return input_dict


def FittingParamPolar(
    ntypes,
    dim_descrpt,
    mixed_types,
    type_map,
    exclude_types=[],
    precision="float64",
    embedding_width=None,
    numb_param=0,  # test numb_fparam, numb_aparam and dim_case_embd together
):
    assert embedding_width is not None, "embedding_width for polar fitting is required."
    input_dict = {
        "ntypes": ntypes,
        "dim_descrpt": dim_descrpt,
        "mixed_types": mixed_types,
        "embedding_width": embedding_width,
        "type_map": type_map,
        "exclude_types": exclude_types,
        "seed": GLOBAL_SEED,
        "precision": precision,
        "numb_fparam": numb_param,
        "numb_aparam": numb_param,
        "dim_case_embd": numb_param,
    }
    return input_dict


def FittingParamProperty(
    ntypes,
    dim_descrpt,
    mixed_types,
    type_map,
    exclude_types=[],
    precision="float64",
    embedding_width=None,
    numb_param=0,  # test numb_fparam, numb_aparam and dim_case_embd together
):
    input_dict = {
        "ntypes": ntypes,
        "dim_descrpt": dim_descrpt,
        "mixed_types": mixed_types,
        "type_map": type_map,
        "task_dim": 3,
        "property_name": "band_prop",
        "exclude_types": exclude_types,
        "seed": GLOBAL_SEED,
        "precision": precision,
        "numb_fparam": numb_param,
        "numb_aparam": numb_param,
        "dim_case_embd": numb_param,
    }
    return input_dict


def fitting_cases(fitting: ModuleType) -> tuple:
    """Pair each fitting head with its output-specific parameters."""
    return (
        (FittingParamEnergy, fitting.EnergyFittingNet),
        (FittingParamDos, fitting.DOSFittingNet),
        (FittingParamDipole, fitting.DipoleFitting),
        (FittingParamPolar, fitting.PolarFitting),
        (FittingParamProperty, fitting.PropertyFittingNet),
    )


class FittingTest(FittingTestCase):
    def setUp(self) -> None:
        (params, self.module_class), self.mixed_types = self.param
        super().setUp()
        self.input_dict = params(
            self.nt,
            self.dim_descrpt,
            self.mixed_types,
            ["O", "H"],
            embedding_width=self.dim_embed,
        )
        self.module = self.module_class(**self.input_dict)
