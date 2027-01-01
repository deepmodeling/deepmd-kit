# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fitting heads shared by layer, atomic and full-model checks."""

from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

from deepmd.dpmodel.fitting.heads.dipole import (
    DipoleFitting,
)
from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.dpmodel.fitting.heads.polarizability import (
    PolarFitting,
)
from deepmd.dpmodel.fitting.heads.property import (
    PropertyFittingNet,
)
from deepmd.dpmodel.fitting.projection.readout import (
    BaseFitting,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)


def make_fitting(
    head: type[BaseFitting],
    type_map: list[str],
    dim_descrpt: int,
    mixed_types: bool,
    embedding_width: int,
    numb_param: int = 0,
) -> BaseFitting:
    """Use the same width for frame, atom and task conditions."""
    options: dict[str, Any] = {}
    if issubclass(head, EnergyFittingNet) and numb_param:
        options["default_fparam"] = [1.0] * numb_param
    elif issubclass(head, (DipoleFitting, PolarFitting)):
        options["embedding_width"] = embedding_width
    elif issubclass(head, PropertyFittingNet):
        options.update(task_dim=3, property_name="band_prop")

    return head(
        ntypes=len(type_map),
        dim_descrpt=dim_descrpt,
        mixed_types=mixed_types,
        type_map=type_map,
        seed=GLOBAL_SEED,
        precision="float64",
        numb_fparam=numb_param,
        numb_aparam=numb_param,
        dim_case_embd=numb_param,
        **options,
    )


def make_components(
    descriptor: type,
    params: Callable[..., dict],
    head: type[BaseFitting],
    rcut: float,
    sel: list[int],
    type_map: list[str],
    *,
    numb_param: int = 0,
    **options: Any,
) -> tuple[Any, BaseFitting]:
    """Match the input and rotation widths of a head to its descriptor."""
    ds = descriptor(**params(rcut, rcut / 2, sel, type_map, **options))
    ft = make_fitting(
        head,
        type_map,
        ds.get_dim_out(),
        ds.mixed_types(),
        ds.get_rotation_dim(),
        numb_param=numb_param,
    )
    return ds, ft
