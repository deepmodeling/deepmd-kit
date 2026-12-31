# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fitting heads shared by layer, atomic and full-model checks."""

from collections.abc import (
    Callable,
)
from types import (
    ModuleType,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.dpmodel import (
    fitting,
)

from ...cases.data.neighbor_lists import (
    TestCaseSingleFrameWithNlist,
)
from ...cases.seed import (
    GLOBAL_SEED,
)


def make_fitting(
    head: type[fitting.BaseFitting],
    type_map: list[str],
    dim_descrpt: int,
    mixed_types: bool,
    embedding_width: int,
    numb_param: int = 0,
) -> fitting.BaseFitting:
    """Use the same width for frame, atom and task conditions."""
    options: dict[str, Any] = {}
    if issubclass(head, fitting.EnergyFittingNet) and numb_param:
        options["default_fparam"] = [1.0] * numb_param
    elif issubclass(head, (fitting.DipoleFitting, fitting.PolarFitting)):
        options["embedding_width"] = embedding_width
    elif issubclass(head, fitting.PropertyFittingNet):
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
    head: type[fitting.BaseFitting],
    rcut: float,
    sel: list[int],
    type_map: list[str],
    *,
    numb_param: int = 0,
    **options: Any,
) -> tuple[Any, fitting.BaseFitting]:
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


def fitting_cases(heads: ModuleType) -> tuple[type[fitting.BaseFitting], ...]:
    return (
        heads.EnergyFittingNet,
        heads.DOSFittingNet,
        heads.DipoleFitting,
        heads.PolarFitting,
        heads.PropertyFittingNet,
    )


class FittingTest(TestCaseSingleFrameWithNlist):
    def setUp(self) -> None:
        super().setUp()
        head, self.mixed_types = self.param
        dim_descrpt, dim_embed = 100, 20
        self.module = make_fitting(
            head, ["O", "H"], dim_descrpt, self.mixed_types, dim_embed
        )
        rng = np.random.default_rng(GLOBAL_SEED)
        descriptor = rng.normal(size=(self.nloc, dim_descrpt))
        gr = rng.normal(size=(self.nloc, dim_embed, 3))
        perm = self.perm[: self.nloc]
        self.mock_descriptor = np.stack((descriptor, descriptor[perm]))
        self.mock_gr = np.stack((gr, gr[perm]))

    def test_mask_and_type_order(self) -> None:
        """Bias rows follow the element while excluded atoms contribute exactly zero."""
        record = self.module.serialize()
        bias = record["@variables"]["bias_atom_e"]
        record["@variables"]["bias_atom_e"] = np.random.default_rng(GLOBAL_SEED).random(
            bias.shape
        )
        self.module = self.module.deserialize(record)
        types = self.atype_ext[:, : self.nloc]
        key = (
            "polarizability"
            if self.module.var_name == "polar"
            else self.module.var_name
        )
        expected = self.assert_round_trip(self.mock_descriptor, types, gr=self.mock_gr)[
            key
        ]
        np.testing.assert_allclose(expected[1], expected[0, self.perm[: self.nloc]])
        predict = self.forward_wrapper(self.module)
        for excluded in (0, 1):
            masked = expected.copy()
            masked[types == excluded] = 0
            self.module.reinit_exclude([excluded])
            actual = predict(self.mock_descriptor, types, gr=self.mock_gr)[key]
            np.testing.assert_allclose(actual, masked)
            if self.mixed_types:
                for elements in (["H", "O"], ["C", "O", "H"], ["O", "H"]):
                    self.module.change_type_map(elements)
                    indices = np.array([elements.index("O"), elements.index("H")])
                    actual = predict(
                        self.mock_descriptor, indices[types], gr=self.mock_gr
                    )[key]
                    np.testing.assert_allclose(actual, masked)
        self.module.reinit_exclude([])
        actual = predict(self.mock_descriptor, types, gr=self.mock_gr)[key]
        np.testing.assert_allclose(actual, expected)
