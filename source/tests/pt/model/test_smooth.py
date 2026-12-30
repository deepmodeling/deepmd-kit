# SPDX-License-Identifier: LGPL-3.0-or-later
"""Cutoff smoothness for pair exclusions and multi-cutoff PT descriptors."""

import copy

import pytest
import torch

from deepmd.pt.model.model import (
    get_model,
)
from deepmd.pt.utils import (
    env,
)

from ...seed import (
    GLOBAL_SEED,
)
from ..common import (
    eval_model,
)
from .test_permutation import (
    model_dpa1,
    model_dpa2,
    model_dpa3,
)


def _check_smoothness(config: dict, atol: float = 1e-5) -> None:
    model = get_model(copy.deepcopy(config)).to(env.DEVICE)
    generator = torch.Generator(device=env.DEVICE).manual_seed(GLOBAL_SEED)
    dtype = torch.float64
    epsilon = 1e-5
    cell = 8.6 * torch.eye(3, dtype=dtype, device=env.DEVICE)
    atype = torch.cat(
        (
            torch.arange(3, device=env.DEVICE),
            torch.randint(0, 3, (7,), device=env.DEVICE, generator=generator),
        )
    )
    # Move neighbors across the 4 and 6 angstrom shells along each axis.
    near = 4.0 - 0.5 * epsilon
    far = 6.0 - 0.5 * epsilon
    shell = torch.tensor(
        [(0, 0, 0), (near, 0, 0), (0, near, 0), (far, 0, 0), (0, far, 0)],
        dtype=dtype,
        device=env.DEVICE,
    )
    other = torch.rand((5, 3), dtype=dtype, device=env.DEVICE, generator=generator)
    coords = torch.cat((shell, other @ cell)).repeat(4, 1, 1)
    coords[1, 1, 0] += epsilon
    coords[1, 3, 0] += 2 * epsilon
    coords[2, 2, 1] += epsilon
    coords[2, 4, 1] += 2 * epsilon
    coords[3, 1, 0] += epsilon
    coords[3, 2, 1] += epsilon
    results = eval_model(model, coords, cell.repeat(4, 1, 1), atype)
    for key in ("energy", "force", "virial"):
        for a, b in ((0, 1), (1, 2), (0, 3)):
            torch.testing.assert_close(
                results[key][a], results[key][b], rtol=0, atol=atol, msg=key
            )


@pytest.mark.parametrize("excluded", [[[0, 1]], [[0, 1], [0, 2]]])
def test_excluded_pairs(excluded: list[list[int]]) -> None:
    _check_smoothness({**model_dpa1, "pair_exclude_types": excluded})


def test_repformer_cutoff() -> None:
    config = copy.deepcopy(model_dpa2)
    config["descriptor"]["repinit"].update(rcut=8.0, rcut_smth=3.5)
    _check_smoothness(config, atol=1e-4)


def test_float32_repflow_cutoffs() -> None:
    _check_smoothness(model_dpa3)
