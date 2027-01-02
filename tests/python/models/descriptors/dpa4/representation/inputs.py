# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from tests.cases.model_inputs.dpa4 import (
    message_sensitive_descriptor,
)


def excluded_descriptor(**overrides: object) -> DescrptDPA4:
    kwargs = {
        "ntypes": 3,
        "sel": 8,
        "rcut": 4.0,
        "channels": 16,
        "n_radial": 8,
        "lmax": 3,
        "mmax": 1,
        "n_blocks": 2,
        "grid_branch": [1, 1, 1],
        "s2_activation": [False, True],
        "random_gamma": False,
        "exclude_types": [(0, 0)],
        "precision": "float64",
        "seed": 42,
    }
    kwargs.update(overrides)
    return DescrptDPA4(**kwargs).cpu().eval()


def make_descriptor(
    nt: int, sel: int | list[int], rcut: float | list[float], **overrides: object
) -> DescrptDPA4:
    kwargs = {
        "ntypes": nt,
        "sel": sel,
        "rcut": rcut,
        "channels": 16,
        "n_radial": 8,
        "lmax": 2,
        "mmax": 1,
        "n_blocks": 2,
        "grid_branch": [1, 1, 1],
        "s2_activation": [False, True],
        "random_gamma": False,
        "precision": "float64",
        "seed": 7,
    }
    kwargs.update(overrides)
    return DescrptDPA4(**kwargs)


def active_descriptor(
    nt: int, sel: int | list[int], rcut: float | list[float], **overrides: object
) -> DescrptDPA4:
    """Return a descriptor whose zero-initialized residual projections are set.

    A fresh descriptor reads out the type embedding alone, so outputs that
    depend on the geometry and the options need populated projections.
    """
    return message_sensitive_descriptor(
        make_descriptor(nt, sel, rcut, **overrides), seed=29
    )


def scheduled_descriptor(**overrides: object) -> DescrptDPA4:
    """Build a small float64 DPA4 descriptor two blocks tall by default."""
    kwargs = {
        "ntypes": 2,
        "sel": 8,
        "rcut": 4.0,
        "channels": 16,
        "n_radial": 8,
        "lmax": 2,
        "l_schedule": [2, 2],
        "mmax": 1,
        "grid_branch": [1, 1, 1],
        "s2_activation": [False, True],
        "random_gamma": False,
        "precision": "float64",
        "seed": 42,
    }
    kwargs.update(overrides)
    return DescrptDPA4(**kwargs).cpu().eval()
