# SPDX-License-Identifier: LGPL-3.0-or-later
"""Flattening frames preserves per-atom energies and the assignment of frame inputs."""

import numpy as np
import pytest

from deepmd.dpmodel.fitting import (
    InvarFitting,
)

from ....cases.models.fitting import (
    fitting_inputs,
)


@pytest.mark.parametrize("vacuum_ref", [False, True])
@pytest.mark.parametrize("ndf", [0, 3])
def test_call_graph_matches_dense_raveled(ndf: int, vacuum_ref: bool) -> None:
    rng = np.random.default_rng(8)
    desc, atype = fitting_inputs()
    nf, nloc, nd = desc.shape
    ft = InvarFitting(
        "energy",
        2,
        nd,
        1,
        mixed_types=True,
        seed=7,
        numb_fparam=ndf,
        vacuum_ref=vacuum_ref,
    )
    fparam = rng.normal(size=(nf, ndf)) if ndf else None
    vacuum = rng.normal(size=(2, nd)) if vacuum_ref else None
    dense = ft(desc, atype, fparam=fparam, vacuum_descriptor=vacuum)["energy"]
    flat = ft.call_graph(
        desc.reshape(-1, nd),
        atype.ravel(),
        fparam=np.repeat(fparam, nloc, axis=0) if ndf else None,
        vacuum_descriptor=vacuum,
    )["energy"]
    assert flat.shape == (nf * nloc, 1)
    np.testing.assert_allclose(flat, dense.reshape(-1, 1), rtol=1e-12, atol=1e-12)
