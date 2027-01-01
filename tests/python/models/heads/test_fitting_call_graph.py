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


def test_integral_conditions_use_fitting_precision() -> None:
    """The same statistics apply to rectangular rows and flat graph nodes."""
    fitting = InvarFitting(
        "energy", 1, 2, 1, neuron=[], numb_fparam=1, numb_aparam=1, seed=7
    )
    fitting.fparam_avg[:] = fitting.aparam_avg[:] = 0.5
    fitting.fparam_inv_std[:] = fitting.aparam_inv_std[:] = 1.5
    features = np.array([[[0.1, 0.2]]])
    types = np.zeros((1, 1), dtype=np.int64)
    fp = np.ones((1, 1), dtype=np.int32)
    dense = fitting(
        features, types, fparam=fp, aparam=fp[:, :, None], return_middle_output=True
    )
    graph = fitting.call_graph(
        features[0], types[0], fparam=fp, aparam=fp, return_middle_output=True
    )
    np.testing.assert_allclose(dense["middle_output"][0, 0, -2:], [0.75, 0.75])
    np.testing.assert_allclose(dense["energy"][0], graph["energy"])
