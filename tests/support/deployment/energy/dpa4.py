#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate the DPA4 graph archive and eager references for C++ and LAMMPS."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import numpy as np

from tests.cases.data import (
    nio,
    water,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
)
from tests.support.deployment.artifacts.expected import (
    atomic_reference,
    write_expected_ref,
)
from tests.support.deployment.artifacts.paths import (
    model_dir,
)
from tests.support.deployment.artifacts.predictions import (
    predict,
)
from tests.support.deployment.artifacts.source import (
    model_record,
    source_model,
)

if TYPE_CHECKING:
    from deepmd.infer import (
        Session,
    )


def _check_system(
    frozen: Session,
    eager: Session,
    coord: np.ndarray,
    atype: np.ndarray,
    box_length: float,
    *,
    atol: float,
    rtol: float,
) -> dict[str, dict[str, np.ndarray]]:
    """Compare all graph outputs with eager inference in both boundary conditions."""
    box = box_length * np.eye(3)
    sections = {}
    for label, cell in (("pbc", box), ("nopbc", None)):
        expected = predict(eager, coord, cell, atype)
        assert np.max(np.abs(expected["force"])) > 1e-6
        observed = predict(frozen, coord, cell, atype)
        for key, value in observed.items():
            assert np.isfinite(expected[key]).all(), f"{label}: {key}"
            np.testing.assert_allclose(
                value, expected[key], atol=atol, rtol=rtol, err_msg=f"{label}: {key}"
            )
        sections[label] = atomic_reference(expected)
    return sections


def main() -> None:
    from deepmd.deploy import (
        freeze,
    )
    from deepmd.infer import (
        open_session,
    )

    archive = model_dir(create=True) / "deeppot_dpa4_graph.pt2"
    # Nonzero residual projections make the energy sensitive to the edge set.
    config = dpa4_model_config()
    data = model_record(config, jitter_seed=20240615)
    eager = source_model(data)
    assert eager.get_sel() == [20]
    # The full graph must retain all physical pairs, even with sel=1.
    data["model_def_script"]["descriptor"]["sel"] = 1
    data["model"]["descriptor"]["config"]["sel"] = [1]
    source = source_model(data)
    assert source.get_sel() == [1]
    freeze(source, archive)

    dense_atype = np.array([0, 0, 1, 1, 1, 1], dtype=np.int64)
    with open_session(archive) as frozen, open_session(eager) as baseline:
        sections = _check_system(
            frozen, baseline, water.COORD, water.TYPE_OH - 1, 13.0, atol=1e-10, rtol=0
        )
        _check_system(
            frozen, baseline, nio.COORDS, dense_atype, 6.0, atol=1e-8, rtol=1e-8
        )
    write_expected_ref(
        archive.with_suffix(".expected"), sections, source_script=__file__
    )


if __name__ == "__main__":
    main()
