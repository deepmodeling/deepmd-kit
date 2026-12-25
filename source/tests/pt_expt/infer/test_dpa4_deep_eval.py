# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 graph-route ``.pt2`` reload parity through :class:`DeepPot`."""

from __future__ import (
    annotations,
)

import os

import numpy as np
import pytest

from deepmd.infer import (
    DeepPot,
)

# A small, fixed water-like box: 2 oxygens + 4 hydrogens.
_NATOMS = 6
_ATYPES = np.array([0, 0, 1, 1, 1, 1], dtype=np.int32)
_COORDS = np.array(
    [
        [1.0, 1.0, 1.0],
        [3.2, 1.4, 1.1],
        [1.3, 1.8, 1.0],
        [0.4, 1.2, 1.6],
        [3.6, 2.0, 1.3],
        [3.4, 0.7, 1.7],
    ],
    dtype=np.float64,
).reshape(1, _NATOMS, 3)
_CELL = (np.eye(3, dtype=np.float64) * 6.0).reshape(1, 9)

_INFER_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "infer")
_DPA4_GRAPH_PT2 = os.path.join(_INFER_DIR, "deeppot_dpa4_graph.pt2")
_DPA4_GRAPH_NLIST_REF_PT2 = os.path.join(_INFER_DIR, "deeppot_dpa4_graph_nlist_ref.pt2")


@pytest.mark.skipif(
    not (os.path.exists(_DPA4_GRAPH_PT2) and os.path.exists(_DPA4_GRAPH_NLIST_REF_PT2)),
    reason="gen_dpa4.py graph fixtures not generated (e.g. skipped under "
    "LeakSanitizer, or gen_dpa4.py has not been run)",
)
@pytest.mark.parametrize("pbc", [True, False])  # periodic vs open boundary
def test_dpa4_graph_deep_eval_matches_nlist_ref(pbc: bool) -> None:
    """DPA4 graph ``.pt2`` matches its dense-nlist reference when reloaded via ``DeepPot``.

    Per-atom virials are not compared element-wise because the graph route
    attributes each edge virial to its source atom while the dense route uses
    the symmetric decomposition; both sum to the same global virial.
    """
    dp_graph = DeepPot(_DPA4_GRAPH_PT2)
    dp_nlist = DeepPot(_DPA4_GRAPH_NLIST_REF_PT2)

    cell = _CELL if pbc else None
    e_g, f_g, v_g, ae_g, _av_g = dp_graph.eval(_COORDS, cell, _ATYPES, atomic=True)
    e_n, f_n, v_n, ae_n, _av_n = dp_nlist.eval(_COORDS, cell, _ATYPES, atomic=True)

    tag = "pbc" if pbc else "nopbc"
    cross_tol = {"rtol": 1e-8, "atol": 1e-8}
    np.testing.assert_allclose(e_g, e_n, err_msg=f"{tag}: energy", **cross_tol)
    np.testing.assert_allclose(f_g, f_n, err_msg=f"{tag}: force", **cross_tol)
    np.testing.assert_allclose(v_g, v_n, err_msg=f"{tag}: global virial", **cross_tol)
    np.testing.assert_allclose(ae_g, ae_n, err_msg=f"{tag}: atom energy", **cross_tol)
