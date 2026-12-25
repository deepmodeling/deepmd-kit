# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full-descriptor invariance and round-trip tests for the DPA4 SO(3) grid."""

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4 import (
    DescrptDPA4,
)


def build_neighbor_list_np(coord: np.ndarray, rcut: float, nnei: int) -> np.ndarray:
    """Build a padded, distance-sorted gas-phase neighbor list."""
    nf, nloc, _ = coord.shape
    nlist = -np.ones((nf, nloc, nnei), dtype=np.int64)
    for f in range(nf):
        dist = np.linalg.norm(coord[f][:, None, :] - coord[f][None, :, :], axis=-1)
        for i in range(nloc):
            neighbors = [
                (dist[i, j], j) for j in range(nloc) if j != i and dist[i, j] < rcut
            ]
            neighbors.sort()
            for slot, (_, j) in enumerate(neighbors[:nnei]):
                nlist[f, i, slot] = j
    return nlist


def make_inputs(
    seed: int = 5,
    nf: int = 2,
    nloc: int = 6,
    rcut: float = 6.0,
    nnei: int = 20,
    ntypes: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    coord = rng.uniform(0.0, 3.5, size=(nf, nloc, 3))
    atype = rng.integers(0, ntypes, size=(nf, nloc))
    nlist = build_neighbor_list_np(coord, rcut, nnei)
    return coord, atype, nlist


def example_descriptor_kwargs(**overrides) -> dict:
    """Small example-config-like descriptor block with SO(3) grid flags."""
    kwargs = {
        "ntypes": 2,
        "sel": 20,
        "rcut": 6.0,
        "channels": 8,
        "n_radial": 8,
        "lmax": 3,
        "mmax": 1,
        "n_blocks": 2,
        "mixing_layers": 2,
        "n_focus": 2,
        "focus_dim": 0,
        "ffn_so3_grid": True,
        "grid_mlp": [False, False, False],
        "grid_branch": [1, 1, 1],
        "message_node_so3": True,
        "precision": "float64",
        "seed": 42,
    }
    kwargs.update(overrides)
    return kwargs


@pytest.mark.parametrize(
    "grid_flags",
    [
        {"ffn_so3_grid": True, "message_node_so3": False},
        {"ffn_so3_grid": False, "message_node_so3": True},
        {"ffn_so3_grid": True, "message_node_so3": True},
    ],
)
def test_so3_grid_serialize_roundtrip(grid_flags: dict) -> None:
    """SO(3)-grid descriptors round-trip identically through serialize/deserialize."""
    dd = DescrptDPA4(**example_descriptor_kwargs(**grid_flags))
    restored = DescrptDPA4.deserialize(dd.serialize())
    coord, atype, nlist = make_inputs()
    coord_ext = coord.reshape(atype.shape[0], -1)
    out = np.asarray(dd.call(coord_ext, atype, nlist)[0])
    out_restored = np.asarray(restored.call(coord_ext, atype, nlist)[0])
    assert np.abs(out).max() > 1e-6
    np.testing.assert_allclose(out_restored, out, rtol=1e-12, atol=1e-12)


def test_permutation_invariance() -> None:
    """Permuting the neighbor order within the nlist leaves the output unchanged."""
    dd = DescrptDPA4(**example_descriptor_kwargs())
    coord, atype, nlist = make_inputs()
    coord_ext = coord.reshape(atype.shape[0], -1)
    out = np.asarray(dd.call(coord_ext, atype, nlist)[0])

    rng = np.random.default_rng(7)
    perm = rng.permutation(nlist.shape[-1])
    nlist2 = nlist[:, :, perm]
    out2 = np.asarray(dd.call(coord_ext, atype, nlist2)[0])
    assert np.abs(out).max() > 1e-6
    np.testing.assert_allclose(out2, out, rtol=1e-10, atol=1e-12)


def test_masked_edge_noop() -> None:
    """An extra all-(-1) neighbor slot must not change the descriptor."""
    dd = DescrptDPA4(**example_descriptor_kwargs())
    coord, atype, nlist = make_inputs()
    nf, nloc = atype.shape
    coord_ext = coord.reshape(nf, -1)
    out = np.asarray(dd.call(coord_ext, atype, nlist)[0])
    assert np.abs(out).max() > 1e-6

    pad = -np.ones((nf, nloc, 1), dtype=nlist.dtype)
    nlist2 = np.concatenate([nlist, pad], axis=-1)
    out2 = np.asarray(dd.call(coord_ext, atype, nlist2)[0])
    np.testing.assert_allclose(out2, out, rtol=1e-10, atol=1e-12)
