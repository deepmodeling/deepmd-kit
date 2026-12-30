# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np

from ..seed import (
    GLOBAL_SEED,
)


class TestCaseSingleFrameWithNlist:
    def setUp(self) -> None:
        # nloc == 3, nall == 4
        self.nloc = 3
        self.nall = 4
        self.nf, self.nt = 2, 2
        self.dim_descrpt = 100
        self.dim_embed = 20
        rng = np.random.default_rng(GLOBAL_SEED)
        self.coord_ext = np.array(
            [
                [0, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
                [0, -2, 0],
            ],
            dtype=np.float64,
        ).reshape([1, self.nall, 3])
        self.coord = self.coord_ext[:, : self.nloc, :]
        self.atype_ext = np.array([0, 0, 1, 0], dtype=int).reshape([1, self.nall])
        self.atype = self.atype_ext[:, : self.nloc]
        self.mapping = np.array([0, 1, 2, 0], dtype=int).reshape([1, self.nall])
        # sel = [5, 2]
        self.sel = [5, 2]
        self.sel_mix = [7]
        self.natoms = [3, 3, 2, 1]
        self.nlist = np.array(
            [
                [1, 3, -1, -1, -1, 2, -1],
                [0, -1, -1, -1, -1, 2, -1],
                [0, 1, -1, -1, -1, -1, -1],
            ],
            dtype=int,
        ).reshape([1, self.nloc, sum(self.sel)])
        self.mock_descriptor = rng.normal(size=(1, self.nloc, self.dim_descrpt))
        self.mock_gr = rng.normal(size=(1, self.nloc, self.dim_embed, 3))
        self.mock_energy_bias = rng.normal(size=(self.nt, 1))
        self.rcut = 2.2
        self.rcut_smth = 0.4
        # permutations
        self.perm = np.array([2, 0, 1, 3], dtype=np.int32)
        inv_perm = np.array([1, 2, 0, 3], dtype=np.int32)
        # permute the coord and atype
        self.coord_ext = np.concatenate(
            [self.coord_ext, self.coord_ext[:, self.perm, :]], axis=0
        ).reshape(self.nf, self.nall * 3)
        self.atype_ext = np.concatenate(
            [self.atype_ext, self.atype_ext[:, self.perm]], axis=0
        )
        self.mapping = np.concatenate(
            [self.mapping, inv_perm[self.mapping[:, self.perm]]], axis=0
        )
        self.mock_descriptor = np.concatenate(
            [self.mock_descriptor, self.mock_descriptor[:, self.perm[: self.nloc], :]],
            axis=0,
        )
        self.mock_gr = np.concatenate(
            [self.mock_gr, self.mock_gr[:, self.perm[: self.nloc], :, :]], axis=0
        )

        # permute the nlist
        nlist1 = self.nlist[:, self.perm[: self.nloc], :]
        mask = nlist1 == -1
        nlist1 = inv_perm[nlist1]
        nlist1 = np.where(mask, -1, nlist1)
        self.nlist = np.concatenate([self.nlist, nlist1], axis=0)
        self.atol = 1e-12


class TestCaseSingleFrameWithNlistWithVirtual:
    def setUp(self) -> None:
        # nloc == 3, nall == 4
        self.nloc = 4
        self.nall = 5
        self.nf, self.nt = 2, 2
        self.coord_ext = np.array(
            [
                [0, 0, 0],
                [0, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
                [0, -2, 0],
            ],
            dtype=np.float64,
        ).reshape([1, self.nall, 3])
        self.atype_ext = np.array([0, -1, 0, 1, 0], dtype=int).reshape([1, self.nall])
        # sel = [5, 2]
        self.sel = [5, 2]
        self.sel_mix = [7]
        self.natoms = [3, 3, 2, 1]
        self.nlist = np.array(
            [
                [2, 4, -1, -1, -1, 3, -1],
                [-1, -1, -1, -1, -1, -1, -1],
                [0, -1, -1, -1, -1, 3, -1],
                [0, 2, -1, -1, -1, -1, -1],
            ],
            dtype=int,
        ).reshape([1, self.nloc, sum(self.sel)])
        self.rcut = 2.2
        self.rcut_smth = 0.4
        # permutations
        self.perm = np.array([3, 0, 1, 2, 4], dtype=np.int32)
        inv_perm = np.argsort(self.perm)
        # permute the coord and atype
        self.coord_ext = np.concatenate(
            [self.coord_ext, self.coord_ext[:, self.perm, :]], axis=0
        ).reshape(self.nf, self.nall * 3)
        self.atype_ext = np.concatenate(
            [self.atype_ext, self.atype_ext[:, self.perm]], axis=0
        )
        # permute the nlist
        nlist1 = self.nlist[:, self.perm[: self.nloc], :]
        mask = nlist1 == -1
        nlist1 = inv_perm[nlist1]
        nlist1 = np.where(mask, -1, nlist1)
        self.nlist = np.concatenate([self.nlist, nlist1], axis=0)
        self.get_real_mapping = np.array([[0, 2, 3], [0, 1, 3]], dtype=np.int32)
        self.atol = 1e-12


class TestCaseSingleFrameWithoutNlist:
    def setUp(self) -> None:
        # nloc == 3, nall == 4
        self.nloc = 3
        self.nf, self.nt = 1, 2
        self.coord = np.array(
            [
                [0, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
            ],
            dtype=np.float64,
        ).reshape([1, self.nloc * 3])
        self.atype = np.array([0, 0, 1], dtype=int).reshape([1, self.nloc])
        self.cell = 2.0 * np.eye(3).reshape([1, 9])
        # sel = [5, 2]
        self.sel = [16, 8]
        self.sel_mix = [24]
        self.natoms = [3, 3, 2, 1]
        self.rcut = 2.2
        self.rcut_smth = 0.4
        self.atol = 1e-12


def asymmetric_nlist_distinguish_types_cases() -> tuple[
    tuple[np.ndarray, np.ndarray, list[int], np.ndarray],
    tuple[np.ndarray, np.ndarray, list[int], np.ndarray],
]:
    """Return two asymmetric type-grouped fixtures sharing ``sel = [3, 1, 2]``.

    The primary fixture has shape ``(nf=2, nloc=2, nnei=6)`` with ``nall=7`` and
    covers multi-frame inputs, unequal per-type caps, truncation preserving
    input order, virtual atoms (``atype == -1``), and all-padding rows. The
    secondary fixture has a different shape ``(nf=1, nloc=3, nnei=7)`` with
    ``nall=9`` (``nnei > sum(sel)``) for exercising dynamic-shape traced/static
    graphs without retracing.
    """
    sel = [3, 1, 2]
    atype_primary = np.array(
        [
            [0, 1, 2, 0, 1, 2, 0],
            [2, 0, 1, 1, 0, -1, 2],
        ],
        dtype=np.int64,
    )
    nlist_primary = np.array(
        [
            [[4, 1, 5, 0, -1, 6], [2, 3, 6, 0, 1, 5]],
            [[3, 5, 2, 6, 1, 0], [-1, -1, -1, -1, -1, -1]],
        ],
        dtype=np.int64,
    )
    expected_primary = np.array(
        [
            [[0, 6, -1, 4, 5, -1], [3, 6, 0, 1, 2, 5]],
            [[1, -1, -1, 3, 6, 0], [-1, -1, -1, -1, -1, -1]],
        ],
        dtype=np.int64,
    )

    atype_dynamic = np.array([[1, 2, 0, 0, 2, 1, 0, 2, -1]], dtype=np.int64)
    nlist_dynamic = np.array(
        [
            [
                [7, 6, 0, 8, 2, 1, 5],
                [4, 7, 1, -1, 3, 6, 2],
                [5, -1, 8, -1, -1, -1, -1],
            ]
        ],
        dtype=np.int64,
    )
    expected_dynamic = np.array(
        [
            [
                [6, 2, -1, 0, 7, 1],
                [3, 6, 2, -1, 4, 7],
                [-1, -1, -1, 5, -1, -1],
            ]
        ],
        dtype=np.int64,
    )
    return (
        (nlist_primary, atype_primary, sel, expected_primary),
        (nlist_dynamic, atype_dynamic, sel, expected_dynamic),
    )


def empty_nlist_distinguish_types_cases() -> tuple[
    tuple[str, np.ndarray, np.ndarray, list[int], tuple[int, int, int]],
    ...,
]:
    """Return zero-sized ``(name, nlist, atype, sel, expected_shape)`` cases.

    Covers an empty local axis (``nloc == 0``), an empty neighbor axis
    (``nnei == 0`` with all-zero caps) and an empty frame axis (``nf == 0``).
    """
    sel = [3, 1, 2]
    return (
        (
            "nloc=0",
            np.empty((2, 0, 6), dtype=np.int64),
            np.empty((2, 0), dtype=np.int64),
            sel,
            (2, 0, sum(sel)),
        ),
        (
            "nnei=0",
            np.empty((2, 3, 0), dtype=np.int64),
            np.zeros((2, 5), dtype=np.int64),
            [0, 0, 0],
            (2, 3, 0),
        ),
        (
            "nf=0",
            np.empty((0, 3, 6), dtype=np.int64),
            np.empty((0, 5), dtype=np.int64),
            sel,
            (0, 3, sum(sel)),
        ),
    )


def large_nall_nlist_distinguish_types_case() -> tuple[
    np.ndarray, np.ndarray, list[int], np.ndarray
]:
    """Return ``(nlist, atype, sel, expected)`` with ``nall >> nnei``.

    ``nlist`` has shape ``(nf=1, nloc=512, nnei=6)`` over ``nall=65536`` atoms,
    so tiling ``atype`` to ``(nf, nloc, nall)`` would allocate ~268 MB of int64
    while a direct gather only reads ``nloc * nnei`` entries. Every row
    references atoms ``0``, ``nall - 1`` and ``2`` (types ``0``, ``1``, ``0``)
    with ``sel = [2, 2]``, so every output row equals ``[0, 2, nall - 1, -1]``.
    """
    nloc, nall, nnei = 512, 65536, 6
    atype = (np.arange(nall, dtype=np.int64) % 2)[None, :]
    nlist = np.full((1, nloc, nnei), -1, dtype=np.int64)
    nlist[0, :, 0] = 0
    nlist[0, :, 1] = nall - 1
    nlist[0, :, 2] = 2
    expected_row = np.array([0, 2, nall - 1, -1], dtype=np.int64)
    expected = np.broadcast_to(expected_row, (1, nloc, 4)).copy()
    return nlist, atype, [2, 2], expected


def get_tols(prec):
    """Return (rtol, atol) for a given precision string."""
    if prec in ["single", "float32"]:
        rtol, atol = 0.0, 1e-4
    elif prec in ["double", "float64"]:
        rtol, atol = 0.0, 1e-12
    else:
        raise ValueError(f"unknown prec {prec}")
    return rtol, atol
