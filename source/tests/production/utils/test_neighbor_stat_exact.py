# SPDX-License-Identifier: LGPL-3.0-or-later
"""Run the independent integer oracle on the selected PyTorch device."""

import pytest

from deepmd.execution.neighbor.statistics import (
    NeighborStat,
)

from ...common.test_neighbor_stat_exact import (
    SCALE,
    check_cutoff_boundary,
    check_exact_case,
    check_overlap_in_tail,
    check_permutations,
)


# integer_case varies frame count (1, 7, 8, 9, 17, 23), atom count (2, 3, 5),
# wrapping, virtual atoms and changes in periodicity. Assign caps to geometries
# so the eight-frame limit sees an exact fit, a short set and a partial tail.
@pytest.mark.parametrize(
    ("seed", "cap"),
    [
        (0, None),
        (1, 8),
        (2, 8),
        (3, 8),
        (4, 3),
        (6, 1),
        (9, 1),
        (10, None),
        (11, 100),
        (13, 3),
        (14, None),
        (15, 8),
        (16, 1),
        (17, 8),
        (21, 3),
    ],
)
@pytest.mark.parametrize("mixed", [False, True])
def test_matches_independent_integer_oracle(
    monkeypatch: pytest.MonkeyPatch, seed: int, mixed: bool, cap: int | None
) -> None:
    check_exact_case(NeighborStat, monkeypatch, seed, mixed, cap)


@pytest.mark.parametrize("seed", [1, 5, 10, 17, 22])
@pytest.mark.parametrize("mixed", [False, True])
def test_frame_atom_order_and_translation(monkeypatch, seed, mixed):
    check_permutations(NeighborStat, monkeypatch, seed, mixed)


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("separation", [SCALE - 1, SCALE, SCALE + 1])
def test_cutoff_boundary_and_virtual_overlap(
    monkeypatch: pytest.MonkeyPatch, periodic: bool, mixed: bool, separation: int
) -> None:
    check_cutoff_boundary(NeighborStat, monkeypatch, periodic, mixed, separation, 8)


@pytest.mark.parametrize("periodic", [False, True])
def test_real_overlap_in_final_partial_batch(
    monkeypatch: pytest.MonkeyPatch, periodic: bool
) -> None:
    check_overlap_in_tail(NeighborStat, monkeypatch, periodic, 8)
