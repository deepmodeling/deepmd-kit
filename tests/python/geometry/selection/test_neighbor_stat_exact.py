# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check both neighbor counters against the same integer image enumeration."""

from copy import (
    deepcopy,
)

import numpy as np
import pytest

from tests.python.geometry.selection.integer_oracle import (
    NTYPES,
    SCALE,
    as_data,
    integer_case,
)


@pytest.fixture(params=["numpy", "torch"])
def stat_type(request: pytest.FixtureRequest) -> type:
    if request.param == "numpy":
        from deepmd.execution.geometry.statistics import NeighborStatDP as NeighborStat
    else:
        from deepmd.execution.geometry.statistics import (
            NeighborStat,
        )

    return NeighborStat


# A cap of eight exercises both sides of a batch boundary. Multi-system
# records also switch between free and periodic boundaries in both orders.
@pytest.mark.parametrize(
    ("seed", "cap", "mixed"),
    [
        pytest.param(0, None, False, id="isolated"),
        pytest.param(1, 8, True, id="short-wrapped"),
        pytest.param(2, 8, False, id="full-batch"),
        pytest.param(3, 8, True, id="partial-tail"),
        pytest.param(6, 1, False, id="wrapped-with-virtual"),
        pytest.param(10, None, False, id="periodic-then-free"),
        pytest.param(11, 100, True, id="oversized-cap"),
        pytest.param(14, None, False, id="distinct-type-maxima"),
        pytest.param(14, None, True, id="joint-maximum"),
        pytest.param(15, 8, False, id="many-images"),
        pytest.param(16, 1, True, id="free-then-periodic"),
        pytest.param(17, 8, False, id="multiple-batches"),
        pytest.param(18, 3, True, id="self-images"),
        pytest.param(21, 8, False, id="nearest-outside-counting-radius"),
    ],
)
def test_matches_independent_integer_oracle(
    stat_type: type,
    monkeypatch: pytest.MonkeyPatch,
    seed: int,
    mixed: bool,
    cap: int | None,
) -> None:
    records, cutoff, reference = integer_case(seed)
    data = as_data(records)
    if cap is None:
        monkeypatch.delenv("DP_NEIGHBOR_STAT_BATCH_SIZE", raising=False)
    else:
        monkeypatch.setenv("DP_NEIGHBOR_STAT_BATCH_SIZE", str(cap))
    monkeypatch.setenv("DP_INFER_BATCH_SIZE", "1000000")
    before = deepcopy(list(data.iter_neighbor_sets()))
    actual = stat_type(NTYPES, cutoff / SCALE, mixed).get_stat(data)
    expected = reference[int(mixed)]
    assert actual[0] == expected[0]
    np.testing.assert_array_equal(actual[1], expected[1])
    for current, original in zip(data.iter_neighbor_sets(), before, strict=True):
        np.testing.assert_equal(current, original)


@pytest.mark.parametrize(("seed", "mixed"), [(10, False), (17, False), (22, True)])
def test_frame_atom_order_and_translation(
    stat_type: type, monkeypatch: pytest.MonkeyPatch, seed: int, mixed: bool
) -> None:
    records, cutoff, reference = integer_case(seed)
    rng = np.random.default_rng(seed)
    transformed = []
    for periodic, arrays in records:
        frames = rng.permutation(len(arrays["coord"]))
        atoms = rng.permutation(arrays["coord"].shape[1])
        changed = {
            "coord": arrays["coord"][frames][:, atoms]
            + [SCALE, -2 * SCALE, SCALE // 2],
            "type": arrays["type"][frames][:, atoms],
            "cell": arrays["cell"][frames],
        }
        if periodic:
            changed["coord"][:, 1] += 2 * changed["cell"][:, 0]
        transformed.append((periodic, changed))
    monkeypatch.delenv("DP_NEIGHBOR_STAT_BATCH_SIZE", raising=False)
    monkeypatch.delenv("DP_INFER_BATCH_SIZE", raising=False)
    actual = stat_type(NTYPES, cutoff / SCALE, mixed).get_stat(as_data(transformed))
    expected = reference[int(mixed)]
    assert actual[0] == expected[0]
    np.testing.assert_array_equal(actual[1], expected[1])


@pytest.mark.parametrize(("periodic", "mixed"), [(False, True), (True, False)])
@pytest.mark.parametrize("separation", [SCALE - 1, SCALE, SCALE + 1])
def test_cutoff_boundary_and_virtual_overlap(
    stat_type: type,
    monkeypatch: pytest.MonkeyPatch,
    periodic: bool,
    mixed: bool,
    separation: int,
) -> None:
    coords = np.tile([[0, 0, 0], [separation, 0, 0], [0, 0, 0]], (9, 1, 1))
    if periodic:
        coords[:, 1, 0] += 8 * SCALE
    records = [
        (
            periodic,
            {
                "coord": coords,
                "cell": np.tile(np.eye(3, dtype=int) * 4 * SCALE, (9, 1, 1)),
                "type": np.tile([0, 1, -1], (9, 1)),
            },
        )
    ]
    monkeypatch.setenv("DP_NEIGHBOR_STAT_BATCH_SIZE", "8")
    actual = stat_type(NTYPES, 1.0, mixed).get_stat(as_data(records))
    assert actual[0] == separation / SCALE
    if mixed:
        expected = [int(separation < SCALE)]
    else:
        expected = [int(separation < SCALE), int(separation < SCALE), 0]
    np.testing.assert_array_equal(actual[1], expected)


@pytest.mark.parametrize("periodic", [False, True])
def test_real_overlap_in_final_partial_batch(
    stat_type: type, monkeypatch: pytest.MonkeyPatch, periodic: bool
) -> None:
    coord = np.tile([[0, 0, 0], [SCALE, 0, 0]], (9, 1, 1))
    coord[-1, 1] = coord[-1, 0]
    records = [
        (
            periodic,
            {
                "coord": coord,
                "cell": np.tile(np.eye(3, dtype=int) * 4 * SCALE, (9, 1, 1)),
                "type": np.zeros((9, 2), dtype=np.int32),
            },
        )
    ]
    monkeypatch.setenv("DP_NEIGHBOR_STAT_BATCH_SIZE", "8")
    with pytest.raises(RuntimeError, match="overlapping"):
        stat_type(NTYPES, 1.5).get_stat(as_data(records))
