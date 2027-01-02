# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reciprocal grids, mesh interpolation and their serialized settings."""

import itertools
import warnings
from unittest.mock import (
    Mock,
)

import array_api_strict as xp
import numpy as np
import pytest
import torch

from deepmd.dpmodel.long_range import (
    BaseInteractionKernel,
    LatentChargeLongRange,
    LESKernel,
    SOGKernel,
)
from deepmd.dpmodel.long_range.reciprocal import (
    kspace_energy,
    mesh_energy,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.neighbor.local.ownership import (
    FrameExchange,
)
from deepmd.dpmodel.neighbor.topology.all_pairs import (
    ALL_PAIRS,
)
from deepmd.dpmodel.neighbor.topology.geometry import (
    build_topologies,
)
from deepmd.dpmodel.neighbor.topology.reciprocal import (
    K_BLOCK,
    K_GRID,
    PME_MESH,
    build_fixed_k_grid,
    build_k_grid,
    build_mesh_grid,
    empty_k_grid,
    enumerate_k_grid_bounds,
    k_grid_bounds_of_cells,
    mesh_dims_of_cells,
)
from deepmd.execution.geometry.topology import (
    flatten_topologies,
    unflatten_topologies,
)
from tests.cases.data.periodic import (
    _periodic_case,
)
from tests.python.models.long_range.reference import (
    COULOMB_CONSTANT,
    _kspace_reference,
)
from tests.python.models.long_range.systems import (
    _cells,
    _long_range,
)

pytestmark = pytest.mark.cpu_ci


def _module_topologies(
    module: LatentChargeLongRange,
    coord: np.ndarray,
    n_node: np.ndarray,
    box: np.ndarray | None,
    atype: np.ndarray,
) -> dict:
    """The topologies of a module, built with its parameters."""
    return build_topologies(
        module.required_topologies(),
        coord,
        n_node,
        box,
        atype=atype,
        topology_params=module.topology_params(),
    )


def test_build_k_grid_orthogonality_and_guards() -> None:
    """The k points satisfy k . a_d = 2 pi n_d, every frame fills a row of its own."""
    box = np.array([[8.0, 0.6, 0.0], [0.0, 7.5, 0.4], [0.0, 0.0, 9.0]])[None]
    grid = build_k_grid(box, 2.0, np.zeros((4, 3)), np.array([4]))
    # Guard points complete the last block of each row.
    assert grid.mask.shape == grid.vec.shape[:3]
    assert grid.vec.shape[2] == K_BLOCK
    flat_mask = grid.mask.reshape(-1)
    count = int(flat_mask.sum())
    assert flat_mask[:count].all() and not flat_mask[count:].any()
    np.testing.assert_array_equal(grid.slot, [[0, 1, 2, 3]])
    vec = grid.vec.reshape(-1, 3)[:count]
    n_integer = vec @ box[0].T / (2 * np.pi)
    np.testing.assert_allclose(n_integer, np.round(n_integer), atol=1e-10)
    k_sq = np.sum(vec**2, axis=-1)
    assert (k_sq > 0).all() and (k_sq <= 4.0 + 1e-12).all()
    np.testing.assert_allclose(grid.volume, np.abs(np.linalg.det(box[0])))
    # Every integer point inside the sphere is present exactly once.
    ns = np.round(n_integer).astype(int)
    assert len({tuple(row) for row in ns}) == ns.shape[0]
    rec = 2 * np.pi * np.linalg.inv(box[0])
    n_d = np.ceil(2.0 * np.linalg.norm(box[0], axis=1) / (2 * np.pi)).astype(int)
    candidates = itertools.product(*(range(-n, n + 1) for n in n_d))
    expected = {
        n for n in candidates if n != (0, 0, 0) and np.sum((rec @ n) ** 2) <= 4.0
    }
    assert {tuple(row) for row in ns} == expected


def test_k_grid_phase_positions_with_spare_capacity() -> None:
    """Wrap physical positions and leave the unused capacity untouched."""
    box = xp.asarray([[[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]]])
    coord = xp.asarray([[9.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 12.0]])
    grid = build_k_grid(box, 2.0, coord, xp.asarray([2]))
    np.testing.assert_allclose(
        np.asarray(grid.coord), [[1.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 12.0]]
    )


def test_oversized_reciprocal_grids() -> None:
    """Neither a single axis nor a product of valid axes may wrap int64."""
    for huge in (np.diag([1e20, 10.0, 10.0]), 1e7 * np.eye(3)):
        cells = np.stack([np.eye(3), huge])
        for measure in (mesh_dims_of_cells, k_grid_bounds_of_cells):
            with pytest.raises(ValueError, match="frame 1 exceeds"):
                measure(cells, 1.0)
    with pytest.raises(ValueError, match="int64"):
        enumerate_k_grid_bounds([2**32, 2**32, 1])
    # Enumeration before filtering pads rows only in the tensor program.
    cells = np.stack([np.eye(3), 350000.0 * np.eye(3)])
    k_grid_bounds_of_cells(cells, 2 * np.pi)
    with pytest.raises(ValueError, match=r"frame 1 exceeds.*2 frame"):
        k_grid_bounds_of_cells(cells, 2 * np.pi, batched=True)


def test_mesh_capacity_by_transform() -> None:
    """Plan large meshes without allocating the corresponding FFT buffers."""
    sizes = ((2**20, 2, 2), (2048, 2048, 2048))
    box = np.stack([np.diag(size) for size in sizes])
    assert mesh_dims_of_cells(box, 1.0, full_fft=True) == sizes

    # The exact product fits until rounding of the last axis raises it to
    # 2**59 complex128 points. A real FFT stores only the half spectrum.
    cell = np.diag([2**19, 2**20, 2**20 - 1])
    assert mesh_dims_of_cells(cell, 1.0) == ((2**19, 2**20, 2**20),)
    with pytest.raises(ValueError, match=r"frame 0 exceeds.*complex128"):
        mesh_dims_of_cells(cell, 1.0, full_fft=True)

    # Only equal mesh shapes are transformed together, across all channels.
    cell = np.diag([2**18, 2**19, 2**20])
    mixed = np.stack([cell, cell[::-1], cell])
    assert len(mesh_dims_of_cells(mixed[:2], 1.0, channels=2, full_fft=True)) == 2
    with pytest.raises(ValueError, match=r"frame 2 exceeds.*2 channel"):
        mesh_dims_of_cells(mixed, 1.0, channels=2, full_fft=True)


def test_fixed_grid_capacity_uses_only_saved_bounds() -> None:
    """Missing planes warn even if a hypothetical ragged table cannot fit."""
    cell = np.eye(3)[None] * 1e7
    with pytest.warns(UserWarning, match=r"frame 0.*truncated"):
        fixed = build_fixed_k_grid(
            cell, [1, 1, 1], 1.0, np.zeros((1, 3)), np.array([1])
        )
    assert fixed.mask.sum() == 26

    # Each frame fits by itself, but an integer box covering all three
    # longest axes cannot be stored in a single shared table.
    model = _long_range(periodic=True, k_grid_mode="fixed")
    cells = np.stack([np.diag(row) for row in np.eye(3) * 1e7 + 1.0])
    with pytest.raises(ValueError, match="int64 address"):
        model.size_k_grid([{"box": cells}])
    assert model.needs_grid_stats()


def test_build_topologies_periodic_branching() -> None:
    """A cell switches the pair topology to guards and the k grid on, and back."""
    coord = np.random.default_rng(1).normal(size=(4, 3))
    atype = np.array([0, 1, 1, 0])
    n_node = np.array([4])
    box = np.eye(3)[None] * 10.0
    names = (ALL_PAIRS, K_GRID)
    params = {K_GRID: {"k_max": 2.0}}
    with_box = build_topologies(
        names, coord, n_node, box, atype=atype, topology_params=params
    )
    assert with_box[ALL_PAIRS].index.shape[1] == 4  # guards only
    assert not with_box[ALL_PAIRS].mask.any()
    assert with_box[K_GRID].mask.sum() > 0
    without_box = build_topologies(
        names, coord, n_node, None, atype=atype, topology_params=params
    )
    pairs = without_box[ALL_PAIRS]
    assert pairs.index.shape == (2, 8)
    assert pairs.mask.tolist() == [True] * 6 + [False] * 2
    np.testing.assert_allclose(
        pairs.vec[:6], coord[pairs.index[0, :6]] - coord[pairs.index[1, :6]]
    )
    assert not without_box[K_GRID].mask.any()
    assert build_topologies((), coord, n_node, atype=atype) == {}
    # Even a masked gather needs a valid endpoint on the compact node axis.
    for cell in (None, box):
        empty = build_topologies(
            names,
            coord[:0],
            np.array([0]),
            cell,
            atype=atype[:0],
            topology_params=params,
        )
        assert empty[ALL_PAIRS].index.shape == (2, 0)
    with pytest.raises(NotImplementedError, match="non-periodic"):
        build_topologies((ALL_PAIRS,), coord, n_node, box, atype=atype)
    with pytest.raises(ValueError, match="k_max"):
        build_topologies(names, coord, n_node, box, atype=atype)
    # Only the non-periodic sum admits pair exclusions.
    pair_excl = PairExclusions(2, [(0, 1)])
    with pytest.raises(NotImplementedError, match="pair_exclude_types"):
        build_topologies(
            names,
            coord,
            n_node,
            box,
            atype=atype,
            pair_excl=pair_excl,
            topology_params=params,
        )
    excluded = build_topologies(
        names, coord, n_node, None, atype=atype, pair_excl=pair_excl
    )
    assert 0 < excluded[ALL_PAIRS].mask.sum() < without_box[ALL_PAIRS].mask.sum()
    with pytest.raises(ValueError, match="nearly singular"):
        build_topologies(
            names, coord, n_node, np.zeros((1, 9)), atype=atype, topology_params=params
        )


def test_open_partition_topologies() -> None:
    """A partition exchanges only declared open pairs, even for a periodic model."""
    coord = np.zeros((2, 3))
    types = np.array([0, 1])
    counts = np.array([2])
    exchange = Mock(spec=FrameExchange)
    assert build_topologies((), coord, counts, atype=types, exchange=exchange) == {}
    with pytest.raises(ValueError, match="all_pairs"):
        build_topologies((K_GRID,), coord, counts, atype=types, exchange=exchange)
    pairs = build_topologies(
        (ALL_PAIRS, K_GRID), coord, counts, atype=types, exchange=exchange
    )
    assert tuple(pairs) == (ALL_PAIRS,)
    assert pairs[ALL_PAIRS].positions is coord
    assert pairs[ALL_PAIRS].exchange is exchange


def test_build_k_grid_pads_the_rows_of_the_frames() -> None:
    """Every frame keeps its own points and nodes; shorter rows end in masked guards."""
    box = np.stack([np.diag([8.0, 7.5, 9.0]), np.diag([5.0, 5.5, 6.0])])
    n_node = np.array([3, 5])
    grid = build_k_grid(box, 2.0, np.zeros((8, 3)), n_node)
    alone = [
        build_k_grid(box[f : f + 1], 2.0, np.zeros((n, 3)), np.array([n]))
        for f, n in enumerate(n_node)
    ]
    counts = [int(single.mask.sum()) for single in alone]
    blocks = max(-(-max(counts) // K_BLOCK), 2)
    assert grid.vec.shape == (2, blocks, K_BLOCK, 3)
    for f, single in enumerate(alone):
        mask = grid.mask[f].reshape(-1)
        vec = grid.vec[f].reshape(-1, 3)
        np.testing.assert_array_equal(mask, np.arange(blocks * K_BLOCK) < counts[f])
        np.testing.assert_allclose(
            vec[: counts[f]], single.vec[0].reshape(-1, 3)[: counts[f]]
        )
        guard = np.linalg.norm(vec[~mask], axis=-1)
        assert np.all(np.isfinite(guard) & (guard > 0))
    np.testing.assert_array_equal(grid.slot, [[0, 1, 2, -1, -1], [3, 4, 5, 6, 7]])


@pytest.mark.parametrize("kernel", [LESKernel(alpha=0.6), SOGKernel(n_gaussian=3)])
def test_kspace_energy_of_padded_frames_matches_frames_alone(
    kernel: BaseInteractionKernel,
) -> None:
    """Frames of unequal node counts, an empty one among them, sum as they do alone."""
    box = np.stack(
        [np.diag([8.0, 7.5, 9.0]), np.diag([6.0, 6.5, 7.0]), np.diag([5.0, 5.5, 6.0])]
    )
    n_node = np.array([4, 0, 6])
    rng = np.random.default_rng(3)
    coord = rng.uniform(0.0, 5.0, (10, 3))
    charge = rng.normal(0.0, 0.5, (10, 2))
    energy = kspace_energy(charge, build_k_grid(box, 2.5, coord, n_node), kernel)
    start = 0
    for f, n in enumerate(n_node):
        if n == 0:
            continue
        nodes = slice(start, start + n)
        alone = build_k_grid(box[f : f + 1], 2.5, coord[nodes], np.array([n]))
        np.testing.assert_allclose(
            energy[nodes], kspace_energy(charge[nodes], alone, kernel), rtol=1e-12
        )
        start += n


def test_kspace_energy_keeps_the_self_term_without_wave_numbers() -> None:
    """A periodic frame without spectral modes keeps its self term.

    A small cell and a wide kernel leave only -k_e K(0) q_i² / 2 on each
    node. Without a cell the reciprocal contribution vanishes.
    """
    kernel = LESKernel(alpha=0.03)
    k_max = kernel.kspace_cutoff()
    box = np.diag([3.0, 3.0, 3.0])[None]
    assert 2.0 * np.pi / 3.0 > k_max
    coord = np.array([[0.2, 0.3, 0.4], [1.7, 1.6, 1.5]])
    charge = np.array([[1.0], [-1.0]])
    n_node = np.array([2])
    expected = -0.5 * COULOMB_CONSTANT * 2.0 * 0.03 / np.sqrt(np.pi) * charge[:, 0] ** 2
    for grid in (
        build_k_grid(box, k_max, coord, n_node),
        build_fixed_k_grid(box, np.array([1, 1, 1]), k_max, coord, n_node),
    ):
        assert not np.any(grid.mask)
        np.testing.assert_allclose(
            kspace_energy(charge, grid, kernel), expected, rtol=1e-12
        )
    mesh = build_mesh_grid(box, 0.5, coord, n_node)
    frame_id = np.zeros(2, dtype=np.int64)
    np.testing.assert_allclose(
        mesh_energy(charge, mesh, frame_id, kernel, 8), expected, rtol=1e-4
    )
    np.testing.assert_array_equal(
        kspace_energy(charge, empty_k_grid(1, coord), kernel), 0.0
    )


def test_enumerate_k_grid_bounds() -> None:
    """The grid is the lexicographic meshgrid of the bounds, without the zero vector."""
    n_grid = enumerate_k_grid_bounds([2, 1, 0])
    assert n_grid.shape == (5 * 3 * 1 - 1, 3)
    assert not np.any(np.all(n_grid == 0, axis=-1))
    expected = [
        (n0, n1, 0) for n0 in range(-2, 3) for n1 in range(-1, 2) if (n0, n1) != (0, 0)
    ]
    np.testing.assert_array_equal(n_grid, np.asarray(expected, dtype=np.int64))
    for bounds in ([1, -1, 0], [-0.9, 1.1, 2]):
        with pytest.raises(ValueError, match="bounds"):
            enumerate_k_grid_bounds(bounds)


def test_fixed_k_grid_matches_ragged_enumeration() -> None:
    """Away from the cutoff, both grids select the same lattice points."""
    box = _cells()
    k_max = 2.0
    bounds = np.max(k_grid_bounds_of_cells(box, k_max), axis=0)
    nk = enumerate_k_grid_bounds(bounds).shape[0]
    n_node = np.array([4, 5])
    fixed = build_fixed_k_grid(box, bounds, k_max, np.zeros((9, 3)), n_node)
    assert fixed.vec.shape == (2, -(-nk // K_BLOCK), K_BLOCK, 3)
    ragged = build_k_grid(box, k_max, np.zeros((9, 3)), n_node)
    for frame in range(2):
        expected = {
            tuple(row) for row in np.round(ragged.vec[frame][ragged.mask[frame]], 8)
        }
        got = {tuple(row) for row in np.round(fixed.vec[frame][fixed.mask[frame]], 8)}
        assert got == expected
    # The smaller cell masks more points of the shared grid.
    assert fixed.mask[0].sum() < fixed.mask[1].sum()
    np.testing.assert_allclose(fixed.volume, np.abs(np.linalg.det(box)), rtol=1e-12)

    # The first excluded plane is outside the cutoff, even though a ceiling
    # on the continuous bound gives four.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        complete = build_fixed_k_grid(
            10 * np.eye(3)[None], [3, 3, 3], k_max, np.zeros((1, 3)), np.array([1])
        )
    assert complete.mask.sum() == 146

    # The same integer bounds truncate a larger cell or a wider spectrum.
    with pytest.warns(UserWarning, match="truncated"):
        bigger = build_fixed_k_grid(box * 2.0, bounds, k_max, np.zeros((9, 3)), n_node)
    assert bigger.vec.shape == (2, -(-nk // K_BLOCK), K_BLOCK, 3)
    # Within the integer bounds the spherical cutoff still applies.
    k2 = np.sum(bigger.vec**2, axis=-1)
    real = (np.arange(bigger.mask[0].size) < nk).reshape(bigger.mask.shape[1:])
    np.testing.assert_array_equal(bigger.mask, real & (k2 <= k_max * k_max))
    assert bigger.mask.sum() > fixed.mask.sum()
    with pytest.warns(UserWarning, match="truncated"):
        build_fixed_k_grid(box, bounds, k_max * 2.0, np.zeros((9, 3)), n_node)


def test_wave_vectors_on_cutoff_sphere() -> None:
    """Each lattice contraction selects its own modes at a rounding boundary."""
    cell = np.array([[[5.0, 1, 1], [1, 6, 1], [1, 2, 7]]])
    radius = 3.5134580116950636
    args = (radius, np.zeros((1, 3)), np.array([1]))
    bounds = k_grid_bounds_of_cells(cell, radius)[0]
    modes = enumerate_k_grid_bounds(bounds).astype(np.float64)
    basis = 2 * np.pi * np.linalg.inv(cell)
    for grid, vectors in (
        (build_k_grid(cell, *args), modes @ basis[0].T),
        (
            build_fixed_k_grid(cell, bounds, *args),
            np.einsum("jm,fdm->fjd", modes, basis)[0],
        ),
    ):
        expected = modes[np.sum(vectors**2, axis=-1) <= radius**2]
        selected = grid.vec[grid.mask] @ cell[0].T / (2 * np.pi)
        np.testing.assert_array_equal(np.rint(selected), expected)


def test_grid_configuration() -> None:
    """Periodic options and explicit bounds require the corresponding grid mode."""
    for options in (
        {"k_grid_mode": "fixed"},
        {"k_grid_mode": "pme"},
        {"pme_spacing": 1.0},
        {"pme_order": 6},
        {"decouple_k_grid": True},
    ):
        with pytest.raises(ValueError, match="periodic"):
            _long_range(**options)
    with pytest.raises(ValueError, match="k_grid_mode"):
        _long_range(periodic=True, k_grid_mode="dense")
    with pytest.raises(ValueError, match="k_grid_bounds"):
        _long_range(periodic=True, k_grid_mode="ragged", k_grid_bounds=[3, 3, 3])
    with pytest.raises(ValueError, match="non-negative"):
        _long_range(periodic=True, k_grid_mode="fixed", k_grid_bounds=[0, 0, 0])
    for order in (1, 2.9):
        with pytest.raises(ValueError, match="pme_order"):
            _long_range(periodic=True, pme_order=order)
    with pytest.raises(ValueError, match="pme_spacing"):
        _long_range(periodic=True, pme_spacing=-1.0)
    # An explicit grid can specify the spacing for conversion to a mesh.
    fixed = _long_range(
        periodic=True, k_grid_mode="fixed", k_grid_bounds=[2, 2, 2], pme_spacing=1.0
    )
    torch.testing.assert_close(
        fixed.k_grid_bounds,
        torch.tensor(
            [2, 2, 2], dtype=torch.int64, device=next(fixed.parameters()).device
        ),
    )
    assert fixed.mesh_spacing() == 1.0


def _axis_maxima_cells() -> np.ndarray:
    """A different cell supplies the maximum length along each axis."""
    return np.array([np.diag(v) for v in ((16, 7, 8), (6, 14, 9), (8, 9, 12))], float)


def test_fixed_k_grid_stats_size_the_grid() -> None:
    """The grid covers all lattice vectors, including those of earlier batches."""
    long_range = _long_range(periodic=True, k_grid_mode="fixed")
    coord = np.zeros((9, 3))
    atype = np.zeros(9, dtype=np.int64)
    with pytest.raises(ValueError, match="compute_input_stats"):
        _module_topologies(long_range, coord, np.array([4, 5]), _cells(), atype)
    absent = np.zeros((1, 9))
    with pytest.raises(ValueError, match="No sampled frame contains a cell"):
        long_range.compute_input_stats([{"coord": np.zeros((1, 3))}, {"box": absent}])
    for invalid in (np.ones((1, 9)), np.full((1, 9), np.nan)):
        with pytest.raises(ValueError, match="nonfinite or nearly singular"):
            long_range.compute_input_stats([{"box": invalid}])
    box = _axis_maxima_cells()
    first = np.concatenate([absent, box[:1].reshape(1, 9)])
    long_range.compute_input_stats([{"box": first}, {"box": box[1:]}])
    # ceil(2 alpha sqrt(log(1 / tolerance)) * length / (2 pi)).
    expected = np.array([7, 6, 5])
    torch.testing.assert_close(
        long_range.k_grid_bounds,
        torch.as_tensor(
            expected, dtype=torch.int64, device=next(long_range.parameters()).device
        ),
    )
    topologies = _module_topologies(long_range, coord, np.array([4, 5]), box[1:], atype)
    nk = np.prod(2 * expected + 1) - 1
    assert topologies["k_grid"].vec.shape == (2, -(-nk // K_BLOCK), K_BLOCK, 3)
    record = long_range.serialize()
    assert record["k_grid_mode"] == "fixed"
    restored = LatentChargeLongRange.deserialize(record)
    assert restored.k_grid_mode == "fixed"
    torch.testing.assert_close(restored.k_grid_bounds, long_range.k_grid_bounds)


def test_periodic_grid_defaults_and_legacy_record() -> None:
    """Periodic models default to PME and records without a mode use direct sums."""
    default = _long_range(periodic=True)
    assert default.required_topologies() == (ALL_PAIRS, PME_MESH)
    record = default.serialize()
    assert record["k_grid_mode"] == "pme"
    assert record["pme_order"] == 8
    assert default.mesh_spacing() == pytest.approx(
        0.75 * np.pi / default.kernel.kspace_cutoff(default.kspace_tolerance)
    )
    record.pop("k_grid_mode")
    legacy = LatentChargeLongRange.deserialize(record)
    assert legacy.k_grid_mode == "ragged"
    assert legacy.required_topologies() == (ALL_PAIRS, K_GRID)
    assert legacy.k_grid_bounds is None
    assert not legacy.decouple_k_grid
    assert legacy.frozen_k_max is None


@pytest.mark.parametrize(
    ("mode", "bounds", "alpha"),
    [("ragged", None, 1.5), ("fixed", [5, 5, 5], 0.05)],
)
@torch.no_grad()
def test_decoupled_k_grid_ignores_kernel_drift(
    mode: str, bounds: list[int] | None, alpha: float
) -> None:
    """A decoupled grid keeps the initial cutoff across updates and reloads."""
    coord = np.random.default_rng(3).normal(size=(5, 3))
    atype = np.zeros(5, dtype=np.int64)
    n_node = np.array([5])
    box = np.eye(3)[None] * 8.0

    decoupled = _long_range(
        periodic=True, k_grid_mode=mode, k_grid_bounds=bounds, decouple_k_grid=True
    )
    assert decoupled.frozen_k_max == pytest.approx(
        LESKernel(alpha=0.3).kspace_cutoff(1e-8)
    )
    initial = _module_topologies(decoupled, coord, n_node, box, atype)[K_GRID]
    decoupled.kernel.log_alpha.fill_(np.log(alpha))
    drifted = _module_topologies(decoupled, coord, n_node, box, atype)[K_GRID]
    np.testing.assert_array_equal(drifted.vec, initial.vec)
    np.testing.assert_array_equal(drifted.mask, initial.mask)
    if mode == "ragged":
        coupled = _long_range(periodic=True, k_grid_mode=mode)
        reference = _module_topologies(coupled, coord, n_node, box, atype)[K_GRID]
        np.testing.assert_array_equal(initial.vec, reference.vec)
        coupled.kernel.log_alpha.fill_(np.log(alpha))
        moved = _module_topologies(coupled, coord, n_node, box, atype)[K_GRID]
        assert np.sum(moved.mask) > np.sum(initial.mask)

    # Restoring the drifted kernel preserves the original cutoff.
    record = decoupled.serialize()
    assert record["decouple_k_grid"] is True
    assert record["frozen_k_max"] == pytest.approx(decoupled.frozen_k_max)
    restored = LatentChargeLongRange.deserialize(record)
    assert restored.decouple_k_grid
    assert restored.frozen_k_max == pytest.approx(decoupled.frozen_k_max)
    assert restored.kernel.kspace_cutoff(1e-8) != pytest.approx(restored.frozen_k_max)
    rebuilt = _module_topologies(restored, coord, n_node, box, atype)[K_GRID]
    np.testing.assert_array_equal(rebuilt.vec, initial.vec)
    np.testing.assert_array_equal(rebuilt.mask, initial.mask)


def test_pme_mesh_grid_build_and_flatten() -> None:
    """The mesh grid packs the cells and the mesh, flags the frames and flattens."""
    coord = np.random.default_rng(1).normal(size=(4, 3))
    atype = np.array([0, 1, 1, 0])
    box = np.repeat(_cells()[1:], 2, axis=0)
    spacing = 0.66
    params = {PME_MESH: {"spacing": spacing}}
    tops = build_topologies(
        ("all_pairs", PME_MESH),
        coord,
        np.array([2, 2]),
        box,
        atype=atype,
        topology_params=params,
    )
    mesh = tops[PME_MESH]
    np.testing.assert_array_equal(mesh.box, box)
    assert mesh.mask.shape == (2,) and mesh.mask.all()
    dims = tuple(m.shape[0] for m in (mesh.mode_1, mesh.mode_2, mesh.mode_3))
    assert (dims, dims) == mesh_dims_of_cells(box, spacing)
    # Distinct axis lengths distinguish mode_1, mode_2 and mode_3 during flattening.
    assert len(set(dims)) == 3
    # Each axis lists its integer frequencies in FFT order.
    for mode, size in zip((mesh.mode_1, mesh.mode_2, mesh.mode_3), dims, strict=True):
        expected = np.arange(size, dtype=float)
        np.testing.assert_array_equal(
            mode, np.where(expected > size // 2, expected - size, expected)
        )
    assert tops["all_pairs"].index.shape[1] == 4  # guards only
    fields = {
        ALL_PAIRS: ("index", "vec", "mask"),
        PME_MESH: (
            "box",
            "volume",
            "coord",
            "strain",
            "mask",
            "mode_1",
            "mode_2",
            "mode_3",
        ),
    }
    flat = flatten_topologies(tops)
    back = unflatten_topologies((ALL_PAIRS, PME_MESH), flat)
    order = [(name, key) for name, keys in fields.items() for key in keys]
    for item, (name, key) in zip(flat, order, strict=True):
        original = getattr(tops[name], key)
        np.testing.assert_array_equal(item, original)
        np.testing.assert_array_equal(getattr(back[name], key), original)
    # Without a cell, only the direct pair sum contributes.
    tops_np = build_topologies(
        ("all_pairs", PME_MESH),
        coord,
        np.array([2, 2]),
        None,
        atype=atype,
        topology_params=params,
    )
    assert tops_np["all_pairs"].mask.any()
    assert not tops_np[PME_MESH].mask.any()
    with pytest.raises(ValueError, match="spacing"):
        build_topologies((PME_MESH,), coord, np.array([4]), box, atype=atype)


def test_pme_mesh_dims_resolve_every_cell() -> None:
    """The mesh is the smallest even 7-smooth one resolving every cell."""

    def smooth(size: int) -> bool:
        for factor in (2, 3, 5, 7):
            while size % factor == 0:
                size //= factor
        return size == 1

    box = _axis_maxima_cells()
    for spacing in (0.37, 0.5, 1.1):
        assert mesh_dims_of_cells(box[:0], spacing) == ()
        dims = mesh_dims_of_cells(box, spacing)
        assert dims[::-1] == mesh_dims_of_cells(box[::-1], spacing)
        lengths = np.linalg.norm(box, axis=-1).ravel()
        for size, length in zip(
            itertools.chain.from_iterable(dims), lengths, strict=True
        ):
            assert size % 2 == 0 and size >= length / spacing and smooth(size)
            assert not any(
                smooth(n) for n in range(2, size, 2) if n >= length / spacing
            )


def test_pme_energy_converges_to_direct_reference() -> None:
    """Mesh refinement approaches the analytic LES sum of a neutral cell."""
    positions, types, box = _periodic_case()
    coord = positions[0]
    charge = np.array([1.0, -0.5])[types[0], None]
    charge -= charge.mean(axis=0, keepdims=True)
    reference = _kspace_reference(
        coord, charge, box[0], {"type": "les", "alpha": 0.3}, tolerance=1e-10
    ).sum()
    frame_id = np.zeros(len(coord), dtype=np.int64)
    errors = []
    for spacing in (2.0, None):
        module = _long_range(periodic=True, pme_spacing=spacing)
        mesh = build_mesh_grid(
            box, module.mesh_spacing(), coord, np.array([len(coord)])
        )
        energy = mesh_energy(charge, mesh, frame_id, module.kernel, module.pme_order)
        errors.append(abs(energy.sum() - reference))
    assert errors[1] < errors[0]
    assert errors[1] < 1e-6 * abs(reference)


def test_pme_self_correction_in_a_mixed_batch() -> None:
    """A two-point mesh keeps only the self term next to a spectral mesh."""
    kernel = LESKernel(alpha=1.0)
    box = np.array([np.diag([length, 8.0, 8.0]) for length in (8.0, 12.0)])
    frac = np.array([[1, 2, 2], [5, 2, 2]]) / 16.0
    coord = (frac @ box).reshape(-1, 3)
    charge = np.array([[1.0], [-1.0]] * 2)
    frame_id = np.array([0, 0, 1, 1])
    assert mesh_dims_of_cells(box, 4.5) == ((2, 2, 2), (4, 2, 2))
    mesh = build_mesh_grid(box, 4.5, coord, np.array([2, 2]))
    energy = mesh_energy(charge, mesh, frame_id, kernel, 2).reshape(2, 2).sum(-1)
    # Only the modes ±(1, 0, 0) survive on the second mesh. The two
    # charges are one grid point apart with linear weights (3/4, 1/4).
    k2 = (2 * np.pi / 12.0) ** 2
    spectral = 1.25 * 4 * np.pi * np.exp(-k2 / 4) / (k2 * 12 * 8 * 8)
    expected = COULOMB_CONSTANT * (np.array([0.0, spectral]) - 2 / np.sqrt(np.pi))
    np.testing.assert_allclose(energy, expected, rtol=1e-13)


def test_pme_round_trip() -> None:
    """The record keeps the pme mode, the order and the spacing."""
    long_range = _long_range(periodic=True, pme_spacing=1.0, pme_order=5)
    record = long_range.serialize()
    assert record["k_grid_mode"] == "pme"
    assert record["pme_order"] == 5
    assert record["pme_spacing"] == 1.0
    restored = LatentChargeLongRange.deserialize(record)
    assert restored.k_grid_mode == "pme"
    assert restored.pme_order == 5
    assert restored.pme_spacing == 1.0
