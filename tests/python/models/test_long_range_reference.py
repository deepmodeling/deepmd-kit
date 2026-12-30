# SPDX-License-Identifier: LGPL-3.0-or-later
"""Primitives of the long-range modules: pair topology, kernels and constraint."""

import itertools
import pathlib

import numpy as np
import pytest
from scipy.integrate import (
    trapezoid,
)
from scipy.special import (
    erf,
)

from deepmd.config.arguments.long_range import (
    long_range_args,
)
from deepmd.dpmodel.fitting.latent_charge import (
    LatentChargeFitting,
)
from deepmd.dpmodel.long_range import (
    COULOMB_CONSTANT,
    BaseInteractionKernel,
    LatentChargeLongRange,
    LESKernel,
    SOGKernel,
)
from deepmd.dpmodel.long_range.multipole import (
    MultipoleOperator,
)
from deepmd.dpmodel.long_range.reciprocal import (
    prepare_reciprocal,
)
from deepmd.dpmodel.model import (
    get_model,
)
from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.graph import (
    ALL_PAIRS,
    K_BLOCK,
    K_GRID,
    PME_MESH,
    build_k_grid,
    build_pair_graph,
    build_topologies,
    enumerate_k_grid_bounds,
    pair_force_virial,
    unordered_pair_index,
)


@pytest.mark.parametrize(
    ("counts", "masked"),
    [
        ([0], False),
        ([1, 2], True),
        ([3, 0, 1, 5], False),
        ([7, 200, 1, 0, 33], True),
        ([1000], False),
    ],
)
def test_pair_index_matches_brute_force(counts: list[int], masked: bool) -> None:
    """Each frame contributes the strict upper triangle of its valid nodes."""
    nodes = np.arange(sum(counts))
    mask = np.random.default_rng(0).random(len(nodes)) > 0.3 if masked else None
    pairs = []
    for frame in np.split(nodes, np.cumsum(counts)[:-1]):
        valid = frame if mask is None else frame[mask[frame]]
        pairs.append(valid[np.array(np.triu_indices(len(valid), k=1))])
    index = unordered_pair_index(np.asarray(counts), mask)
    np.testing.assert_array_equal(index, np.concatenate(pairs, axis=1))


def test_pair_force_virial_of_a_central_potential() -> None:
    """For E = sum 1/r the assembled force is Newtonian and the virial sums."""
    coord = np.array([[0.0, 0.0, 0.0], [1.0, 0.2, 0.0], [0.0, 1.5, 0.3]])
    pairs = build_pair_graph(coord, np.array([3]), np.array([0, 1, 0]))
    # d(1/r)/d(vec) on the real pairs; the zero-length guards carry no gradient.
    r = np.where(pairs.mask, np.linalg.norm(pairs.vec, axis=-1), 1.0)
    grad = np.where(pairs.mask[:, None], -pairs.vec / r[:, None] ** 3, 0.0)
    force, atom_virial, virial = pair_force_virial(
        grad, pairs.vec, pairs.index, pairs.mask, np.array([3])
    )
    expected = np.zeros((3, 3))
    for i, j in itertools.permutations(range(3), 2):
        d = coord[i] - coord[j]
        expected[i] += d / np.linalg.norm(d) ** 3
    np.testing.assert_allclose(force, expected, rtol=1e-12)
    np.testing.assert_allclose(atom_virial.sum(0), virial[0], rtol=1e-12)
    # The virial of central pairs in a cluster is sum_i r_i (x) f_i.
    np.testing.assert_allclose(virial[0], coord.T @ force, rtol=1e-12, atol=1e-15)


def test_pair_force_virial_orients_the_pair_virial() -> None:
    """The virial of a pair is -g_p (x) pair_vec, the gradient index first."""
    coord = np.array([[0.0, 0.0, 0.0], [1.0, 0.2, 0.0], [0.0, 1.5, 0.3]])
    pairs = build_pair_graph(coord, np.array([3]), np.array([0, 1, 0]))
    # A gradient that is not parallel to its pair, for which the virial is
    # not symmetric and its orientation shows.
    rng = np.random.default_rng(1)
    grad = np.where(pairs.mask[:, None], rng.normal(size=pairs.vec.shape), 0.0)
    _, atom_virial, virial = pair_force_virial(
        grad, pairs.vec, pairs.index, pairs.mask, np.array([3])
    )
    expected = -np.einsum("pa,pb->ab", grad, pairs.vec)
    assert not np.allclose(expected, expected.T)
    np.testing.assert_allclose(virial[0], expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(atom_virial.sum(0), expected, rtol=1e-12, atol=1e-15)


def test_les_kernel_closed_form() -> None:
    """LES is erf(alpha r)/r, finite at contact."""
    kernel = LESKernel(alpha=0.7)
    r = np.array([0.0, 0.5, 2.0, 9.0])
    values = kernel(r**2)
    np.testing.assert_allclose(values[1:], erf(0.7 * r[1:]) / r[1:], rtol=1e-10)
    np.testing.assert_allclose(values[0], 2 * 0.7 / np.sqrt(np.pi), rtol=1e-10)


def test_sog_kernel_closed_form_and_defaults() -> None:
    """SOG is sum_k a_k exp(-r^2 / 2 sigma_k^2); the defaults discretize 1/r."""
    kernel = SOGKernel(amplitude=[0.7, -0.2], width=[0.8, 1.7])
    r = np.array([0.0, 1.1, 3.0])
    expected = 0.7 * np.exp(-(r**2) / (2 * 0.8**2)) - 0.2 * np.exp(
        -(r**2) / (2 * 1.7**2)
    )
    np.testing.assert_allclose(kernel(r**2), expected, rtol=1e-12)
    # A scalar amplitude is shared by every Gaussian.
    shared = SOGKernel(amplitude=0.4, width=[0.8, 1.7])
    expected = 0.4 * (np.exp(-(r**2) / (2 * 0.8**2)) + np.exp(-(r**2) / (2 * 1.7**2)))
    np.testing.assert_allclose(shared(r**2), expected, rtol=1e-12)
    default = SOGKernel(n_gaussian=3, base_width=2.0, width_ratio=1.5)
    np.testing.assert_allclose(np.exp(default.log_width), [2.0, 3.0, 4.5])
    np.testing.assert_allclose(
        default.amplitude, np.sqrt(2 / np.pi) * np.log(1.5) / np.array([2.0, 3.0, 4.5])
    )
    # The default kernel exerts the Coulomb force, r^2 K'(r) = -1, between a
    # few times its first width and a fraction of its widest one.
    default = SOGKernel()
    r = np.geomspace(6.5, 150.0, 200)
    step = 1e-4 * r
    slope = (default((r + step) ** 2) - default((r - step) ** 2)) / (2 * step)
    np.testing.assert_allclose(r**2 * slope, -1.0, rtol=0, atol=5e-3)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"type": "les", "alpha": 0.0},
        {"type": "sog", "width": [1.0, -2.0], "amplitude": 1.0},
        {"type": "sog", "width": [1.0, 2.0], "amplitude": [1.0, 2.0, 3.0]},
        {"type": "sog", "width": [1.0, 2.0]},
        {"type": "sog", "width_ratio": 1.0},
    ],
)
def test_kernel_parameter_domain(kwargs: dict) -> None:
    """Widths must be positive and increase by default; amplitudes match the Gaussians."""
    options = kwargs.copy()
    kernel_cls = BaseInteractionKernel.get_class_by_type(options.pop("type"))
    with pytest.raises(ValueError):
        kernel_cls(**options)


def _model_config() -> dict:
    return {
        "type": "standard",
        "type_map": ["A", "B"],
        "descriptor": {"type": "dpa4c", "rcut": 3.0, "channels": 8, "seed": 1},
        "fitting_net": {"type": "ener", "neuron": [8], "seed": 2},
        "long_range": {"type": "latent_charge", "charge_net": {"neuron": [4]}},
    }


def test_kernel_defaults_to_les() -> None:
    """A configuration without a kernel, or without its type, selects LES."""
    args = long_range_args()
    config = args.normalize_value({"type": "latent_charge"}, trim_pattern="_*")
    assert config["kernel"] == {"type": "les", "alpha": 1.0, "trainable": True}
    config = args.normalize_value(
        {"type": "latent_charge", "kernel": {"alpha": 2.0}}, trim_pattern="_*"
    )
    assert config["kernel"]["type"] == "les"
    model = get_model(_model_config())
    kernel = model.atomic_model.long_range.kernel
    assert isinstance(kernel, LESKernel)
    np.testing.assert_allclose(np.exp(kernel.log_alpha), 1.0)


def test_full_cutoff_rejects_bounded_pair_table(tmp_path: pathlib.Path) -> None:
    """A bounded pair table cannot limit a long-range model's full neighborhood."""
    table = tmp_path / "table.txt"
    np.savetxt(table, np.column_stack([np.linspace(0.0, 6.0, 61), *[np.zeros(61)] * 3]))
    child = _model_config()
    pairtab = {"type": "pairtab", "tab_file": str(table), "rcut": 5.0, "sel": 20}
    with pytest.raises(NotImplementedError, match="NeighborGraph"):
        get_model(
            {
                "type": "linear_ener",
                "type_map": ["A", "B"],
                "weights": "sum",
                "models": [child, pairtab],
            }
        )


def _long_range(*, numb_fparam: int = 0, **options: object) -> LatentChargeLongRange:
    charge_net = LatentChargeFitting(
        "latent_charge", 2, 4, 2, neuron=[4], numb_fparam=numb_fparam, seed=1
    )
    return LatentChargeLongRange(charge_net, LESKernel(alpha=0.3), **options)


def test_constraint_shifts_one_channel_over_the_charged_atoms() -> None:
    """The constrained channel sums to the target over the charged atoms only."""
    constraint = {"source": "fparam", "channel": 1, "fparam_index": 0}
    record = _long_range(numb_fparam=1, charge_constraint=constraint).serialize()
    long_range = LatentChargeLongRange.deserialize(record)
    assert long_range.charge_constraint == constraint
    assert long_range.required_topologies() == (ALL_PAIRS,)
    assert not long_range.uses_charge_spin()
    rng = np.random.default_rng(2)
    charge = rng.normal(size=(7, 2))
    node_mask = np.array([True, True, False, True, True, True, False])
    charge[~node_mask] = 0.0
    n_node = np.array([4, 3])
    frame_id = np.array([0, 0, 0, 0, 1, 1, 1])
    fparam = np.array([[1.5], [-2.0]])
    constrained = long_range._constrain(
        charge, node_mask, frame_id, n_node, fparam, None
    )
    np.testing.assert_array_equal(constrained[:, 0], charge[:, 0])
    np.testing.assert_array_equal(constrained[~node_mask], 0.0)
    totals = np.bincount(frame_id, weights=constrained[:, 1], minlength=2)
    np.testing.assert_allclose(totals, [1.5, -2.0], rtol=1e-12)
    # Only relative weights count, including when a frame's sum is below one.
    weights = np.array([0.1, 0.2, 0.9, 0.3, 0.05, 0.15, 0.4])
    weighted = long_range._constrain(
        charge, node_mask, frame_id, n_node, fparam, None, weights
    )
    expected = charge.copy()
    for frame, target in enumerate(fparam[:, 0]):
        keep = (frame_id == frame) & node_mask
        error = target - charge[keep, 1].sum()
        expected[keep, 1] += error * weights[keep] / weights[keep].sum()
    np.testing.assert_allclose(weighted, expected, rtol=1e-12)
    # A frame without charged atoms is left as it is.
    empty = long_range._constrain(
        charge * 0.0,
        np.zeros(7, dtype=bool),
        frame_id,
        n_node,
        fparam,
        None,
    )
    np.testing.assert_array_equal(empty, 0.0)


@pytest.mark.parametrize(
    "constraint",
    [
        {"source": "total"},
        {"source": "neutral", "channel": 2},
        {"source": "fparam", "fparam_index": 1},
    ],
)
def test_constraint_configuration_is_validated(constraint: dict) -> None:
    """Unknown sources and out-of-range channels or columns are rejected."""
    with pytest.raises(ValueError):
        _long_range(numb_fparam=1, charge_constraint=constraint)


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_kernel_kspace_matches_radial_ft(kernel: str) -> None:
    """The serialized transform and self term agree with direct radial quadrature."""
    r = np.linspace(1e-9, 60.0, 20000)
    k = np.array([0.5, 1.0, 2.0, 5.0])
    if kernel == "les":
        original = LESKernel(alpha=0.8)
        # Integrate the rapidly decaying complement of 1/r and subtract
        # its transform from the Coulomb transform 4 pi / k².
        radial = (1.0 - erf(0.8 * r)) / r
        contact = 2 * 0.8 / np.sqrt(np.pi)
    else:
        amplitude = np.array([0.7, -0.2, 0.1])
        width = np.array([0.8, 1.7, 3.2])
        original = SOGKernel(amplitude=amplitude.tolist(), width=width.tolist())
        radial = np.sum(amplitude * np.exp(-0.5 * (r[:, None] / width) ** 2), -1)
        contact = amplitude.sum()
    restored = BaseInteractionKernel.deserialize(original.serialize())
    r_sq = np.linspace(0.0, 30.0, 7)
    np.testing.assert_array_equal(restored(r_sq), original(r_sq))
    integral = trapezoid(
        4 * np.pi * r**2 * radial * np.sinc(k[:, None] * r / np.pi), r, axis=-1
    )
    expected = 4 * np.pi / k**2 - integral if kernel == "les" else integral
    np.testing.assert_allclose(restored.kspace(k**2), expected, rtol=1e-3, atol=1e-5)
    np.testing.assert_allclose(restored.contact_value(r_sq), contact, rtol=1e-12)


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
    pair_excl = PairExcludeMask(2, [(0, 1)])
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
    with pytest.raises(ValueError, match="no volume"):
        build_topologies(
            names, coord, n_node, np.zeros((1, 9)), atype=atype, topology_params=params
        )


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
        assert np.all(vec[counts[f] :] == [1e-6, 0.0, 0.0])
    np.testing.assert_array_equal(grid.slot, [[0, 1, 2, -1, -1], [3, 4, 5, 6, 7]])


@pytest.mark.parametrize("kernel", [LESKernel(alpha=0.6), SOGKernel(n_gaussian=3)])
def test_kspace_energy_of_padded_frames_matches_frames_alone(
    kernel: BaseInteractionKernel,
) -> None:
    """Frames of unequal node counts, an empty one among them, sum as they do alone."""
    from deepmd.dpmodel.long_range.reciprocal import (
        kspace_energy,
    )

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
    from deepmd.dpmodel.long_range.reciprocal import (
        kspace_energy,
        mesh_energy,
    )
    from deepmd.dpmodel.neighbor.graph import (
        build_mesh_grid,
    )
    from deepmd.dpmodel.neighbor.graph.reciprocal_graph import (
        build_fixed_k_grid,
        empty_k_grid,
    )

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
    mesh = build_mesh_grid(box, 0.5, coord)
    frame_id = np.zeros(2, dtype=np.int64)
    np.testing.assert_allclose(
        mesh_energy(charge, mesh, frame_id, kernel, 8), expected, rtol=1e-4
    )
    np.testing.assert_array_equal(
        kspace_energy(charge, empty_k_grid(1, coord), kernel), 0.0
    )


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


def _cells() -> np.ndarray:
    """Two cells of different sizes, the second the larger one."""
    return np.array(
        [
            [[8.0, 0.6, 0.0], [0.0, 7.5, 0.4], [0.0, 0.0, 9.0]],
            [[12.0, 0.5, 0.0], [0.2, 11.0, 0.3], [0.1, 0.4, 10.5]],
        ]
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
    with pytest.raises(ValueError, match="bounds"):
        enumerate_k_grid_bounds([1, -1, 0])


def test_fixed_k_grid_matches_ragged_enumeration() -> None:
    """The masked points of the fixed grid are exactly the ragged k points."""
    from deepmd.dpmodel.neighbor.graph import (
        build_fixed_k_grid,
        enumerate_k_grid_bounds,
        k_grid_bounds_of_cells,
    )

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
    with pytest.raises(ValueError, match="pme_order"):
        _long_range(periodic=True, pme_order=1)
    with pytest.raises(ValueError, match="pme_spacing"):
        _long_range(periodic=True, pme_spacing=-1.0)
    # Explicit grids still deploy on a mesh.
    fixed = _long_range(
        periodic=True, k_grid_mode="fixed", k_grid_bounds=[2, 2, 2], pme_spacing=1.0
    )
    np.testing.assert_array_equal(fixed.k_grid_bounds, [2, 2, 2])
    assert fixed.mesh_spacing() == 1.0


def test_fixed_k_grid_stats_size_the_grid() -> None:
    """The data statistics size the grid by the largest sampled cell."""
    long_range = _long_range(periodic=True, k_grid_mode="fixed")
    coord = np.zeros((9, 3))
    atype = np.zeros(9, dtype=np.int64)
    with pytest.raises(ValueError, match="not sized yet"):
        _module_topologies(long_range, coord, np.array([4, 5]), _cells(), atype)
    with pytest.raises(ValueError, match="no simulation cell"):
        long_range.compute_input_stats([{"coord": np.zeros((1, 3))}])
    long_range.compute_input_stats(
        [{"box": _cells()[:1].reshape(1, 9)}, {"box": _cells()}]
    )
    k_max = long_range.kernel.kspace_cutoff(long_range.kspace_tolerance)
    from deepmd.dpmodel.neighbor.graph import (
        k_grid_bounds_of_cells,
    )

    expected = np.max(k_grid_bounds_of_cells(_cells(), k_max), axis=0)
    np.testing.assert_array_equal(long_range.k_grid_bounds, expected)
    topologies = _module_topologies(
        long_range, coord, np.array([4, 5]), _cells(), atype
    )
    nk = np.prod(2 * expected + 1) - 1
    assert topologies["k_grid"].vec.shape == (2, -(-nk // K_BLOCK), K_BLOCK, 3)
    record = long_range.serialize()
    assert record["k_grid_mode"] == "fixed"
    restored = LatentChargeLongRange.deserialize(record)
    assert restored.k_grid_mode == "fixed"
    np.testing.assert_array_equal(restored.k_grid_bounds, long_range.k_grid_bounds)


def test_periodic_grid_defaults_and_legacy_record() -> None:
    """Periodic models default to PME and records without a mode use direct sums."""
    default = _long_range(periodic=True)
    assert default.required_topologies() == (ALL_PAIRS, PME_MESH)
    record = default.serialize()
    assert record["k_grid_mode"] == "pme"
    assert record["pme_order"] == 8
    record.pop("k_grid_mode")
    legacy = LatentChargeLongRange.deserialize(record)
    assert legacy.k_grid_mode == "ragged"
    assert legacy.required_topologies() == (ALL_PAIRS, K_GRID)
    assert legacy.k_grid_bounds is None
    assert not legacy.decouple_k_grid
    assert legacy.frozen_k_max is None


def test_decoupled_k_grid_ignores_kernel_drift() -> None:
    """A decoupled grid keeps the initial cutoff across updates and reloads."""
    coord = np.random.default_rng(3).normal(size=(5, 3))
    atype = np.zeros(5, dtype=np.int64)
    n_node = np.array([5])
    box = np.eye(3)[None] * 8.0

    decoupled = _long_range(periodic=True, k_grid_mode="ragged", decouple_k_grid=True)
    coupled = _long_range(periodic=True, k_grid_mode="ragged")
    assert decoupled.frozen_k_max == pytest.approx(
        LESKernel(alpha=0.3).kspace_cutoff(1e-8)
    )
    initial = _module_topologies(decoupled, coord, n_node, box, atype)["k_grid"]
    reference = _module_topologies(coupled, coord, n_node, box, atype)["k_grid"]
    np.testing.assert_array_equal(initial.vec, reference.vec)
    # A larger alpha increases the cutoff of the coupled grid.
    for module in (decoupled, coupled):
        module.kernel.log_alpha = np.log(1.5)
    drifted = _module_topologies(decoupled, coord, n_node, box, atype)["k_grid"]
    moved = _module_topologies(coupled, coord, n_node, box, atype)["k_grid"]
    np.testing.assert_array_equal(drifted.vec, initial.vec)
    np.testing.assert_array_equal(drifted.mask, initial.mask)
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


def test_decoupled_fixed_grid_keeps_its_mask() -> None:
    """The mask of a decoupled fixed grid ignores the kernel drift."""
    coord = np.zeros((5, 3))
    atype = np.zeros(5, dtype=np.int64)
    n_node = np.array([5])
    box = np.eye(3)[None] * 8.0

    long_range = _long_range(
        periodic=True,
        k_grid_mode="fixed",
        k_grid_bounds=[5, 5, 5],
        decouple_k_grid=True,
    )
    before = _module_topologies(long_range, coord, n_node, box, atype)["k_grid"]
    # A smaller alpha would tighten the coupled mask.
    long_range.kernel.log_alpha = np.log(0.05)
    after = _module_topologies(long_range, coord, n_node, box, atype)["k_grid"]
    np.testing.assert_array_equal(after.mask, before.mask)
    np.testing.assert_array_equal(after.vec, before.vec)


def test_pme_mesh_grid_build_and_flatten() -> None:
    """The mesh grid packs the cells and the mesh, flags the frames and flattens."""
    from deepmd.dpmodel.neighbor.graph import (
        flatten_topologies,
        mesh_dims_of_cells,
        unflatten_topologies,
    )

    coord = np.random.default_rng(1).normal(size=(4, 3))
    atype = np.array([0, 1, 1, 0])
    box = _cells()
    params = {PME_MESH: {"spacing": 1.0}}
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
    assert dims == mesh_dims_of_cells(box, 1.0)
    # Each axis lists its integer frequencies in FFT order.
    n1 = dims[0]
    expected = np.arange(n1, dtype=float)
    np.testing.assert_array_equal(
        mesh.mode_1, np.where(expected > n1 // 2, expected - n1, expected)
    )
    assert tops["all_pairs"].index.shape[1] == 4  # guards only
    flat = flatten_topologies(tops)
    assert len(flat) == 3 + 8
    back = unflatten_topologies(("all_pairs", PME_MESH), flat)
    np.testing.assert_array_equal(back[PME_MESH].box, box)
    np.testing.assert_array_equal(back[PME_MESH].mask, mesh.mask)
    np.testing.assert_array_equal(back[PME_MESH].mode_3, mesh.mode_3)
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
    from deepmd.dpmodel.neighbor.graph import (
        mesh_dims_of_cells,
    )

    def smooth(size: int) -> bool:
        for factor in (2, 3, 5, 7):
            while size % factor == 0:
                size //= factor
        return size == 1

    box = _cells()
    longest = np.max(np.linalg.norm(box, axis=-1), axis=0)
    for spacing in (0.37, 0.5, 1.1):
        dims = mesh_dims_of_cells(box, spacing)
        for size, length in zip(dims, longest, strict=True):
            assert size % 2 == 0 and size >= length / spacing and smooth(size)
            assert not any(
                smooth(n) for n in range(2, size, 2) if n >= length / spacing
            )
    assert mesh_dims_of_cells(box, 0.5) == mesh_dims_of_cells(box[1:], 0.5)


def test_pme_energy_converges_to_direct_reference() -> None:
    """Mesh refinement approaches the analytic LES sum of a neutral cell."""
    from deepmd.dpmodel.long_range.reciprocal import (
        mesh_energy,
    )
    from deepmd.dpmodel.neighbor.graph import (
        build_mesh_grid,
    )

    coord = 3.0 + np.random.default_rng(7).uniform(0.0, 1.4, (6, 3))
    box = np.array([[9.0, 0.4, 0.0], [0.0, 8.5, 0.3], [0.0, 0.0, 9.5]])
    charge = np.array([[1.0], [-0.5], [1.0], [-0.5], [-0.5], [1.0]])
    charge -= charge.mean(axis=0, keepdims=True)

    # The spectral weight falls below 1e-10 outside this sphere.
    alpha = 0.3
    k_max = 2 * alpha * np.sqrt(np.log(1e10))
    bounds = np.ceil(k_max * np.linalg.norm(box, axis=1) / (2 * np.pi)).astype(int)
    modes = list(itertools.product(*(range(-n, n + 1) for n in bounds)))
    wave = np.asarray(modes) @ (2 * np.pi * np.linalg.inv(box)).T
    k2 = np.sum(wave**2, axis=1)
    keep = (k2 > 0) & (k2 <= k_max**2)
    rho = np.exp(1j * (wave[keep] @ coord.T)) @ charge[:, 0]
    weight = 4 * np.pi * np.exp(-k2[keep] / (4 * alpha**2)) / k2[keep]
    reference = COULOMB_CONSTANT * (
        (weight @ np.abs(rho) ** 2) / (2 * abs(np.linalg.det(box)))
        - alpha * np.sum(charge**2) / np.sqrt(np.pi)
    )
    frame_id = np.zeros(len(coord), dtype=np.int64)
    errors = []
    for spacing in (2.0, None):
        module = _long_range(periodic=True, pme_spacing=spacing)
        mesh = build_mesh_grid(box[None], module.mesh_spacing(), coord)
        energy = mesh_energy(charge, mesh, frame_id, module.kernel, module.pme_order)
        errors.append(abs(energy.sum() - reference))
    assert errors[1] < errors[0]
    assert errors[1] < 1e-6 * abs(reference)


def test_pme_mesh_follows_the_cells_of_the_batch() -> None:
    """The mesh of a batch resolves its cells at the spacing, without statistics."""
    from deepmd.dpmodel.neighbor.graph import (
        mesh_dims_of_cells,
    )

    long_range = _long_range(periodic=True)
    coord = np.zeros((9, 3))
    atype = np.zeros(9, dtype=np.int64)
    spacing = long_range.mesh_spacing()
    assert spacing == pytest.approx(
        0.75 * np.pi / long_range.kernel.kspace_cutoff(long_range.kspace_tolerance)
    )
    for box, counts in ((_cells()[:1], [9]), (2.0 * _cells(), [4, 5])):
        topologies = _module_topologies(long_range, coord, np.array(counts), box, atype)
        mesh = topologies[PME_MESH]
        dims = tuple(m.shape[0] for m in (mesh.mode_1, mesh.mode_2, mesh.mode_3))
        assert dims == mesh_dims_of_cells(box, spacing)
        assert mesh.mask.all()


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


def test_elemental_polarizabilities() -> None:
    """The table follows atom-type order and uses atomic units."""
    from deepmd.dpmodel.long_range.polarizability import (
        polarizabilities_from_type_map,
    )

    np.testing.assert_array_equal(
        polarizabilities_from_type_map(["Og", "Fe", "H", "Fe"]),
        [58.0, 62.0, 4.50711, 62.0],
    )
    with pytest.raises(ValueError, match="Xx"):
        polarizabilities_from_type_map(["O", "Xx"])


@pytest.mark.parametrize(
    "kernel",
    [LESKernel(alpha=0.7), SOGKernel(amplitude=[0.7, -0.2], width=[0.8, 1.7])],
)
def test_multipole_pair_fields(kernel: BaseInteractionKernel) -> None:
    """A dipole is the limit of two opposite charges displaced along its moment."""
    rng = np.random.default_rng(13)
    coord = rng.normal(size=(6, 3))
    coord[0] = coord[1]
    coord[2] = coord[3] + 1e-7
    source = rng.normal(size=(6, 4))
    pairs = build_pair_graph(coord, np.array([2, 2, 2]), np.zeros(6, dtype=int))
    frame = np.repeat(np.arange(3), 2)
    op = MultipoleOperator.prepare(pairs, frame, kernel, source.dtype)
    # The two nodes of each frame see one another's fields.
    partner = np.array([1, 0, 3, 2, 5, 4])
    q, p = source[partner, 0], source[partner, 1:]
    step = 2e-4

    def value(vec: np.ndarray) -> np.ndarray:
        return kernel(np.sum(vec * vec, axis=-1))

    def potential(offset: np.ndarray) -> np.ndarray:
        r = coord - coord[partner] + offset
        return q * value(r) + (value(r - step * p) - value(r + step * p)) / (2 * step)

    gradient = [(potential(d) - potential(-d)) / (2 * step) for d in step * np.eye(3)]
    expected = np.stack([potential(np.zeros(3)), *gradient], axis=1)
    np.testing.assert_allclose(op.apply(source), expected, atol=2e-7)
    np.testing.assert_allclose(
        op.interaction(source), (source * expected).sum(-1), atol=3e-7
    )


@pytest.mark.parametrize("mode", ["ragged", "pme"])
def test_multipole_periodic_fields(mode: str) -> None:
    """Charge and dipole fields agree with the complex Fourier projection."""
    rng = np.random.default_rng(17)
    coord = rng.uniform(0.0, 5.0, (5, 3))
    mask = np.array([False, True, True, False, True])
    source, left = rng.normal(size=(2, 5, 4))
    coord[~mask] = source[~mask] = left[~mask] = np.nan
    box = _cells()[:1]
    alpha = 0.4
    kernel = LESKernel(alpha=alpha)
    top = build_topologies(
        (ALL_PAIRS, K_GRID, PME_MESH),
        coord,
        np.array([5]),
        box,
        mask,
        atype=np.zeros(5, dtype=int),
        topology_params={
            K_GRID: {"k_max": kernel.kspace_cutoff(1e-13)},
            PME_MESH: {"spacing": 0.25},
        },
    )
    frame = np.zeros(5, dtype=np.int64)
    lattice = prepare_reciprocal(
        top, mode, frame, kernel, order=8, dipoles=True, node_mask=mask
    )
    op = MultipoleOperator.prepare(
        top[ALL_PAIRS], frame, kernel, source.dtype, lattice, mask
    )

    # Each row maps all physical moments to a complex structure factor
    # through (q + i k·p) exp(i k·r). Its adjoint gives the node response.
    grid = top[K_GRID]
    wave = grid.vec[grid.mask]
    phase = np.exp(1j * (wave @ coord[mask].T))
    basis = np.column_stack([np.ones(len(wave)), 1j * wave])
    projection = (phase[:, :, None] * basis[:, None, :]).reshape(len(wave), -1)
    density = projection @ source[mask].ravel()
    weight = kernel.kspace(np.sum(wave * wave, axis=-1)) / grid.volume[0]
    field = (projection.conj().T @ (weight * density)).real.reshape(-1, 4)
    dipole = 2 * alpha**2 / 3
    contact = 2 * alpha / np.sqrt(np.pi) * np.array([1.0, dipole, dipole, dipole])
    expected = np.zeros_like(source)
    expected[mask] = field - contact * source[mask]
    np.testing.assert_allclose(op.apply(source), expected, atol=1e-8)
    for probe in (None, left):
        moments = np.where(mask[:, None], source if probe is None else probe, 0.0)
        np.testing.assert_allclose(
            op.interaction(source, probe), (moments * expected).sum(-1), atol=1e-8
        )
    np.testing.assert_allclose(
        op.interaction(source, left).sum(),
        op.interaction(left, source).sum(),
        atol=1e-12,
    )
