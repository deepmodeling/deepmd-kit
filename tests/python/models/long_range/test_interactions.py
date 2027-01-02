# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pair interactions, charge constraints and multipole fields."""

import itertools
import pathlib

import numpy as np
import pytest
import torch
from scipy.integrate import (
    trapezoid,
)
from scipy.special import (
    erf,
)

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.long_range import (
    BaseInteractionKernel,
    LatentChargeLongRange,
    LESKernel,
    SOGKernel,
)
from deepmd.dpmodel.long_range.latent_charge import (
    constrain_charge,
)
from deepmd.dpmodel.long_range.multipole import (
    MultipoleOperator,
)
from deepmd.dpmodel.long_range.reciprocal import (
    prepare_reciprocal,
)
from deepmd.dpmodel.neighbor.topology.all_pairs import (
    ALL_PAIRS,
    build_pair_graph,
    unordered_pair_index,
)
from deepmd.dpmodel.neighbor.topology.geometry import (
    build_topologies,
)
from deepmd.dpmodel.neighbor.topology.reciprocal import (
    K_GRID,
    PME_MESH,
)
from deepmd.dpmodel.options.model.long_range import (
    long_range_args,
)
from deepmd.execution.response.edges import (
    pair_force_virial,
)
from tests.cases.compositions.long_range import (
    KERNELS,
)
from tests.python.models.long_range.systems import (
    _cells,
    _long_range,
)

pytestmark = pytest.mark.cpu_ci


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
    if mask is not None:
        # Type-based selection alone may also accept the unused capacity.
        mask = np.append(mask, [True, True])
    index = unordered_pair_index(np.asarray(counts), mask)
    np.testing.assert_array_equal(index, np.concatenate(pairs, axis=1))


def test_pair_force_and_virial() -> None:
    """Check the central force and the virial orientation for a noncentral force."""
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
    # A noncentral gradient distinguishes a dyadic product from its transpose.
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
    np.testing.assert_allclose(default.log_width.detach().cpu().exp(), [2.0, 3.0, 4.5])
    np.testing.assert_allclose(
        default.amplitude.detach().cpu(),
        np.sqrt(2 / np.pi) * np.log(1.5) / np.array([2.0, 3.0, 4.5]),
    )
    # The default kernel exerts the Coulomb force, r^2 K'(r) = -1, between a
    # few times its first width and a fraction of its widest one.
    default = SOGKernel()
    r = np.geomspace(6.5, 150.0, 200)
    step = 1e-4 * r
    slope = (default((r + step) ** 2) - default((r - step) ** 2)) / (2 * step)
    np.testing.assert_allclose(r**2 * slope, -1.0, rtol=0, atol=5e-3)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"type": "les", "alpha": 0.0}, "alpha"),
        ({"type": "sog", "width": [1.0, -2.0], "amplitude": 1.0}, "width.*positive"),
        (
            {"type": "sog", "width": [1.0, 2.0], "amplitude": [1.0, 2.0, 3.0]},
            "one value per Gaussian",
        ),
        ({"type": "sog", "width": [1.0, 2.0]}, "amplitude.*required"),
        ({"type": "sog", "width_ratio": 1.0}, "width_ratio"),
    ],
)
def test_kernel_parameter_domain(options: dict, message: str) -> None:
    kwargs = options.copy()
    kernel_cls = BaseInteractionKernel.get_class_by_type(kwargs.pop("type"))
    with pytest.raises(ValueError, match=message):
        kernel_cls(**kwargs)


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
    model = build(_model_config())
    kernel = model.atomic_model.long_range.kernel
    assert isinstance(kernel, LESKernel)
    assert kernel.log_alpha.exp().item() == pytest.approx(1.0)


def test_full_cutoff_rejects_bounded_pair_table(tmp_path: pathlib.Path) -> None:
    """A bounded pair table cannot limit a long-range model's full neighborhood."""
    table = tmp_path / "table.txt"
    np.savetxt(table, np.column_stack([np.linspace(0.0, 6.0, 61), *[np.zeros(61)] * 3]))
    child = _model_config()
    pairtab = {"type": "pairtab", "tab_file": str(table), "rcut": 5.0, "sel": 20}
    with pytest.raises(NotImplementedError, match="NeighborGraph"):
        build(
            {
                "type": "linear_ener",
                "type_map": ["A", "B"],
                "weights": "sum",
                "models": [child, pairtab],
            }
        )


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
    frame_id = np.array([0, 0, 0, 0, 1, 1, 1])
    fparam = np.array([[1.5], [-2.0]])
    constrained = constrain_charge(charge, node_mask, frame_id, fparam[:, 0], channel=1)
    np.testing.assert_array_equal(constrained[:, 0], charge[:, 0])
    np.testing.assert_array_equal(constrained[~node_mask], 0.0)
    totals = np.bincount(frame_id, weights=constrained[:, 1], minlength=2)
    np.testing.assert_allclose(totals, [1.5, -2.0], rtol=1e-12)
    # Only relative weights count, including when a frame's sum is below one.
    weights = np.array([0.1, 0.2, 0.9, 0.3, 0.05, 0.15, 0.4])
    weighted = constrain_charge(
        charge, node_mask, frame_id, fparam[:, 0], channel=1, weights=weights
    )
    expected = charge.copy()
    for frame, target in enumerate(fparam[:, 0]):
        keep = (frame_id == frame) & node_mask
        error = target - charge[keep, 1].sum()
        expected[keep, 1] += error * weights[keep] / weights[keep].sum()
    np.testing.assert_allclose(weighted, expected, rtol=1e-12)
    # A frame without charged atoms is left as it is.
    empty = constrain_charge(
        charge * 0.0,
        np.zeros(7, dtype=bool),
        frame_id,
        fparam[:, 0],
        channel=1,
    )
    np.testing.assert_array_equal(empty, 0.0)


@pytest.mark.parametrize(
    ("constraint", "message"),
    [
        ({"source": "total"}, "source"),
        ({"source": "neutral", "channel": 2}, "channel"),
        ({"source": "neutral", "channel": 1.9}, "channel"),
        ({"source": "fparam", "fparam_index": 1}, "fparam_index"),
        ({"source": "fparam", "fparam_index": 0.2}, "fparam_index"),
    ],
)
def test_constraint_configuration_is_validated(constraint: dict, message: str) -> None:
    """Unknown sources and out-of-range channels or columns are rejected."""
    with pytest.raises(ValueError, match=message):
        _long_range(numb_fparam=1, charge_constraint=constraint)


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_kernel_kspace_matches_radial_ft(kernel: str) -> None:
    """The serialized transform and self term agree with direct radial quadrature."""
    r = np.linspace(1e-9, 60.0, 20000)
    k = np.array([0.5, 1.0, 2.0, 5.0])
    if kernel == "les":
        alpha = KERNELS[kernel]["alpha"]
        original = LESKernel(alpha=alpha)
        # Integrate the rapidly decaying complement of 1/r and subtract
        # its transform from the Coulomb transform 4 pi / k².
        radial = (1.0 - erf(alpha * r)) / r
        contact = 2 * alpha / np.sqrt(np.pi)
    else:
        amplitude = np.asarray(KERNELS[kernel]["amplitude"])
        width = np.asarray(KERNELS[kernel]["width"])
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


def test_les_kernel_uses_1d_parameter_and_loads_legacy_scalar() -> None:
    """LESKernel stores log_alpha as a 1D parameter while accepting 0D records."""
    kernel = LESKernel(alpha=0.5)
    assert kernel.log_alpha.shape == (1,)
    assert kernel.coefficients(np.zeros(1))["alpha"].shape == ()

    record = kernel.serialize()
    record["@variables"]["log_alpha"] = np.asarray(np.log(0.5), dtype=np.float64)
    restored = LESKernel.deserialize(record)
    assert restored.log_alpha.shape == (1,)
    torch.testing.assert_close(restored.log_alpha, kernel.log_alpha)
