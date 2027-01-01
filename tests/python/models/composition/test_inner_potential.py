# SPDX-License-Identifier: LGPL-3.0-or-later
"""dpmodel ``InnerPotential`` (analytical bridging term) unit tests.

The universal-ZBL formula and its truncation are reproduced in-test, and the
half-split per-edge scatter must sum back to the full analytic pair energy.
"""

import array_api_compat
import numpy as np
import pytest

from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.atomic_model.inner_potential import (
    InnerPotential,
    InnerPotentialAtomicModel,
    atomic_pair_energies,
    nlh_provenance,
)
from deepmd.dpmodel.elements import (
    PERIODIC_TABLE,
    atomic_number,
)
from deepmd.dpmodel.elements.radii import (
    covalent_radii_from_type_map,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)

from ....cases.reference.zbl import (
    AMPLITUDES,
    BOHR,
    COULOMB,
    RATES,
    ZBLReference,
    series_derivative,
    truncated,
)


def _end_radius(pot: InnerPotential, ia: int, ib: int) -> float:
    """Separation at which the truncated term of one type pair ends, in Å."""
    radius = covalent_radii_from_type_map(pot.type_map)
    return pot.truncation * float(radius[ia] + radius[ib])


def _two_atom_inputs(r: float):
    """Two atoms at distance r with BOTH directed edges (symmetric list)."""
    edge_vec = np.array([[r, 0.0, 0.0], [-r, 0.0, 0.0]], dtype=np.float64)
    edge_index = np.array([[0, 1], [1, 0]], dtype=np.int64)  # src, dst
    edge_mask = np.array([True, True])
    return edge_vec, edge_index, edge_mask


@pytest.mark.parametrize(
    ("type_map", "atypes"), [(["O"], [0, 0]), (["O", "H"], [0, 1])]
)
def test_zbl_known_value(type_map: list[str], atypes: list[int]) -> None:
    r = 0.8
    pot = InnerPotential(type_map=type_map)
    edge_vec, edge_index, edge_mask = _two_atom_inputs(r)
    out = atomic_pair_energies(
        edge_vec,
        edge_index,
        np.asarray(atypes, dtype=np.int64),
        edge_mask,
        pot.pair_table,
        n_node=2,
    )
    assert out.shape == (2, 1)
    # Each endpoint receives half the pair energy, including unlike species.
    expected = ZBLReference(type_map, pot.truncation).pair(r, *atypes)
    assert expected > 0.0
    np.testing.assert_allclose(out[:, 0], [expected / 2, expected / 2], rtol=1e-12)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("mode", ["zbl", "nlh"])
def test_energy_and_force_at_the_cutoff(mode: str, precision: str) -> None:
    """The leading energy and force at the cutoff are quartic and cubic."""
    import torch

    pot = InnerPotential(["O"], mode=mode, precision=precision)
    assert pot.pair_table.dtype == np.dtype(precision)
    end = _end_radius(pot, 0, 0)
    evaluation_end = float(np.asarray(end, dtype=precision))
    amplitude, rate = _pair_series(pot, 0, 0)
    fourth = series_derivative(amplitude.astype(float), rate.astype(float), end, 4)
    for fraction in (1.0 - 2.0**-15, 1.0 - 2.0**-28, 1.0, 1.01):
        r = evaluation_end * fraction
        edges, index, mask = _two_atom_inputs(r)
        vec = torch.tensor(edges, dtype=torch.float64, device="cpu", requires_grad=True)
        energy = atomic_pair_energies(
            vec,
            torch.tensor(index, device="cpu"),
            torch.zeros(2, dtype=torch.long, device="cpu"),
            torch.tensor(mask, device="cpu"),
            pot.pair_table,
            2,
        ).sum()
        grad = torch.autograd.grad(energy, vec)[0]
        gap = max(evaluation_end - float(np.asarray(r, dtype=precision)), 0.0)
        assert energy.item() == pytest.approx(fourth * gap**4 / 24, rel=5e-4, abs=0)
        assert -2 * grad[0, 0].item() == pytest.approx(
            fourth * gap**3 / 6, rel=5e-4, abs=0
        )


def test_pair_table_must_be_representable_in_compute_precision() -> None:
    with pytest.raises(ValueError, match="non-finite pair coefficients in float32"):
        InnerPotential(["H"], truncation=1e-12, precision="float32")
    pot = InnerPotential(["H"], truncation=1e-12, precision="float64")
    edges, index, mask = _two_atom_inputs(1.0)
    energy = atomic_pair_energies(
        edges, index, np.zeros(2, dtype=np.int64), mask, pot.pair_table, 2
    )
    np.testing.assert_array_equal(energy, 0.0)


def test_single_precision_pairs_keep_the_double_precision_sum() -> None:
    """The energy at a center is the FP64 sum of its incident half-pairs."""
    model = InnerPotentialAtomicModel(["O", "H"], rcut=3.0, precision="float32")
    types = np.array([0, 1, 0])
    coords = np.array([[0, 0, 0], [0.2, 0, 0], [0, 0.5, 0]], dtype=np.float32)
    edges = np.array([[1, 2, 0, 0], [0, 0, 1, 2]])
    vectors = coords[edges[0]] - coords[edges[1]]

    def energy(mask: list[bool]) -> np.ndarray:
        graph = NeighborGraph(
            n_node=np.array([3]),
            edge_index=edges,
            edge_vec=vectors,
            edge_mask=np.array(mask * 2),
        )
        return model.forward_common_atomic_graph(graph, types)["energy"]

    expected = energy([True, False]) + energy([False, True])
    np.testing.assert_array_equal(energy([True, True]), expected)


def test_edge_mask_zeroes_edges():
    pot = InnerPotential(type_map=["O"])
    edge_vec, edge_index, _ = _two_atom_inputs(0.8)
    out = atomic_pair_energies(
        edge_vec,
        edge_index,
        np.zeros(2, dtype=np.int64),
        np.array([False, False]),
        pot.pair_table,
        n_node=2,
    )
    np.testing.assert_array_equal(np.asarray(out), 0.0)


def test_unknown_element_raises():
    with pytest.raises(ValueError, match="Unknown chemical element symbol"):
        InnerPotential(type_map=["O", "Xx"])


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="Unknown InnerPotential mode"):
        InnerPotential(type_map=["O"], mode="lj")


def test_torch_namespace_smoke_and_gradient():
    """Torch inputs match numpy at 1e-12 and edge_vec gradients exist."""
    import torch

    pot = InnerPotential(type_map=["O", "H"])
    edge_vec_np, edge_index, edge_mask = _two_atom_inputs(0.8)
    atypes = np.array([0, 1], dtype=np.int64)
    ref = np.asarray(
        atomic_pair_energies(
            edge_vec_np, edge_index, atypes, edge_mask, pot.pair_table, 2
        )
    )

    ev = torch.tensor(
        edge_vec_np, dtype=torch.float64, device="cpu", requires_grad=True
    )
    out = atomic_pair_energies(
        ev,
        torch.tensor(edge_index, device="cpu"),
        torch.tensor(atypes, device="cpu"),
        torch.tensor(edge_mask, device="cpu"),
        pot.pair_table,
        2,
    )
    np.testing.assert_allclose(out.detach().numpy(), ref, rtol=1e-12)
    grad = torch.autograd.grad(out.sum(), ev)[0]
    assert torch.isfinite(grad).all()
    assert grad.abs().max().item() > 0.0


# ---------------------------------------------------------------------------
# NLH mode: the bundled coefficient table and the conditions it guarantees
# ---------------------------------------------------------------------------
_ALL_ELEMENTS = list(PERIODIC_TABLE)


def _pair_series(
    pot: InnerPotential, ia: int, ib: int
) -> tuple[np.ndarray, np.ndarray]:
    """Amplitudes in eV Å and decay rates in Å⁻¹ of one ordered type pair."""
    stride = pot.ntypes + 1
    row = np.asarray(pot.pair_table)[ia * stride + ib, :8]
    return row[:4], row[4:]


def test_nlh_matches_its_table():
    """The scattered energy is the series the table holds for that pair."""
    r = 0.8
    pot = InnerPotential(type_map=["O", "H"], mode="nlh")
    assert pot.mode == "NLH"
    edge_vec, edge_index, edge_mask = _two_atom_inputs(r)
    out = atomic_pair_energies(
        edge_vec,
        edge_index,
        np.array([0, 1], dtype=np.int64),
        edge_mask,
        pot.pair_table,
        2,
    )
    amp, rate = _pair_series(pot, 0, 1)
    expected = truncated(amp, rate, r, _end_radius(pot, 0, 1))
    np.testing.assert_allclose(out[:, 0], [expected / 2, expected / 2], rtol=1e-12)


def test_nlh_differs_from_zbl():
    """The two modes are distinct potentials, not the same table twice."""
    r = 0.8
    values = [
        series_derivative(*_pair_series(InnerPotential(["O"], mode=mode), 0, 0), r, 0)
        for mode in ("zbl", "nlh")
    ]
    assert values[1] > 0.0
    assert abs(values[1] / values[0] - 1.0) > 0.05


def test_nlh_screening_and_decay() -> None:
    """Every active exponential has positive rate and the correct Coulomb limit."""
    pot = InnerPotential(type_map=_ALL_ELEMENTS, mode="nlh")
    charge = np.arange(1, 119, dtype=float)
    ntypes = len(_ALL_ELEMENTS)
    table = np.asarray(pot.pair_table)[:, :8].reshape(ntypes + 1, ntypes + 1, 8)
    amp, rate = table[:ntypes, :ntypes, :4], table[:ntypes, :ntypes, 4:]
    assert amp.min() >= 0.0
    assert np.all(np.isfinite(rate))
    reference = COULOMB * charge[:, None] * charge[None, :]
    np.testing.assert_allclose(amp.sum(-1), reference, rtol=1e-12)

    # Monotone positive terms yield a decreasing positive potential for every r > 0.
    # Bounds follow from the outer ZBL rate and the united-atom 1s orbital.
    a_u = 0.88534 * BOHR / (charge[:, None] ** 0.23 + charge[None, :] ** 0.23)
    b_lo = (RATES[-1] / a_u)[..., None]
    b_hi = (2.0 * (charge[:, None] + charge[None, :]) / BOHR)[..., None]
    live = amp > 0.0
    assert np.all(rate[live] >= np.broadcast_to(b_lo, rate.shape)[live] * (1.0 - 1e-9))
    assert np.all(rate[live] <= np.broadcast_to(b_hi, rate.shape)[live] * (1.0 + 1e-9))
    # Sample both ends of the physical interval to catch floating-point underflow.
    radii = np.array([1e-3, 0.05, 1.0, 2.0, 20.0])
    values = (amp[..., None] * np.exp(-rate[..., None] * radii)).sum(-2) / radii
    assert values.min() > 0.0
    assert np.diff(values, axis=-1).max() < 0.0


def test_nlh_damaged_archive_pairs_match_their_neighbors():
    """Pairs with damaged or gapped raw DMol files stay smooth across atomic number."""
    # Check Xe-Pb (54, 82), Xe-Pr (54, 59), Sc-Dy (21, 66), Dy-Pa (66, 91),
    # and Nd-Rn (60, 86) against their immediate Z-neighbors on [0.01, 0.2] A.
    checks = [
        (("Xe", "Pb"), [("I", "Pb"), ("Cs", "Pb"), ("Xe", "Tl"), ("Xe", "Bi")]),
        (("Xe", "Pr"), [("I", "Pr"), ("Cs", "Pr"), ("Xe", "Ce"), ("Xe", "Nd")]),
        (("Sc", "Dy"), [("Ca", "Dy"), ("Ti", "Dy"), ("Sc", "Tb"), ("Sc", "Ho")]),
        (("Dy", "Pa"), [("Tb", "Pa"), ("Ho", "Pa"), ("Dy", "Th"), ("Dy", "U")]),
        (("Nd", "Rn"), [("Pr", "Rn"), ("Pm", "Rn"), ("Nd", "At"), ("Nd", "Fr")]),
    ]
    symbols = list(
        dict.fromkeys(
            symbol
            for pair, neighbors in checks
            for row in (pair, *neighbors)
            for symbol in row
        )
    )
    pot = InnerPotential(type_map=symbols, mode="nlh")
    idx = {s: i for i, s in enumerate(symbols)}
    radii = np.array([0.01, 0.05, 0.1, 0.2])

    def phi(a: str, b: str) -> np.ndarray:
        amp, rate = _pair_series(pot, idx[a], idx[b])
        scale = COULOMB * atomic_number(a) * atomic_number(b)
        return (amp * np.exp(-rate * radii[:, None])).sum(-1) / scale

    for pair, neighbors in checks:
        nb_mean = np.mean([phi(*n) for n in neighbors], axis=0)
        rel_diff = np.max(np.abs(phi(*pair) / nb_mean - 1.0))
        assert rel_diff < 0.06, (pair, rel_diff)


@pytest.mark.parametrize("mode", ["zbl", "nlh"])
def test_symmetric_pairs_and_zero_padding(mode: str) -> None:
    """Swapping two types leaves the row unchanged and padding rows vanish."""
    pot = InnerPotential(type_map=["H", "O", "U"], mode=mode)
    table = np.asarray(pot.pair_table).reshape(4, 4, -1)
    np.testing.assert_array_equal(table, np.swapaxes(table, 0, 1))
    np.testing.assert_array_equal(table[3], 0.0)
    np.testing.assert_array_equal(table[:, 3], 0.0)


@pytest.mark.parametrize("options", [{}, {"truncation": 1.2}])
def test_nlh_change_type_map_rebuilds_from_symbols(options: dict) -> None:
    """Reorder, extend and reduce the type map while preserving pair coefficients."""
    pot = InnerPotential(type_map=["O", "H"], mode="nlh", **options)
    original = np.asarray(_pair_series(pot, 0, 1)[0]).copy()
    for symbols in (["H", "O", "Fe"], ["H", "O"]):
        pot.change_type_map(symbols)
        assert pot.type_map == symbols
        assert pot.ntypes == len(symbols)
        assert pot.pair_table.shape == ((len(symbols) + 1) ** 2, 16)
        np.testing.assert_allclose(_pair_series(pot, 1, 0)[0], original, rtol=1e-12)
        fresh = InnerPotential(type_map=symbols, mode="nlh", **options)
        np.testing.assert_array_equal(pot.pair_table, fresh.pair_table)


def test_nlh_provenance_records_the_source_and_the_modification():
    """The attribution travels inside the data file."""
    meta = nlh_provenance()
    assert "10.5281/zenodo.14172633" in meta["source_data"]["doi"]
    assert "CC BY 4.0" in meta["source_data"]["licence"]
    assert "10.1103/PhysRevA.111.032818" in meta["source_paper"]["doi"]
    assert "not the coefficients published" in meta["modification"]
    assert "MP2" in meta["rows"]["Z1 = 5, Z2 = 10"]
    assert "nlh_coeffs.dat" in meta["rows"]["Z1, Z2 in {(21, 66), (54, 59), (54, 82)}"]
    assert "ZBL" in meta["rows"]["Z1 > 92 or Z2 > 92"]


# ---------------------------------------------------------------------------
# Truncation: the cubic Taylor remainder of the series at its end radius
# ---------------------------------------------------------------------------
def _pair_derivatives(pot: InnerPotential, r: float, atypes: list[int]) -> list[float]:
    """Return the pair energy and its first three radial derivatives."""
    import torch

    x = torch.tensor(r, dtype=torch.float64, device="cpu", requires_grad=True)
    zero = x * 0.0
    edge_vec = torch.stack(
        [torch.stack([x, zero, zero]), torch.stack([-x, zero, zero])]
    )
    out = atomic_pair_energies(
        edge_vec,
        torch.tensor([[0, 1], [1, 0]], device="cpu"),
        torch.tensor(atypes, dtype=torch.int64, device="cpu"),
        torch.tensor([True, True], device="cpu"),
        pot.pair_table,
        2,
    ).sum()
    values = [out]
    for _ in range(3):
        values.append(torch.autograd.grad(values[-1], x, create_graph=True)[0])
    return [float(v.detach()) for v in values]


def _series_derivatives(pot: InnerPotential, r: float, ia: int, ib: int) -> list[float]:
    """Return the untruncated series of one type pair and its first three derivatives."""
    amp, rate = _pair_series(pot, ia, ib)
    return [series_derivative(amp, rate, r, n) for n in range(4)]


def test_truncated_term_is_the_taylor_remainder():
    """Below the end the term is V minus its cubic Taylor polynomial; zero beyond."""
    pot = InnerPotential(type_map=["C", "O"], mode="zbl", truncation=1.2)
    end = _end_radius(pot, 0, 1)
    amp, rate = _pair_series(pot, 0, 1)
    # The remainder cancels the series to many digits near the end, so the
    # tolerance is relative to the series value there.
    atol = 1e-12 * series_derivative(amp, rate, end, 0)
    for fraction in (0.2, 0.5, 0.9, 0.999):
        r = fraction * end
        np.testing.assert_allclose(
            _pair_derivatives(pot, r, [0, 1])[0],
            truncated(amp, rate, r, end),
            rtol=1e-10,
            atol=atol,
        )
    for fraction in (1.0, 1.01, 1.5):
        assert _pair_derivatives(pot, fraction * end, [0, 1])[0] == 0.0


@pytest.mark.parametrize("mode", ["zbl", "nlh"])
def test_truncated_term_is_c3_at_its_end(mode):
    """Value and the first three derivatives vanish as the end is approached."""
    pot = InnerPotential(type_map=["Fe", "O"], mode=mode)
    end = _end_radius(pot, 0, 1)
    inside = _pair_derivatives(pot, end * (1.0 - 1e-7), [0, 1])
    scale = _series_derivatives(pot, end, 0, 1)
    for order, value in enumerate(inside):
        assert abs(value) <= 1e-5 * abs(scale[order]) + 1e-12, (order, value)


@pytest.mark.parametrize("mode", ["zbl", "nlh"])
def test_truncated_term_is_positive_decreasing_and_convex(mode: str) -> None:
    """The energy, slope and curvature have opposite successive signs inside the cutoff."""
    import torch

    type_map = ["H", "Li", "C", "O", "F", "Na", "Si", "Fe", "Cu", "Cs", "W", "U"]
    pot = InnerPotential(type_map=type_map, mode=mode)
    pairs = np.stack(np.triu_indices(len(type_map)), axis=1)
    end = pot.truncation * covalent_radii_from_type_map(type_map)[pairs].sum(axis=1)
    fractions = np.array([0.1, 0.3, 0.6, 0.9, 0.99])
    distances = (end[:, None] * fractions).ravel()
    # Each disjoint dimer has one independent distance. Differentiating the sum
    # therefore gives every radial derivative in one reverse pass per order.
    radius = torch.from_numpy(distances).requires_grad_(True)
    vector = radius[:, None] * radius.new_tensor([1.0, 0.0, 0.0])
    types = torch.from_numpy(pairs.repeat(len(fractions), axis=0).ravel())
    nodes = torch.arange(types.numel(), device="cpu")
    atomic = atomic_pair_energies(
        torch.stack((vector, -vector), dim=1).reshape(-1, 3),
        torch.stack((nodes, nodes ^ 1)),
        types,
        torch.ones_like(nodes, dtype=torch.bool),
        pot.pair_table,
        types.numel(),
    )
    energy = atomic.reshape(-1, 2).sum(dim=1)
    slope = torch.autograd.grad(energy.sum(), radius, create_graph=True)[0]
    curvature = torch.autograd.grad(slope.sum(), radius)[0]
    assert torch.all(energy > 0)
    assert torch.all(slope < 0)
    assert torch.all(curvature > 0)


def test_padded_zero_length_edge_has_a_finite_hessian() -> None:
    """A masked edge of zero length leaves every second derivative finite."""
    import torch

    pot = InnerPotential(type_map=["O", "H"])
    edge_vec_np, edge_index, edge_mask = _two_atom_inputs(0.8)
    edge_vec_np = np.concatenate([edge_vec_np, np.zeros((1, 3))])
    edge_index = np.concatenate([edge_index, np.array([[0], [0]])], axis=1)
    edge_mask = np.concatenate([edge_mask, [False]])
    ev = torch.tensor(
        edge_vec_np, dtype=torch.float64, device="cpu", requires_grad=True
    )
    out = atomic_pair_energies(
        ev,
        torch.tensor(edge_index, device="cpu"),
        torch.tensor(np.array([0, 1], dtype=np.int64), device="cpu"),
        torch.tensor(edge_mask, device="cpu"),
        pot.pair_table,
        2,
    )
    grad = torch.autograd.grad(out.sum(), ev, create_graph=True)[0]
    hessian = torch.stack(
        [torch.autograd.grad(g, ev, retain_graph=True)[0] for g in grad.reshape(-1)]
    ).reshape(3, 3, 3, 3)
    assert torch.isfinite(grad).all()
    assert torch.isfinite(hessian).all()
    assert torch.count_nonzero(grad[2]) == 0
    assert torch.count_nonzero(hessian[2]) == torch.count_nonzero(hessian[:, :, 2]) == 0


@pytest.mark.parametrize("distance", [0.0, 1e-9])
def test_contact_curvature_in_single_precision(distance: float) -> None:
    """At nuclear contact the curvature is set by the regularized Coulomb term."""
    import torch

    pot = InnerPotential(["U"], precision="float32")
    x = torch.tensor(
        [distance, 0.0, 0.0], device="cpu", dtype=torch.float32, requires_grad=True
    )
    _, index, mask = _two_atom_inputs(distance)
    energy = atomic_pair_energies(
        torch.stack((x, -x)),
        torch.tensor(index, device="cpu"),
        torch.zeros(2, dtype=torch.long, device="cpu"),
        torch.tensor(mask, device="cpu"),
        pot.pair_table,
        2,
    ).sum()
    gradient = torch.autograd.grad(energy, x, create_graph=True)[0]
    curvature = torch.autograd.grad(gradient[0], x)[0][0]
    eps = 1e-10
    expected = (
        COULOMB
        * 92**2
        * sum(AMPLITUDES)
        * (2 * distance**2 - eps**2)
        / (distance**2 + eps**2) ** 2.5
    )
    assert curvature.item() == pytest.approx(expected, rel=3e-6)


@pytest.mark.parametrize("truncation", [True, 0.0, -1.0, float("nan"), float("inf")])
def test_truncation_must_be_finite_and_positive(truncation):
    with pytest.raises(ValueError, match="finite and positive"):
        InnerPotential(type_map=["O"], truncation=truncation)


def test_rejected_type_map_change_leaves_the_model_unchanged():
    """A map whose largest pair would end beyond the cutoff is refused before any change."""
    model = InnerPotentialAtomicModel(
        ["O", "H"], mode="zbl", rcut=4.0, sel=8, truncation=1.2
    )
    table = np.asarray(model.potential.pair_table).copy()
    with pytest.raises(ValueError, match="cutoff"):
        model.change_type_map(["O", "H", "Cs"])
    assert model.get_type_map() == ["O", "H"]
    assert model.potential.type_map == ["O", "H"]
    np.testing.assert_array_equal(np.asarray(model.potential.pair_table), table)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_remap_analytical_pairs(backend: str) -> None:
    """Tables, atomic energies and device buffers follow the type map through reload."""
    if backend == "torch":
        import torch

        from deepmd.execution.bindings.atomic_model import (
            InnerPotentialAtomicModel as TensorModel,
        )
        from deepmd.execution.runtime import (
            env,
        )

        model = TensorModel(type_map=["Ni", "O"], rcut=4.0, truncation=1.05).to(
            env.DEVICE
        )
    else:
        model = InnerPotentialAtomicModel(
            type_map=["Ni", "O"], rcut=4.0, truncation=1.05
        )

    table = model.potential.pair_table
    xp = array_api_compat.array_namespace(table)
    device = array_api_compat.device(table)
    vectors, index, mask = _two_atom_inputs(0.5)
    graph = NeighborGraph(
        n_node=xp.asarray([2], device=device),
        edge_index=xp.asarray(index, device=device),
        edge_vec=xp.asarray(vectors, device=device),
        edge_mask=xp.asarray(mask, device=device),
    )
    # The short distance keeps even H-H inside the truncation radius.
    for symbols, selected in [(["O", "Ni"], 0), (["O", "Ni", "H"], 2), (["Ni"], 0)]:
        model.change_type_map(symbols)
        reference = ZBLReference(symbols, 1.05).pair(0.5, selected, selected)
        assert reference > 0
        types = xp.full((2,), selected, dtype=xp.int64, device=device)
        restored = type(model).deserialize(model.serialize())
        for current in (model, restored):
            assert current.get_type_map() == current.potential.type_map == symbols
            assert current.potential.truncation == 1.05
            table = current.potential.pair_table
            if backend == "torch":
                assert isinstance(table, torch.Tensor)
                assert table.device == device
            assert table.shape == ((len(symbols) + 1) ** 2, 16)
            out = current.forward_common_atomic_graph(graph, types)
            np.testing.assert_allclose(
                to_numpy_array(out["energy"]), 0.5 * reference, rtol=1e-12
            )
        np.testing.assert_allclose(
            to_numpy_array(model.potential.pair_table),
            to_numpy_array(restored.potential.pair_table),
            rtol=1e-12,
        )
