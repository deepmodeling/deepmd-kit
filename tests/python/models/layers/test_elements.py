# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest

from deepmd.atomistic.elements import (
    PERIODIC_TABLE,
)
from deepmd.dpmodel.elements.configuration import (
    electronic_configuration_embedding,
    normalized_electronic_configuration_embedding,
    orbital_populations,
    subshell_occupations,
)
from deepmd.dpmodel.elements.prior import (
    ELEMENT_PRIOR_FEATURES,
    element_descriptors,
    element_prior,
    standardize_descriptors,
    valence_occupations,
)

_PERIODIC_TYPE_MAP = list(PERIODIC_TABLE)


def test_descriptors_match_the_periodic_table() -> None:
    """Period, group, radius and valence counts of known elements."""
    descriptors = element_descriptors(_PERIODIC_TYPE_MAP)
    assert descriptors.shape == (118, 8)
    np.testing.assert_allclose(descriptors[:, 3], np.log(np.arange(1, 119)), rtol=1e-12)
    # ``log Z`` is the fourth descriptor; the valence counts follow it.
    expected = {
        "H": (1, 1, 1, 0, 0, 0),
        "C": (2, 14, 2, 2, 0, 0),
        "Fe": (4, 8, 2, 0, 6, 0),
        "Pd": (5, 10, 0, 0, 10, 0),
        "La": (6, 3, 2, 0, 1, 0),
        "Ce": (6, 3, 2, 0, 1, 1),
        "Au": (6, 11, 1, 0, 10, 14),
        "Og": (7, 18, 2, 6, 10, 14),
    }
    for first, last in (("La", "Lu"), ("Ac", "Lr")):
        start = _PERIODIC_TYPE_MAP.index(first)
        stop = _PERIODIC_TYPE_MAP.index(last) + 1
        np.testing.assert_array_equal(descriptors[start:stop, 1], 3)
    for element, values in expected.items():
        row = descriptors[_PERIODIC_TYPE_MAP.index(element)]
        np.testing.assert_array_equal(row[[0, 1, 4, 5, 6, 7]], values)
    # The covalent radius column reads the table the descriptor already uses.
    from deepmd.dpmodel.elements.radii import (
        COVALENT_RADII,
    )

    for element in ("H", "C", "Fe", "Au"):
        z = _PERIODIC_TYPE_MAP.index(element) + 1
        assert descriptors[z - 1][2] == pytest.approx(COVALENT_RADII[z - 1])


def test_all_subshell_counts_recover_the_atomic_number() -> None:
    """Every ground-state configuration sums to its own electron count."""
    for element in _PERIODIC_TYPE_MAP:
        occupations = subshell_occupations(element)
        assert sum(occupations.values()) == _PERIODIC_TYPE_MAP.index(element) + 1
        s, p, d, f = valence_occupations(element)
        assert min(s, p, d, f) >= 0


def test_standardization_is_exact() -> None:
    """The standardized descriptors are centered and scaled column by column."""
    standardized, mean, scale = standardize_descriptors(
        element_descriptors(_PERIODIC_TYPE_MAP)
    )
    np.testing.assert_allclose(standardized.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(standardized.std(axis=0), 1.0, atol=1e-12)
    np.testing.assert_allclose(
        standardized * scale + mean, element_descriptors(_PERIODIC_TYPE_MAP), atol=1e-12
    )
    symbols = ["U", "H", "Ce"]
    selected, mu, sigma = element_prior(symbols, padding=True)
    np.testing.assert_array_equal(
        selected[:-1], standardized[[_PERIODIC_TYPE_MAP.index(s) for s in symbols]]
    )
    np.testing.assert_array_equal(selected[-1], 0)
    np.testing.assert_array_equal(mu, mean)
    np.testing.assert_array_equal(sigma, scale)
    for values, other in zip(
        (selected, mu, sigma), element_prior(symbols, padding=True), strict=True
    ):
        assert not np.shares_memory(values, other)
    # A column without spread keeps unit scale instead of dividing by zero.
    constant, _, unit = standardize_descriptors(
        np.ones((4, len(ELEMENT_PRIOR_FEATURES)))
    )
    assert np.all(unit == 1.0)
    assert np.all(constant == 0.0)


def test_fe() -> None:
    res = orbital_populations("Fe")
    expected_res = {
        (1, "s"): [2],
        (2, "s"): [2],
        (2, "p"): [2, 2, 2],
        (3, "s"): [2],
        (3, "p"): [2, 2, 2],
        (3, "d"): [2, 1, 1, 1, 1],
        (4, "s"): [2],
        (4, "p"): [0, 0, 0],
        (4, "d"): [0, 0, 0, 0, 0],
        (4, "f"): [0, 0, 0, 0, 0, 0, 0],
        (5, "s"): [0],
        (5, "p"): [0, 0, 0],
        (5, "d"): [0, 0, 0, 0, 0],
        (5, "f"): [0, 0, 0, 0, 0, 0, 0],
        (6, "s"): [0],
        (6, "p"): [0, 0, 0],
        (6, "d"): [0, 0, 0, 0, 0],
        (7, "s"): [0],
        (7, "p"): [0, 0, 0],
    }
    assert {kk: list(vv) for kk, vv in res.items()} == expected_res

    # Four singly occupied 3d orbitals precede the filled 4s orbital.
    spin = [1, 1] * 10 + [-1, 1] * 4 + [1, 1] + [-1, -1] * 44
    assert list(electronic_configuration_embedding["Fe"]) == spin
    assert list(normalized_electronic_configuration_embedding["Fe"]) == [
        value / len(spin) ** 0.5 for value in spin
    ]
