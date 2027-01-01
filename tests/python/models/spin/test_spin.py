# SPDX-License-Identifier: LGPL-3.0-or-later
"""Spin configuration and the layout of virtual sites."""

import numpy as np
import pytest

from deepmd.dpmodel.options.composition import (
    env_protection_descriptors,
)
from deepmd.dpmodel.spin import (
    Spin,
    normalize_spin_use_spin,
    parse_spin_scheme,
)


def test_hybrid_only_configures_environment_matrix_children() -> None:
    environment = {"type": "se_e2_a", "env_protection": 0.02}
    dpa4 = {"type": "DPA4", "eps": 1e-7}
    nested_environment = {"type": "se_atten"}
    hybrid = {
        "type": "hybrid",
        "env_protection": 0.04,
        "list": [nested_environment, {"type": "dpa4c"}, {"type": "SeZM"}],
    }
    descriptor = {
        "type": "hybrid",
        "env_protection": 0.03,
        "list": [environment, dpa4, hybrid],
    }
    first, second = env_protection_descriptors(descriptor)
    assert first is environment and second is nested_environment
    assert environment["env_protection"] == 0.02
    assert nested_environment["env_protection"] == 0.04
    assert "env_protection" not in descriptor
    assert "env_protection" not in hybrid
    assert dpa4 == {"type": "DPA4", "eps": 1e-7}


def test_magnetic_species_follow_type_order() -> None:
    symbols = ["Ni", "O", "H"]
    mask = [True, False, True]
    for entries in (mask, [2, 0], ["H", "Ni"]):
        original = entries.copy()
        assert normalize_spin_use_spin(entries, symbols) == mask
        assert entries == original
    assert normalize_spin_use_spin([], symbols) == [False] * 3


def test_invalid_spin_masks() -> None:
    symbols = ["Ni", "O", "H"]
    with pytest.raises(ValueError, match="absent from type_map"):
        normalize_spin_use_spin(["Fe"], symbols)
    for entries in (
        [-1],
        [3],
        [True, False],
        [1, False],
        [True, 0, True],
        ["Ni", 1],
        [0.5],
    ):
        with pytest.raises(ValueError):
            normalize_spin_use_spin(entries, symbols)


@pytest.mark.parametrize(
    "active, placeholders",
    [([False, False], [2, 3]), ([False, True, False, True], [4, 6])],
)
def test_virtual_sites(active: list[bool], placeholders: list[int]) -> None:
    """Each inactive species has a placeholder excluded from every pair."""
    size = len(active)
    spin = Spin(active, 0.1)
    assert spin.get_ntypes_real() == size
    assert spin.get_ntypes_spin() == sum(active)
    assert spin.get_ntypes_real_and_spin() == size + sum(active)
    assert spin.get_ntypes_input() == 2 * size
    np.testing.assert_array_equal(spin.get_use_spin(), active)
    np.testing.assert_allclose(spin.get_virtual_scale_mask(), np.array(active) * 0.1)
    assert sorted(spin.get_pair_exclude_types()) == [
        [site, other] for site in placeholders for other in range(2 * size)
    ]


def test_virtual_scale_layouts() -> None:
    """Scales for magnetic types are assigned in type-map order."""
    active = [False, True, False, True]
    by_type = Spin(active, [0.1, 0.2, 0.1, 0.3])
    magnetic = Spin(active, [0.2, 0.3])
    expected = [0.0, 0.2, 0.0, 0.3]
    np.testing.assert_allclose(magnetic.get_virtual_scale(), expected)
    np.testing.assert_allclose(magnetic.get_virtual_scale_mask(), expected)
    np.testing.assert_allclose(by_type.get_virtual_scale_mask(), expected)
    scalar = Spin(active, 1)
    np.testing.assert_array_equal(scalar.get_virtual_scale(), [1.0] * 4)
    for invalid in (True, np.inf, [np.nan, -1.0, 0.0, 1.0]):
        with pytest.raises(ValueError, match="finite real"):
            Spin(active, invalid)
    assert scalar.get_pair_exclude_types() == by_type.get_pair_exclude_types()


@pytest.mark.parametrize(
    "scheme,mode",
    [
        ("deepspin", None),
        ("native:soc", "orbit"),
        ("native:nonsoc", "exchange"),
        ("native", "orbit"),
        ("native:orbit", "orbit"),
        ("native:exchange", "exchange"),
    ],
)
def test_native_spin_scheme_mode(scheme: str, mode: str | None) -> None:
    assert parse_spin_scheme(scheme) == mode


@pytest.mark.parametrize("scheme", ["native:", "native:unknown", "native:orbit:extra"])
def test_invalid_native_spin_scheme(scheme: str) -> None:
    with pytest.raises(ValueError, match="Unknown spin scheme"):
        parse_spin_scheme(scheme)
