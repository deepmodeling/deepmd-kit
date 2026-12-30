# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for type_map validation and local→global atom-type remapping."""

import numpy as np
import pytest

from dpa_adapt.data.errors import (
    DPADataError,
)
from dpa_adapt.data.loader import (
    load_data,
)
from dpa_adapt.data.type_map import (
    data_type_map,
    remap_atom_types,
)

PERIODIC_PREFIX_9 = ["H", "He", "Li", "Be", "B", "C", "N", "O", "F"]


def _make_system(tmp_path, name, type_indices, type_map):
    """Create a minimal deepmd/npy system and load it via dpdata."""
    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    n_atoms = len(type_indices)
    (root / "type.raw").write_text("\n".join(str(i) for i in type_indices) + "\n")
    if type_map is not None:
        (root / "type_map.raw").write_text("\n".join(type_map) + "\n")
    sd = root / "set.000"
    sd.mkdir(exist_ok=True)
    np.save(sd / "coord.npy", np.zeros((1, n_atoms * 3)))
    np.save(sd / "box.npy", np.eye(3).reshape(1, 9))
    return load_data(str(root))[0]


@pytest.mark.parametrize(
    ("names", "atoms", "expected"),
    [
        (["H", "C", "N", "O", "F"], [0, 1, 2, 3, 4], [0, 5, 6, 7, 8]),
        (["O", "H"], [0, 1, 0], [7, 0, 7]),
    ],
)
def test_remap_by_element(tmp_path, names, atoms, expected):
    system = _make_system(tmp_path, "system", atoms, names)
    assert data_type_map(system) == names
    actual = remap_atom_types(
        np.array(atoms), system, PERIODIC_PREFIX_9, ["H", "C", "N", "O", "F"]
    )
    np.testing.assert_array_equal(actual, expected)


def test_no_type_map(tmp_path):
    system = _make_system(tmp_path, "system", [0, 1], None)
    assert data_type_map(system) == []
    types = np.array([0, 1])
    np.testing.assert_array_equal(
        remap_atom_types(types, system, PERIODIC_PREFIX_9), types
    )
    np.testing.assert_array_equal(
        remap_atom_types(types, system, PERIODIC_PREFIX_9, ["C", "F"]), [5, 8]
    )
    with pytest.raises(DPADataError, match="out of range"):
        remap_atom_types(np.array([0, 42]), system, PERIODIC_PREFIX_9)


@pytest.mark.parametrize(
    ("names", "supplied"), [(["H", "Xx"], None), (["H", "O"], ["H", "C", "Xx"])]
)
def test_unsupported_element(tmp_path, names, supplied):
    system = _make_system(tmp_path, "system", [0, 1], names)
    atoms = np.array([0, 1])
    with pytest.raises(DPADataError, match=r"not supported.*Xx"):
        remap_atom_types(atoms, system, PERIODIC_PREFIX_9, supplied)
    np.testing.assert_array_equal(remap_atom_types(atoms, system, [], supplied), atoms)
