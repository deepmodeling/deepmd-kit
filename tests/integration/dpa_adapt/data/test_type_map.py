# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for type_map validation and local→global atom-type remapping."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from dpa_adapt.data import (
    convert,
)
from dpa_adapt.data.errors import (
    DPADataError,
)
from dpa_adapt.data.systems import (
    load_data,
)
from dpa_adapt.data.type_map import (
    data_type_map,
    remap_atom_types,
    system_types,
)
from tests.integration.dpa_adapt.fixtures.systems import (
    write_system,
)

PERIODIC_PREFIX_9 = ["H", "He", "Li", "Be", "B", "C", "N", "O", "F"]


pytestmark = pytest.mark.cpu_ci


def test_named_and_unnamed_species(tmp_path: Path) -> None:
    root = write_system(tmp_path / "system", elements=("O", "H"))
    (system,) = load_data(root)
    names = data_type_map(system)
    types = np.array([0, 1, -1])
    assert names == ["O", "H"]
    np.testing.assert_array_equal(
        remap_atom_types(types, ["O", "H", "Xx"], ["H", "O"]), [1, 0, -1]
    )
    actual = remap_atom_types(types, names, PERIODIC_PREFIX_9, ["C", "F"])
    np.testing.assert_array_equal(actual, [7, 0, -1])

    (root / "type.raw").write_text("0\n-1\n")
    output = tmp_path / "reordered"
    convert(str(root), str(output), fmt="deepmd/npy", type_map=["H", "O"], strict=True)
    np.testing.assert_array_equal(np.loadtxt(output / "type.raw"), [1, -1])
    (padded,) = load_data(output)
    np.testing.assert_array_equal(
        system_types(padded), np.tile([1, -1], (len(padded), 1))
    )

    (root / "type_map.raw").unlink()
    (system,) = load_data(root)
    names = data_type_map(system)
    assert names == []
    np.testing.assert_array_equal(
        remap_atom_types(types, names, PERIODIC_PREFIX_9), types
    )
    np.testing.assert_array_equal(
        remap_atom_types(types, names, PERIODIC_PREFIX_9, ["C", "F"]), [5, 8, -1]
    )
    with pytest.raises(DPADataError, match="out of range"):
        remap_atom_types(np.array([0, 42]), names, PERIODIC_PREFIX_9)


def test_mixed_type_map_uses_per_frame_species(tmp_path: Path) -> None:
    source = write_system(
        tmp_path / "mixed",
        real_atom_types=np.array([[1, 2], [2, -1], [2, 1]]),
    )
    (source / "type_map.raw").write_text("C\nO\nH\n")
    (source / "type.raw").write_text("0\n0\n")
    output = tmp_path / "reordered"
    convert(source, str(output), type_map=["H", "O"], strict=True)
    (system,) = load_data(output)
    np.testing.assert_array_equal(system_types(system), [[1, 0], [0, -1], [0, 1]])
    with pytest.raises(DPADataError, match=r"not supported.*O"):
        convert(source, str(tmp_path / "incomplete"), type_map=["H"])


@pytest.mark.parametrize(
    ("names", "supplied"), [(["H", "Xx"], None), ([], ["H", "Xx", "O"])]
)
def test_unsupported_element(names: list[str], supplied: list[str] | None) -> None:
    atoms = np.array([0, 1])
    with pytest.raises(DPADataError, match=r"not supported.*Xx"):
        remap_atom_types(atoms, names, PERIODIC_PREFIX_9, supplied)
    np.testing.assert_array_equal(remap_atom_types(atoms, names, [], supplied), atoms)
